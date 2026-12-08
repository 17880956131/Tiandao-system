# -*- coding: utf-8 -*-
"""
TrainingDataPipeline — 统一训练数据加载管道 v1.0

填补缺口:
  之前系统无标准 PyTorch Dataset/DataLoader 训练数据管道。
  训练引擎使用随机张量, unified_multimodal_trainer 手写批次循环。

功能:
  1. TextDataset: 开放语料文本 Dataset (txt/jsonl/parquet)
  2. MultimodalDataset: 文本+图像+音频联合数据集
  3. create_train_dataloader: 一行代码创建完整训练管道
  4. 自动 collate + padding + 词表映射
"""

from __future__ import annotations

import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = get_logger("data_storage_pipeline")

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    Dataset = object
    DataLoader = object


class TextDataset(Dataset if _HAS_TORCH else object):
    def __init__(self,
                 data_paths: List[str],
                 max_seq_len: int = 256,
                 max_samples: int = 10000,
                 min_text_len: int = 4):
        super().__init__()
        self.max_seq_len = max_seq_len
        self._texts: List[str] = []
        self._labels: List[str] = []

        for path in data_paths:
            if not os.path.exists(path):
                logger.debug("Dataset path not found: %s", path)
                continue
            count = self._load_file(path, min_text_len, max_samples - len(self._texts))
            logger.info("Loaded %d samples from %s", count, path)
            if len(self._texts) >= max_samples:
                break

        if not self._texts:
            # [Phase 10-补丁3 P0-2] L10 修正：合成兜底显式标注（label='synthetic'），不静默混合
            self._texts = self._generate_synthetic(max_samples)
            self._labels = ['synthetic'] * len(self._texts)
        logger.info("TextDataset: %d samples", len(self._texts))

    def _load_file(self, path: str, min_len: int, max_remaining: int) -> int:
        count = 0
        ext = path.rsplit('.', 1)[-1].lower()
        try:
            if ext == 'txt':
                count += self._load_txt(path, min_len, max_remaining)
            elif ext in ('jsonl', 'json'):
                count += self._load_jsonl(path, min_len, max_remaining)
            elif ext in ('parquet', 'pq'):
                count += self._load_parquet(path, min_len, max_remaining)
        except Exception as e:
            logger.warning("Failed to load %s: %s", path, e)
        return count

    def _load_txt(self, path: str, min_len: int, max_count: int) -> int:
        count = 0
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                line = line.strip()
                if len(line) >= min_len and count < max_count:
                    self._texts.append(line)
                    self._labels.append('text')
                    count += 1
        return count

    def _load_jsonl(self, path: str, min_len: int, max_count: int) -> int:
        count = 0
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    text = obj.get('text', obj.get('content', obj.get('sentence', '')))
                    if isinstance(text, list):
                        text = ' '.join(str(t) for t in text)
                    text = str(text).strip()
                    if len(text) >= min_len and count < max_count:
                        self._texts.append(text)
                        self._labels.append(obj.get('label', 'text'))
                        count += 1
                except (json.JSONDecodeError, KeyError):
                    continue
        return count

    def _load_parquet(self, path: str, min_len: int, max_count: int) -> int:
        try:
            import pyarrow.parquet as pq
            table = pq.read_table(path, columns=['text'] if 'text' in pq.read_schema(path).names else None)
            text_col = table.column('text') if 'text' in table.column_names else table.column(0)
            count = 0
            for val in text_col.to_pylist():
                text = str(val).strip()
                if len(text) >= min_len and count < max_count:
                    self._texts.append(text)
                    self._labels.append('text')
                    count += 1
            return count
        except ImportError:
            logger.debug("pyarrow not available, skipping parquet: %s", path)
            return 0

    def _generate_synthetic(self, n: int) -> List[str]:
        templates = [
            "The system detected a {noun} in the {location}.",
            "User asked to {action} the {noun} with {setting}.",
            "Processing {noun} data from {source} at {time}.",
            "Cognitive matrix reports {metric} value of {value}.",
            "Hilbert coherence reached {value} during {phase}.",
        ]
        nouns = ["camera", "sensor", "microphone", "display", "module"]
        locations = ["backend", "frontend", "perception layer", "memory bus"]
        actions = ["calibrate", "adjust", "reset", "configure", "update"]
        settings = ["high precision", "low latency", "default mode", "eco mode"]
        sources = ["visual stream", "audio channel", "tactile sensor", "network"]
        metrics = ["energy", "coherence", "entropy", "purity", "stability"]
        phases = ["initialization", "evolution", "measurement", "decoherence"]

        import random
        texts = []
        for _ in range(n):
            text = random.choice(templates).format(
                noun=random.choice(nouns),
                location=random.choice(locations),
                action=random.choice(actions),
                setting=random.choice(settings),
                source=random.choice(sources),
                time=f"{random.randint(1, 24)}:{random.randint(0, 59):02d}",
                metric=random.choice(metrics),
                value=f"{random.random():.3f}",
                phase=random.choice(phases),
            )
            texts.append(text)
        return texts

    def __len__(self) -> int:
        return len(self._texts)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        text = self._texts[idx]
        label = self._labels[idx] if idx < len(self._labels) else 'text'
        return {
            'text': text,
            'label': label,
            # [Phase 10-补丁3 P0-2] L10：合成样本显式标注（真实=text/synthetic 区分）
            'synthetic': label == 'synthetic',
            'len': len(text),
        }

    def collate_fn(self, batch: List[Dict]) -> Dict[str, Any]:
        return {
            'texts': [b['text'] for b in batch],
            'labels': [b['label'] for b in batch],
            'synthetics': [b.get('synthetic', False) for b in batch],
            'lens': [b['len'] for b in batch],
        }


class MultimodalDataset(Dataset if _HAS_TORCH else object):
    def __init__(self,
                 texts: Optional[List[str]] = None,
                 images: Optional[List[np.ndarray]] = None,
                 audio_paths: Optional[List[str]] = None,
                 max_samples: int = 500):
        super().__init__()
        self._texts = texts or []
        self._images = images or []
        self._audio_paths = audio_paths or []
        self._n = max(len(self._texts), len(self._images), len(self._audio_paths))
        if self._n == 0:
            self._n = max_samples
        self._n = min(self._n, max_samples)

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = {}
        if self._texts:
            item['text'] = self._texts[idx % len(self._texts)]
        if self._images:
            item['image'] = self._images[idx % len(self._images)]
        if self._audio_paths:
            item['audio_path'] = self._audio_paths[idx % len(self._audio_paths)]
        return item


def create_train_dataloader(
    data_paths: Optional[List[str]] = None,
    max_seq_len: int = 256,
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = -1,
) -> Tuple[Any, TextDataset]:
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch required for DataLoader")

    # P1-5 fix: auto-detect num_workers when set to -1
    if num_workers < 0:
        import os, platform
        cpu_count = os.cpu_count() or 4
        if platform.system() == 'Windows':
            num_workers = min(2, max(0, cpu_count - 1))
        else:
            num_workers = min(4, max(0, cpu_count - 1))

    if data_paths is None:
        data_paths = []
        for root in ['data', 'datasets', '.']:
            for pattern in ['*.txt', '*.jsonl', '*.parquet']:
                if not os.path.exists(root):
                    continue
                import glob
                data_paths.extend(glob.glob(os.path.join(root, pattern)))
            if data_paths:
                break

    dataset = TextDataset(data_paths=data_paths, max_seq_len=max_seq_len)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=num_workers > 0,
        collate_fn=dataset.collate_fn,
        drop_last=True,
    )

    return dataloader, dataset


def quick_train_dataset(batch_size: int = 8, n_batches: int = 50,
                        num_workers: int = 0, pin_memory: bool = False) -> Any:
    if not _HAS_TORCH:
        return None

    class QuickDataset(Dataset):
        def __init__(self, n: int):
            self._texts = TextDataset(data_paths=[], max_samples=n)._generate_synthetic(n)

        def __len__(self):
            return len(self._texts)

        def __getitem__(self, idx):
            return {'text': self._texts[idx], 'label': 'text', 'len': len(self._texts[idx])}

        def collate_fn(self, batch):
            return {'texts': [b['text'] for b in batch],
                    'labels': [b['label'] for b in batch],
                    'lens': [b['len'] for b in batch]}

    ds = QuickDataset(n_batches * batch_size)
    return DataLoader(ds, batch_size=batch_size, shuffle=True,
                       collate_fn=ds.collate_fn, drop_last=True,
                       num_workers=num_workers, pin_memory=pin_memory)

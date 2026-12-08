"""
训练数据管道 — 数据加载、分词、批次划分

负责从多种文件格式(JSON/JSONL/CSV/Parquet/TXT)加载文本数据，
构建词汇表，划分为训练/验证/测试集，生成批次数据。
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase
import gc
import json
import logging
import os
from typing import Any, List, Optional, Tuple

import numpy as np
import torch

from common.L1_0_definitions.constants.path_constants import resolve
from common.L2_0_tools.exception_handler import ExceptionHandler
from common.L1_0_definitions.config.trainer_config import (
    BatchItem, DataSplit, TRAIN_SPLIT, VAL_SPLIT,
)

_logger = logging.getLogger("DataPipeline")


class DataPipeline(ToolBase):
    def __init__(self, project_root: str, tokenizer, max_seq_len: int = 256,
                 batch_size: int = 16, max_items: int = 1000, _yaml_cfg: dict = None):
        self._project_root = project_root
        self._tokenizer = tokenizer
        self._max_seq_len = max_seq_len
        self._batch_size = batch_size
        self._max_items = max_items
        self._yaml_cfg = _yaml_cfg or {}
        self._all_items: List[BatchItem] = []
        self._split: Optional[DataSplit] = None
        self._discovered_paths: List[str] = []
        self._eh = ExceptionHandler.skip_on_error(_logger, "DataPipeline")

    @classmethod
    def from_config(cls, tokenizer, config_path: str = None):
        cfg = {}
        eh = ExceptionHandler.skip_on_error(_logger, "DataPipeline")

        def _load_config():
            nonlocal cfg
            import yaml
            cp = config_path if config_path else str(resolve('module_config', 'configs/systems/integration/module_integration.yaml'))
            # P327: 路由优先，路由不可用则保留原路径（降级）
            try:
                from common.L3_0_base.config.config_router import get_config_path
                _routed = get_config_path("module_integration", required=False)
                if _routed:
                    cp = str(_routed)
            except Exception as e:
                _logger.warning("_load_config 操作失败: %s", e)
            if os.path.exists(cp):
                with open(cp, "r", encoding="utf-8") as f:
                    root = yaml.safe_load(f)
                cfg = root.get("training_data_pipeline", {})

        eh.safe_execute(_load_config)

        return cls(
            project_root=cfg.get("data_root", "."),
            tokenizer=tokenizer,
            max_seq_len=cfg.get("max_seq_len", 256),
            batch_size=cfg.get("batch_size", 16),
            max_items=cfg.get("max_items", 10000),
            _yaml_cfg=cfg,
        )

    def load_from_files(self, file_paths: List[str], max_items: int = None,
                         build_vocab: bool = True) -> int:
        self._all_items.clear()
        self._split = None
        self._discovered_paths = list(file_paths)
        limit = max_items or self._max_items

        if hasattr(self._tokenizer, 'max_vocab'):
            self._tokenizer.max_vocab = max(self._tokenizer.max_vocab, 6308)

        for fpath in self._discovered_paths:
            items = self._load_file(fpath)
            self._all_items.extend(items)
            if len(self._all_items) >= limit:
                break

        if not self._all_items:
            _logger.info("[DataPipeline] 未发现数据，使用内置基础语料")
            self._all_items = self._builtin_corpus()

        if build_vocab:
            _logger.info("[DataPipeline] 解析完成: %d items, 开始构建词汇表...", len(self._all_items))
            self.build_vocabulary()
            _logger.info("[DataPipeline] 词汇表: %d tokens, 开始编码...", self._tokenizer.vocab_size)
        self.tokenize_all()
        self.split(seed=42)
        _logger.info("[DataPipeline] 加载 %d 条样本 from %d 文件",
                      len(self._all_items), len(file_paths))
        return len(self._all_items)

    def unload_data(self):
        self._all_items.clear()
        self._split = None
        self._discovered_paths.clear()
        gc.collect()

    def discover_and_load(self) -> int:
        self._all_items.clear()
        data_dir = os.path.join(self._project_root, "data")
        patterns = ["*.json", "*.jsonl", "*.parquet", "*.csv", "*.txt"]

        yaml_skip = self._yaml_cfg.get("exclude_dirs", []) if self._yaml_cfg else []
        skip_dirs = yaml_skip if yaml_skip else [
            'documentation-images', 'frequency_memories', 'data_pool', 'charts',
            'deployments', 'weight_snapshots', 'storage', 'exports', 'slices',
            'snapshots', 'audio']

        for root, _, files in os.walk(data_dir):
            for fn in files:
                path_parts = root.replace('\\', '/').split('/')
                if any(skip in path_parts for skip in skip_dirs):
                    continue
                if any(fn.endswith(p.lstrip("*")) for p in patterns):
                    self._discovered_paths.append(
                        os.path.join(root, fn))

        yaml_priority = self._yaml_cfg.get("source_priority", {}) if self._yaml_cfg else {}
        if yaml_priority:
            def _quality_score(fp):
                for src, prio in yaml_priority.items():
                    if src.lower() in fp.lower():
                        return -prio
                return -(yaml_priority.get("default", 0))
        else:
            def _quality_score(fp):
                s = 0
                if 'modelscope_datasets' in fp:  s += 100
                if 'parquet' in fp.lower():       s += 80
                if 'text/' in fp:                 s += 60
                if 'MOSI' in fp:                  s += 40
                if 'custom_datasets' in fp:       s += 20
                return -s

        self._discovered_paths.sort(key=_quality_score)

        for fpath in self._discovered_paths:
            items = self._load_file(fpath)
            self._all_items.extend(items)
            if len(self._all_items) >= self._max_items:
                break

        if not self._all_items:
            _logger.info("[DataPipeline] 未发现数据，使用内置基础语料")
            self._all_items = self._builtin_corpus()

        _logger.info("[DataPipeline] 加载 %d 条样本 from %d 文件",
                      len(self._all_items), len(self._discovered_paths))
        return len(self._all_items)

    def _load_file(self, fpath: str) -> List[BatchItem]:
        def _parse_json():
            with open(fpath, "r", encoding="utf-8") as f:
                obj = json.load(f)
            return self._extract_texts(obj)

        def _parse_jsonl():
            texts = []
            with open(fpath, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = self._eh.safe_execute(
                        lambda: self._extract_texts(json.loads(line)),
                        default_return=[line[:512]],
                        operation="parse_jsonl_line"
                    )
                    texts.extend(obj)
            return texts

        def _parse_csv():
            try:
                import csv as _csv
                texts = []
                with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                    reader = _csv.reader(f)
                    next(reader, None)
                    for row in reader:
                        for cell in row:
                            cell = cell.strip()
                            if cell and len(cell) > 2:
                                texts.append(cell[:512])
                return texts
            except Exception:
                with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                    return [f.read(20480)]

        def _parse_txt():
            with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                return [f.read(20480)]

        def _parse_parquet():
            try:
                import pyarrow.parquet as pq
                table = pq.read_table(fpath)
                texts = []
                for col in table.column_names:
                    for val in table.column(col)[:5000]:
                        val_str = str(val.as_py()) if hasattr(val, 'as_py') else str(val)
                        texts.append(val_str[:512])
                return texts
            except ImportError:
                try:
                    import pandas as pd
                    df = pd.read_parquet(fpath)
                    texts = []
                    for col in df.columns:
                        for val in df[col].dropna().head(5000):
                            texts.append(str(val)[:512])
                    return texts
                except ImportError:
                    return []
            except Exception:
                return []

        items: List[BatchItem] = []
        ext = os.path.splitext(fpath)[1].lower()

        parse_funcs = {
            ".json": _parse_json,
            ".jsonl": _parse_jsonl,
            ".csv": _parse_csv,
            ".txt": _parse_txt,
            ".parquet": _parse_parquet,
        }

        texts = self._eh.safe_execute(
            parse_funcs.get(ext, lambda: [os.path.basename(fpath)]),
            default_return=[],
            operation=f"load_file_{ext}"
        )

        for t in texts:
            if t and t.strip():
                items.append(BatchItem(
                    token_ids=[], text=t, source=os.path.basename(fpath),
                ))

        return items

    @staticmethod
    def _extract_texts(obj: Any) -> List[str]:
        texts: List[str] = []
        text_keys = ('text', 'sentence', 'sentence1', 'sentence2', 'content',
                      'title', 'question', 'answer', 'passage', 'summary', 'review')
        if isinstance(obj, str):
            texts.append(obj[:512])
        elif isinstance(obj, dict):
            for tk in text_keys:
                if tk in obj and isinstance(obj[tk], str) and len(obj[tk]) > 1:
                    texts.append(str(obj[tk])[:512])
            for k, v in obj.items():
                if isinstance(v, str) and k not in text_keys and len(v) > 1 and len(v) < 512:
                    texts.append(v[:512])
            combined = " ".join(str(v) for v in obj.values() if isinstance(v, (str, int, float)) and len(str(v)) < 200)
            if combined and len(combined) > 5:
                texts.append(combined[:512])
        elif isinstance(obj, list):
            for item in obj[:50]:
                texts.extend(DataPipeline._extract_texts(item))
        return [t for t in texts if t.strip() and len(t.strip()) > 2]

    @staticmethod
    def _builtin_corpus() -> List[BatchItem]:
        corpus = [
            "天道系统是一个自进化的认知架构",
            "知识图谱从传感器数据中抽取实体关系",
            "脉冲神经网络基于LIF神经元模型",
            "世界模型通过JEPA架构预测未来状态",
            "三线验证确保多模态输入的一致性",
            "认知矩阵融合视觉特征和知识图谱特征",
            "反思引擎分析历史错误模式优化推理",
            "注意力机制使用分组查询多头自注意力",
            "持续学习者从用户行为中提取训练信号",
            "记忆蒸馏器将短期记忆压缩为长期知识",
        ]
        import hashlib
        texts = []
        for t in corpus:
            for i in range(3):
                seed = hashlib.md5(f"{t}_{i}".encode()).hexdigest()[:4]
                variant = t.replace(
                    t[t.find("用") + 1:][:1] if "用" in t else t[2:3],
                    seed,
                ) if len(seed) < len(t) else t + seed
                texts.append(variant if variant != t else t + " " + seed)
        return [BatchItem(token_ids=[], text=t, source="builtin") for t in texts]

    def build_vocabulary(self) -> int:
        if not self._all_items:
            self.discover_and_load()
        texts = [item.text for item in self._all_items]
        self._tokenizer.build_from_texts(texts, min_freq=1, max_subword_len=4)
        self._tokenizer.save()
        return self._tokenizer.vocab_size

    def tokenize_all(self):
        for item in self._all_items:
            item.token_ids = self._tokenizer.encode(item.text, self._max_seq_len)

    def pad_all_items(self, pad_to: int):
        pad_id = self._tokenizer.pad_token_id
        for item in self._all_items:
            ids = item.token_ids[:pad_to]
            if len(ids) < pad_to:
                ids = ids + [pad_id] * (pad_to - len(ids))
            item.token_ids = ids

    def split(self, seed: int = 42) -> DataSplit:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(self._all_items))
        n = len(self._all_items)
        n_train = int(n * TRAIN_SPLIT)
        n_val = int(n * VAL_SPLIT)
        self._split = DataSplit(
            train=[self._all_items[idx] for idx in indices[:n_train]],
            val=[self._all_items[idx] for idx in indices[n_train:n_train + n_val]],
            test=[self._all_items[idx] for idx in indices[n_train + n_val:]],
        )
        _logger.info("[DataPipeline] 划分: train=%d val=%d test=%d",
                      len(self._split.train), len(self._split.val),
                      len(self._split.test))
        return self._split

    def get_batch(self, items: List[BatchItem]) -> Tuple[torch.Tensor, torch.Tensor, list]:
        take = items[:self._batch_size]
        if not take:
            return (
                torch.zeros((1, 8), dtype=torch.long),
                torch.zeros((1, 8), dtype=torch.long),
                [""],
            )
        max_len = max(len(it.token_ids) for it in take)
        batch_ids = []
        targets = []
        for it in take:
            ids = it.token_ids[:max_len]
            batch_ids.append(ids)
            tgt = ids[1:] + [self._tokenizer.pad_token_id]
            targets.append(tgt)
        return (
            torch.tensor(batch_ids, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long),
            [it.text[:50] for it in take],
        )

    @property
    def split_data(self) -> Optional[DataSplit]:
        return self._split

    @property
    def num_samples(self) -> int:
        return len(self._all_items)

    def add_external_sample(self, text: str):
        item = BatchItem(token_ids=[], text=text[:self._max_seq_len],
                         source="visual_closed_loop")
        self._all_items.append(item)

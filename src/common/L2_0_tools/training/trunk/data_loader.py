# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base.os_abstraction import get_os_adapter
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L2_0_tools.tools_core.tool_base import ToolBase

import json
import logging
from common.L1_0_definitions.brand import get_logger
from typing import Any, List, Tuple

import numpy as np

_log = get_logger("trunk")


class TrunkDataLoader(ToolBase):
    @staticmethod
    def load_jsonl_files(pattern: str = path_canon.canonicalize("data/datasets/**/*.jsonl"),
                         max_samples: int = 5000) -> List[str]:
        import glob
        texts = []
        for fpath in glob.glob(pattern, recursive=True):
            if len(texts) >= max_samples:
                break
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    for line in f:
                        if len(texts) >= max_samples:
                            break
                        try:
                            obj = json.loads(line)
                            for key in ("text", "content", "query", "question",
                                        "input", "instruction", "sentence"):
                                if key in obj:
                                    t = str(obj[key]).strip()
                                    if len(t) > 4:
                                        texts.append(t[:500])
                                        break
                        except Exception:
                            continue
            except Exception as e:
                _log.warning("load_jsonl_files 操作失败: %s", e)
        _log.info("JSONL加载: %d 样本 from %s", len(texts), pattern)
        return texts

    @staticmethod
    def load_txt_files(pattern: str = path_canon.canonicalize("data/datasets/**/*.txt"),
                       max_samples: int = 5000) -> List[str]:
        import glob
        texts = []
        for fpath in glob.glob(pattern, recursive=True):
            if "requirements" in fpath or "void" in fpath or "test" in fpath:
                continue
            if len(texts) >= max_samples:
                break
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if len(line) > 4:
                            texts.append(line[:500])
                            if len(texts) >= max_samples:
                                break
            except Exception as e:
                _log.warning("load_txt_files 操作失败: %s", e)
        _log.info("TXT加载: %d 样本", len(texts))
        return texts

    @staticmethod
    def _auto_num_workers() -> int:
        """P1-5 fix: auto-detect optimal num_workers for DataLoader.
        
        On Windows, keep conservative (max 2) to avoid multiprocessing issues.
        On Linux/macOS, use min(cpu_count-1, 4) for better throughput.
        """
        import os
        import platform
        cpu_count = os.cpu_count() or 4
        if get_os_adapter().is_windows():
            return min(2, max(0, cpu_count - 1))
        return min(4, max(0, cpu_count - 1))

    @staticmethod
    def build_tensor_loader(texts: List[str], batch_size: int = 8,
                            max_seq_len: int = 128, num_workers: int = -1,
                            pin_memory: bool = False) -> Any:
        if not texts:
            return None

        import torch
        from torch.utils.data import TensorDataset, DataLoader

        # P1-5 fix: auto-detect num_workers when set to -1
        if num_workers < 0:
            num_workers = TrunkDataLoader._auto_num_workers()

        n = len(texts)
        encoded = np.zeros((n, max_seq_len), dtype=np.int64)
        for i, t in enumerate(texts):
            chars = np.frombuffer(t[:max_seq_len].encode('utf-8'), dtype=np.uint8).astype(np.int64)
            if len(chars) > max_seq_len:
                chars = chars[:max_seq_len]
            encoded[i, :len(chars)] = chars

        tensor = torch.from_numpy(encoded)
        dataset = TensorDataset(tensor, tensor)
        # [P404] 显式传 generator！不要让 DataLoader 自己创建！
        # 否则 PyTorch 的 _device.py 会做设备一致性检查，
        # 如果全局设备被设成了 xpu，就会报 "Expected xpu generator but found cpu"
        from common.L2_0_tools.device.device_adapter import DeviceAdapter
        g = DeviceAdapter.get_instance().get_generator(seed=42)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=pin_memory,
                          generator=g)

    @staticmethod
    def load_all(max_samples: int = 2000) -> Tuple[List[str], Any]:
        texts = []
        texts += TrunkDataLoader.load_txt_files(max_samples=max_samples)
        if len(texts) < max_samples:
            texts += TrunkDataLoader.load_jsonl_files(
                max_samples=max_samples - len(texts))
        loader = TrunkDataLoader.build_tensor_loader(texts)
        return texts, loader




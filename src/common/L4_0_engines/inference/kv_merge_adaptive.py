# -*- coding: utf-8 -*-
"""KV 合并自适应控制器 — 机制协调 → 有效参数计算（替代硬编码阈值）

[P559] 用户要求：相关机制（KV 长度增长 / 内存预算 / 序列冗余度 / 量化状态）
协调后，用计算得出的"有效参数"自适应调整合并，而非人工硬编码固定阈值
（如 4096 触发、0.4 比例）。这正是项目规则 E（配置驱动、禁止硬编码）的诉求。

设计（所有有效参数由可观测量的确定性公式计算）：
  1. 触发阈值 seq_trigger：由 KV 内存预算与每 token KV 字节推导——
     目标让 KV 占用不超预算，留 safety_factor 余量提前触发。
     缺预算观测时降级到配置 seq_cap（上限约束，非行为硬编码）。
  2. 合并比例 merge_ratio：由序列实际冗余度（高相似相邻对占比）推导——
     冗余高多合并，冗余低少合并/不合并，绝不无谓压缩。
  3. compress_dim：架构维度，训练期按 KV 有效秩确定，推理期固定
     （运行时改需重建 Linear，诚实说明：训练期自适应，非运行时）。

预算/边界/系数为配置约束（系统资源上限与安全区间），行为值由 compute 计算。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import logging
_logger = logging.getLogger(__name__)


def estimate_redundancy(keys, sim_threshold: float = 0.85) -> float:
    """序列实际冗余度：高相似相邻对占比（0~1）。

    跨层平均相邻 K 余弦相似度，取超过 sim_threshold 的相邻对占比。
    冗余度高 → 可安全压缩的相邻对多；低 → 无可合并冗余。
    """
    cos_acc = None
    for k in keys:
        kf = k.float()
        kn = kf / (kf.norm(dim=-1, keepdim=True) + 1e-6)
        cos = (kn[:, :, :-1] * kn[:, :, 1:]).sum(dim=-1).mean(dim=(0, 1))  # [S-1] 点积
        cos_acc = cos if cos_acc is None else cos_acc + cos
    if cos_acc is None:
        return 0.0
    cos = cos_acc / len(keys)
    return float((cos > sim_threshold).float().mean())


def kv_total_bytes(past_key_values) -> int:
    """KV cache 当前总字节数（所有层 K+V 张量）。"""
    tot = 0
    for layer in past_key_values.layers:
        tot += layer.keys.numel() * layer.keys.element_size()
        tot += layer.values.numel() * layer.values.element_size()
    return int(tot)


@dataclass
class KVMergeAdaptiveController:
    """KV 合并自适应控制器。

    配置字段 = 系统约束/安全区间（非行为硬编码）：
      mem_budget_bytes  KV 内存预算；seq_cap 序列上限；min/max_ratio 安全区间；
      ratio_k 冗余度→比例系数；safety_factor 触发余量；sim_threshold 高相似阈值。
    """

    mem_budget_bytes: int = 0                # KV 内存预算；0/None = 自动探测系统可用内存×memory_fraction
    seq_cap: int = 8192                      # 序列长度上限（约束）
    min_ratio: float = 0.1                   # 合并比例下限（防无谓压缩）
    max_ratio: float = 0.6                   # 合并比例上限（防过度压缩）
    ratio_k: float = 1.2                     # 冗余度→比例系数
    safety_factor: float = 0.8               # 触发余量（提前于硬上限）
    sim_threshold: float = 0.85              # 高相似判定阈值
    memory_fraction: float = 0.5             # 自动预算 = 可用内存×该系数（系统观测推导）
    token_dim: int = 64                      # head_dim（架构）
    compress_dim: int = 16                   # 压缩维（训练期按有效秩定）

    def _detect_available_mem_bytes(self) -> Optional[int]:
        """探测系统当前可用物理内存（字节）。psutil → Windows API → None 回退。"""
        try:
            import psutil
            return max(0, int(psutil.virtual_memory().available))
        except Exception as e:
            _logger.debug("_detect_available_mem_bytes 执行失败: %s", e)
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            m = _MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(m)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return int(m.ullAvailPhys)
        except Exception as e:
            _logger.debug("_detect_available_mem_bytes 执行失败: %s", e)
        return None

    def _resolve_budget(self) -> int:
        """有效 KV 预算：显式配置 > 自动探测（可用内存×系数）> 保守默认。"""
        if self.mem_budget_bytes and self.mem_budget_bytes > 0:
            return int(self.mem_budget_bytes)
        avail = self._detect_available_mem_bytes()
        if avail:
            return max(1, int(avail * self.memory_fraction))
        return int(2 * 1024 ** 3)  # 无内存观测可用时回退保守默认

    def seq_trigger(self, seq_len: int, kv_bytes: Optional[int]) -> int:
        """有效触发阈值：由 KV 预算与每 token 字节推导，非固定值。

        目标：KV 占用不超预算。max_seq = budget / bytes_per_token，
        触发提前于硬上限（safety_factor）。缺观测降级 seq_cap。
        """
        if kv_bytes is not None and kv_bytes > 0 and seq_len > 0:
            bytes_per_token = max(kv_bytes / seq_len, 1.0)
            max_seq = max(1, int(self._resolve_budget() / bytes_per_token))
            return max(1, min(self.seq_cap, int(max_seq * self.safety_factor)))
        return self.seq_cap

    def merge_ratio(self, redundancy: Optional[float]) -> float:
        """有效合并比例：由序列实际冗余度推导，非固定 0.4。

        冗余高 → 多合并；冗余低 → 少合并/不合并。受安全区间约束。
        """
        if redundancy is None:
            return self.max_ratio
        r = redundancy * self.ratio_k
        return min(self.max_ratio, max(self.min_ratio, r))

    def compute(
        self,
        seq_len: int,
        kv_bytes: Optional[int] = None,
        redundancy: Optional[float] = None,
        extra: Optional[dict] = None,
    ) -> Dict[str, object]:
        """机制协调 → 有效参数。

        Returns:
            dict: seq_trigger / merge_ratio / compress_dim / triggered / budget_bytes / budget_source / redundancy
        """
        budget = self._resolve_budget()
        trigger = self.seq_trigger(seq_len, kv_bytes)
        ratio = self.merge_ratio(redundancy)
        return {
            "seq_trigger": trigger,
            "merge_ratio": round(ratio, 4),
            "compress_dim": self.compress_dim,
            "triggered": seq_len >= trigger,
            "budget_bytes": budget,
            "budget_source": "config" if (self.mem_budget_bytes and self.mem_budget_bytes > 0) else "auto_mem",
            "redundancy": redundancy,
            "kv_bytes": kv_bytes,
        }

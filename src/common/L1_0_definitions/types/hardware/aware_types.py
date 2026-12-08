# -*- coding: utf-8 -*-
"""硬件感知编码器类型定义 — L1 定义层版本"""
from __future__ import annotations
from typing import Any  # p1-cleanup auto
from dataclasses import dataclass, field
from enum import Enum
from typing import List


class GPUArchitecture(Enum):
    NVIDIA_AMPERE = "ampere"
    NVIDIA_ADA = "ada_lovelace"
    NVIDIA_HOPPER = "hopper"
    NVIDIA_BLACKWELL = "blackwell"
    NVIDIA_TURING = "turing"
    NVIDIA_VOLTA = "volta"
    MUSA_MTT_S5000 = "musa_s5000"
    UNKNOWN = "unknown"


@dataclass
class MemoryTier:
    size_bytes: int = 0
    bandwidth_gb_s: float = 0.0
    latency_cycles: int = 0
    bits_per_bank: int = 0
    num_banks: int = 0
    cache_line_bytes: int = 64
    HARDENED: 'Any' = None
    LONGTERM: 'Any' = None
    TASK: 'Any' = None
    WORKING: 'Any' = None


@dataclass
class WarpSpec:
    warp_size: int = 32
    num_warp_schedulers: int = 4
    warps_per_sm: int = 64
    max_threads_per_sm: int = 2048
    thread_blocks_per_sm: int = 32
    branch_divergence_penalty_cycles: int = 20


@dataclass
class TensorCoreSpec:
    num_tensor_cores_per_sm: int = 4
    mma_m: int = 16
    mma_n: int = 16
    mma_k: int = 16
    supported_dtypes: List[str] = field(default_factory=lambda: ["fp16", "bf16", "tf32", "fp8"])
    throughput_tflops_fp16: float = 312.0


__all__ = [
    "GPUArchitecture",
    "MemoryTier",
    "WarpSpec",
    "TensorCoreSpec",
]

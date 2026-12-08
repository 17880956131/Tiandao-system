from typing import Any  # p1-cleanup auto
# -*- coding: utf-8 -*-
"""计算图执行器类型定义 — 从 L4 下沉到 L1

包含 ggml 计算图引擎相关的配置类和枚举
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List


class PrecisionLevel(Enum):
    """ggml 量化类型映射 — llama.cpp ftype"""
    F32 = "f32"
    F16 = "f16"
    Q8_0 = "q8_0"
    Q6_K = "q6_k"
    Q4_K_M = "q4_k_m"
    Q4_K_S = "q4_k_s"
    Q2_K = "q2_k"
    IQ2_XS = "iq2_xs"
    BF16 = 'bf16'
    FP16 = 'fp16'
    FP32 = 'fp32'
    INT4 = 'int4'
    INT8 = 'int8'
    MIXED = 'mixed'


# 域前缀别名 — 消除与 computing/precision_types 的命名歧义
ExecutorPrecisionLevel = PrecisionLevel


@dataclass
class MemoryBlock:
    """内存块 — ggml 张量的等价表示"""
    id: str
    size: int
    address: int = -1
    ref_count: int = 0
    view_count: int = 0
    is_output: bool = False
    is_input: bool = False
    can_reuse_parent: bool = False
    alive: 'Any' = None
    block_id: 'Any' = None
    offset: 'Any' = None


@dataclass
class FreeBlock:
    """空闲块 — ggml 回收的空闲内存段"""
    address: int
    size: int
    offset: 'Any' = None


@dataclass
class ComputeNode:
    """计算节点 — ggml 图中的操作节点"""
    id: str
    op_name: str
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    weight: float = 1.0
    is_fusible: bool = False
    attrs: 'Any' = None
    node_id: 'Any' = None
    op: 'Any' = None


@dataclass
class PrecisionProfile:
    """精度配置 — llama.cpp ftype + 设备目标"""
    level: PrecisionLevel
    bits_per_element: float
    compression_ratio: float
    target_device: str = "cpu"
    input_precision: 'Any' = None
    node_id: 'Any' = None
    output_precision: 'Any' = None
    quantization_error: 'Any' = None

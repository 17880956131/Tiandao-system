# -*- coding: utf-8 -*-
"""动态计算引擎类型定义 — L1 定义层版本

从 L4_0_engines.hardware.compute.dynamic.compute.engine_core 下沉的纯类型:
  ComputeBackend / ComputeTaskPriority / OpType (Enum)

注: IRNode / ComputeTask 含 __post_init__ 业务逻辑，保留在源文件本地。
"""
from __future__ import annotations
from enum import Enum


# [修复 2026-08-17 代码内部死引用专项] 本模块文档声明 ComputeBackend 为枚举；原误导入运行时后端类导致 ComputeBackend.AUTO 缺失
# [P502-v8 2026-10-07] 补 GPU_XPU / NPU：类型层与运行时后端（XPU/OpenVINO-NPU）对齐，调度枚举不再只有 cuda
class ComputeBackend(Enum):
    """计算设备后端枚举（自动选择 / CPU / GPU / NPU）"""
    AUTO = "auto"
    CPU = "cpu"
    GPU_CUDA = "cuda"
    GPU_XPU = "xpu"
    NPU = "npu"


class ComputeTaskPriority(Enum):
    CRITICAL = 0
    HIGH = 1
    NORMAL = 2
    LOW = 3
    BACKGROUND = 4


class OpType(Enum):
    CONV2D = "conv2d"
    DENSE = "dense"
    RELU = "relu"
    LIF = "lif"
    LIQUID_CELL = "liquid_cell"
    STDP = "stdp"
    LAPLACIAN = "laplacian"
    SOFTMAX = "softmax"
    SPARSE_MM = "sparse_mm"
    ELEMENT_WISE = "element_wise"
    ATTENTION = "attention"
    CUSTOM = "custom"
    COMPACT = 'COMPACT'
    EXEC_APPROVAL = 'EXEC_APPROVAL'
    INTERRUPT = 'INTERRUPT'
    NEW = 'NEW'
    SHUTDOWN = 'SHUTDOWN'
    UNDO = 'UNDO'
    USER_INPUT = 'USER_INPUT'


__all__ = [
    "ComputeBackend",
    "ComputeTaskPriority",
    "OpType",
]

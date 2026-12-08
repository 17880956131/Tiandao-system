"""实时摄像头演示类型定义 — re-export 桥接
类型已下沉到 L1_0_definitions.types.vision.camera.demo_types。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.vision.camera.demo_types import (
    Frame,
    FlowPair,
    ShapeList,
    PerfDict,
    ATTENTION_MODES,
    UNDERSTANDING_WEIGHTS,
)

__all__ = [
    "Frame",
    "FlowPair",
    "ShapeList",
    "PerfDict",
    "ATTENTION_MODES",
    "UNDERSTANDING_WEIGHTS",
]

# -*- coding: utf-8 -*-
"""
whole_brain.core — 认知矩阵核心（魂之核）

三才四层架构：魂层（第2层）的核心组件。
物理实现在 common/，本目录为薄壳重导出 — 魂不造零件，只组装。

依赖关系：
  whole_brain/core/  →  common/L4_1_models/matrix/  →  common/L3_0_base/

设计原则（金字塔沉积式）：
  - 魂层不复制代码，只做 import 聚合
  - 魂层符号必须与 common 层保持一致（同一对象、同一签名）
  - 物理修改在 common 层进行，魂层薄壳同步更新
"""
from common.L4_1_models.matrix.core import (
    CognitiveMatrixCore,
    MatrixState,
    get_cognitive_matrix_core,
)

__all__ = [
    "CognitiveMatrixCore",
    "MatrixState",
    "get_cognitive_matrix_core",
]

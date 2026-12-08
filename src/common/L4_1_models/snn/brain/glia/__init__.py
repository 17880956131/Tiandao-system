# -*- coding: utf-8 -*-
"""
神经胶质细胞网络 (Glia Network)

Phase 1 (P2) 实现: Astrocyte 星形胶质细胞 (代谢 + 离子 + 突触)
Phase 2 (桩)     : Microglia 小胶质细胞 (免疫 + 修剪包装)
Phase 3 (桩)     : Oligodendrocyte 少突胶质细胞 (髓鞘 + 跳跃传导)
"""

from .cells import (
    GlialCell,
    Astrocyte,
    Microglia,
)
# [2026-10-04 修复] Oligodendrocyte 从 .oligodendrocyte 直接导入（而非经 cells re-export），
# 解除 cells<->oligodendrocyte 顶层循环导入。
from .oligodendrocyte import Oligodendrocyte

__all__ = [
    "GlialCell",
    "Astrocyte",
    "Microglia",
    "Oligodendrocyte",
]

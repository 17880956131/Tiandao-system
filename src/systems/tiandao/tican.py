"""
CognitiveViz 认知可视化 — 薄壳重导出

正本已下沉到 common/L2_0_tools/tican.py。
本文件保留兼容入口。

整改记录:
  - 2026-07-09: 99.8% 重复，改为重导出
"""
from common.L2_0_tools.tican import (
    CognitiveViz,
    generate_viz,
    _demo,
    _W,
    _H,
    _MARGIN,
    _CENTER,
    _clamp,
    _lerp,
    _hsl_to_rgb,
    _rgb_hex,
)

__all__ = [
    "CognitiveViz",
    "generate_viz",
]

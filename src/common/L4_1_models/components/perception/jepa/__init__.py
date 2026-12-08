# -*- coding: utf-8 -*-
"""
component_set.perception.jepa — 老 NumPy 版 JEPA 组件（弃用过渡）

权威 JEPA 组件位于 common.L4_1_models.cognitive.jepa（JEPAEncoder / JEPAPredictor）。
本包保留旧类作兼容别名，2 个版本后移除。
"""

import warnings

warnings.warn(
    "component_set.perception.jepa is deprecated; use the authoritative "
    "common.L4_1_models.cognitive.jepa JEPA components instead.",
    DeprecationWarning,
    stacklevel=2,
)

from common.L2_0_tools.importer.lazy_reexport import LazyReExporter

from .encoder import (
    PerceptionJEPAEncoder,
    PerceptionJEPAPredictor,
    PerceptionJEPAEncoderPredictor,
)

__all__ = [
    "PerceptionJEPAEncoder",
    "PerceptionJEPAPredictor",
    "PerceptionJEPAEncoderPredictor",
]

# === DEPRECATED 别名标记 — 供扫描器/工具识别（hasattr(module, '_deprecated_reexport')） ===
_deprecated_reexport = LazyReExporter({
    "PerceptionJEPAEncoder": f"{__name__}.encoder",
    "PerceptionJEPAPredictor": f"{__name__}.encoder",
    "PerceptionJEPAEncoderPredictor": f"{__name__}.encoder",
})
_deprecated_reexport_map = _deprecated_reexport.symbol_map

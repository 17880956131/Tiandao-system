# -*- coding: utf-8 -*-
# DEPRECATED: 本文件为 SNNProcessor 的 L3 旧实现（22方法），
# 已由 common.L4_1_models.snn.processor.SNNProcessor 取代（27方法，含资源监控）。
# 优化决策：SNN 接线图优化（wiring_snn.yaml 重复对 #2 — L3/L4 跨层重复）
# 保留原因：向后兼容现有 import 路径；新代码请使用
#           `from common.L4_1_models.snn.processor import SNNProcessor`。
# 计划删除时间：v5.0.0 之后评估移除
"""SNNProcessor 薄壳重导出。

实际实现已迁移至 common.L4_1_models.snn.processor.SNNProcessor。
本文件仅提供向后兼容的 import 路径，使用懒加载避免 L3→L4 反向依赖。
"""

__all__ = ["SNNProcessor"]  # noqa: F822  # lazy-loaded via __getattr__


def __getattr__(name):
    if name == "SNNProcessor":
        import warnings
        warnings.warn(
            "common.L3_0_base.models_snn.snn_processor.SNNProcessor is deprecated. "
            "Please import from common.L4_1_models.snn.processor instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        try:
            from common.L4_1_models.snn.processor import SNNProcessor
        except ImportError:
            SNNProcessor = None
        return SNNProcessor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

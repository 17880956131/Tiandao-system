# -*- coding: utf-8 -*-
"""
Foundation SNN 向后兼容重导出

注意：SNN 基类已迁移至 foundation.L3_0_base.base.snn
SNNProcessor 已迁移至 foundation.L4_1_models.snn
本模块仅提供向后兼容的重导出，新代码请直接从 base.snn 或 L4_1_models.snn 导入。
"""

__all__ = [
    "SNNProcessor",
    "BaseLIFNeuron",
    "BasePlasticityRule",
]


def __getattr__(name):
    if name == "SNNProcessor":
        import warnings
        warnings.warn(
            "common.L3_0_base.models_snn.SNNProcessor is deprecated. "
            "Please import from common.L4_1_models.snn instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        try:
            from common.L4_1_models.snn.processor import SNNProcessor
        except ImportError:
            SNNProcessor = None
        return SNNProcessor
    if name == "BaseLIFNeuron":
        import warnings
        warnings.warn(
            "common.L3_0_base.models_snn.BaseLIFNeuron is deprecated. "
            "Please import from common.L3_0_base.base.snn instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        from common.L3_0_base.base.snn.lif_neuron import BaseLIFNeuron
        return BaseLIFNeuron
    if name == "BasePlasticityRule":
        import warnings
        warnings.warn(
            "common.L3_0_base.models_snn.BasePlasticityRule is deprecated. "
            "Please import from common.L3_0_base.base.snn instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        from common.L3_0_base.base.snn.plasticity_rule import BasePlasticityRule
        return BasePlasticityRule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

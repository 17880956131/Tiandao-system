# -*- coding: utf-8 -*-
"""SNN 学习规则 — 突触可塑性、训练器"""

__all__ = [
    "SynapticPlasticityController", "STDPLearning",
    "SNNTrainer", "SimpleClassificationDataset", "create_simple_classification_dataloaders",
]


def __getattr__(name):
    import importlib
    if name in ("SynapticPlasticityController", "STDPLearning"):
        mod = importlib.import_module(".synaptic_plasticity", __package__)
        return getattr(mod, name)
    if name in ("SNNTrainer", "SimpleClassificationDataset", "create_simple_classification_dataloaders"):
        mod = importlib.import_module(".trainer", __package__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# -*- coding: utf-8 -*-


__all__ = ["BaseEmotionEvaluator", "EmotionVector", "EmotionMemory"]

def __getattr__(name):
    if name in __all__:
        from .evaluator import BaseEmotionEvaluator, EmotionVector, EmotionMemory
        return globals().get(name)
    raise AttributeError(f"module has no attribute '{name}'")

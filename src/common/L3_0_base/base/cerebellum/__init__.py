# -*- coding: utf-8 -*-


__all__ = ["BaseCerebellumController", "EfferenceCopyResult", "PredictionResult"]

def __getattr__(name):
    if name in __all__:
        from .controller import (
            BaseCerebellumController, EfferenceCopyResult, PredictionResult,
        )
        return globals().get(name)
    raise AttributeError(f"module has no attribute '{name}'")

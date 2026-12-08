# -*- coding: utf-8 -*-


__all__ = ["BaseSleepSystem", "WeightImportance", "SleepCycleState"]

def __getattr__(name):
    if name in __all__:
        from .system import BaseSleepSystem, WeightImportance, SleepCycleState
        return globals().get(name)
    raise AttributeError(f"module has no attribute '{name}'")

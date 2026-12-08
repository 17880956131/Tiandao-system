"""博弈策略函数"""
from __future__ import annotations
from typing import Callable, List


def tit_for_tat() -> Callable[[List, List], str]:
    """以牙还牙策略"""
    def strategy(my_history, opponent_history):
        if not opponent_history:
            return "C"
        return opponent_history[-1]
    return strategy


def always_defect() -> Callable[[List, List], str]:
    """永远背叛策略"""
    def strategy(my_history, opponent_history):
        return "D"
    return strategy


def always_cooperate() -> Callable[[List, List], str]:
    """永远合作策略"""
    def strategy(my_history, opponent_history):
        return "C"
    return strategy


__all__ = ["tit_for_tat", "always_defect", "always_cooperate"]

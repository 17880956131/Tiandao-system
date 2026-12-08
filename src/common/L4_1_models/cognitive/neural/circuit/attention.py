# -*- coding: utf-8 -*-
"""
神经电路注意力 — 重导出真实实现

从 multi_source_attention 重新导出 MultiSourceGate / MultiSourceFusion / ScaledOpticalFlow。
"""

from common.L4_1_models.cognitive.multi.source.attention import (
    MultiSourceGate, MultiSourceFusion, ScaledOpticalFlow,
)

from types import SimpleNamespace


def get_neural_circuit_attention():
    """
    工厂函数 — _system_mount.yaml init_method 入口。

    sub: auto_agent, perception_loop, self_play, config_init — 由独立模块动态注入。
    """
    return SimpleNamespace(
        multi_source_gate=MultiSourceGate,
        multi_source_fusion=MultiSourceFusion,
        optical_flow=ScaledOpticalFlow,
        auto_agent=None,        # 由 auto_agent 模块动态注入
        perception_loop=None,   # 由感知循环模块动态注入
        self_play=None,         # 由自博弈模块动态注入
        config_init=None,       # 由配置初始化模块动态注入
    )


__all__ = [
    "MultiSourceGate", "MultiSourceFusion", "ScaledOpticalFlow",
    "get_neural_circuit_attention",
]

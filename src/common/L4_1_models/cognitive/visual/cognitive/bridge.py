# -*- coding: utf-8 -*-
"""
视觉认知桥接 — 视觉特征→认知状态转换（重导出真实实现）

从 common.L5_0_core.visual_cognitive_bridge 重新导出核心类，
并提供 _system_mount.yaml 期望的 get_visual_cognitive_bridge() 工厂。

配置驱动 (_system_mount.yaml):
  init_method: get_visual_cognitive_bridge
  sub: vc_bridge / vc_closed_loop / flow_bridge
"""
from common.L3_0_base import BaseModule

from common.L4_0_engines.cognitive.integrations.variants.visual import (
    SpikeTrain, SynapticCurrent, VisualCognitiveState,
    VisualDetectBridge, VisualSpikeEncoder,
    SynapticCurrentFilter, CognitiveStateInjector,
    VisualToCognitiveBridge,
    create_visual_cognitive_bridge,
)


def get_visual_cognitive_bridge(
    entity_dim: int = 128, time_steps: int = 50,
    tau: float = 15.0, encoding: str = "rate_population",
):
    """
    工厂函数 — _system_mount.yaml 的 init_method 入口。

    返回命名空间包含 vc_bridge / vc_closed_loop / flow_bridge 子组件。
    """
    bridge = create_visual_cognitive_bridge(
        entity_dim=entity_dim, time_steps=time_steps,
        tau=tau, encoding=encoding,
    )

    class VisualCognitiveNamespace(BaseModule):
        vc_bridge = bridge
        vc_closed_loop = None   # 由独立闭环模块注入
        flow_bridge = None      # 由独立流桥模块注入

    return VisualCognitiveNamespace()


__all__ = [
    "SpikeTrain", "SynapticCurrent", "VisualCognitiveState",
    "VisualDetectBridge", "VisualSpikeEncoder",
    "SynapticCurrentFilter", "CognitiveStateInjector",
    "VisualToCognitiveBridge",
    "create_visual_cognitive_bridge", "get_visual_cognitive_bridge",
]

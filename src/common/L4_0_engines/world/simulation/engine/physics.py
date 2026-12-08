# -*- coding: utf-8 -*-
r"""天道多Agent模拟引擎 — 物理引擎扩展占位符

[占位状态: superseded]（2026-08-14 标注，详见 docs/design/代码库独立审计登记与规则更新专项方案.md §2.3）
- 本文件为占位壳（simulate() 未实现，全库零生产引用）
- 真实物理引擎已由 `world_model/component_set/physics/` 取代：
    - NewtonianPhysics（经典力学）
    - PDEPhysics（偏微分方程）
    - FreqPINNPhysicsEngine（频率物理信息神经网络，已转正）
- 判定：无消费 + 有真实替代 → superseded，保留供历史引用，不物理删除。

未来可扩展:
  - 物理能量守恒计算
  - 势能/动能转换
  - 物理场叠加
  - 碰撞检测
"""
from __future__ import annotations
from common.L3_0_base import BaseModule


class PhysicsSimulator(BaseModule):
    """[占位状态: superseded] 物理模拟器占位符 — 真实实现见 world_model/component_set/physics"""

    def __init__(self):
        raise NotImplementedError(
            "[占位状态: superseded] PhysicsSimulator 已被 world_model/component_set/physics/"
            "(NewtonianPhysics/PDEPhysics/FreqPINNPhysicsEngine) 取代，"
            "详见 docs/design/代码库独立审计登记与规则更新专项方案.md §2.3"
        )

    def simulate(self, dt: float = 0.01):
        raise NotImplementedError("Physics simulation not yet implemented")


__all__ = ["PhysicsSimulator"]

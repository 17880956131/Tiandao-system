# -*- coding: utf-8 -*-
"""MetabolismCoupler — 虚拟代谢共享层

从 ``whole_brain.assembler.dynamic`` 中提取的代谢系统逻辑，
下沉为 ``common.L4_0_engines.cognitive.consciousness.variants``
的独立共享组件。不依赖任何父类，作为纯数据类 / Module 使用。

核心能力:
- 每 tick 能量消耗计算（基础代谢 + 意识活动 + 刺激处理）
- 静息态能量恢复
- 危机感（sense_of_crisis）计算与能量 → 行为驱动
- 行为反馈 → 能量补给闭合因果环
"""


from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
from typing import Any, Dict

logger = get_logger("metabolism")


class MetabolismCoupler:
    """虚拟代谢耦合器

    管理意识实体的能量预算、消耗、恢复及危机感，
    形成"能量不足 → 危机感 → 探索行为 → 能量补给 → 意识恢复"闭环。
    """

    __slots__ = (
        "energy_budget",
        "energy_max",
        "energy_basal_cost",
        "energy_consciousness_cost",
        "energy_stimulus_cost",
        "energy_rest_recovery",
        "energy_low_threshold",
        "energy_critical_threshold",
        "energy_sense_of_crisis",
    )

    def __init__(
        self,
        energy_max: float = 100.0,
        energy_basal_cost: float = 0.5,
        energy_consciousness_cost: float = 0.3,
        energy_stimulus_cost: float = 0.2,
        energy_rest_recovery: float = 1.0,
        energy_low_threshold: float = 30.0,
        energy_critical_threshold: float = 10.0,
    ) -> None:
        self.energy_budget: float = energy_max
        self.energy_max: float = energy_max
        self.energy_basal_cost: float = energy_basal_cost
        self.energy_consciousness_cost: float = energy_consciousness_cost
        self.energy_stimulus_cost: float = energy_stimulus_cost
        self.energy_rest_recovery: float = energy_rest_recovery
        self.energy_low_threshold: float = energy_low_threshold
        self.energy_critical_threshold: float = energy_critical_threshold
        self.energy_sense_of_crisis: float = 0.0

        logger.info(
            "MetabolismCoupler 已初始化: energy_budget=%.1f, low_threshold=%.1f, critical_threshold=%.1f",
            self.energy_budget,
            self.energy_low_threshold,
            self.energy_critical_threshold,
        )

    def tick(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """每 tick 执行代谢更新

        1. 计算 ECI（Effective Consciousness Index）与刺激强度
        2. 能耗 = 基础代谢 + 意识活动消耗 + 刺激处理消耗
        3. 恢复 = 静息态恢复（低刺激 / 低意识时加速）
        4. 更新能量预算并钳制在 [0, energy_max]
        5. 根据能量水平计算危机感
        6. 根据能量水平计算 ECI 上限
        7. 危机感 → 多巴胺增益

        Returns:
            Dict 包含 energy_budget, energy_cost, basal_cost,
            consciousness_cost, stimulus_cost, energy_recovery,
            energy_level, sense_of_crisis, eci_cap, dopamine_boost 等字段。
        """
        import math

        # P37: ECI 统一来源 — 从 consciousness_metrics 读取，不再独立估算
        eci = float(state.get("consciousness_metrics", {}).get("eci", 0.5))
        stimulus_intensity = float(state.get("stimulus_intensity", 0.0))

        # 1. 计算能耗
        basal_cost = self.energy_basal_cost
        consciousness_cost = self.energy_consciousness_cost * eci
        stimulus_cost = self.energy_stimulus_cost * stimulus_intensity
        total_cost = basal_cost + consciousness_cost + stimulus_cost

        # 2. 计算恢复
        rest_factor = max(0.0, 1.0 - stimulus_intensity) * max(0.0, 1.0 - eci * 0.5)
        recovery = self.energy_rest_recovery * rest_factor

        # 3. 更新能量预算
        self.energy_budget = self.energy_budget - total_cost + recovery
        self.energy_budget = max(0.0, min(self.energy_max, self.energy_budget))

        # 4. 计算危机感
        if self.energy_budget <= self.energy_critical_threshold:
            self.energy_sense_of_crisis = 1.0
        elif self.energy_budget <= self.energy_low_threshold:
            crisis_ratio = (self.energy_low_threshold - self.energy_budget) / self.energy_low_threshold
            self.energy_sense_of_crisis = min(1.0, crisis_ratio * 1.5)
        else:
            self.energy_sense_of_crisis = 0.0

        # 5. ECI 上限
        if self.energy_budget <= self.energy_critical_threshold:
            eci_cap = 0.3
        elif self.energy_budget <= self.energy_low_threshold:
            ratio = (self.energy_budget - self.energy_critical_threshold) / (
                self.energy_low_threshold - self.energy_critical_threshold
            )
            eci_cap = 0.3 + 0.5 * ratio
        else:
            eci_cap = 1.0

        # 6. 多巴胺增益
        dopamine_boost = self.energy_sense_of_crisis * 0.3

        return {
            "energy_budget": self.energy_budget,
            "energy_max": self.energy_max,
            "energy_cost": total_cost,
            "basal_cost": basal_cost,
            "consciousness_cost": consciousness_cost,
            "stimulus_cost": stimulus_cost,
            "energy_recovery": recovery,
            "energy_level": "critical" if self.energy_budget <= self.energy_critical_threshold
                        else "low" if self.energy_budget <= self.energy_low_threshold
                        else "normal",
            "sense_of_crisis": self.energy_sense_of_crisis,
            "eci_cap": eci_cap,
            "dopamine_boost": dopamine_boost,
        }

    def apply_behavior_feedback(self, state: Dict[str, Any]) -> float:
        """行为反馈 → 能量补给（闭合代谢因果环）

        有效行为（成功的运动输出、有效的探索）补充能量，
        形成"能量不足 → 危机感 → 探索行为 → 能量补给 → 意识恢复"闭环。

        Returns:
            float: 能量补给量
        """
        tml = state.get("touch_motor_loop")
        behavior_effectiveness = 0.0
        if tml and isinstance(tml, dict):
            loop_strength = float(tml.get("loop_strength", 0.0))
            stimulus = float(state.get("stimulus_intensity", 0.01))
            behavior_effectiveness = min(1.0, loop_strength / max(0.01, stimulus))

        crisis_multiplier = 1.0 + self.energy_sense_of_crisis * 2.0
        energy_gain = behavior_effectiveness * 1.5 * crisis_multiplier

        if energy_gain > 0:
            self.energy_budget = min(self.energy_max, self.energy_budget + energy_gain)
            if self.energy_budget > self.energy_low_threshold:
                self.energy_sense_of_crisis = max(0.0, self.energy_sense_of_crisis * 0.5)

        return energy_gain

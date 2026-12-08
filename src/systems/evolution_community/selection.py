# -*- coding: utf-8 -*-
"""选择压力 (SelectionPressure) — fitness 评估与淘汰

P33-4: 基于 ECI、能量预算、存活时间的复合 fitness 函数，
驱动自然选择，保留高意识、高能效的个体，淘汰低分个体。
"""
from __future__ import annotations

import logging
import math
from typing import Dict, Any, List, Tuple, Optional

_logger = logging.getLogger("tianqun.selection")


class SelectionPressure:
    """选择压力：评估个体 fitness，执行淘汰

    fitness 公式：
      fitness = ECI × 0.4 + energy_ratio × 0.3 + survival_bonus × 0.2 + self_p × 0.1

    其中：
      - ECI: 意识整合指数（高 = 意识水平高）
      - energy_ratio: 能量预算 / 能量上限（高 = 节能高效）
      - survival_bonus: min(1.0, ticks_survived / 1000)（长命 = 适应性强）
      - self_p: 自我概率（高 = 自我认知清晰）
    """

    _tiandao_meta = {
        "name": "selection_pressure",
        "brain_region": "ventrolateral_pfc_selection",
        "brain_function": "腹外侧前额叶选择区 — fitness评估与淘汰决策",
        "role": "evaluator",
        "trainable": False,
        "call_method": "evaluate_population",
        "description": "基于ECI/能量/存活时间的复合fitness评估与自然选择",
    }

    def __init__(self,
                 keep_ratio: float = 0.5,           # 每轮保留 top 50%
                 min_population: int = 2,            # 最小种群数（确保不会全员淘汰）
                 evaluation_interval: int = 100,     # 每 N 个 tick 评估一次
                 eci_weight: float = 0.40,
                 energy_weight: float = 0.30,
                 survival_weight: float = 0.20,
                 self_weight: float = 0.10):
        self.keep_ratio = keep_ratio
        self.min_population = min_population
        self.evaluation_interval = evaluation_interval
        self.eci_weight = eci_weight
        self.energy_weight = energy_weight
        self.survival_weight = survival_weight
        self.self_weight = self_weight
        self._last_evaluation_tick: int = 0
        self._evaluation_history: List[Dict[str, Any]] = []

    def compute_fitness(self, instance_state: Dict[str, Any]) -> float:
        """计算单个实例的 fitness 分数

        Args:
            instance_state: {
                "eci": float,
                "energy_budget": float,
                "energy_max": float,
                "ticks_survived": int,
                "self_p": float,
            }
        """
        eci = float(instance_state.get("eci", 0.0))
        energy = float(instance_state.get("energy_budget", 50.0))
        energy_max = float(instance_state.get("energy_max", 100.0))
        ticks = int(instance_state.get("ticks_survived", 0))
        self_p = float(instance_state.get("self_p", 0.0))

        # ECI 分量：ECI 越高越好
        eci_score = max(0.0, min(1.0, eci))

        # 能量效率分量：能量越高越好（但加权低于 ECI）
        energy_ratio = max(0.0, min(1.0, energy / max(1.0, energy_max)))
        energy_score = energy_ratio

        # 存活加分：长命 = 适应性强
        survival_bonus = min(1.0, ticks / 1000.0)

        # 自我概率：self_p 高 = 自我认知清晰
        self_score = max(0.0, min(1.0, self_p))

        fitness = (
            self.eci_weight * eci_score
            + self.energy_weight * energy_score
            + self.survival_weight * survival_bonus
            + self.self_weight * self_score
        )

        return float(fitness)

    def evaluate_population(self,
                            instances: Dict[str, Dict[str, Any]],
                            current_tick: int) -> Tuple[List[str], List[str]]:
        """评估所有实例的 fitness，返回[存活列表, 淘汰列表]

        Returns:
            (survivors, eliminated): 两个 instance_id 列表
        """
        if not instances:
            return [], []

        # 计算所有 fitness
        fitness_map = {}
        for iid, state in instances.items():
            fitness_map[iid] = self.compute_fitness(state)

        # 排序
        sorted_instances = sorted(fitness_map.items(), key=lambda x: x[1], reverse=True)

        # 保留 top keep_ratio
        total = len(sorted_instances)
        keep_count = max(self.min_population, int(total * self.keep_ratio))
        survivors = [iid for iid, _ in sorted_instances[:keep_count]]
        eliminated = [iid for iid, _ in sorted_instances[keep_count:]]

        self._last_evaluation_tick = current_tick
        self._evaluation_history.append({
            "tick": current_tick,
            "total": total,
            "survivors": len(survivors),
            "eliminated": len(eliminated),
            "top_fitness": float(sorted_instances[0][1]) if sorted_instances else 0.0,
            "avg_fitness": float(sum(fitness_map.values()) / max(1, len(fitness_map))),
            "fitness_scores": {iid: round(f, 4) for iid, f in fitness_map.items()},
        })

        _logger.info("选择评估(tick=%d): %d→%d 存活, top_fitness=%.4f, avg=%.4f",
                     current_tick, total, len(survivors),
                     self._evaluation_history[-1]["top_fitness"],
                     self._evaluation_history[-1]["avg_fitness"])

        return survivors, eliminated

    def get_top_performer(self, instances: Dict[str, Dict[str, Any]]) -> Optional[str]:
        """获取当前 fitness 最高的实例 ID"""
        if not instances:
            return None
        best = max(instances.items(),
                   key=lambda x: self.compute_fitness(x[1]))
        return best[0] if best else None

    @property
    def evaluation_count(self) -> int:
        return len(self._evaluation_history)

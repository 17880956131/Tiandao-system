from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np

_logger = logging.getLogger("LSEIntegration")


class LSEFitnessWrapper(BaseModule):
    def __init__(self, lse_enhancer, base_evaluator=None):
        self._lse = lse_enhancer
        self._base_evaluator = base_evaluator
        self._last_raw_fitness: Optional[float] = None
        self._last_delta_fitness: Optional[float] = None
        self._last_accepted: bool = False

    def evaluate(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        raw = {}
        if self._base_evaluator is not None:
            try:
                raw = self._base_evaluator.evaluate(metrics)
            except Exception as e:
                _logger.warning("evaluate 执行失败: %s", e)

        total = float(raw.get("total", raw.get("fitness", 0.5)))

        self._lse.update_context(metrics)
        delta_fitness, accepted = self._lse.evaluate_delta(total)

        self._last_raw_fitness = total
        self._last_delta_fitness = delta_fitness
        self._last_accepted = accepted

        if raw:
            raw["total"] = delta_fitness
            raw["delta"] = float(delta_fitness - self._last_raw_fitness)
            raw["delta_accepted"] = accepted
            raw["lse_enhanced"] = True
        else:
            raw = {
                "total": delta_fitness,
                "delta": 0.0,
                "delta_accepted": accepted,
                "lse_enhanced": True,
            }
        return raw

    @property
    def last_accepted(self) -> bool:
        return self._last_accepted


class LSEWeightMerge(BaseModule):
    def __init__(self, lse_enhancer):
        self._lse = lse_enhancer

    def merge_weights_ema(self, weight_manager, weight_names: list,
                          output_name: str, old_perf: float,
                          alpha: float = 0.9) -> Tuple[bool, Dict[str, Any]]:
        if len(weight_names) < 2:
            return False, {"error": "至少需要2个权重名"}

        old_weights = weight_manager.load(weight_names[0])
        new_weights = weight_manager.load(weight_names[-1])

        if old_weights is None or new_weights is None:
            return False, {"error": "权重加载失败"}

        new_perf = self._lse._delta_fitness._parent_fitness or old_perf + 0.01

        merged, accepted = self._lse.gated_ema(
            old_weights, new_weights, old_perf, new_perf,
        )

        if accepted:
            weight_manager.save(output_name, merged)
            _logger.info(
                "[LSE-EMA] 增量权重合并通过: %s (alpha=%.2f)",
                output_name, alpha,
            )
        else:
            _logger.info(
                "[LSE-EMA] 增量不通过, 保留原权重: %s (delta阈值未达到)",
                output_name,
            )

        return accepted, {
            "accepted": accepted,
            "output_name": output_name,
            "old_perf": old_perf,
            "new_perf": new_perf,
        }


class LSEMutationAdvisor(BaseModule):
    def __init__(self, lse_enhancer):
        self._lse = lse_enhancer

    def get_recommended_mutation(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        self._lse.update_context(metrics)
        mut_type, score = self._lse.recommend_mutation()
        return {
            "mutation_type": mut_type.value,
            "confidence": round(score, 4),
            "source": "lse_tree_search",
            "context": self._lse.context,
        }

    def record_outcome(self, mutation_type_str: str, parent_fitness: float,
                       child_fitness: float, accepted: bool):
        try:
            from common.L4_0_engines.evolution.lse.evolution.enhancer import MutationType
            mt = MutationType(mutation_type_str)
        except ValueError as e:
            _logger.warning("record_outcome 执行失败: %s", e)
            return
        self._lse.record_mutation_outcome(mt, parent_fitness, child_fitness, accepted)

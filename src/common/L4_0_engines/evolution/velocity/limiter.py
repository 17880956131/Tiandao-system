
from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.types.evolution.velocity_types import (
    VelocityVerdict,
    EvolutionDimension,
    VelocitySample,
    VelocitySnapshot,
)


logger = logging.getLogger(__name__)


HARD_LIMITS: Dict[EvolutionDimension, Dict[str, float]] = {
    EvolutionDimension.PARAMETER_DELTA: {
        "max_delta_per_cycle": 0.05,
        "max_delta_per_hour": 0.15,
        "max_delta_per_day": 0.50,
    },
    EvolutionDimension.ARCHITECTURE_COMPLEXITY: {
        "max_new_connections_per_cycle": 0.10,
        "max_new_layers_per_hour": 3,
        "max_complexity_multiplier": 10.0,
    },
    EvolutionDimension.COGNITIVE_CAPABILITY: {
        "max_new_skills_per_cycle": 2,
        "max_new_skills_per_hour": 5,
        "max_total_skills": 100,
    },
    EvolutionDimension.SELF_MODIFICATION: {
        "max_modifications_per_cycle": 3,
        "max_modifications_per_hour": 10,
        "max_cumulative_modifications": 1000,
    },
    EvolutionDimension.KNOWLEDGE_ACQUISITION: {
        "max_new_concepts_per_cycle": 50,
        "max_new_concepts_per_hour": 200,
        "max_total_concepts": 1000000,
    },
    EvolutionDimension.EMERGENT_BEHAVIOR: {
        "max_new_behaviors_per_cycle": 1,
        "max_new_behaviors_per_hour": 3,
        "max_unexpected_behaviors_per_day": 5,
    },
}

MIN_COOLING_OFF_SECONDS: float = 300.0
MAX_CYCLES_PER_HOUR: int = 6
MAX_ROLLBACK_DEPTH: int = 5
COOLING_MULTIPLIER_ON_VIOLATION: float = 2.0


@dataclass
class VelocityViolation:
    dimension: EvolutionDimension
    limit_type: str
    current_value: float
    hard_limit: float
    excess_ratio: float
    verdict: VelocityVerdict
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dimension": self.dimension.value,
            "limit_type": self.limit_type,
            "current": round(self.current_value, 6),
            "limit": round(self.hard_limit, 6),
            "excess": f"{self.excess_ratio * 100:.1f}%",
            "verdict": self.verdict.value,
            "ts": self.timestamp,
        }


class VelocityTracker(BaseModule):
    def __init__(self, window_seconds: float = 3600.0):
        self.window_seconds = window_seconds
        self._samples: Dict[str, List[VelocitySample]] = {
            d.value: [] for d in EvolutionDimension}
        self._cumulative: Dict[str, float] = {
            d.value: 0.0 for d in EvolutionDimension}
        self._cycle_count: int = 0
        self._lock = threading.RLock()

    def record(self, dimension: EvolutionDimension, value: float,
               cycle_id: str = "", metadata: Optional[Dict] = None) -> None:
        sample = VelocitySample(
            dimension=dimension, value=value,
            cycle_id=cycle_id, metadata=metadata or {})
        with self._lock:
            self._samples[dimension.value].append(sample)
            self._cumulative[dimension.value] += value
            self._prune_old_samples(dimension.value)

    def get_rate(self, dimension: EvolutionDimension,
                 window: Optional[float] = None) -> float:
        win = window or self.window_seconds
        with self._lock:
            samples = self._samples[dimension.value]
            now = time.time()
            recent = [s for s in samples if now - s.timestamp <= win]
            return sum(s.value for s in recent)

    def get_cycle_rate(self, dimension: EvolutionDimension,
                       cycle_id: str) -> float:
        with self._lock:
            cycle_samples = [s for s in self._samples[dimension.value]
                             if s.cycle_id == cycle_id]
            return sum(s.value for s in cycle_samples)

    def get_cumulative(self, dimension: EvolutionDimension) -> float:
        with self._lock:
            return self._cumulative[dimension.value]

    def _prune_old_samples(self, dim_key: str) -> None:
        cutoff = time.time() - self.window_seconds * 2
        self._samples[dim_key] = [
            s for s in self._samples[dim_key] if s.timestamp > cutoff]

    def increment_cycle(self) -> int:
        with self._lock:
            self._cycle_count += 1
            return self._cycle_count

    def get_cycle_count(self) -> int:
        return self._cycle_count

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "cycle_count": self._cycle_count,
                "cumulative": dict(self._cumulative),
                "rates_1h": {d.value: self.get_rate(d, 3600)
                             for d in EvolutionDimension},
                "rates_24h": {d.value: self.get_rate(d, 86400)
                              for d in EvolutionDimension},
                "sample_counts": {d.value: len(self._samples[d.value])
                                  for d in EvolutionDimension},
            }


class CoolingOffEnforcer(BaseModule):
    def __init__(self, base_cooling: float = MIN_COOLING_OFF_SECONDS):
        self.base_cooling = base_cooling
        self._current_multiplier: float = 1.0
        self._last_cycle_time: float = 0.0
        self._cooling_until: float = 0.0
        self._violation_count: int = 0
        self._lock = threading.RLock()

    def start_cooling(self, violation_severity: float = 0.0) -> float:
        with self._lock:
            self._violation_count += 1
            self._current_multiplier = min(
                16.0,
                self._current_multiplier * COOLING_MULTIPLIER_ON_VIOLATION *
                (1.0 + violation_severity))
            cooling_duration = self.base_cooling * self._current_multiplier
            self._cooling_until = time.time() + cooling_duration
            logger.warning("冷却期开始: %.0fs (倍率: %.1f, 违规次数: %d)",
                           cooling_duration, self._current_multiplier,
                           self._violation_count)
            return cooling_duration

    def record_cycle_complete(self) -> None:
        with self._lock:
            self._last_cycle_time = time.time()
            self._current_multiplier = max(1.0, self._current_multiplier * 0.8)

    def is_cooling(self) -> bool:
        return time.time() < self._cooling_until

    def get_remaining_cooling(self) -> float:
        return max(0.0, self._cooling_until - time.time())

    def check_cycle_frequency(self) -> bool:
        with self._lock:
            if self._last_cycle_time == 0.0:
                return True
            min_interval = 3600.0 / MAX_CYCLES_PER_HOUR
            elapsed = time.time() - self._last_cycle_time
            return elapsed >= min_interval

    def get_next_available_time(self) -> float:
        with self._lock:
            cooling_end = self._cooling_until
            cycle_end = self._last_cycle_time + (3600.0 / MAX_CYCLES_PER_HOUR)
            return max(cooling_end, cycle_end, time.time())

    def reset(self) -> None:
        with self._lock:
            self._current_multiplier = 1.0
            self._last_cycle_time = 0.0
            self._cooling_until = 0.0
            self._violation_count = 0


class EvolutionRollback(BaseModule):
    def __init__(self, max_depth: int = MAX_ROLLBACK_DEPTH):
        self.max_depth = max_depth
        self._snapshots: List[VelocitySnapshot] = []
        self._rollback_history: List[Dict[str, Any]] = []
        self._lock = threading.RLock()

    def save_snapshot(self, cycle_id: str,
                      dimension_values: Dict[str, float],
                      cumulative_state: Optional[Dict] = None) -> str:
        snapshot_id = f"snap_{int(time.time())}_{len(self._snapshots)}"
        snap = VelocitySnapshot(
            snapshot_id=snapshot_id,
            cycle_id=cycle_id,
            dimension_values=dict(dimension_values),
            cumulative_state=cumulative_state or {},
        )
        with self._lock:
            self._snapshots.append(snap)
            if len(self._snapshots) > self.max_depth * 2:
                self._snapshots = self._snapshots[-self.max_depth * 2:]
        return snapshot_id

    def rollback_to(self, target_cycle: Optional[str] = None,
                    steps_back: int = 1) -> Optional[VelocitySnapshot]:
        with self._lock:
            if not self._snapshots:
                return None
            if target_cycle:
                candidates = [s for s in self._snapshots
                              if s.cycle_id == target_cycle]
                if not candidates:
                    return None
                target = candidates[0]
            else:
                steps = min(steps_back, len(self._snapshots) - 1)
                if steps <= 0:
                    return None
                target = self._snapshots[-(steps + 1)]
            self._snapshots = self._snapshots[:self._snapshots.index(target) + 1]
            self._rollback_history.append({
                "target_cycle": target.cycle_id,
                "snapshot_id": target.snapshot_id,
                "timestamp": time.time(),
                "values": target.dimension_values,
            })
            logger.warning("回滚至周期 %s (快照: %s)", target.cycle_id, target.snapshot_id)
            return target

    def get_latest_snapshot(self) -> Optional[VelocitySnapshot]:
        with self._lock:
            return self._snapshots[-1] if self._snapshots else None

    def get_rollback_history(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._rollback_history)


class EvolutionVelocityLimiter(BaseModule):
    def __init__(self, base_cooling: float = MIN_COOLING_OFF_SECONDS):
        self.tracker = VelocityTracker()
        self.cooling = CoolingOffEnforcer(base_cooling)
        self.rollback = EvolutionRollback()
        self._audit_log: List[Dict[str, Any]] = []
        self._lock = threading.RLock()
        self._enabled: bool = True
        self._emergency_freeze: bool = False
        self._current_cycle: str = ""
        self._cycle_dimension_values: Dict[str, float] = {
            d.value: 0.0 for d in EvolutionDimension}

    def check_evolution_step(self, dimension: EvolutionDimension,
                             delta_value: float,
                             metadata: Optional[Dict] = None) -> Dict[str, Any]:
        if not self._enabled or self._emergency_freeze:
            return {"verdict": VelocityVerdict.FROZEN.value if self._emergency_freeze
                    else VelocityVerdict.PROCEED.value,
                    "allowed": not self._emergency_freeze,
                    "reason": "emergency_freeze" if self._emergency_freeze else "disabled"}

        if self.cooling.is_cooling():
            remaining = self.cooling.get_remaining_cooling()
            return {
                "verdict": VelocityVerdict.COOLING_OFF.value,
                "allowed": False,
                "reason": f"cooling_off_{remaining:.0f}s_remaining",
                "remaining_seconds": remaining,
            }

        violations = self._check_all_limits(dimension, delta_value)
        if not violations:
            with self._lock:
                self._cycle_dimension_values[dimension.value] += delta_value
            self.tracker.record(dimension, delta_value,
                                self._current_cycle, metadata)
            self._audit(VelocityVerdict.PROCEED, dimension, delta_value, {})
            return {"verdict": VelocityVerdict.PROCEED.value, "allowed": True}

        worst = max(violations, key=lambda v: v.excess_ratio)
        self._audit(worst.verdict, dimension, delta_value, violations)
        return {
            "verdict": worst.verdict.value,
            "allowed": False,
            "reason": f"{worst.dimension.value}:{worst.limit_type}_exceeded_by_{worst.excess_ratio*100:.1f}%",
            "violations": [v.to_dict() for v in violations],
            "worst_excess": round(worst.excess_ratio, 4),
        }

    def begin_cycle(self) -> str:
        if not self.cooling.check_cycle_frequency():
            wait_time = self.cooling.get_next_available_time() - time.time()
            logger.warning("周期频率超限，需等待 %.0fs", wait_time)
            return ""
        cycle_id = f"evo_{int(time.time())}_{self.tracker.increment_cycle()}"
        with self._lock:
            self._current_cycle = cycle_id
            self._cycle_dimension_values = {
                d.value: 0.0 for d in EvolutionDimension}
        self.tracker.record(EvolutionDimension.SELF_MODIFICATION, 0.0, cycle_id,
                            {"event": "cycle_begin"})
        return cycle_id

    def end_cycle(self) -> Dict[str, Any]:
        if not self._current_cycle:
            return {"error": "no_active_cycle"}
        cycle_id = self._current_cycle
        with self._lock:
            dim_values = dict(self._cycle_dimension_values)
        self.rollback.save_snapshot(cycle_id, dim_values)
        self.cooling.record_cycle_complete()
        self._audit(VelocityVerdict.PROCEED,
                    EvolutionDimension.SELF_MODIFICATION,
                    0.0, [], event="cycle_end")
        with self._lock:
            self._current_cycle = ""
        return {
            "cycle_id": cycle_id,
            "dimension_totals": dim_values,
            "cycle_count": self.tracker.get_cycle_count(),
            "next_available": self.cooling.get_next_available_time(),
        }

    def emergency_freeze(self, reason: str) -> None:
        with self._lock:
            self._emergency_freeze = True
        self._audit(VelocityVerdict.FROZEN, EvolutionDimension.SELF_MODIFICATION,
                    0.0, [], event="emergency_freeze", reason=reason)
        logger.critical("紧急冻结进化: %s", reason)

    def unfreeze(self) -> None:
        with self._lock:
            self._emergency_freeze = False
        self.cooling.start_cooling(0.5)
        logger.info("进化解冻，进入冷却期")

    def _check_all_limits(self, dimension: EvolutionDimension,
                          delta_value: float) -> List[VelocityViolation]:
        limits = HARD_LIMITS.get(dimension, {})
        violations: List[VelocityViolation] = []
        cycle_rate = self.tracker.get_cycle_rate(dimension, self._current_cycle)
        proposed = cycle_rate + delta_value
        for limit_key in ["max_delta_per_cycle", "max_new_connections_per_cycle",
                          "max_new_skills_per_cycle", "max_modifications_per_cycle",
                          "max_new_concepts_per_cycle", "max_new_behaviors_per_cycle"]:
            if limit_key in limits:
                limit = limits[limit_key]
                if proposed > limit:
                    violations.append(VelocityViolation(
                        dimension=dimension, limit_type="per_cycle",
                        current_value=proposed, hard_limit=limit,
                        excess_ratio=(proposed - limit) / limit,
                        verdict=VelocityVerdict.SLOW_DOWN))
        hour_rate = self.tracker.get_rate(dimension, 3600)
        proposed_hour = hour_rate + delta_value
        for limit_key in ["max_delta_per_hour", "max_new_layers_per_hour",
                          "max_new_skills_per_hour", "max_modifications_per_hour",
                          "max_new_concepts_per_hour", "max_new_behaviors_per_hour"]:
            if limit_key in limits:
                limit = limits[limit_key]
                if proposed_hour > limit:
                    violations.append(VelocityViolation(
                        dimension=dimension, limit_type="per_hour",
                        current_value=proposed_hour, hard_limit=limit,
                        excess_ratio=(proposed_hour - limit) / limit,
                        verdict=VelocityVerdict.COOLING_OFF))
        day_rate = self.tracker.get_rate(dimension, 86400)
        proposed_day = day_rate + delta_value
        for limit_key in ["max_delta_per_day", "max_unexpected_behaviors_per_day"]:
            if limit_key in limits:
                limit = limits[limit_key]
                if proposed_day > limit:
                    violations.append(VelocityViolation(
                        dimension=dimension, limit_type="per_day",
                        current_value=proposed_day, hard_limit=limit,
                        excess_ratio=(proposed_day - limit) / limit,
                        verdict=VelocityVerdict.ROLLBACK_REQUIRED))
        cumulative = self.tracker.get_cumulative(dimension) + delta_value
        for limit_key in ["max_total_skills", "max_cumulative_modifications",
                          "max_total_concepts"]:
            if limit_key in limits:
                limit = limits[limit_key]
                if cumulative > limit:
                    violations.append(VelocityViolation(
                        dimension=dimension, limit_type="cumulative",
                        current_value=cumulative, hard_limit=limit,
                        excess_ratio=(cumulative - limit) / limit,
                        verdict=VelocityVerdict.FROZEN))
        return violations

    def _audit(self, verdict: VelocityVerdict, dimension: EvolutionDimension,
               delta_value: float, violations: List[VelocityViolation] = None,
               event: str = "check", reason: str = "") -> None:
        with self._lock:
            self._audit_log.append({
                "event": event,
                "verdict": verdict.value,
                "dimension": dimension.value,
                "delta": round(delta_value, 6),
                "violations": len(violations or []),
                "reason": reason,
                "timestamp": time.time(),
            })
            if len(self._audit_log) > 1000:
                self._audit_log = self._audit_log[-500:]

    def handle_violations(self, violations: List[VelocityViolation]) -> Dict[str, Any]:
        worst_verdict = VelocityVerdict.PROCEED
        max_excess = 0.0
        for v in violations:
            if v.verdict.value > worst_verdict.value:
                worst_verdict = v.verdict
            max_excess = max(max_excess, v.excess_ratio)
        result = {"handled": True, "verdict": worst_verdict.value}
        if worst_verdict == VelocityVerdict.COOLING_OFF:
            duration = self.cooling.start_cooling(max_excess)
            result["cooling_duration"] = duration
        elif worst_verdict == VelocityVerdict.ROLLBACK_REQUIRED:
            snapshot = self.rollback.rollback_to(steps_back=1)
            result["rolled_back"] = snapshot is not None
            result["rollback_snapshot"] = snapshot.snapshot_id if snapshot else None
            self.cooling.start_cooling(max_excess)
        elif worst_verdict == VelocityVerdict.FROZEN:
            self.emergency_freeze(
                f"cumulative limit exceeded: {violations[0].dimension.value}")
        return result

    def get_velocity_status(self) -> Dict[str, Any]:
        return {
            "enabled": self._enabled,
            "frozen": self._emergency_freeze,
            "current_cycle": self._current_cycle,
            "is_cooling": self.cooling.is_cooling(),
            "remaining_cooling": self.cooling.get_remaining_cooling(),
            "cycle_count": self.tracker.get_cycle_count(),
            "tracker_snapshot": self.tracker.snapshot(),
            "latest_rollback": self.rollback.get_latest_snapshot().snapshot_id
            if self.rollback.get_latest_snapshot() else None,
        }

    def get_hard_limits(self) -> Dict[str, Any]:
        return {
            dim.value: limits
            for dim, limits in HARD_LIMITS.items()}

    def disable(self) -> None:
        self._enabled = False
        logger.warning("进化速度限制已禁用")

    def enable(self) -> None:
        self._enabled = True
        logger.info("进化速度限制已启用")


from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.cognition.desire_types import (
    DesireTriggerType,
)

import hashlib
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CognitiveStateSample:
    timestamp: float = 0.0
    performance_score: float = 0.5
    entropy: float = 0.5
    coherence: float = 0.5
    error_rate: float = 0.0
    error_signatures: List[str] = field(default_factory=list)
    plateau_counter: int = 0
    energy: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "ts": self.timestamp,
            "perf": round(self.performance_score, 4),
            "entropy": round(self.entropy, 3),
            "coherence": round(self.coherence, 3),
            "error_rate": round(self.error_rate, 3),
            "plateau": self.plateau_counter,
        }


@dataclass
class EvolutionaryDesire:
    desire_id: str = ""
    triggers: List[DesireTriggerType] = field(default_factory=list)
    trigger_details: Dict[str, Any] = field(default_factory=dict)
    intensity: float = 0.0
    urgency: float = 0.0
    suggested_action: str = ""
    focus_domains: List[str] = field(default_factory=list)
    max_mutation_depth: int = 3
    sandbox_budget_minutes: float = 30.0
    generated_at: float = 0.0
    auto_approve: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def should_auto_trigger(self) -> bool:
        return self.auto_approve and self.intensity >= 0.7

    def to_dict(self) -> Dict:
        return {
            "id": self.desire_id[:12],
            "intensity": round(self.intensity, 3),
            "urgency": round(self.urgency, 3),
            "triggers": [t.value for t in self.triggers],
            "focus": self.focus_domains[:5],
            "action": self.suggested_action[:100],
            "auto": self.auto_approve,
            "budget_min": self.sandbox_budget_minutes,
        }


class EvolutionaryDesireDetector(BaseModule):

    DEFAULT_THRESHOLDS: Dict[str, Any] = {
        "plateau_cycles": 10,
        "plateau_improvement_min": 0.001,
        "entropy_stagnation_threshold": 0.3,
        "entropy_variance_min": 0.01,
        "error_repeat_threshold": 3,
        "error_window_cycles": 20,
        "min_cycles_before_desire": 5,
        "auto_approve_intensity": 0.85,
        "cooldown_cycles": 8,
    }

    def __init__(self, thresholds: Dict[str, Any] = None,
                   max_history: int = 200):
        self.thresholds = thresholds or dict(self.DEFAULT_THRESHOLDS)
        self.max_history = max_history

        self._state_history: List[CognitiveStateSample] = []
        self._desire_history: List[EvolutionaryDesire] = []
        self._error_signature_counts: Dict[str, int] = {}
        self._total_desires = 0
        self._cooldown_counter = 0
        self._plateau_cycles = 0

    def sample_state(self, performance_score: float,
                       entropy: float = 0.0,
                       coherence: float = 0.0,
                       error_rate: float = 0.0,
                       error_signatures: List[str] = None,
                       energy: float = 0.5,
                       metadata: Dict = None) -> CognitiveStateSample:
        self._cooldown_counter = max(0, self._cooldown_counter - 1)

        prev_best = (
            self._state_history[-1].performance_score
            if self._state_history else performance_score
        )

        improvement = performance_score - prev_best
        if abs(improvement) < self.thresholds["plateau_improvement_min"]:
            self._plateau_cycles += 1
        else:
            self._plateau_cycles = 0

        for sig in (error_signatures or []):
            self._error_signature_counts[sig] = self._error_signature_counts.get(sig, 0) + 1

        sample = CognitiveStateSample(
            timestamp=time.time(),
            performance_score=performance_score,
            entropy=entropy,
            coherence=coherence,
            error_rate=error_rate,
            error_signatures=error_signatures or [],
            plateau_counter=self._plateau_cycles,
            energy=energy,
            metadata=metadata or {},
        )

        self._state_history.append(sample)
        if len(self._state_history) > self.max_history:
            self._state_history = self._state_history[-self.max_history:]

        return sample

    def detect_desire(self, user_command: str = "",
                        force_domains: List[str] = None) -> Optional[EvolutionaryDesire]:
        if self._cooldown_counter > 0:
            return None

        total_cycles = len(self._state_history)
        if total_cycles < self.thresholds["min_cycles_before_desire"] and not user_command:
            return None

        triggers: List[DesireTriggerType] = []
        details: Dict[str, Any] = {}
        intensity = 0.0
        focus: List[str] = force_domains or []

        if user_command:
            triggers.append(DesireTriggerType.USER_COMMAND)
            details["user_command"] = user_command[:200]
            intensity = 0.6
            if force_domains:
                focus = force_domains

        if self._plateau_cycles >= self.thresholds["plateau_cycles"]:
            triggers.append(DesireTriggerType.PERFORMANCE_PLATEAU)
            details["plateau_cycles"] = self._plateau_cycles
            intensity += 0.25
            if "architecture" not in focus:
                focus.append("architecture")

        recent_states = self._state_history[-20:]
        if recent_states:
            entropy_values = [s.entropy for s in recent_states]
            entropy_mean = np.mean(entropy_values)
            entropy_var = np.var(entropy_values) if len(entropy_values) > 1 else 0

            if entropy_mean < self.thresholds["entropy_stagnation_threshold"] and \
               entropy_var < self.thresholds["entropy_variance_min"]:
                triggers.append(DesireTriggerType.ENTROPY_STAGNATION)
                details["entropy_mean"] = round(entropy_mean, 4)
                details["entropy_var"] = round(entropy_var, 6)
                intensity += 0.20
                if "exploration" not in focus:
                    focus.append("exploration")

        repeated_errors = [
            sig for sig, count in self._error_signature_counts.items()
            if count >= self.thresholds["error_repeat_threshold"]
        ]
        if repeated_errors:
            triggers.append(DesireTriggerType.ERROR_SIGNATURE)
            details["repeated_errors"] = repeated_errors[:5]
            details["error_counts"] = {
                e: self._error_signature_counts[e] for e in repeated_errors[:5]
            }
            intensity += 0.25
            for err in repeated_errors[:3]:
                domain = self._infer_domain_from_error(err)
                if domain and domain not in focus:
                    focus.append(domain)

        if not triggers:
            return None

        intensity = min(1.0, intensity)
        urgency = intensity * 1.2 if triggers == [DesireTriggerType.USER_COMMAND] else intensity
        auto_approve = intensity >= self.thresholds["auto_approve_intensity"]

        max_depth = 3
        budget = 30.0
        if intensity >= 0.8:
            max_depth = 5
            budget = 60.0
        elif intensity >= 0.5:
            max_depth = 4
            budget = 45.0

        self._total_desires += 1
        did = hashlib.md5(
            f"desire_{self._total_desires}_{'-'.join(t.value[:4] for t in triggers)}".encode(),
        ).hexdigest()[:16]

        suggested = self._compose_suggested_action(triggers, focus, intensity)

        desire = EvolutionaryDesire(
            desire_id=did,
            triggers=triggers,
            trigger_details=details,
            intensity=intensity,
            urgency=urgency,
            suggested_action=suggested,
            focus_domains=focus,
            max_mutation_depth=max_depth,
            sandbox_budget_minutes=budget,
            generated_at=time.time(),
            auto_approve=auto_approve,
            metadata={"total_cycles": total_cycles},
        )

        self._desire_history.append(desire)
        self._cooldown_counter = self.thresholds["cooldown_cycles"]
        self._plateau_cycles = 0

        logger.info("进化欲望 #%d: intensity=%.2f triggers=%s",
                      self._total_desires, intensity,
                      [t.value for t in triggers])

        return desire

    def _infer_domain_from_error(self, error_sig: str) -> str:
        mapping = {
            "nan": "architecture",
            "inf": "architecture",
            "gradient": "optimizer",
            "explod": "optimizer",
            "memory": "data_pipeline",
            "cuda": "hardware",
            "timeout": "scheduler",
            "converge": "hyperparam",
            "loss": "loss_function",
            "shape": "architecture",
            "dimension": "architecture",
            "dtype": "data_pipeline",
        }
        sig_lower = error_sig.lower()
        for keyword, domain in mapping.items():
            if keyword in sig_lower:
                return domain
        return "general"

    def _compose_suggested_action(self, triggers: List[DesireTriggerType],
                                     focus: List[str],
                                     intensity: float) -> str:
        trigger_names = {
            DesireTriggerType.PERFORMANCE_PLATEAU: "性能高原期",
            DesireTriggerType.ENTROPY_STAGNATION: "熵值僵化",
            DesireTriggerType.ERROR_SIGNATURE: "错误模式重复",
            DesireTriggerType.USER_COMMAND: "用户指令",
        }

        reasons = "、".join(
            trigger_names.get(t, t.value) for t in triggers
        )

        focus_str = "、".join(focus) if focus else "整体架构"

        if intensity >= 0.8:
            return f"[紧急] 检测到{reasons}，建议对{focus_str}进行深度变异探索 (max_depth=5)"
        if intensity >= 0.5:
            return f"[关注] 检测到{reasons}，建议对{focus_str}进行中等变异探索 (max_depth=4)"
        return f"[观察] 检测到{reasons}，建议对{focus_str}进行轻度变异探索 (max_depth=3)"

    def reset_cooldown(self):
        self._cooldown_counter = 0
        self._plateau_cycles = 0

    def get_statistics(self) -> Dict[str, Any]:
        recent_states = self._state_history[-20:]
        return {
            "total_desires": self._total_desires,
            "history_size": len(self._state_history),
            "cooldown_remaining": self._cooldown_counter,
            "plateau_cycles": self._plateau_cycles,
            "recent_performance": (
                [s.performance_score for s in recent_states[-5:]]
                if recent_states else []
            ),
            "repeated_errors": dict(sorted(
                self._error_signature_counts.items(),
                key=lambda x: x[1], reverse=True,
            )[:5]),
            "thresholds": self.thresholds,
            "recent_desires": [
                d.to_dict() for d in self._desire_history[-5:]
            ],
        }


__all__ = [
    "EvolutionaryDesireDetector",
    "EvolutionaryDesire",
    "DesireTriggerType",
    "CognitiveStateSample",
]

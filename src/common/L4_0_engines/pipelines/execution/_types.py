# -*- coding: utf-8 -*-
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.types.execution.guard_types import (
    GuardPhase, StepDecision,
)


@dataclass
class PIDCorrector:
    Kp: float = 1.2
    Ki: float = 0.3
    Kd: float = 0.5
    setpoint: float = 0.0
    _integral: float = field(default=0.0, init=False)
    _prev_error: float = field(default=0.0, init=False)
    _last_time: float = field(default=0.0, init=False)

    def reset(self):
        self._integral = 0.0
        self._prev_error = 0.0

    def update(self, error: float, dt: Optional[float] = None) -> float:
        now = time.perf_counter()
        if dt is None:
            dt = now - self._last_time if self._last_time > 0 else 0.033
        self._last_time = now

        self._integral += error * dt
        derivative = (error - self._prev_error) / max(dt, 0.001)
        self._prev_error = error

        output = self.Kp * error + self.Ki * self._integral + self.Kd * derivative
        self._integral = max(-3.0, min(3.0, self._integral))
        return output


@dataclass
class GuardStep:
    step_index: int
    phase: GuardPhase
    decision: StepDecision
    divergence: float = 0.0
    correction_applied: Optional[Dict[str, Any]] = None
    pid_output: float = 0.0
    abort_reason: str = ""
    latency_us: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_log(self) -> str:
        div = "%.3f" % self.divergence if self.divergence else "  -  "
        pid = " pid=%.2f" % self.pid_output if self.pid_output else ""
        corr = " ←修正" if self.correction_applied else ""
        return ("step=%d %-18s %-8s div=%s%s%s"
                % (self.step_index, self.phase.value, self.decision.value,
                   div, pid, corr))


@dataclass
class GuardResult:
    plan_name: str
    total_steps: int
    steps_executed: int
    steps_corrected: int
    steps_aborted: int
    completed: bool
    final_divergence: float
    trace: List[GuardStep] = field(default_factory=list)
    total_time_ms: float = 0.0
    avg_divergence: float = 0.0
    cognitive_events: int = 0
    summary: str = ""
    coherence: 'Any' = None
    consistency_score: 'Any' = None
    cycle_mse: 'Any' = None
    passed: 'Any' = None
    reversibility: 'Any' = None
    safety_level: 'Any' = None
    timestamp: 'Any' = None
    trajectory: 'Any' = None
    warning: 'Any' = None


@dataclass
class ExecutionPlan:
    name: str
    steps: List[Dict[str, Any]]
    expected_goal: Dict[str, Any] = field(default_factory=dict)
    max_steps: int = 100
    expected_trajectory: Optional[List[Dict]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_actions(cls, name: str, actions: List[str],
                      initial: Dict[str, Any] = None,
                      goal: Dict[str, Any] = None) -> "ExecutionPlan":
        from .guard import _action_to_step
        steps = [_action_to_step(a, initial or {}) for a in actions]
        return cls(name=name, steps=steps, expected_goal=goal or {})


__all__ = [
    "PIDCorrector", "GuardStep", "GuardResult", "ExecutionPlan",
]

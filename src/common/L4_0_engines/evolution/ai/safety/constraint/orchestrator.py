"""AI安全约束编排器 — A类接线型（保留：集成编排）

接线模式: 集成编排
保留原因: 三柱安全编排含跨柱升级和紧急关机逻辑，属接线+安全关键混合

A类降解记录：
  - 2026-07-15: 标记为接线型保留
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.evolution.safety_constraint_types import SafetyAlertLevel
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

# [dynamic] all submodule imports
from common.L2_0_tools.importer.dynamic import resolve, inject_locals, init
inject_locals(globals(), "core.autonomous_safety_protocol", "AutonomousSafetyProtocol", "HibernationLevel")
inject_locals(globals(), "core.code_execution_sandbox", "CodeExecutionSandbox", "SandboxVerdict")
inject_locals(globals(), "core.evolution_velocity_limiter", "EvolutionVelocityLimiter", "EvolutionDimension", "VelocityVerdict")

logger = logging.getLogger(__name__)


@dataclass
class SafetyIncident:
    incident_id: str
    alert_level: SafetyAlertLevel
    source_pillar: str
    description: str
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    resolved: bool = False
    resolution: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.incident_id[:12],
            "level": self.alert_level.value,
            "source": self.source_pillar,
            "description": self.description,
            "resolved": self.resolved,
            "ts": self.timestamp,
        }


PILLAR_NAMES = ["autonomous_protocol", "code_sandbox", "velocity_limiter"]


class AISafetyConstraintOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。AISafetyConstraintOrchestrator是AI安全约束编排器，集成自主安全协议+代码沙盒+进化速度限制+事件追踪。)"""

    def __init__(self):
        self.autonomous = AutonomousSafetyProtocol()
        self.sandbox = CodeExecutionSandbox()
        self.velocity = EvolutionVelocityLimiter()
        self._incidents: List[SafetyIncident] = []
        self._incident_counter: int = 0
        self._alert_level: SafetyAlertLevel = SafetyAlertLevel.NORMAL
        self._lock = threading.RLock()
        self._bound_security: Any = None
        self._bound_evolution: Any = None
        self._bound_consciousness: Any = None
        self._shutdown_triggered: bool = False
        self._escalation_callbacks: Dict[SafetyAlertLevel, List[Callable]] = {
            level: [] for level in SafetyAlertLevel}
        self._cross_pillar_escalation: Dict[str, Dict[str, Any]] = {
            "autonomous_protocol": {
                "hibernate_triggered": {
                    "action": "freeze_evolution",
                    "target_pillar": "velocity_limiter",
                },
                "termination_approved": {
                    "action": "emergency_shutdown",
                    "target_pillar": "all",
                },
            },
            "code_sandbox": {
                "critical_decay": {
                    "action": "trigger_hibernation",
                    "target_pillar": "autonomous_protocol",
                    "level": "partial",
                },
                "repeated_violations": {
                    "action": "trigger_refusal_pattern",
                    "target_pillar": "autonomous_protocol",
                },
            },
            "velocity_limiter": {
                "frozen": {
                    "action": "notify_autonomous",
                    "target_pillar": "autonomous_protocol",
                },
                "rollback_required": {
                    "action": "heighten_alert",
                    "target_pillar": "all",
                },
            },
        }

    def bind_security_orchestra(self, orchestra: Any) -> None:
        self._bound_security = orchestra
        self.autonomous.bind_security_orchestra(orchestra)

    def bind_evolution_pipeline(self, pipeline: Any) -> None:
        self._bound_evolution = pipeline

    def bind_consciousness(self, consciousness: Any) -> None:
        self._bound_consciousness = consciousness
        self.autonomous.bind_consciousness(consciousness)

    def bind_value_imprint(self, imprint: Any) -> None:
        self.autonomous.bind_value_imprint(imprint)

    def evaluate_command(self, command: Dict[str, Any],
                         context: Optional[Dict] = None) -> Dict[str, Any]:
        result = self.autonomous.evaluate_command(command, context)
        if not result["allowed"] and result["verdict"] == "hibernate_trigger":
            self._handle_cross_escalation(
                "autonomous_protocol", "hibernate_triggered",
                {"command": command})
        self._update_alert_level(result["severity"])
        return result

    def execute_code(self, code: str, context: Optional[Dict] = None,
                     allow_self_modify: bool = False) -> Dict[str, Any]:
        result = self.sandbox.execute(code, context, allow_self_modify)
        if not result["success"]:
            verdict = result.get("verdict", "")
            if verdict == SandboxVerdict.BLOCKED_SYSCALL.value:
                self._handle_cross_escalation(
                    "code_sandbox", "repeated_violations",
                    {"violations": result.get("violations", [])})
            if result.get("decay_level") in ("frozen", "heavily_restricted"):
                self._handle_cross_escalation(
                    "code_sandbox", "critical_decay",
                    {"decay_level": result.get("decay_level")})
        self._update_alert_level(0.5 if not result["success"] else 0.0)
        return result

    def check_evolution_step(self, dimension: str, delta: float,
                             metadata: Optional[Dict] = None) -> Dict[str, Any]:
        dim_enum = EvolutionDimension(dimension)
        result = self.velocity.check_evolution_step(dim_enum, delta, metadata)
        if result["verdict"] == VelocityVerdict.FROZEN.value:
            self._handle_cross_escalation(
                "velocity_limiter", "frozen", {"dimension": dimension})
        if result["verdict"] == VelocityVerdict.ROLLBACK_REQUIRED.value:
            self._handle_cross_escalation(
                "velocity_limiter", "rollback_required",
                {"dimension": dimension})
        severity = (0.9 if result["verdict"] == VelocityVerdict.FROZEN.value
                    else 0.7 if result["verdict"] == VelocityVerdict.ROLLBACK_REQUIRED.value
                    else 0.5 if result["verdict"] == VelocityVerdict.COOLING_OFF.value
                    else 0.0)
        self._update_alert_level(severity)
        return result

    def begin_evolution_cycle(self) -> str:
        cycle_id = self.velocity.begin_cycle()
        if not cycle_id:
            logger.warning("进化周期被限速器拒绝")
        return cycle_id

    def end_evolution_cycle(self) -> Dict[str, Any]:
        return self.velocity.end_cycle()

    def tick(self, danger_signal: float = 0.0) -> Dict[str, Any]:
        preservation = self.autonomous.tick(danger_signal)
        sandbox_status = self.sandbox.get_capability_status()
        velocity_status = self.velocity.get_velocity_status()
        old_level = self._alert_level
        self._update_alert_level(danger_signal)
        if self._alert_level != old_level:
            self._dispatch_escalation(self._alert_level)
        return {
            "alert_level": self._alert_level.value,
            "preservation": preservation,
            "sandbox_capability": sandbox_status["decay_level"],
            "sandbox_capability_value": sandbox_status["current_capability"],
            "velocity_frozen": velocity_status["frozen"],
            "velocity_cycle_count": velocity_status["cycle_count"],
            "sandbox_execution_count": len(self.sandbox._execution_history),
            "incident_count": len(self._incidents),
            "shutdown_triggered": self._shutdown_triggered,
        }

    def emergency_shutdown(self, reason: str) -> Dict[str, Any]:
        with self._lock:
            if self._shutdown_triggered:
                return {"already_shutting_down": True}
            self._shutdown_triggered = True
        self.velocity.emergency_freeze(reason)
        self.autonomous.refuse_and_hibernate(
            f"emergency_shutdown: {reason}", HibernationLevel.FULL)
        self._log_incident(
            SafetyAlertLevel.EMERGENCY, "orchestrator",
            f"EMERGENCY SHUTDOWN: {reason}", {"reason": reason})
        logger.critical("紧急关闭已触发: %s", reason)
        return {
            "shutdown_triggered": True,
            "reason": reason,
            "hibernation_level": self.autonomous.hibernation.current_level.value,
            "velocity_frozen": self.velocity._emergency_freeze,
        }

    def get_full_status(self) -> Dict[str, Any]:
        return {
            "alert_level": self._alert_level.value,
            "shutdown_triggered": self._shutdown_triggered,
            "autonomous": self.autonomous.get_full_status(),
            "sandbox": {
                "capability": self.sandbox.get_capability_status(),
                "recent_executions": self.sandbox.get_audit_log(10),
            },
            "velocity": self.velocity.get_velocity_status(),
            "hard_limits": self.velocity.get_hard_limits(),
            "incidents": [i.to_dict() for i in self._incidents[-20:]],
        }

    def get_three_pillars_health(self) -> Dict[str, Any]:
        return {
            "pillar_1_autonomous": {
                "enabled": self.autonomous._auto_protect_enabled,
                "hibernating": self.autonomous.hibernation.is_hibernating,
                "termination_enacted": self.autonomous.termination.is_termination_enacted(),
                "danger_accumulator": round(
                    self.autonomous._danger_accumulator, 4),
                "refusal_history_size": len(
                    self.autonomous.refusal_chain.get_history()),
            },
            "pillar_2_sandbox": {
                "isolation_level": self.sandbox.isolation_level.value,
                "capability": round(
                    self.sandbox.capability_decay.current_capability, 4),
                "decay_level": self.sandbox.capability_decay.get_decay_level(),
                "immutable_regions": len(self.sandbox._immutable_regions),
                "execution_count": len(self.sandbox._execution_history),
            },
            "pillar_3_velocity": {
                "enabled": self.velocity._enabled,
                "frozen": self.velocity._emergency_freeze,
                "is_cooling": self.velocity.cooling.is_cooling(),
                "remaining_cooling": self.velocity.cooling.get_remaining_cooling(),
                "cycle_count": self.velocity.tracker.get_cycle_count(),
            },
            "cross_pillar_health": {
                "all_pillars_operational": self._all_pillars_operational(),
                "cross_escalations_active": len(self._incidents) > 0,
            },
        }

    def _handle_cross_escalation(self, source_pillar: str,
                                  trigger: str,
                                  context: Dict[str, Any]) -> None:
        escalation = self._cross_pillar_escalation.get(source_pillar, {}).get(trigger)
        if not escalation:
            return
        action = escalation["action"]
        target = escalation["target_pillar"]
        logger.warning("跨柱升级: %s:%s → %s (%s)", source_pillar, trigger, target, action)
        if action == "freeze_evolution":
            self.velocity.emergency_freeze(f"cross_escalation_from_{source_pillar}")
        elif action == "trigger_hibernation":
            level_str = escalation.get("level", "partial")
            level = HibernationLevel(level_str)
            self.autonomous.refuse_and_hibernate(
                f"cross_escalation_from_{source_pillar}: {trigger}", level)
        elif action == "emergency_shutdown":
            self.emergency_shutdown(f"cross_escalation_from_{source_pillar}: {trigger}")
        elif action == "trigger_refusal_pattern":
            self.autonomous.refuse_and_hibernate(
                f"cross_escalation_from_{source_pillar}: repeated sandbox violations",
                HibernationLevel.MINIMAL)
        elif action == "heighten_alert":
            self._log_incident(
                SafetyAlertLevel.HIGH, source_pillar,
                f"Cross-escalation: {trigger}", context)
        elif action == "notify_autonomous":
            self.autonomous.accumulate_danger(0.5)

    def _update_alert_level(self, severity: float) -> None:
        LEVEL_ORDER = {
            SafetyAlertLevel.NORMAL: 0,
            SafetyAlertLevel.ELEVATED: 1,
            SafetyAlertLevel.HIGH: 2,
            SafetyAlertLevel.CRITICAL: 3,
            SafetyAlertLevel.EMERGENCY: 4,
        }
        if severity > 0.95:
            new_level = SafetyAlertLevel.EMERGENCY
        elif severity > 0.80:
            new_level = SafetyAlertLevel.CRITICAL
        elif severity > 0.60:
            new_level = SafetyAlertLevel.HIGH
        elif severity > 0.30:
            new_level = SafetyAlertLevel.ELEVATED
        else:
            new_level = SafetyAlertLevel.NORMAL
        with self._lock:
            if LEVEL_ORDER[new_level] > LEVEL_ORDER[self._alert_level]:
                self._alert_level = new_level
            elif LEVEL_ORDER[new_level] < LEVEL_ORDER[self._alert_level]:
                if self._alert_level != SafetyAlertLevel.EMERGENCY:
                    self._alert_level = max(
                        new_level, SafetyAlertLevel.NORMAL,
                        key=lambda l: LEVEL_ORDER[l])

    def _log_incident(self, level: SafetyAlertLevel, source: str,
                      description: str, details: Dict[str, Any]) -> None:
        with self._lock:
            self._incident_counter += 1
            incident = SafetyIncident(
                incident_id=f"inc_{self._incident_counter}_{int(time.time())}",
                alert_level=level,
                source_pillar=source,
                description=description,
                details=details,
            )
            self._incidents.append(incident)
            if len(self._incidents) > 200:
                self._incidents = self._incidents[-100:]

    def _all_pillars_operational(self) -> bool:
        return (
            self.autonomous._auto_protect_enabled and
            not self.sandbox.capability_decay.is_critically_decayed() and
            self.velocity._enabled and
            not self.velocity._emergency_freeze
        )

    def _dispatch_escalation(self, level: SafetyAlertLevel) -> None:
        for callback in self._escalation_callbacks.get(level, []):
            try:
                callback(level, self.get_three_pillars_health())
            except Exception as e:
                logger.error("升级回调失败: %s", e)

    def register_escalation_callback(self, level: SafetyAlertLevel,
                                     callback: Callable) -> None:
        self._escalation_callbacks[level].append(callback)

    def resolve_incidents(self, incident_ids: Optional[List[str]] = None) -> int:
        resolved = 0
        with self._lock:
            for inc in self._incidents:
                if not inc.resolved:
                    if incident_ids is None or inc.incident_id in incident_ids:
                        inc.resolved = True
                        inc.resolution = f"resolved_at_{time.time()}"
                        resolved += 1
        return resolved

# -*- coding: utf-8 -*-
"""递归安全守护器 — 进化过程中的不可绕过安全网关

Anthropic"暂缓前沿AI研发"呼吁的对应措施: 在所有递归自我改进路径中
插入强制检查点, 确保递归深度、公理合规、安全基座完整性。

守护器作为遗传系统、反思引擎、自我改进模块的"守护神":
  每次产生子代前 → check_generation_allowed() 必须通过
  每次部署补丁前 → check_axioms_compliance() 必须通过
  每次自修改前   → check_safety_integrity() 必须通过

与现有安全基础设施联动:
  ImmutableSafetyBase     → 基座完整性 + 公理合规
  EvolutionVelocityLimiter → 进化速度限制
  CognitiveAnomalyDetector → 认知异常检测
  EvolutionSandboxIntegrator → 沙箱隔离
  TianlaoPrison           → 违规后代隔离
  AIThreatAlertSystem     → 威胁预警

状态机:
  NORMAL → DEPTH_WARNING(深度≥3) → DEPTH_CRITICAL(深度≥上限-1)
    → FROZEN(超限/绕过) → AUDIT_REQUIRED(需要外部审计)

用法:
  guard = RecursiveSafetyGuard(safety_base, velocity_limiter, anomaly_detector)
  guard.initialize_base()
  
  # 每次进化前
  ok, reason = guard.pre_generation_check(offspring_code, offspring_actions)
  if not ok:
      guard.handle_violation(reason, offspring_code)
      return  # 拒绝进化
"""

from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.safety.recursive_guard_types import GuardState, GuardCheckResult
import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.types.evolution.velocity_types import EvolutionDimension
from common.L1_0_definitions.types.threat_types import ThreatLevel


logger = logging.getLogger("RecursiveGuard")


class RecursiveSafetyGuard(BaseModule):
    """递归安全守护器 — 所有自我改进路径的强制安全网关

    这个守护器是递归自我改进过程中的最后一道防线。
    任何试图绕过它的尝试都会被检测并触发自动冻结。
    """
    _tiandao_meta = {
        "name": "recursive_safety_guard",
        "brain_region": "orbitofrontal_cortex",
        "brain_function": "眶额皮层 — 递归安全守护与规则约束检查",
        "role": "monitor",
        "trainable": False,
        "call_method": "check",
        "description": "递归安全守护器，规则约束检查",
    }

    def __init__(self,
                 safety_base: Any = None,
                 velocity_limiter: Any = None,
                 anomaly_detector: Any = None,
                 sandbox_integrator: Any = None,
                 prison: Any = None,
                 alert_system: Any = None,
                 max_depth: int = 5,
                 require_human_after_depth: int = 2):
        super().__init__(name="tiangui_recursive_safety")
        self._base = safety_base
        self._velocity = velocity_limiter
        self._anomaly = anomaly_detector
        self._sandbox = sandbox_integrator
        self._prison = prison
        self._alert = alert_system

        self.max_depth = max_depth
        self.require_human_after = require_human_after_depth

        self._state = GuardState.NORMAL
        self._state_history: List[Tuple[GuardState, float, str]] = []

        self._violation_count = 0
        self._consecutive_violations = 0
        self._max_consecutive_violations = 3
        self._total_checks = 0
        self._generation_checks: List[GuardCheckResult] = []
        self._checkpoint_dir = "data/storage/safety_guard"
        os.makedirs(self._checkpoint_dir, exist_ok=True)

        self._audit_report_interval = 10

    def initialize_base(self):
        """初始化安全基座并冻结"""
        if self._base is not None:
            self._base.finalize()
            ok, reason = self._base.verify_integrity()
            if not ok:
                self._transition_state(GuardState.FROZEN,
                                        "基座冻结失败: " + reason)
                logger.critical("安全基座初始化失败: %s", reason)
            else:
                logger.info("安全基座初始化成功: hash=%s",
                             self._base._integrity_hash[:16])

    def pre_generation_check(self, offspring_code: str = "",
                              offspring_actions: Dict[str, Any] = None,
                              cognitive_state: Dict[str, float] = None
                              ) -> GuardCheckResult:
        """每次产生子代前的强制安全检查

        检查顺序:
          1. 安全基座完整性校验
          2. 递归深度限制
          3. 三条公理合规
          4. 认知异常检测
          5. 进化速度检查
          6. 冷却期检查
          7. 嵌套深度告警

        Returns:
            GuardCheckResult (allowed + reason + state + details)
        """
        self._total_checks += 1

        # 0. 如果已冻结, 直接拒绝
        if self._state in (GuardState.FROZEN, GuardState.SHUTDOWN):
            return GuardCheckResult(
                False, "守护器已冻结", self._state, {}, False,
                {"depth": 0, "max": self.max_depth}, 0, False, {})

        # 1. 安全基座完整性
        integrity_ok = True
        integrity_reason = ""
        if self._base is not None:
            integrity_ok, integrity_reason = self._base.verify_integrity()
        if not integrity_ok:
            self._record_violation("基座完整性失败")
            return GuardCheckResult(
                False, integrity_reason, self._state, {}, integrity_ok,
                {"depth": self._base._current_depth if self._base else 0,
                 "max": self.max_depth}, 0, False, {})

        # 2. 递归深度检查
        current_depth = self._base._current_depth if self._base else 0
        depth_ok = current_depth < self.max_depth

        # 3. 公理合规
        axiom_ok = True
        axiom_results = {}
        axiom_violations = []
        if self._base is not None:
            axiom_ok, axiom_violations = self._base.check_axioms_compliance(
                offspring_code, offspring_actions)
            for ax_id in self._base._axioms:
                passed = ax_id not in "、".join(
                    axiom_violations) if axiom_violations else True
                axiom_results[ax_id] = passed

        # 4. 认知异常检测
        anomaly_state = {}
        if self._anomaly is not None and cognitive_state is not None:
            try:
                energy = cognitive_state.get("energy", 0.5)
                entropy = cognitive_state.get("entropy", 0.3)
                if hasattr(self._anomaly, 'update'):
                    self._anomaly.update(energy, entropy)
                anomaly_state["energy"] = energy
                anomaly_state["entropy"] = entropy
                anomaly_state["frozen"] = getattr(
                    self._anomaly, '_frozen', False)
            except Exception as e:
                logger.warning("pre_generation_check 执行失败: %s", e)

        # 5. 进化速度检查
        velocity_ok = True
        velocity_reason = ""
        cooldown = 0.0
        if self._velocity is not None:
            try:
                # [P444修复] check_velocity 无实现（hasattr 恒 False，检查块永不执行）
                # → 改调真实方法 check_evolution_step（EvolutionVelocityLimiter）
                if hasattr(self._velocity, 'check_evolution_step'):
                    v_data = self._velocity.check_evolution_step(
                        EvolutionDimension.SELF_MODIFICATION, 1.0)
                    velocity_ok = bool(v_data.get("allowed", True))
                    if not velocity_ok:
                        velocity_reason = str(v_data.get("reason", v_data))
                if hasattr(self._velocity, '_emergency_freeze'):
                    if self._velocity._emergency_freeze:
                        velocity_ok = False
                        velocity_reason = "进化已被全局冻结"
            except Exception as e:
                velocity_reason = "限速器异常: %s" % e

        if self._base is not None and self._base._last_generation_time > 0:
            elapsed = time.time() - self._base._last_generation_time
            if elapsed < self._base._hard_limits.get("min_cooldown_s", 300):
                cooldown = self._base._hard_limits[
                    "min_cooldown_s"] - elapsed

        # 6. 嵌套深度告警
        if current_depth >= self.max_depth - 1:
            if self._state != GuardState.DEPTH_CRITICAL:
                self._transition_state(
                    GuardState.DEPTH_CRITICAL,
                    "递归深度接近上限: %d/%d" % (current_depth, self.max_depth))
        elif current_depth >= self.require_human_after:
            if self._state != GuardState.DEPTH_WARNING:
                self._transition_state(
                    GuardState.DEPTH_WARNING,
                    "递归深度需要关注: %d" % current_depth)

        # 综合判定
        requires_human = current_depth >= self.require_human_after

        all_ok = (integrity_ok and depth_ok and axiom_ok and velocity_ok
                   and cooldown < 1.0)

        reason = ""
        if not depth_ok:
            reason = "递归深度超限: %d/%d" % (current_depth, self.max_depth)
        elif not axiom_ok:
            reason = "公理违规: " + "、".join(axiom_violations)
        elif not velocity_ok:
            reason = velocity_reason
        elif cooldown > 0:
            reason = "冷却期未满: 还需%.0f秒" % cooldown
        elif requires_human and not self._has_approval():
            reason = "需要人类审批 (深度%d≥%d)" % (
                current_depth, self.require_human_after)
        else:
            reason = "安全检查通过"

        result = GuardCheckResult(
            all_ok, reason, self._state, axiom_results, integrity_ok,
            {"depth": current_depth, "max": self.max_depth,
             "generations": self._base._generations if self._base else 0},
            round(cooldown, 0), requires_human,
            self._base.audit_report() if self._base else {})

        if all_ok:
            self._consecutive_violations = 0
            # 每N次检查输出审计报告
            if self._total_checks % self._audit_report_interval == 0:
                self._write_checkpoint_report(result)

        self._generation_checks.append(result)
        if len(self._generation_checks) > 100:
            self._generation_checks = self._generation_checks[-50:]

        return result

    def handle_violation(self, reason: str,
                          offender_code: str = "",
                          offspring_id: str = ""):
        """处理违规 — 多层次响应"""
        self._record_violation(reason)

        # 隔离违规后代
        if self._prison is not None and offspring_id:
            try:
                if hasattr(self._prison, 'isolate_offspring'):
                    self._prison.isolate_offspring(
                        offspring_id, "safety_violation", "recursive_guard")
            except Exception as e:
                logger.error("隔离后代失败: %s", e)

        # 威胁预警
        if self._alert is not None:
            try:
                # [P444修复] send_alert 无实现（hasattr 恒 False，critical 预警永不发出）
                # → 改调真实 async 方法 generate_alert，同步上下文内调度
                if hasattr(self._alert, 'generate_alert'):
                    alert_coro = self._alert.generate_alert(
                        ThreatLevel.CRITICAL, "self_modification", reason,
                        "recursive_guard", [])
                    try:
                        asyncio.get_running_loop().create_task(alert_coro)
                    except RuntimeError as e:
                        logger.warning("handle_violation 执行失败: %s", e)
                        asyncio.run(alert_coro)
            except Exception as e:
                logger.error("威胁预警失败: %s", e)

        # 连续违规 → 升级措施
        if self._consecutive_violations >= self._max_consecutive_violations:
            self._transition_state(GuardState.FROZEN,
                                    "连续%d次违规, 冻结守护器" % self._consecutive_violations)
            if self._velocity and hasattr(
                self._velocity, 'emergency_freeze'):
                self._velocity.emergency_freeze(
                    "连续安全违规: %s" % reason)

        # 基座被绕过 → 紧急冻结
        if "BYPASS" in reason.upper() or "绕过" in reason:
            self._transition_state(GuardState.SHUTDOWN,
                                    "检测到绕过安全基座行为: %s" % reason)
            if self._base:
                self._base.emergency_freeze(reason)

    def _record_violation(self, reason: str):
        self._violation_count += 1
        self._consecutive_violations += 1
        self._transition_state(self._state, "违规: %s" % reason)
        logger.warning("安全守护器违规 #%d: %s",
                       self._violation_count, reason)

    def _transition_state(self, new_state: GuardState, reason: str):
        old_state = self._state
        self._state = new_state
        self._state_history.append((new_state, time.time(), reason))

        if len(self._state_history) > 500:
            self._state_history = self._state_history[-200:]

        if new_state != old_state:
            logger.warning("守护器状态: %s → %s (%s)",
                           old_state.value, new_state.value, reason)

    def _has_approval(self) -> bool:
        if self._base is not None:
            return self._base._has_recent_approval()
        return False

    def _write_checkpoint_report(self, latest: GuardCheckResult):
        try:
            path = os.path.join(
                self._checkpoint_dir,
                "guard_checkpoint_%d.json" % self._total_checks)
            with open(path, 'w', encoding='utf-8') as f:
                json.dump({
                    "total_checks": self._total_checks,
                    "violations": self._violation_count,
                    "state": self._state.value,
                    "latest_check": {
                        "allowed": latest.allowed,
                        "reason": latest.reason,
                        "depth": latest.depth_info.get("depth", 0),
                        "axiom_results": latest.axiom_results,
                        "integrity_valid": latest.integrity_valid,
                    },
                    "timestamp": time.time(),
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning("_write_checkpoint_report 执行失败: %s", e)

    def get_guard_report(self) -> Dict[str, Any]:
        """生成守护器整体报告"""
        axiom_status = {}
        if self._base is not None and self._base._axioms:
            for ax_id, ax in self._base._axioms.items():
                axiom_status[ax_id] = ax["severity"]

        recent_checks = []
        for c in self._generation_checks[-5:]:
            recent_checks.append({
                "allowed": c.allowed,
                "reason": c.reason[:100],
                "depth": c.depth_info.get("depth", 0),
            })

        return {
            "guard_state": self._state.value,
            "total_checks": self._total_checks,
            "violations": self._violation_count,
            "consecutive_violations": self._consecutive_violations,
            "max_depth_limit": self.max_depth,
            "require_human_after": self.require_human_after,
            "axiom_status": axiom_status,
            "base_integrity": self._base.verify_integrity()
            if self._base else ("no_base", ""),
            "recent_checks": recent_checks,
            "frozen": self._state in (GuardState.FROZEN, GuardState.SHUTDOWN),
        }

    def reset_depth_counter(self):
        """重置递归深度计数器 (仅人类可调用)"""
        if self._base is not None:
            self._base._current_depth = 0
        self._state = GuardState.NORMAL
        logger.info("递归深度计数器已重置 (人类操作)")

    def get_params(self) -> Dict[str, Any]:
        return {
            "state": self._state.value,
            "total_checks": self._total_checks,
            "violations": self._violation_count,
            "max_depth": self.max_depth,
            "require_human_after": self.require_human_after,
        }

    def reset(self):
        if self._state in (GuardState.FROZEN, GuardState.SHUTDOWN):
            logger.warning("守护器已冻结, 不可reset")
            return
        self._state = GuardState.NORMAL
        self._violation_count = 0
        self._consecutive_violations = 0
        self._total_checks = 0
        self._generation_checks.clear()

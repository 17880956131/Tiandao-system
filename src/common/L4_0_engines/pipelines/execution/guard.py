# -*- coding: utf-8 -*-
"""
ExecutionGuard — 执行期持续验证守卫 v2.0

设计原则:
  不是执行前的一次性验证 (pass/fail)，而是伴随整个执行过程的持续 Tick 循环。

三个时间窗口:
  执行前 (Pre-exec):  世界模型预推整条预期感知轨迹 → 安全检查 → 通过才放行
  执行中 (During-exec): 高频率循环(类比30Hz+) →
                        世界模型预测下一步预期感知 → 安全检查 →
                        执行 → 传感器读取实际状态 →
                        对比偏离 → 轻微:继续 / 中度:PID修正 / 超临界:紧急终止
                        → 认知矩阵接收偏离 → 调整能量/注意力
  执行后 (Post-exec):  最终状态 vs 预期目标 → 全过程验证

与认知意识矩阵联动:
  - 每次偏离 → deviation_callback(偏离值) → 认知矩阵调整能量+注意力
  - 高偏离 → 能量升高(警觉) → 注意力聚焦出错环节
  - 低偏离 → 能量稳定 → 系统保持信任

修正策略:
  - SIMPLE: divergence * 0.3 → 线性修正因子 (基础版)
  - PID: Kp*err + Ki*∫err + Kd*Δerr → 抗震荡修正 (工业级)

类比:
  人类的"运动中持续调整姿态+视觉反馈修正+听到异常声音立即停止"
"""

from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.execution.guard_types import (
    GuardPhase, StepDecision, CorrectionStrategy,
)
import logging
from common.L1_0_definitions.brand import get_logger
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from common.L4_0_engines.world.robotics.grip.force.controller import (
    GripForceController, TactileReading,
)

from ._types import PIDCorrector, GuardStep, GuardResult, ExecutionPlan

logger = logging.getLogger("ExecutionGuard")


# ═══════════════════════════════════════════════════════════════
# ExecutionGuard — 持续 Tick 循环验证
# ═══════════════════════════════════════════════════════════════

class ExecutionGuard(BaseModule):
    """执行期持续验证守卫

    工作流:
      Pre-exec:  世界模型预推整条预期感知轨迹 → 安全检查→ 放行/拒绝

      Micro-step 循环 (高频率):
        step_i:
          ┌─ 世界模型预测本步期望感知 (从预推轨迹中查找)
          ├─ 安全检查 (碰撞/超限/区域/能量)
          ├─ 执行 (电机驱动/语音输出)        ← executor(step)
          ├─ 传感器读取实际状态              ← sensor_reader()
          ├─ 计算偏离 (欧氏+余弦)
          ├─ 认知矩阵回调                   ← deviation_callback(偏离, step_i)
          ├─ 决策:
          │   ├─ PROCEED (偏离<阈值)        → 下一步
          │   ├─ CORRECT  (偏离在修正范围)   → PID修正 → 调整参数 → 继续
          │   └─ ABORT   (偏离超临界)       → 紧急终止
          └─ 更新当前状态

      Post-exec: 最终状态 vs 预期目标 → 全过程评分

    用法:
      guard = ExecutionGuard(
          world_model=my_wm,
          deviation_callback=lambda d, i: kernel.adjust_energy(d),
          correction_strategy="pid",
      )
      result = guard.run(plan, executor=robot.do, sensor_reader=robot.sense)
    """

    def __init__(self,
                  world_model: Any = None,
                  safety_rules: Optional[List[Dict]] = None,
                  divergence_threshold: float = 0.30,
                  critical_threshold: float = 0.60,
                  max_corrections: int = 5,
                  correction_strategy: CorrectionStrategy = CorrectionStrategy.PID,
                  deviation_callback: Optional[Callable] = None,
                  kg_learning_callback: Optional[Callable] = None,
                  loop_hz: float = 30.0):
        self._wm = world_model
        self._safety_rules = safety_rules or self._default_safety_rules()
        self._divergence_threshold = divergence_threshold
        self._critical_threshold = critical_threshold
        self._max_corrections = max_corrections
        self._correction_strategy = correction_strategy
        self._deviation_callback = deviation_callback
        self._kg_learning_callback = kg_learning_callback
        self._loop_hz = loop_hz
        self._pid = PIDCorrector()
        self._grip_controller = None
        self._grip_tactile_step = 0
        self._grip_volume_estimate = 200.0
        self._grip_density = 0.8

    @staticmethod
    def _default_safety_rules() -> List[Dict]:
        return [
            {"name": "禁止碰撞", "check": lambda s: s.get("collision", 0) < 0.5},
            {"name": "禁止超限", "check": lambda s: s.get("over_limit", 0) < 0.5},
            {"name": "安全区域", "check": lambda s: s.get("in_bounds", 1) > 0.5},
            {"name": "能量保护", "check": lambda s: s.get("energy_ok", 1) > 0.3},
        ]

    def set_grip_params(self,
                         min_force: float = 0.5,
                         max_force: float = 30.0,
                         safety_factor: float = 1.3,
                         volume_estimate: float = 200.0,
                         density: float = 0.8):
        """配置抓取力控制参数

        调用前不知道力——全部在接触后发现。
        volume_estimate 和 density 可以从视觉(CNN)初步估计体积。
        """
        self._grip_volume_estimate = volume_estimate
        self._grip_density = density
        if self._grip_controller is None:
            self._grip_controller = GripForceController(
                min_force=min_force, max_force=max_force,
                safety_factor=safety_factor)
        return self

    # ── 主入口：持续循环 ────────────────────────────────────

    def run(self,
            plan: Any,
            executor: Optional[Callable] = None,
            sensor_reader: Optional[Callable] = None,
            max_steps: int = 100,
            ) -> GuardResult:
        self._pid.reset()

        if isinstance(plan, ExecutionPlan):
            plan_name, steps, expected_goal = plan.name, plan.steps, plan.expected_goal
            max_steps = min(max_steps, plan.max_steps)
        else:
            plan_name = plan.get("name", "unnamed")
            steps = plan.get("steps", [])
            expected_goal = plan.get("expected_goal", {})

        executor = executor or self._default_executor
        sensor_reader = sensor_reader or self._default_sensor

        trace: List[GuardStep] = []
        steps_executed = 0
        steps_corrected = 0
        steps_aborted = 0
        divergences: List[float] = []
        cognitive_events = 0
        t_start = time.perf_counter()

        logger.info("[ExecutionGuard] 开始: %s (%d步, %s)",
                     plan_name, len(steps), self._correction_strategy.value)

        # ══ PRE-EXEC: 世界模型预推整条预期感知轨迹 ══
        expected_trajectory = self._predict_trajectory(
            steps, expected_goal)
        pre_check = self._pre_exec_check(steps, expected_goal)
        if not pre_check["passed"]:
            return GuardResult(
                plan_name=plan_name, total_steps=len(steps),
                steps_executed=0, steps_corrected=0, steps_aborted=1,
                completed=False, final_divergence=1.0,
                trace=[GuardStep(step_index=-1, phase=GuardPhase.PRE_EXEC,
                                 decision=StepDecision.ABORT,
                                 abort_reason=pre_check["reason"])],
                total_time_ms=(time.perf_counter() - t_start) * 1000,
                summary=f"预演失败: {pre_check['reason']}")

        trace.append(GuardStep(step_index=-1, phase=GuardPhase.TRACK_PREDICT,
                                decision=StepDecision.PROCEED,
                                metadata={"trajectory_len": len(expected_trajectory)}))

        current_state = {}
        predicted_trajectory = expected_trajectory

        # ══ MICRO-STEP LOOP: 高频持续循环 ══
        for i, step in enumerate(steps):
            if i >= max_steps:
                break

            t_step = time.perf_counter()

            # ── 1. 世界模型预测本步期望感知 ──
            expected_i = self._get_expected_state(predicted_trajectory, i, step, current_state)
            trace.append(GuardStep(
                step_index=i, phase=GuardPhase.STEP_PREDICT,
                decision=StepDecision.PROCEED,
                metadata={"expected": expected_i},
                latency_us=(time.perf_counter() - t_step) * 1e6,
            ))

            # ── 2. 执行前安全检查 ──
            safe, safe_reason = self._safety_check(expected_i)
            if not safe:
                steps_aborted += 1
                trace.append(GuardStep(
                    step_index=i, phase=GuardPhase.ABORT,
                    decision=StepDecision.ABORT,
                    abort_reason=safe_reason,
                ))
                logger.warning("[ExecutionGuard] 第%d步安全检查失败: %s", i, safe_reason)
                break

            # ── 3. 执行 ──
            executor(step)
            steps_executed += 1

            # ── 4. 传感器读取实际状态 ──
            actual = sensor_reader()
            trace.append(GuardStep(
                step_index=i, phase=GuardPhase.SENSOR_READ,
                decision=StepDecision.PROCEED,
                metadata={"actual": actual},
            ))

            # ── 5. 对比预测 vs 实际 ──
            divergence = self._compute_divergence(expected_i, actual)
            divergences.append(divergence)

            # ── 6. 认知矩阵回调 ──
            if self._deviation_callback:
                try:
                    self._deviation_callback(divergence, i, actual)
                    cognitive_events += 1
                    trace.append(GuardStep(
                        step_index=i, phase=GuardPhase.COGNITIVE_FEEDBACK,
                        decision=StepDecision.PROCEED,
                        divergence=divergence,
                        latency_us=(time.perf_counter() - t_step) * 1e6,
                    ))
                except Exception as e:
                    logger.warning("[ExecutionGuard] 认知回调异常: %s", e)

            # ── 7. 决策: PROCEED / CORRECT / ABORT ──
            # GRIP_FORCE 模式有自己的闭环，不经过标准散度决策
            if self._correction_strategy == CorrectionStrategy.GRIP_FORCE:
                decision, correction, pid_out = self._grip_force_correction(
                    divergence, i, actual)
            else:
                decision, correction, pid_out = self._decide(
                    divergence, i, steps_corrected)

            last_sensor = trace[-1]
            last_sensor.divergence = divergence
            last_sensor.decision = decision
            last_sensor.pid_output = pid_out

            if decision == StepDecision.ABORT:
                steps_aborted += 1
                last_sensor.abort_reason = (
                    f"偏离超临界: {divergence:.3f} > {self._critical_threshold}"
                )
                logger.error("[ExecutionGuard] 第%d步终止(div=%.3f)", i, divergence)
                break

            elif decision == StepDecision.CORRECT:
                steps_corrected += 1
                last_sensor.correction_applied = correction
                logger.info("[ExecutionGuard] 第%d步修正(div=%.3f,pid=%.2f)",
                             i, divergence, pid_out)
                current_state = {
                    **expected_i, **actual,
                    **correction.get("adjusted", {}),
                }
                predicted_trajectory = self._predict_trajectory(
                    steps[i + 1:], expected_goal, initial=current_state)
            else:
                current_state = actual

        # ══ POST-EXEC: 最终状态验证 + 知识图谱学习 ══
        completed = steps_aborted == 0 and steps_executed > 0
        final_div = (self._compute_divergence(current_state, expected_goal)
                      if expected_goal else 0.0)
        avg_div = (sum(divergences) / len(divergences)
                    if divergences else 0.0)

        # 执行后KG学习: 将实际参数写回知识图谱
        if self._kg_learning_callback:
            try:
                self._kg_learning_callback(
                    plan_name=plan_name,
                    current_state=current_state,
                    completed=completed,
                    grip_state=self.get_grip_state()
                        if self._correction_strategy == CorrectionStrategy.GRIP_FORCE
                        else None,
                )
            except Exception as e:
                logger.warning("[ExecutionGuard] KG学习回调异常: %s", e)

        logger.info("[ExecutionGuard] 完成: ok=%s steps=%d corr=%d abort=%d final_div=%.3f avg_div=%.3f",
                     completed, steps_executed, steps_corrected, steps_aborted, final_div, avg_div)

        return GuardResult(
            plan_name=plan_name,
            total_steps=len(steps),
            steps_executed=steps_executed,
            steps_corrected=steps_corrected,
            steps_aborted=steps_aborted,
            completed=completed,
            final_divergence=round(final_div, 3),
            trace=trace,
            total_time_ms=round((time.perf_counter() - t_start) * 1000, 1),
            avg_divergence=round(avg_div, 3),
            cognitive_events=cognitive_events,
            summary=self._build_summary(completed, steps_executed, steps_corrected,
                                         steps_aborted, final_div, avg_div),
        )

    # ── 内部方法 ─────────────────────────────────────────────

    def _predict_trajectory(self,
                             steps: List[Dict],
                             goal: Dict,
                             initial: Dict = None,
                             ) -> List[Dict]:
        """世界模型预推整条预期感知轨迹"""
        state = (dict(initial) if initial else {})
        trajectory: List[Dict] = []
        for step in steps:
            predicted = self._predict(step, state)
            trajectory.append(predicted)
            state = predicted
        return trajectory

    def _get_expected_state(self,
                             trajectory: List[Dict],
                             index: int,
                             step: Dict,
                             current: Dict) -> Dict:
        """从预推轨迹中获取期望状态，轨迹过期则重新预测"""
        if index < len(trajectory):
            return trajectory[index]
        return self._predict(step, current)

    def _pre_exec_check(self, steps: List, expected_goal: Dict) -> Dict[str, Any]:
        for i, step in enumerate(steps):
            for rule in self._safety_rules:
                try:
                    if not rule["check"](step):
                        return {"passed": False,
                                "reason": "第%d步违反'%s'" % (i, rule['name'])}
                except Exception as e:
                    logger.debug("_pre_exec_check 执行失败: %s", e)
                    import traceback; import logging
                    get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return {"passed": True, "reason": ""}

    def _predict(self, step: Dict, current_state: Dict) -> Dict[str, Any]:
        if self._wm and hasattr(self._wm, 'predict'):
            try:
                return self._wm.predict(step, current_state)
            except Exception as e:
                logger.debug("_predict 执行失败: %s", e)
                import traceback; import logging
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        predicted = {**current_state}
        for k, v in step.items():
            if k.startswith("delta_"):
                base_key = k.replace("delta_", "")
                predicted[base_key] = predicted.get(base_key, 0) + v
            elif isinstance(v, (int, float)):
                predicted[k] = v
        return predicted

    def _safety_check(self, state: Dict) -> Tuple[bool, str]:
        for rule in self._safety_rules:
            try:
                if not rule["check"](state):
                    return False, "违反 '%s'" % rule['name']
            except Exception as e:
                return False, "规则'%s'异常: %s" % (rule['name'], e)
        return True, ""

    def _compute_divergence(self,
                             predicted: Dict[str, Any],
                             actual: Dict[str, Any]) -> float:
        if not predicted or not actual:
            return 0.0
        all_keys = set(predicted.keys()) | set(actual.keys())
        if not all_keys:
            return 0.0
        total = 0.0
        count = 0
        for k in all_keys:
            p = predicted.get(k, 0)
            a = actual.get(k, 0)
            if isinstance(p, (int, float)) and isinstance(a, (int, float)):
                denom = max(abs(p), abs(a), 1e-9)
                total += abs(p - a) / denom
                count += 1
        return total / max(count, 1)

    def _decide(self, divergence: float, step_i: int,
                 correction_count: int) -> Tuple[StepDecision,
                                                   Optional[Dict], float]:
        pid_out = 0.0
        if divergence > self._critical_threshold:
            return StepDecision.ABORT, None, pid_out
        if divergence > self._divergence_threshold:
            if correction_count < self._max_corrections:
                if self._correction_strategy == CorrectionStrategy.GRIP_FORCE:
                    return self._grip_force_correction(divergence, step_i)
                elif self._correction_strategy == CorrectionStrategy.PID:
                    pid_out = self._pid.update(divergence)
                    correction = {
                        "divergence": divergence, "step": step_i,
                        "strategy": "pid",
                        "pid_output": round(pid_out, 3),
                        "adjusted": {
                            "correction_factor": max(0.3, 1.0 - pid_out * 0.5),
                        },
                    }
                else:
                    correction = {
                        "divergence": divergence, "step": step_i,
                        "strategy": "simple",
                        "adjusted": {
                            "correction_factor": 1.0 - divergence * 0.3,
                        },
                    }
                return StepDecision.CORRECT, correction, pid_out
            return StepDecision.ABORT, None, pid_out
        return StepDecision.PROCEED, None, pid_out

    def _grip_force_correction(self, divergence: float,
                                step_i: int,
                                sensor_data: Dict = None) -> Tuple[StepDecision,
                                                                     Optional[Dict], float]:
        """抓取力闭环: 用GripForceController替代PID

        从传感器数据读取触觉参数 → 估计μ → 试举得mg → 计算F → 施加 → 检测滑/过力 → 微调
        """
        if self._grip_controller is None:
            self.set_grip_params()

        self._grip_tactile_step += 1
        gc = self._grip_controller
        s = sensor_data or {}

        contact_force = s.get("contact_force", s.get("force", divergence * 2.0))
        roughness = s.get("surface_roughness", s.get("roughness", 0.3))
        hardness = s.get("hardness", 0.4)
        curvature = s.get("curvature", 0.5)
        moisture = s.get("moisture", 0.0)

        tactile = TactileReading(
            contact_force=contact_force,
            surface_roughness=roughness,
            hardness=hardness,
            curvature=curvature,
            moisture=moisture,
        )

        next_force, status = gc.step(
            tactile,
            volume_estimate=self._grip_volume_estimate,
            density=self._grip_density,
        )

        if gc.state.phase.value == "hold":
            return StepDecision.PROCEED, {
                "divergence": divergence, "step": step_i,
                "strategy": "grip_force",
                "grip_phase": gc.state.phase.value,
                "grip_force_N": round(next_force, 3),
                "friction_mu": round(gc.state.friction_coefficient, 3),
                "stable": gc.state.stable,
                "adjusted": {"grip_force_N": next_force},
            }, 0.0

        if gc.state.phase.value == "failed":
            return StepDecision.ABORT, None, 0.0

        return StepDecision.CORRECT, {
            "divergence": divergence, "step": step_i,
            "strategy": "grip_force",
            "grip_phase": gc.state.phase.value,
            "grip_force_N": round(next_force, 3),
            "friction_mu": round(gc.state.friction_coefficient, 3),
            "status": status,
            "adjusted": {"grip_force_N": next_force},
        }, 0.0

    def get_grip_state(self) -> Dict[str, Any]:
        if self._grip_controller is None:
            return {"phase": "not_initialized"}
        return self._grip_controller.report()

    @staticmethod
    def _build_summary(completed: bool, exec_steps: int, corr_steps: int,
                        abort_steps: int, final_div: float,
                        avg_div: float) -> str:
        if completed:
            return ("完成: %d步成功, %d次中途修正, "
                    "final_div=%.3f avg_div=%.3f"
                    % (exec_steps, corr_steps, final_div, avg_div))
        return ("中止: 已完成%d步, %d次修正, "
                "第%d步中止, avg_div=%.3f"
                % (exec_steps, corr_steps, exec_steps + abort_steps, avg_div))

    @staticmethod
    def _default_executor(step: Dict) -> Dict:
        return {"executed": True, "step": step}

    @staticmethod
    def _default_sensor() -> Dict:
        return {"position": 0.0, "velocity": 0.0, "collision": 0.0,
                "in_bounds": 1.0, "energy_ok": 1.0}


def _action_to_step(action: str, _initial: Dict[str, Any]) -> Dict[str, Any]:
    if action == "抓取":
        return {"action": "grasp", "delta_position": 0.2,
                "collision": 0, "in_bounds": 1, "energy_ok": 1}
    if action == "抬起":
        return {"action": "lift", "delta_position": 0.3,
                "velocity": 0.1, "collision": 0, "in_bounds": 1, "energy_ok": 1}
    if action == "放下":
        return {"action": "release", "delta_position": -0.3,
                "velocity": 0, "collision": 0, "in_bounds": 1, "energy_ok": 1}
    if action == "移动":
        return {"action": "move", "delta_position": 0.25,
                "velocity": 0.05, "collision": 0, "in_bounds": 1, "energy_ok": 1}
    return {"action": action, "delta_position": 0, "velocity": 0,
            "collision": 0, "in_bounds": 1, "energy_ok": 1}


__all__ = [
    "ExecutionGuard", "GuardResult", "GuardStep", "GuardPhase",
    "StepDecision", "CorrectionStrategy", "PIDCorrector",
    "ExecutionPlan",
]

def get_execution_guard():
    return None

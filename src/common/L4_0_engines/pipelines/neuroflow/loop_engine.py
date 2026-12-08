# -*- coding: utf-8 -*-
"""
UnifiedPerceptionLoop 主循环引擎与可观测性 (Mixin)

职责:
  - run_one_cycle    — 对称式三线验证闭环 (10阶段)
  - run / stop       — 批量运行控制
  - Agent 插件调度   — perceive/verify/learn/post_action 阶段分发
  - Pipeline 对齐    — 启动时核心权重版本校验
  - 工具方法         — get_status / get_summary
  - 可观测性         — Prometheus 指标 / 管道健康 / 深度诊断
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import os
import time
from typing import Any, Callable, Dict, List, Optional

from .unified_perception_loop_types import (
    LoopPhase, LoopResult, PerceptionData, CognitiveState,
    ActionPlan, FeedbackData, VerificationReport, InputVerificationReport,
)
from common.L4_0_engines.infra.backup.agent.plugin.registry import PluginContext
from common.L4_0_engines.cognitive.metrics.exporter import MetricsExporter


logger = logging.getLogger("UnifiedPerceptionLoop")


class UnifiedPerceptionLoopEngineMixin(BaseModule):
    """主循环引擎 — 对称式三线验证闭环

    run_one_cycle 执行 10 阶段:
      0. 紧急旁路检查
      1. See — 多模态感知
      2. ✅VerifyIn — 输入侧三线验证
      3. Matrix←See — 已验证特征→认知矩阵
      4. Matrix→State — 读状态向量
      5. Think — 规划层
      6. Speak+Act — 执行层
      7. Hear — 反馈→矩阵
      8. ✅VerifyOut — 输出侧三线验证
      9. Correct — 修正→重试
    """

    # ── 主循环 ──

    def run_one_cycle(self,
                       query: str = "",
                       concept: str = "",
                       frame=None,
                       ) -> LoopResult:
        t0 = time.perf_counter()
        self._tick += 1
        corrections = 0
        last_result: Optional[LoopResult] = None
        input_verification: Optional[InputVerificationReport] = None

        for attempt in range(self._max_corrections + 1):
            if self._emergency_bypass_enabled and self._is_matrix_broken():
                perception = self._phase_see()
                emergency_action = self._emergency_bypass(perception)
                return LoopResult(
                    status="emergency", phase=LoopPhase.ABORT,
                    perception=perception,
                    cognitive=CognitiveState(),
                    action=emergency_action,
                    feedback=FeedbackData(),
                    verification=VerificationReport(passed=False, score=0.0,
                        contradictions=["紧急旁路: 认知矩阵崩溃→感知直接→停止"]),
                    summary="紧急旁路激活")

            perception = self._phase_see(frame=frame)

            perception = self._agent_dispatch_perceive(
                perception, query, concept)

            input_vr, perception = self._phase_verify_input(perception)
            input_verification = input_vr
            if input_vr.retry_recommended:
                if attempt < self._max_corrections:
                    continue
                logger.warning("输入侧验证多次失败: %s", input_vr.reason)

            self._matrix_update_from_sensors(perception)

            cognitive = self._matrix_read_state(perception, query, concept)

            action = self._phase_think(cognitive, query)

            action = self._phase_speak_and_act(action, perception, cognitive)

            feedback = self._phase_hear(perception, action)
            self._matrix_update_from_feedback(feedback, cognitive)

            verification = self._phase_verify_output(
                perception, cognitive, action, feedback)

            if verification.passed:
                verification = self._agent_dispatch_verify(
                    verification, action, cognitive)

                last_result = LoopResult(
                    status="success", phase=LoopPhase.DONE,
                    perception=perception, cognitive=cognitive,
                    action=action, feedback=feedback,
                    verification=verification, corrections=corrections)
                break

            corrections += 1
            if attempt < self._max_corrections:
                self._matrix_apply_correction(verification, cognitive, action)
                last_result = LoopResult(
                    status="retry", phase=LoopPhase.CORRECT,
                    perception=perception, cognitive=cognitive,
                    action=action, feedback=feedback,
                    verification=verification, corrections=corrections)
            else:
                last_result = LoopResult(
                    status="abort", phase=LoopPhase.ABORT,
                    perception=perception, cognitive=cognitive,
                    action=action, feedback=feedback,
                    verification=verification, corrections=corrections,
                    summary="超过最大修正次数(%d)" % self._max_corrections)

        elapsed = (time.perf_counter() - t0) * 1000
        if last_result:
            last_result.elapsed_ms = round(elapsed, 1)
            self._history.append(last_result)
            self._handle_verification_report(
                input_vr=input_verification,
                output_vr=last_result.verification,
                cognitive=last_result.cognitive,
                perception=last_result.perception,
                action=last_result.action,
                feedback=last_result.feedback)

        return last_result or LoopResult(
            status="error", phase=LoopPhase.ABORT,
            summary="循环未产生有效结果")

    def run(self, max_cycles: int = 1,
            query: str = "", concept: str = "",
            sensor_fn: Optional[Callable] = None,
            ) -> List[LoopResult]:
        if not self._pipeline_aligned:
            self._check_pipeline_weights_alignment()
        self._running = True
        results: List[LoopResult] = []

        for _ in range(max_cycles):
            if not self._running:
                break

            kw = {}
            if sensor_fn:
                kw["_sensor_override"] = sensor_fn

            result = self.run_one_cycle(query=query, concept=concept, **kw)
            results.append(result)

            if result.status in ("error", "abort"):
                break

        return results

    def stop(self):
        self._running = False

    # ── Pipeline 权重对齐 ──

    def _check_pipeline_weights_alignment(self):
        try:
            from common.L2_0_tools.modeling.weights.core.store import (
                check_core_weight_alignment)
            import os as _os
            result = check_core_weight_alignment(
                project_root=_os.path.join(
                    _os.path.dirname(__file__), "..", "..", "..", ".."),
                strict=False)
            if not result.is_aligned:
                logger.warning(
                    "核心权重版本不匹配: 权重=%s 当前=%s",
                    result.stored_ver, result.current_ver)
                logger.warning(
                    "  原因: module_integration.yaml 的 version 字段已变更")
                logger.warning(
                    "  建议: 重新训练或运行 migrate_core_weights(%s, %s)",
                    result.stored_ver, result.current_ver)
            else:
                logger.info("核心权重版本匹配: %s", result.current_ver)
        except Exception as e:
            logger.debug("核心权重对齐检查跳过: %s", str(e)[:60])
        self._pipeline_aligned = True

    # ── Agent 插件调度 ──

    def _build_agent_ctx(self, query="", concept="", cognitive=None
                          ) -> "PluginContext":
        energy, entropy, attention = 0.5, 0.5, 0.5
        try:
            if cognitive is not None:
                energy = getattr(cognitive, "energy", 0.5)
                entropy = getattr(cognitive, "entropy", 0.5)
                attention = getattr(cognitive, "attention", 0.5)
        except Exception as e:
            logger.debug("_build_agent_ctx 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return PluginContext(
            tick=self._tick, query=query, concept=concept,
            energy=energy, entropy=entropy, attention=attention,
            kg=getattr(self, "_kg", None))

    def _agent_dispatch_perceive(self, perception, query, concept):
        try:
            ctx = self._build_agent_ctx(query, concept)
            result = self.plugin_manager.dispatch(
                "perceive", "on_perceive", perception, ctx)
            return result if result is not None else perception
        except Exception as e:
            logger.warning("_agent_dispatch_perceive 执行失败: %s", e)
            return perception

    def _agent_dispatch_verify(self, verification, action, cognitive):
        try:
            ctx = self._build_agent_ctx(cognitive=cognitive)
            result = self.plugin_manager.dispatch(
                "verify", "on_verify_output", verification, action, ctx)
            return result if result is not None else verification
        except Exception as e:
            logger.warning("_agent_dispatch_verify 执行失败: %s", e)
            return verification

    def _agent_dispatch_learn(self, output_vr, cognitive, action):
        try:
            ctx = self._build_agent_ctx(cognitive=cognitive)
            self.plugin_manager.dispatch(
                "learn", "on_learn", output_vr, cognitive, action, ctx)
        except Exception as e:
            logger.debug("_agent_dispatch_learn 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

    def _agent_dispatch_post(self, result, cognitive):
        try:
            ctx = self._build_agent_ctx(cognitive=cognitive)
            self.plugin_manager.dispatch(
                "post_action", "on_post_action", result, ctx)
        except Exception as e:
            logger.debug("_agent_dispatch_post 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

    # ── 工具方法 ──

    def get_status(self) -> Dict[str, Any]:
        return {
            "running": self._running,
            "tick": self._tick,
            "history_length": len(self._history),
            "max_corrections": self._max_corrections,
            "last_result": (self._history[-1].status
                             if self._history else "no history"),
        }

    def get_summary(self, last_n: int = 3) -> str:
        if not self._history:
            return "未执行循环。"

        recent = self._history[-last_n:]
        lines = []
        for r in recent:
            lines.append(
                "[%s] see=%dobj think=%s act=%s verify=%.2f corr=%d (%dms)"
                % (r.status,
                   len(r.perception.yolo_detections),
                   r.cognitive.active_concepts[0][:8]
                       if r.cognitive.active_concepts else "?",
                   r.action.motion or r.action.speech[:12],
                   r.verification.score,
                   r.corrections,
                   int(r.elapsed_ms)))
        return "\n".join(lines)

    # ── 可观测性 ──

    @property
    def metrics(self):
        exp = MetricsExporter()
        exp.attach(self)
        return exp

    _pipeline_stats: Dict[str, int] = {}

    @classmethod
    def _tick_stat(cls, key: str):
        cls._pipeline_stats[key] = cls._pipeline_stats.get(key, 0) + 1

    def get_pipeline_status(self) -> Dict[str, Any]:
        stats = dict(self._pipeline_stats)
        stats["yolo_loaded"] = getattr(self.yolo, "_loaded", False)
        stats["yolo_model"] = getattr(self.yolo, "_model_name", "未知")
        stats["cognitive_energy"] = 0
        stats["cognitive_step"] = 0

        try:
            cs = self.cognitive.get_consciousness_state()
            stats["cognitive_energy"] = round(float(cs.get("energy", 0)), 2)
            stats["cognitive_step"] = int(cs.get("current_step", 0))
        except Exception as e:
            logger.debug("get_pipeline_status 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        stats["tick"] = self._tick

        _root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

        weight_files = []
        try:
            for r, _, fs in os.walk(os.path.join(_root, "data", "weights")):
                for f in fs:
                    if f.endswith(('.npy', '.npz', '.pt')):
                        s = os.path.getsize(os.path.join(r, f))
                        weight_files.append({
                            "name": f, "size_kb": round(s / 1024, 1),
                            "dir": os.path.basename(r),
                        })
        except Exception as e:
            logger.debug("get_pipeline_status 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        stats["weight_file_count"] = len(weight_files)
        stats["weight_files"] = sorted(weight_files,
                                        key=lambda x: -x["size_kb"])[:15]

        stats["verification_files"] = 0
        try:
            vdir = os.path.join(_root, "data", "verification")
            if os.path.isdir(vdir):
                stats["verification_files"] = len(os.listdir(vdir))
        except Exception as e:
            logger.debug("get_pipeline_status 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        return stats

    def diagnose_pipeline(self, concept: str = "诊断测试",
                           force_learn: bool = True) -> Dict[str, Any]:
        import time as _time
        report = {"ts": _time.strftime("%H:%M:%S"), "stages": []}
        cycles = []

        for attempt in range(3):
            self._tick += 1
            _start = _time.time()
            t_seg = {}

            _t = _time.time()
            _frame_ok = False
            _frame_err = ""
            try:
                from common.L5_2_services.live.camera.demo.camera import CameraInterface
                _cam = CameraInterface(device_id="0")
                if _cam.open():
                    _frame = _cam.read_frame()
                    _frame_ok = _frame is not None and _frame.size > 0
                    _cam.close()
            except Exception as e:
                _frame_ok = False
                _frame_err = str(e)[:80]
            t_seg["camera"] = {
                "ok": _frame_ok,
                "ms": round((_time.time() - _t) * 1000, 1),
                "error": _frame_err if not _frame_ok else "",
            }

            _t = _time.time()
            try:
                p = self._phase_see()
                t_seg["see"] = {"ok": True, "ms": round((_time.time() - _t) * 1000, 1),
                                "detections": len(p.yolo_detections)}
                for d in p.yolo_detections[:3]:
                    t_seg["see"].setdefault("samples", []).append(
                        "%s@%.0f%%" % (d.get("class", "?"),
                                       d.get("confidence", 0) * 100))
            except Exception as e:
                t_seg["see"] = {"ok": False, "ms": round((_time.time() - _t) * 1000, 1),
                                "error": str(e)[:120]}

            _t = _time.time()
            try:
                ivr, p2 = self._phase_verify_input(p)
                t_seg["verify_in"] = {"ok": True, "ms": round((_time.time() - _t) * 1000, 1),
                                      "retry": ivr.retry_recommended,
                                      "reason": ivr.reason[:60] if ivr.reason else ""}
            except Exception as e:
                t_seg["verify_in"] = {"ok": False, "ms": round((_time.time() - _t) * 1000, 1),
                                      "error": str(e)[:120]}

            _t = _time.time()
            try:
                self._matrix_update_from_sensors(p2)
                t_seg["matrix_update"] = {"ok": True, "ms": round((_time.time() - _t) * 1000, 1)}
            except Exception as e:
                t_seg["matrix_update"] = {"ok": False, "error": str(e)[:80]}

            _t = _time.time()
            try:
                cog = self._matrix_read_state(p2, "诊断测试", concept)
                t_seg["matrix_read"] = {"ok": True, "ms": round((_time.time() - _t) * 1000, 1),
                                        "energy": round(cog.energy, 2),
                                        "attention": round(cog.attention, 2)}
            except Exception as e:
                t_seg["matrix_read"] = {"ok": False, "error": str(e)[:80]}

            _t = _time.time()
            try:
                act = self._phase_think(cog, "诊断测试")
                act2 = self._phase_speak_and_act(act, p2, cog)
                fb = self._phase_hear(p2, act2)
                self._matrix_update_from_feedback(fb, cog)
                ovr = self._phase_verify_output(p2, cog, act2, fb)
                t_seg["think_act_verify"] = {
                    "ok": True, "ms": round((_time.time() - _t) * 1000, 1),
                    "speech": act2.speech[:60],
                    "verify_score": ovr.score,
                    "verify_passed": ovr.passed,
                }
            except Exception as e:
                t_seg["think_act_verify"] = {"ok": False, "error": str(e)[:120]}

            _t = _time.time()
            learn_results = {}
            if force_learn:
                try:
                    if self.kg_learner:
                        getattr(self.kg_learner, '_kg', None)
                        self.kg_learner.fetch_missing_facts(entities=[concept])
                        self.kg_learner.create_snapshot()
                        learn_results["kg_learner"] = "snapshot_created"
                except Exception as e:
                    learn_results["kg_learner"] = "err: %s" % str(e)[:60]

                try:
                    if self.weight_learner:
                        self.weight_learner.collect_sample(
                            score=0.5, stage="diagnose",
                            label=concept[:30])
                        self.weight_learner.update_weights(name="diagnose")
                        learn_results["weight_learner"] = "updated"
                except Exception as e:
                    learn_results["weight_learner"] = "err: %s" % str(e)[:60]

                try:
                    if self.learner:
                        self.learner.on_experience(
                            concept=concept,
                            visual={"diagnose": True},
                            outcome="diagnose",
                            source="diagnose_pipeline")
                        learn_results["learner"] = "recorded"
                except Exception as e:
                    learn_results["learner"] = "err: %s" % str(e)[:60]

                try:
                    self.storage.save_json(
                        "verification", "diagnose_%d" % attempt,
                        {"tick": self._tick, "concept": concept,
                         "stages": {k: v.get("ok", False) for k, v in t_seg.items()}},
                        versioned=True)
                    learn_results["storage"] = "saved"
                except Exception as e:
                    learn_results["storage"] = "err: %s" % str(e)[:60]

            t_seg["learn"] = {"ok": force_learn, "ms": round((_time.time() - _t) * 1000, 1),
                              "results": learn_results}

            cycle_total = round((_time.time() - _start) * 1000, 1)
            all_ok = all(v.get("ok", False) for v in t_seg.values())
            cycles.append({"ok": all_ok, "ms": cycle_total, "stages": t_seg})

            if all_ok or attempt >= 2:
                break

        report["cycles"] = cycles
        report["all_passed"] = all(c["ok"] for c in cycles)
        report["total_ms"] = sum(c["ms"] for c in cycles)
        report["weight_files_after"] = len(
            self.get_pipeline_status().get("weight_files", []))

        return report

    def get_metrics(self) -> str:
        return self.metrics.collect()

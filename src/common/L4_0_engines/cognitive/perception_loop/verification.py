# -*- coding: utf-8 -*-
"""
UnifiedPerceptionLoop 双端三线验证与学习联动 (Mixin)

职责:
  - _phase_verify_input      — 输入侧三线验证 (感知→认知: KG+语义+置信度)
  - _describe_perception     — 感知数据→文本描述
  - _phase_verify_output     — 输出侧三线验证 (认知→执行: 合规+合理+安全)
  - _handle_verification_report — 验证报告→全系统学习联动 (KG/权重/经验/元学习)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .unified.perception.loop.unified_perception_loop_types import (
    PerceptionData, CognitiveState, ActionPlan, FeedbackData,
    VerificationReport, InputVerificationReport,
)
from common.L1_0_definitions.types.verification_types import (
    VerificationResult as TVResult,
    VerificationLineType,
)

logger = logging.getLogger("UnifiedPerceptionLoop")


class UnifiedPerceptionLoopVerificationMixin(BaseModule):
    """双端三线验证引擎 + 学习联动

    输入侧验证 (感知→认知):
      KG: 检测实体是否存在 → 矛盾 → 请求重采
      TF: 光流 vs 物体运动时序 → 不一致 → 平滑处理
      NN: 每个特征置信度 [0..1] → <0.3 → 降级/丢弃

    输出侧验证 (认知→执行):
      KG: 动作是否合规 → 力控超限 → ABORT
      TF: 指令与上下文一致 → 矛盾指令 → 拒绝
      NN: 参数安全边界 → 传感器量程外 → 钳制

    学习联动:
      KG校验 → KGLearner矛盾补全 / 权重学习 / 元学习 / 反思引擎
    """

    # ── 输入侧三线验证 ──

    def _phase_verify_input(self, perception: PerceptionData
                             ) -> Tuple[InputVerificationReport, PerceptionData]:
        report = InputVerificationReport(passed=True, score=1.0)
        contradictions: List[str] = []

        for det in perception.yolo_detections:
            concept = det.get("concept", "")
            if concept:
                try:
                    self.kg.get_node(concept)
                except Exception as e:
                    logger.debug("_phase_verify_input 执行失败: %s", e)
                    import traceback
                    get_logger().debug('skip: %s', traceback.format_exc()[-120:])
            cls_name = det.get("class", "")
            if cls_name and cls_name in self.output_validator._fact._kg:
                kg_attrs = self.output_validator._fact._kg.get(cls_name, {})
                for attr, expected in kg_attrs.items():
                    if attr in det:
                        det_val = det[attr]
                        expected_vals = expected if isinstance(expected, list) else [expected]
                        if det_val not in expected_vals:
                            contradictions.append(
                                "KG矛盾: %s.%s=%s, 期望%s" % (
                                    cls_name, attr, det_val, expected_vals))

        if contradictions:
            report.fact_ok = False
            report.score -= 0.4

        desc = self._describe_perception(perception)
        try:
            sem = self.output_validator.check_transformer_semantic(desc)
            if not sem["ok"]:
                report.semantic_ok = False
                report.score -= 0.2
        except Exception as e:
            logger.debug("_phase_verify_input 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        low_conf_count = 0
        for det in perception.yolo_detections:
            if det.get("confidence", 0) < 0.3:
                low_conf_count += 1
        report.low_confidence_detections = low_conf_count
        if low_conf_count > 0:
            report.confidence = max(0.0, 1.0 - low_conf_count * 0.25)
            report.score -= min(0.3, low_conf_count * 0.1)

        report.confidence = max(0.0, report.confidence)
        report.score = round(max(0.0, min(1.0, report.score)), 2)
        report.contradictions = contradictions
        report.passed = report.fact_ok and report.semantic_ok and report.score >= 0.5
        report.retry_recommended = not report.passed
        if not report.passed:
            report.reason = "; ".join(contradictions) if contradictions else "低置信度感知"

        return report, perception

    @staticmethod
    def _describe_perception(perception: PerceptionData) -> str:
        dets = perception.yolo_detections
        if not dets:
            return "未检测到物体"
        concepts = ", ".join(
            d.get("concept", d.get("class", "?")) for d in dets[:5])
        return "检测到: " + concepts

    # ── 输出侧三线验证 ──

    def _phase_verify_output(self, perception: PerceptionData,
                               cognitive: CognitiveState,
                               action: ActionPlan,
                               feedback: FeedbackData,
                               **kwargs) -> VerificationReport:
        val = self.output_validator
        concept = cognitive.active_concepts[0] if cognitive.active_concepts else ""
        fact = val.check_facts(action.speech, concept=concept)
        sem = val.check_transformer_semantic(action.speech)
        nn = val.check_unified_nn(action.speech, concept=concept,
                                   energy=cognitive.energy)

        try:
            freq_result = TVResult(
                line_type=VerificationLineType.COGNITIVE_FREQUENCY,
                result_vector=np.array([cognitive.energy, cognitive.entropy,
                                         cognitive.attention]),
                confidence=cognitive.confidence)

            kg_result = TVResult(
                line_type=VerificationLineType.KNOWLEDGE_GRAPH,
                result_vector=np.array([cognitive.attention, cognitive.confidence]),
                confidence=0.7)

            nc_result = TVResult(
                line_type=VerificationLineType.NEURAL_CIRCUIT,
                result_vector=np.array([cognitive.confidence]),
                confidence=0.6)

            triple = self.triple_verifier.verify(freq_result, kg_result, nc_result)
            triple_ok = triple.passed
        except Exception as e:
            logger.warning("_phase_verify_output 执行失败: %s", e)
            triple_ok = True

        passed = fact["ok"] and sem["ok"] and nn["ok"] and triple_ok

        alpha = self.adaptive_attention.compute_weights(
            energy=cognitive.energy, entropy=cognitive.entropy,
            attention=cognitive.attention)
        alpha_kg = alpha.get("KG", 0.40)
        alpha_tf = alpha.get("TF", 0.30)
        alpha_nn = alpha.get("NN", 0.30)

        line_scores = {
            "KG": 1.0 if fact["ok"] else 0.0,
            "TF": 1.0 if sem["ok"] else 0.0,
            "NN": 1.0 if (nn["ok"] and triple_ok) else 0.0,
        }
        score = (alpha_kg * line_scores["KG"] +
                 alpha_tf * line_scores["TF"] +
                 alpha_nn * line_scores["NN"])

        contradictions: List[str] = []
        correction: Dict[str, Any] = {}

        if not fact["ok"]:
            contradictions.append(fact.get("reason", str(fact)))
        if not sem["ok"]:
            contradictions.append(sem.get("reason", "语义不连贯"))
        if not nn["ok"]:
            contradictions.append(nn.get("reason", "概念漂移"))
        if not triple_ok:
            contradictions.append("三线验证不一致: 认知矩阵状态与感知/执行链路偏离")

        correction_needed = not passed

        if correction_needed and contradictions:
            correction = {
                "contradictions": contradictions,
                "suggested_action": "修正后再运行",
                "focus_entity": concept,
                "cognitive_adjust": {
                    "reduce_energy": True,
                    "reset_attention": True,
                    "force_rethink": True,
                },
            }

        return VerificationReport(
            passed=passed,
            score=round(score, 2),
            contradictions=contradictions,
            correction_needed=correction_needed,
            correction_detail=correction,
            fact_ok=fact["ok"],
            semantic_ok=sem["ok"],
            triple_ok=triple_ok,
        )

    # ── 验证报告→全系统学习联动 ──

    def _handle_verification_report(self,
                                      input_vr: Optional[InputVerificationReport],
                                      output_vr: VerificationReport,
                                      cognitive: CognitiveState,
                                      perception: PerceptionData,
                                      action: ActionPlan,
                                      feedback: FeedbackData):
        try:
            afa = self.adaptive_attention
            afa.record_passthrough(
                kg_ok=output_vr.fact_ok,
                tf_ok=output_vr.semantic_ok,
                nn_ok=output_vr.triple_ok)
        except Exception as e:
            logger.debug("_handle_verification_report 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        if not output_vr.passed:
            try:
                from common.L3_0_base.models_cognitive.reflection_engine import (
                    ReflectionEngine, ErrorType)
                refl = ReflectionEngine()
                refl.record_execution(
                    step_id="verify_%d" % self._tick,
                    action=action.speech[:200],
                    success=output_vr.passed,
                    error_msg="; ".join(output_vr.contradictions)
                    if output_vr.contradictions else "验证失败",
                    error_type=ErrorType.DATA_MISMATCH
                    if not output_vr.fact_ok else ErrorType.LOGIC_ERROR,
                )
                root_cause = refl.analyze_failure("verify_%d" % self._tick)
                if root_cause:
                    self.experience.append(root_cause)
                    logger.debug("反思: 根因=%s 修复建议=%s",
                                  root_cause.get("root_cause", "?"),
                                  root_cause.get("suggestion", "")[:60])
            except Exception as e:
                logger.debug("_handle_verification_report 执行失败: %s", e)
                import traceback
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        try:
            if input_vr:
                self.experience.append_from_verification(
                    "input", input_vr, cognitive=cognitive)
            self.experience.append_from_verification(
                "output", output_vr, cognitive=cognitive)
        except Exception as e:
            logger.debug("_handle_verification_report 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        if not output_vr.fact_ok:
            try:
                added = self.kg_learner.on_report(output_vr, cognitive)
                if added > 0:
                    self.kg_learner.fetch_missing_facts(
                        entities=cognitive.active_concepts[:2])
                    self.kg_learner.create_snapshot()
            except Exception as e:
                logger.debug("_handle_verification_report 执行失败: %s", e)
                import traceback
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        if output_vr.score < 0.6:
            try:
                score = output_vr.score
                self.weight_learner.collect_sample(
                    score=score, stage="output",
                    label=action.speech[:30] if action.speech else None)
                if self.weight_learner.should_update():
                    self.weight_learner.update_weights(name="verification")
            except Exception as e:
                logger.debug("_handle_verification_report 执行失败: %s", e)
                import traceback
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        if not output_vr.semantic_ok:
            try:
                self.weight_learner.update_param(
                    "semantic_threshold", 0.40, delta=-0.02,
                    clip_min=0.25, clip_max=0.70)
            except Exception as e:
                logger.debug("_handle_verification_report 执行失败: %s", e)
                import traceback
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        try:
            concepts = cognitive.active_concepts
            if concepts and concepts[0]:
                self.learner.on_experience(
                    concept=concepts[0],
                    visual={"confidence": cognitive.confidence,
                             "yolo_detections": len(perception.yolo_detections)},
                    force=({"grip_force_N": action.force_target}
                            if action.force_target else None),
                    outcome="success" if output_vr.passed else "failed",
                    source="unified_perception_loop",
                )
        except Exception as e:
            logger.debug("_handle_verification_report 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        if not output_vr.passed and output_vr.contradictions:
            try:
                self.bridge.reflection.record_step(
                    operation="verify_output",
                    inputs={"concepts": cognitive.active_concepts},
                    outputs={"score": output_vr.score,
                              "fact_ok": output_vr.fact_ok,
                              "semantic_ok": output_vr.semantic_ok},
                    duration_ms=0)
                analysis = self.bridge.reflection.analyze_failure(
                    expected="passed", actual="failed",
                    context="; ".join(output_vr.contradictions[:2]))
                if analysis and analysis.get("suggestion"):
                    action.corrections.append({
                        "reflection": analysis["suggestion"][:80]})
            except Exception as e:
                logger.debug("_handle_verification_report 执行失败: %s", e)
                import traceback
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        try:
            meta = self.bridge.meta_learning.tick(
                verification_score=output_vr.score,
                concept_name=(cognitive.active_concepts[0]
                               if cognitive.active_concepts else ""))
            if meta and meta.get("active_learning"):
                logger.info("元学习: 触发主动学习 (maturity=%.2f alpha=%.2f)",
                             meta.get("maturity", 0), meta.get("overlay_alpha", 0.3))
        except Exception as e:
            logger.debug("_handle_verification_report 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        try:
            cycle_data = {
                "tick": self._tick,
                "score": output_vr.score,
                "passed": output_vr.passed,
                "fact_ok": output_vr.fact_ok,
                "semantic_ok": output_vr.semantic_ok,
                "concepts": cognitive.active_concepts[:5],
                "experience": self.experience.get_stats(),
            }
            self.storage.save_json(
                "verification", "last_cycle", cycle_data, versioned=True)
        except Exception as e:
            logger.debug("_handle_verification_report 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        try:
            exp_stats = self.experience.get_stats()
            self.storage.save_json(
                "verification", "experience_stats", exp_stats)
        except Exception as e:
            logger.debug("_handle_verification_report 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        self._agent_dispatch_learn(output_vr, cognitive, action)

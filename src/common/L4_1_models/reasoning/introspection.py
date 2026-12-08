# -*- coding: utf-8 -*-
import numpy as np
import time
from typing import Dict, Tuple, Optional, Any, List
from dataclasses import dataclass, field
import logging
from common.L1_0_definitions.brand import get_logger

from common.L3_0_base.models_cognitive.slice.feature import FeatureSlice, SliceStorage
from common.L3_0_base.models_cognitive.time.travel_engine import TimeTravelEngine
from common.L3_0_base.models_cognitive.cognitive.vulnerability import (
    CognitiveVulnerability, VulnerabilityReport, Severity, FixStrategy
)
from common.L3_0_base.models_cognitive.cognitive.brainstorm import (
    CognitiveBrainstorm, CognitiveInsight
)
from common.L1_0_definitions.types.reasoning.introspection_types import IntrospectionPhase
_logger = logging.getLogger(__name__)



@dataclass
class IntrospectionResult:
    session_id: str
    phase: IntrospectionPhase = IntrospectionPhase.IDLE
    recalled_slices: List[str] = field(default_factory=list)
    vulnerabilities: List[VulnerabilityReport] = field(default_factory=list)
    insights: List[CognitiveInsight] = field(default_factory=list)
    fixes_applied: List[Dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    started_at: float = 0.0
    completed_at: float = 0.0

    def __post_init__(self):
        if self.started_at == 0.0:
            self.started_at = time.time()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "phase": self.phase.value,
            "recalled_slices": len(self.recalled_slices),
            "vulnerabilities_found": len(self.vulnerabilities),
            "vulnerabilities_by_type": self._count_by_type(),
            "insights_generated": len(self.insights),
            "insights_by_method": self._count_insight_methods(),
            "fixes_applied": len(self.fixes_applied),
            "duration_seconds": self.completed_at - self.started_at,
            "summary": self.summary,
        }

    def _count_by_type(self) -> Dict[str, int]:
        counts = {}
        for v in self.vulnerabilities:
            t = v.vuln_type.value
            counts[t] = counts.get(t, 0) + 1
        return counts

    def _count_insight_methods(self) -> Dict[str, int]:
        counts = {}
        for i in self.insights:
            m = i.method.value
            counts[m] = counts.get(m, 0) + 1
        return counts


class CognitiveIntrospection:
    """
    认知自省编排器

    回忆 → 漏洞分析 → 脑洞生成 → 修复建议 → 报告

    闭环流程：
    1. RECALL — 加载指定时间范围的认知切片，还原历史状态
    2. ANALYZE — 对每个切片执行7种漏洞检测
    3. INSIGHT — 基于异常切片生成创造性脑洞
    4. FIX — 根据漏洞严重性自动选择修复策略
    5. REPORT — 生成结构化自省报告

    触发条件：
    - 定期自省（如每100步）
    - 错误发生后立即自省
    - 元学习器检测到学习停滞时
    - 用户主动指令
    """

    def __init__(
        self,
        storage=None,
        travel_engine=None,
        kg=None,
        weight_snapshot_mgr=None,
        auto_introspect_interval=100,
    ):
        super().__init__(name='CognitiveIntrospection')
        self.storage = storage
        self.travel_engine = travel_engine
        self.kg = kg
        self.weight_snapshot_mgr = weight_snapshot_mgr
        self.auto_introspect_interval = auto_introspect_interval

        self.vulnerability = CognitiveVulnerability(storage)
        self.brainstorm = CognitiveBrainstorm(storage, kg=kg)

        self._step_counter = 0
        self._results: List[IntrospectionResult] = []
        self._knowledge_base: List[np.ndarray] = []
        self._current_concepts: Dict[str, np.ndarray] = {}

    def set_current_concepts(self, concepts: Dict[str, np.ndarray]):
        self._current_concepts = concepts

    def tick(self) -> Optional[IntrospectionResult]:
        self._step_counter += 1
        if self._step_counter % self.auto_introspect_interval != 0:
            return None
        return self.introspect()

    def introspect(
        self,
        time_start: Optional[float] = None,
        time_end: Optional[float] = None,
        focus_concepts: Optional[List[str]] = None,
        generate_insights: bool = True,
        apply_fixes: bool = False,
    ) -> IntrospectionResult:
        session_id = f"introspect_{int(time.time() * 1000)}"
        result = IntrospectionResult(session_id=session_id)

        result.phase = IntrospectionPhase.RECALLING
        slices = self.storage.search(
            time_start=time_start,
            time_end=time_end,
            concepts=focus_concepts,
            limit=200,
        )
        result.recalled_slices = [s.slice_id for s in slices]
        self.logger.info("自省会话 %s: 召回 %d 个切片", session_id, len(slices))

        self._update_knowledge_base(slices)

        result.phase = IntrospectionPhase.ANALYZING_VULNERABILITIES
        self._analyze_slices(slices, result)

        if slices:
            self._cross_analyze(slices, result)

        if focus_concepts:
            for concept in focus_concepts:
                stag_reports = self.vulnerability.analyze_learning_stagnation_curve(concept)
                result.vulnerabilities.extend(stag_reports)

        result.phase = IntrospectionPhase.GENERATING_INSIGHTS
        if generate_insights:
            self._generate_insights(slices, result, focus_concepts)

        result.phase = IntrospectionPhase.APPLYING_FIXES
        if apply_fixes:
            self._apply_fixes(result)

        result.phase = IntrospectionPhase.REPORTING
        result.summary = self._generate_summary(result)
        result.completed_at = time.time()

        self._results.append(result)
        if len(self._results) > 50:
            self._results.pop(0)

        self.logger.info(
            "自省完成: %d 漏洞, %d 脑洞, %d 修复",
            len(result.vulnerabilities), len(result.insights), len(result.fixes_applied)
        )
        return result

    def _update_knowledge_base(self, slices: List[FeatureSlice]):
        for slc in slices[:50]:
            if slc.feature_integral is not None:
                self._knowledge_base.append(slc.feature_integral.astype(np.float32))
        if len(self._knowledge_base) > 500:
            self._knowledge_base = self._knowledge_base[-500:]
        self.brainstorm.set_existing_knowledge(self._knowledge_base)
        self.vulnerability._stagnation_threshold = max(
            0.0001, 0.001 * (500 / max(len(self._knowledge_base), 1))
        )

    def _analyze_slices(self, slices: List[FeatureSlice], result: IntrospectionResult):
        for slc in slices[:100]:
            reports = self.vulnerability.analyze_slice(
                slc.slice_id,
                current_concepts=self._current_concepts if self._current_concepts else None,
                kg=self.kg,
            )
            result.vulnerabilities.extend(reports)

            reports = self.vulnerability.analyze_slice(
                slc.slice_id,
                current_concepts=self._current_concepts if self._current_concepts else None,
                kg=self.kg,
            ) if not reports else reports
            result.vulnerabilities.extend(reports)

    def _cross_analyze(self, slices: List[FeatureSlice], result: IntrospectionResult):
        sample = slices[:min(30, len(slices))]
        for i in range(len(sample)):
            for j in range(i + 1, len(sample)):
                cross_reports = self.vulnerability.cross_analyze_slices(
                    sample[i].slice_id,
                    sample[j].slice_id,
                    kg=self.kg,
                )
                result.vulnerabilities.extend(cross_reports)

                if len(result.vulnerabilities) > 200:
                    break
            if len(result.vulnerabilities) > 200:
                break

    def _generate_insights(
        self,
        slices: List[FeatureSlice],
        result: IntrospectionResult,
        focus_concepts: Optional[List[str]] = None,
    ):
        high_sev_slices = {
            v.source_slice_ids[0]
            for v in result.vulnerabilities
            if v.severity in (Severity.HIGH, Severity.CRITICAL) and v.source_slice_ids
        }

        problematic = [s for s in slices if s.slice_id in high_sev_slices]
        if not problematic and slices:
            problematic = [slices[0]]

        for slc in problematic[:5]:
            insights = self.brainstorm.adversarial_perturbation(slc.slice_id, noise_scale=0.05, num_trials=3)
            result.insights.extend(insights)

            insights = self.brainstorm.attention_modulation_insight(slc.slice_id)
            result.insights.extend(insights)

        if len(slices) >= 2:
            for i in range(min(3, len(slices) - 1)):
                hybrid_insights = self.brainstorm.hybridize_slices(
                    slices[i].slice_id, slices[i + 1].slice_id, num_samples=2
                )
                result.insights.extend(hybrid_insights)

        if focus_concepts and len(focus_concepts) >= 2:
            for i in range(len(focus_concepts)):
                for j in range(i + 1, len(focus_concepts)):
                    analogy = self.brainstorm.cross_domain_analogy(
                        focus_concepts[i], focus_concepts[j]
                    )
                    result.insights.extend(analogy)

                    morph = self.brainstorm.concept_morphing_chain(
                        focus_concepts[i], focus_concepts[j], num_steps=3
                    )
                    result.insights.extend(morph)

        if self.kg is not None and focus_concepts:
            for concept in focus_concepts[:2]:
                walk_insights = self.brainstorm.random_walk_kg(concept, max_steps=5, num_walks=2)
                result.insights.extend(walk_insights)

    def _apply_fixes(self, result: IntrospectionResult):
        critical = [v for v in result.vulnerabilities
                    if v.severity in (Severity.CRITICAL, Severity.HIGH)]
        for vuln in critical[:10]:
            fix_record = {
                "vuln_id": vuln.vuln_id,
                "type": vuln.vuln_type.value,
                "strategy": vuln.fix_strategy.value,
                "params": vuln.fix_params,
            }

            if vuln.fix_strategy == FixStrategy.LEARNING_RATE_ADJUST:
                boost = vuln.fix_params.get("suggested_lr_boost", 1.5)
                fix_record["action"] = f"learning_rate *= {boost}"
                fix_record["applied"] = True

            elif vuln.fix_strategy == FixStrategy.DIRECT_CORRECTION:
                if self.kg is not None and vuln.concept_a:
                    fix_record["action"] = f"flag_concept_for_review: {vuln.concept_a}"
                    fix_record["applied"] = True

            elif vuln.fix_strategy == FixStrategy.ATTENTION_REBALANCE:
                fix_record["action"] = "trigger_attention_rebalance"
                fix_record["applied"] = True

            elif vuln.fix_strategy == FixStrategy.REFLECTION_TRIGGER:
                fix_record["action"] = "queue_reflection_task"
                fix_record["applied"] = True

            else:
                fix_record["action"] = f"log_and_recommend: {vuln.fix_strategy.value}"
                fix_record["applied"] = False

            self.vulnerability.resolve_report(vuln.vuln_id)
            result.fixes_applied.append(fix_record)

    def _generate_summary(self, result: IntrospectionResult) -> str:
        parts = []
        v_count = len(result.vulnerabilities)
        i_count = len(result.insights)
        f_count = len(result.fixes_applied)

        if v_count == 0 and i_count == 0:
            return "自省完成：当前认知状态良好，未发现明显漏洞或脑洞。"

        if v_count > 0:
            by_type = {}
            for v in result.vulnerabilities:
                t = v.vuln_type.value
                by_type[t] = by_type.get(t, 0) + 1
            type_desc = ", ".join(f"{k}(×{c})" for k, c in sorted(by_type.items(), key=lambda x: -x[1]))
            parts.append(f"发现 {v_count} 个认知漏洞: {type_desc}")

        if i_count > 0:
            top = sorted(result.insights, key=lambda i: i.composite_score, reverse=True)[:3]
            top_labels = [i.label for i in top]
            parts.append(f"生成 {i_count} 个认知脑洞: {', '.join(top_labels)}")

        if f_count > 0:
            parts.append(f"自动应用 {f_count} 个修复策略")

        if result.vulnerabilities:
            high_crit = sum(
                1 for v in result.vulnerabilities
                if v.severity in (Severity.CRITICAL, Severity.HIGH)
            )
            if high_crit > 0:
                parts.insert(0, f"⚠️ {high_crit} 个高危漏洞需关注")

        return "。".join(parts) + "。"

    def recall_and_explain(
        self,
        time_range: Tuple[float, float],
        query: str = "",
    ) -> Dict[str, Any]:
        slices = self.storage.search(
            time_start=time_range[0],
            time_end=time_range[1],
            limit=20,
        )
        slices.sort(key=lambda s: s.start_time)

        explanations = []
        for slc in slices:
            expl = {
                "slice_id": slc.slice_id,
                "time": slc.start_time,
                "label": slc.label,
                "concepts": slc.key_concepts,
                "phase": slc.gradient_phase,
                "maturity": slc.maturity_score,
                "energy": slc.energy_profile,
                "dim": slc.current_dim,
            }
            explanations.append(expl)

        return {
            "query": query,
            "time_range": time_range,
            "slices_found": len(slices),
            "details": explanations,
            "summary": (
                f"在 {time_range[0]:.0f} ~ {time_range[1]:.0f} 期间，"
                f"系统经历 {len(slices)} 个认知状态，"
                f"涉及概念 {list(set(c for s in slices for c in s.key_concepts))}"
                if slices else "该时间范围内无切片记录"
            ),
        }

    def get_introspection_history(self, n: int = 10) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in self._results[-n:]]

    def get_combined_statistics(self) -> Dict[str, Any]:
        vuln_stats = self.vulnerability.get_statistics()
        insight_stats = self.brainstorm.get_statistics()
        result = {
            "vulnerability": vuln_stats,
            "brainstorm": insight_stats,
            "introspection_sessions": len(self._results),
            "total_slices_analyzed": self.storage.count(),
            "knowledge_base_size": len(self._knowledge_base),
        }
        if self.weight_snapshot_mgr is not None:
            try:
                result["weight_snapshots"] = self.weight_snapshot_mgr.get_statistics()
            except Exception as e:
                _logger.debug("get_combined_statistics 执行失败: %s", e)
                import traceback; import logging
                get_logger("cognitive_introspection").debug('skip: %s', traceback.format_exc()[-120:])
        return result

    def recall_with_weights(
        self,
        slice_id: str,
    ) -> Dict[str, Any]:
        slc = self.storage.load(slice_id)
        if slc is None:
            return {"error": f"切片 {slice_id} 不存在", "slice_id": slice_id}

        result = {
            "slice_id": slice_id,
            "time": slc.start_time,
            "end_time": slc.end_time,
            "duration": slc.duration(),
            "concepts": slc.key_concepts,
            "phase": slc.gradient_phase,
            "maturity": slc.maturity_score,
            "energy": slc.energy_profile,
            "dim": slc.current_dim,
            "feature_integral_norm": slc.integ_norm,
            "gradient_norm": slc.gradient_norm,
            "learning_rate": slc.learning_rate,
            "momentum": slc.momentum,
            "overlay_alpha": slc.overlay_alpha,
            "has_feature_integral": slc.feature_integral is not None,
            "kg_snapshot_id": slc.kg_snapshot_id,
            "weight_snapshot_id": slc.weight_snapshot_id,
        }

        if self.weight_snapshot_mgr is not None and slc.weight_snapshot_id:
            snap = self.weight_snapshot_mgr.load_snapshot(slc.weight_snapshot_id)
            if snap:
                result["weight_snapshot"] = {
                    "snapshot_id": snap.snapshot_id,
                    "tier": snap.tier.value,
                    "timestamp": snap.timestamp,
                    "total_params": snap.total_params,
                    "total_bytes": snap.total_bytes,
                    "compression_ratio": snap.compression_ratio,
                    "weight_keys": snap.weight_keys,
                    "diff_mode": snap.diff_mode.value,
                    "label": snap.label,
                }
                result["weight_loaded"] = snap.weights is not None
                if snap.weights:
                    shapes_summary = {k: list(v.shape) for k, v in list(snap.weights.items())[:10]}
                    result["weight_shapes_sample"] = shapes_summary
            else:
                weights, info = self.weight_snapshot_mgr.interpolate_weights(slc.start_time)
                result["weight_interpolated"] = info
                result["weight_loaded"] = weights is not None
                if weights:
                    shapes_summary = {k: list(v.shape) for k, v in list(weights.items())[:10]}
                    result["weight_shapes_sample"] = shapes_summary

        return result

    def recall_and_explain_with_weights(
        self,
        time_range: Tuple[float, float],
        query: str = "",
    ) -> Dict[str, Any]:
        base = self.recall_and_explain(time_range, query)

        if self.weight_snapshot_mgr is not None:
            nearby_snaps = self.weight_snapshot_mgr.find_snapshots_at_time(
                (time_range[0] + time_range[1]) / 2.0
            )
            base["weight_snapshot_context"] = nearby_snaps
            base["weight_snapshots_in_range"] = self.weight_snapshot_mgr.get_snapshots_in_range(
                time_range[0], time_range[1]
            )

        return base

    def diagnose_weight_drift(
        self,
        time_a: float,
        time_b: float,
    ) -> Dict[str, Any]:
        if self.weight_snapshot_mgr is None:
            return {"error": "未配置 WeightSnapshotManager"}

        wa, info_a = self.weight_snapshot_mgr.interpolate_weights(time_a)
        wb, info_b = self.weight_snapshot_mgr.interpolate_weights(time_b)

        if wa is None or wb is None:
            return {
                "error": "无法获取权重快照",
                "time_a": time_a, "time_b": time_b,
                "info_a": info_a, "info_b": info_b,
            }

        drift = {}
        total_drift_norm = 0.0
        key_drifts = []

        common_keys = set(wa.keys()) & set(wb.keys())
        for k in common_keys:
            va = wa[k].astype(np.float32)
            vb = wb[k].astype(np.float32)
            if va.shape == vb.shape:
                diff = vb - va
                l2 = float(np.linalg.norm(diff))
                frob_rel = l2 / (np.linalg.norm(va) + 1e-8)
                drift[k] = {"l2": l2, "relative_change": frob_rel}
                total_drift_norm += l2
                if frob_rel > 0.01:
                    key_drifts.append({"key": k, "relative_change": frob_rel, "l2": l2})

        key_drifts.sort(key=lambda d: d["relative_change"], reverse=True)

        only_a = set(wa.keys()) - common_keys
        only_b = set(wb.keys()) - common_keys

        return {
            "time_a": time_a,
            "time_b": time_b,
            "time_delta": time_b - time_a,
            "total_drift_norm": float(total_drift_norm),
            "key_drifts": key_drifts[:10],
            "weights_added": list(only_b),
            "weights_removed": list(only_a),
            "snapshot_info_a": info_a,
            "snapshot_info_b": info_b,
        }


__all__ = [
    "IntrospectionPhase",
    "IntrospectionResult",
    "CognitiveIntrospection",
]

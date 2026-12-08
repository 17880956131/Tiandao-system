# -*- coding: utf-8 -*-
import numpy as np
import time
from typing import Dict, Tuple, Optional, Any, List, Set
from dataclasses import dataclass, field
import logging

from common.L3_0_base import BaseModule

from .feature import FeatureSlice, SliceStorage, SliceType


@dataclass
class CompositeAnalysis:
    composite_id: str
    source_ids: List[str] = field(default_factory=list)
    cumulative_integral: Optional[np.ndarray] = None
    cumulative_norm: float = 0.0
    unified_concepts: List[str] = field(default_factory=list)
    common_dimensions: List[int] = field(default_factory=list)
    unique_dimensions: Dict[str, List[int]] = field(default_factory=dict)
    growth_curve: List[float] = field(default_factory=list)
    growth_phases: List[str] = field(default_factory=list)
    bottleneck_points: List[int] = field(default_factory=list)
    similarity_matrix: Optional[np.ndarray] = None
    temporal_evolution: List[Dict[str, Any]] = field(default_factory=list)
    analogy_pairs: List[Dict[str, Any]] = field(default_factory=list)
    causal_chain: List[Dict[str, Any]] = field(default_factory=list)


class SliceComposer(BaseModule):
    """
    切片串联与复合认知构建

    功能：
    1. 串联切片构建累积积分
    2. 诊断学习瓶颈（积分曲线平台期）
    3. 跨场景类比（找出共同特征维度）
    4. 因果链分析（错误发生前的认知演变）
    5. 生成复合切片用于推理和创意生成
    6. 切片相似度矩阵
    """

    def __init__(self, storage: SliceStorage):
        super().__init__(name='SliceComposer')
        self.storage = storage

    def concatenate(
        self,
        slice_ids: List[str],
        sort_by_time: bool = True,
    ) -> Tuple[Optional[FeatureSlice], CompositeAnalysis]:
        if not slice_ids:
            return None, CompositeAnalysis(composite_id="empty")

        slices = []
        for sid in slice_ids:
            slc = self.storage.load(sid)
            if slc is not None:
                slices.append(slc)

        if not slices:
            return None, CompositeAnalysis(composite_id="empty")

        if sort_by_time:
            slices.sort(key=lambda s: s.start_time)

        composite_id = f"composite_{int(time.time())}_{'_'.join(sid[:8] for sid in slice_ids[:3])}"

        integrals = []
        integrals_weighted = []
        for slc in slices:
            if slc.feature_integral is not None:
                integrals.append(slc.feature_integral)
            if slc.feature_integral_weighted is not None:
                integrals_weighted.append(slc.feature_integral_weighted)

        cumulative_integral = None
        cumulative_norm = 0.0
        if integrals:
            dim = max(arr.shape[0] for arr in integrals)
            cumulative_integral = np.zeros(dim, dtype=np.float32)
            for arr in integrals:
                n = min(arr.shape[0], dim)
                cumulative_integral[:n] += arr[:n]
            cumulative_norm = float(np.linalg.norm(cumulative_integral))

        cumulative_weighted = None
        if integrals_weighted:
            dim = max(arr.shape[0] for arr in integrals_weighted)
            cumulative_weighted = np.zeros(dim, dtype=np.float32)
            for arr in integrals_weighted:
                n = min(arr.shape[0], dim)
                cumulative_weighted[:n] += arr[:n]

        all_concepts: Set[str] = set()
        for slc in slices:
            all_concepts.update(slc.key_concepts)

        composite = FeatureSlice(
            slice_id=composite_id,
            slice_type=SliceType.COMPOSITE,
            start_time=slices[0].start_time,
            end_time=slices[-1].end_time,
            ts_start_jdn=slices[0].ts_start_jdn,
            ts_end_jdn=slices[-1].ts_end_jdn,
            feature_integral=cumulative_integral,
            feature_integral_weighted=cumulative_weighted,
            integ_norm=cumulative_norm,
            energy_profile=float(
                np.mean([s.energy_profile for s in slices])
            ),
            key_concepts=list(all_concepts),
            maturity_score=float(
                np.mean([s.maturity_score for s in slices])
            ),
            gradient_phase=slices[-1].gradient_phase if slices else "unknown",
            composition_source_ids=slice_ids,
            label=f"复合认知 ({len(slices)}切片)",
        )
        self.storage.save(composite)

        analysis = self._analyze_composition(slices, composite_id)

        return composite, analysis

    def _analyze_composition(
        self, slices: List[FeatureSlice], composite_id: str
    ) -> CompositeAnalysis:
        analysis = CompositeAnalysis(
            composite_id=composite_id,
            source_ids=[s.slice_id for s in slices],
        )

        analysis.growth_curve = [s.integ_norm for s in slices]
        analysis.growth_phases = [s.gradient_phase for s in slices]

        analysis.bottleneck_points = self._detect_bottlenecks(slices)

        analysis.common_dimensions = self._find_common_dimensions(slices)
        analysis.unique_dimensions = self._find_unique_dimensions(slices)

        analysis.similarity_matrix = self._compute_similarity_matrix(slices)

        analysis.analogy_pairs = self._find_analogy_pairs(slices)
        analysis.causal_chain = self._build_causal_chain(slices)
        analysis.temporal_evolution = [
            {
                "slice_id": s.slice_id,
                "time": s.start_time,
                "integ_norm": s.integ_norm,
                "maturity": s.maturity_score,
                "phase": s.gradient_phase,
                "dim": s.current_dim,
                "concepts": s.key_concepts,
            }
            for s in slices
        ]

        return analysis

    def _detect_bottlenecks(self, slices: List[FeatureSlice]) -> List[int]:
        if len(slices) < 3:
            return []

        bottlenecks = []
        norms = [s.integ_norm for s in slices]

        for i in range(1, len(slices) - 1):
            prev_growth = norms[i] - norms[i - 1] if norms[i - 1] > 0 else 0
            next_growth = norms[i + 1] - norms[i] if norms[i] > 0 else 0

            if prev_growth < 0.001 and next_growth < 0.001:
                bottlenecks.append(i)
            elif prev_growth > 0 and next_growth > 0 and next_growth < prev_growth * 0.3:
                bottlenecks.append(i)

        return bottlenecks

    def _find_common_dimensions(self, slices: List[FeatureSlice]) -> List[int]:
        if len(slices) < 2:
            return []

        integrals = [
            s.feature_integral for s in slices if s.feature_integral is not None
        ]
        if len(integrals) < 2:
            return []

        min_dim = min(arr.shape[0] for arr in integrals)
        variance_per_dim = np.zeros(min_dim, dtype=np.float32)

        for d in range(min_dim):
            vals = [arr[d] for arr in integrals]
            variance_per_dim[d] = float(np.var(vals))

        median_var = float(np.median(variance_per_dim) + 1e-8)
        high_importance = np.where(variance_per_dim > median_var * 2)[0]
        return high_importance.tolist()

    def _find_unique_dimensions(
        self, slices: List[FeatureSlice]
    ) -> Dict[str, List[int]]:
        result = {}
        if len(slices) < 2:
            return result

        all_integrals = [
            (s.slice_id, s.feature_integral)
            for s in slices if s.feature_integral is not None
        ]

        for sid, integ in all_integrals:
            others = [arr for oid, arr in all_integrals if oid != sid]
            if not others:
                continue

            min_dim = min(arr.shape[0] for arr in others + [integ])
            uniqueness = np.zeros(min_dim, dtype=np.float32)

            for d in range(min_dim):
                other_vals = np.array([arr[d] for arr in others])
                own_val = float(integ[d])
                uniqueness[d] = abs(own_val - float(np.mean(other_vals)))

            threshold = float(np.mean(uniqueness) + np.std(uniqueness) * 1.5)
            unique_dims = np.where(uniqueness > threshold)[0].tolist()
            if unique_dims:
                result[sid] = unique_dims

        return result

    def _compute_similarity_matrix(
        self, slices: List[FeatureSlice]
    ) -> Optional[np.ndarray]:
        integrals = [
            s.feature_integral for s in slices if s.feature_integral is not None
        ]
        if len(integrals) < 2:
            return None

        n = len(integrals)
        min_dim = min(arr.shape[0] for arr in integrals)
        matrix = np.zeros((n, n), dtype=np.float32)

        for i in range(n):
            for j in range(i, n):
                a = integrals[i][:min_dim]
                b = integrals[j][:min_dim]
                sim = float(np.dot(a, b) / (
                    np.linalg.norm(a) * np.linalg.norm(b) + 1e-8
                ))
                matrix[i, j] = sim
                matrix[j, i] = sim

        return matrix

    def _find_analogy_pairs(
        self, slices: List[FeatureSlice]
    ) -> List[Dict[str, Any]]:
        if len(slices) < 2:
            return []

        pairs = []
        for i in range(len(slices)):
            for j in range(i + 1, len(slices)):
                a = slices[i]
                b = slices[j]
                if a.feature_integral is None or b.feature_integral is None:
                    continue

                min_dim = min(
                    a.feature_integral.shape[0],
                    b.feature_integral.shape[0],
                )
                sim = float(np.dot(
                    a.feature_integral[:min_dim],
                    b.feature_integral[:min_dim],
                ) / (
                    np.linalg.norm(a.feature_integral[:min_dim])
                    * np.linalg.norm(b.feature_integral[:min_dim]) + 1e-8
                ))

                if sim > 0.5:
                    shared_concepts = set(a.key_concepts) & set(b.key_concepts)
                    pairs.append({
                        "slice_a": a.slice_id,
                        "slice_b": b.slice_id,
                        "concepts_a": a.key_concepts,
                        "concepts_b": b.key_concepts,
                        "similarity": float(sim),
                        "shared_concepts": list(shared_concepts),
                        "time_separation": b.start_time - a.end_time,
                    })

        pairs.sort(key=lambda p: p["similarity"], reverse=True)
        return pairs[:20]

    def _build_causal_chain(
        self, slices: List[FeatureSlice]
    ) -> List[Dict[str, Any]]:
        chain = []
        for i in range(1, len(slices)):
            prev = slices[i - 1]
            curr = slices[i]

            phase_change = prev.gradient_phase != curr.gradient_phase
            energy_delta = curr.energy_profile - prev.energy_profile
            maturity_delta = curr.maturity_score - prev.maturity_score

            chain.append({
                "from_slice": prev.slice_id,
                "to_slice": curr.slice_id,
                "time_delta": curr.start_time - prev.end_time,
                "phase_change": f"{prev.gradient_phase} → {curr.gradient_phase}",
                "energy_delta": float(energy_delta),
                "maturity_delta": float(maturity_delta),
                "significant": (
                    abs(energy_delta) > 0.2 or abs(maturity_delta) > 0.1 or phase_change
                ),
            })

        return chain

    def diagnose_learning(
        self,
        concept_name: str,
    ) -> Dict[str, Any]:
        slices = self.storage.search(
            concepts=[concept_name],
            slice_type=None,
            limit=200,
        )
        if len(slices) < 2:
            return {"error": f"概念 {concept_name} 切片不足，无法诊断"}

        slices.sort(key=lambda s: s.start_time)

        norms = [s.integ_norm for s in slices]
        growth_rates = []
        for i in range(1, len(norms)):
            if norms[i - 1] > 0:
                growth_rates.append((norms[i] - norms[i - 1]) / norms[i - 1])
            else:
                growth_rates.append(0.0)

        bottlenecks = self._detect_bottlenecks(slices)
        bottleneck_times = [slices[i].start_time for i in bottlenecks]

        total_duration = slices[-1].end_time - slices[0].start_time

        early_norms = norms[:max(1, len(norms) // 3)]
        late_norms = norms[max(2 * len(norms) // 3, 0):]
        early_avg = float(np.mean(early_norms)) if early_norms else 0.0
        late_avg = float(np.mean(late_norms)) if late_norms else 0.0
        convergence_indicator = (late_avg - early_avg) / max(early_avg, 1e-8)

        return {
            "concept": concept_name,
            "slice_count": len(slices),
            "total_duration_seconds": total_duration,
            "growth_trajectory": norms,
            "growth_rates": growth_rates,
            "bottleneck_count": len(bottlenecks),
            "bottleneck_times": bottleneck_times,
            "convergence_indicator": float(convergence_indicator),
            "recommendation": self._generate_diagnosis_recommendation(
                bottlenecks, convergence_indicator
            ),
        }

    def _generate_diagnosis_recommendation(
        self, bottlenecks: List[int], convergence: float
    ) -> str:
        if convergence < 0.1:
            return "收敛良好，不需要特别调整"
        if len(bottlenecks) > 5:
            return "建议增加样本多样性或降低学习率，存在多个学习平台期"
        if len(bottlenecks) > 2:
            return "存在少量学习瓶颈，建议在瓶颈期提供更多相关样本"
        if convergence > 1.0:
            return "学习进展显著，仍在快速收敛中"
        return "学习进程正常"

    def generate_composite_cognition(
        self,
        concept_names: List[str],
        label: Optional[str] = None,
    ) -> Tuple[Optional[FeatureSlice], CompositeAnalysis]:
        all_ids = []
        for name in concept_names:
            results = self.storage.search(
                concepts=[name],
                gradient_phase="consolidation",
                limit=5,
            )
            all_ids.extend([s.slice_id for s in results])

        if not all_ids:
            results = self.storage.search(
                concepts=concept_names,
                limit=20,
            )
            all_ids = [s.slice_id for s in results]

        composite, analysis = self.concatenate(list(set(all_ids)))

        if composite is not None and label:
            composite.label = label
            self.storage.save(composite)

        return composite, analysis


__all__ = [
    "CompositeAnalysis",
    "SliceComposer",
]

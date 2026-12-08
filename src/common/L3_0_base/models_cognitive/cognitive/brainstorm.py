# -*- coding: utf-8 -*-
import numpy as np
import time
import random
from typing import Dict, Tuple, Optional, Any, List, Set
from dataclasses import dataclass, field
from enum import Enum
import logging

from ..slice.feature import SliceStorage
from common.L3_0_base import BaseModule


class BrainstormMethod(Enum):
    SLICE_HYBRIDIZATION = "slice_hybridization"
    KG_RANDOM_WALK = "kg_random_walk"
    ATTENTION_MODULATION = "attention_modulation"
    ADVERSARIAL_PERTURBATION = "adversarial_perturbation"
    CROSS_DOMAIN_ANALOGY = "cross_domain_analogy"
    CONCEPT_MORPHING = "concept_morphing"


class InsightStatus(Enum):
    PENDING = "pending"
    VERIFIED = "verified"
    REJECTED = "rejected"
    EXPLORING = "exploring"


@dataclass
class CognitiveInsight:
    insight_id: str
    method: BrainstormMethod
    label: str = ""
    description: str = ""
    source_slice_ids: List[str] = field(default_factory=list)
    source_concepts: List[str] = field(default_factory=list)
    novelty_score: float = 0.0
    plausibility_score: float = 0.0
    usefulness_score: float = 0.0
    composite_score: float = 0.0
    composite_integral: Optional[np.ndarray] = None
    generated_concept: Optional[str] = None
    walk_path: List[str] = field(default_factory=list)
    perturbed_dims: List[int] = field(default_factory=list)
    status: InsightStatus = InsightStatus.PENDING
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0

    def __post_init__(self):
        if self.created_at == 0.0:
            self.created_at = time.time()
        if self.composite_score == 0.0 and (self.novelty_score + self.plausibility_score + self.usefulness_score) > 0:
            self.composite_score = (
                0.4 * self.novelty_score + 0.3 * self.plausibility_score + 0.3 * self.usefulness_score
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "insight_id": self.insight_id,
            "method": self.method.value,
            "label": self.label,
            "description": self.description,
            "source_slice_ids": self.source_slice_ids[:5],
            "source_concepts": self.source_concepts,
            "novelty": self.novelty_score,
            "plausibility": self.plausibility_score,
            "usefulness": self.usefulness_score,
            "composite_score": self.composite_score,
            "generated_concept": self.generated_concept,
            "walk_path": self.walk_path,
            "status": self.status.value,
        }


class CognitiveBrainstorm(BaseModule):
    """
    认知脑洞生成引擎

    四种核心生成机制：
    1. 切片杂交 — α·slice_A + (1-α)·slice_B，生成中间态特征
    2. 知识图谱随机游走 — 跨节点随机跳转，发现意外路径
    3. 注意力调制 — 临时提高低活跃维度权重
    4. 对抗扰动 — 添加噪声观察认知状态跃迁
    5. 跨域类比 — 找不同领域切片的高相似维度对
    6. 概念渐变 — 多个切片间的线性插值链

    评分体系：novelty(0.4) + plausibility(0.3) + usefulness(0.3)
    """

    def __init__(
        self,
        storage: SliceStorage,
        kg: Optional[Any] = None,
        novelty_weight: float = 0.4,
        plausibility_weight: float = 0.3,
        usefulness_weight: float = 0.3,
        min_insight_score: float = 0.4,
        max_insights_per_session: int = 50,
    ):
        super().__init__(name='CognitiveBrainstorm')
        self.storage = storage
        self.kg = kg
        self.novelty_weight = novelty_weight
        self.plausibility_weight = plausibility_weight
        self.usefulness_weight = usefulness_weight
        self.min_insight_score = min_insight_score
        self.max_insights_per_session = max_insights_per_session

        self._insights: Dict[str, CognitiveInsight] = {}
        self._id_counter = 0
        self._existing_knowledge_vectors: List[np.ndarray] = []

    def set_existing_knowledge(self, vectors: List[np.ndarray]):
        self._existing_knowledge_vectors = vectors

    def hybridize_slices(
        self,
        slice_id_a: str,
        slice_id_b: str,
        alpha_range: Tuple[float, float] = (0.3, 0.7),
        num_samples: int = 5,
    ) -> List[CognitiveInsight]:
        slc_a = self.storage.load(slice_id_a)
        slc_b = self.storage.load(slice_id_b)
        if slc_a is None or slc_b is None:
            return []

        if slc_a.feature_integral is None or slc_b.feature_integral is None:
            return []

        min_dim = min(slc_a.feature_integral.shape[0], slc_b.feature_integral.shape[0])
        fa = slc_a.feature_integral[:min_dim].astype(np.float32)
        fb = slc_b.feature_integral[:min_dim].astype(np.float32)
        base_sim = float(np.dot(fa, fb) / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-8))

        insights = []
        alphas = np.linspace(alpha_range[0], alpha_range[1], num_samples)

        for alpha in alphas:
            if self._id_counter >= self.max_insights_per_session:
                break

            hybrid = alpha * fa + (1.0 - alpha) * fb

            novelty = self._compute_novelty(hybrid)
            plausibility = 0.5 + 0.3 * base_sim * (1.0 - abs(alpha - 0.5) * 2.0)
            usefulness = 0.5 * (slc_a.maturity_score + slc_b.maturity_score) * (1.0 - base_sim)

            concepts = list(set(slc_a.key_concepts + slc_b.key_concepts))
            hybrid_concept = None
            if concepts:
                hybrid_concept = f"hybrid_{concepts[0]}_{concepts[-1] if len(concepts) > 1 else concepts[0]}"

            score = self.novelty_weight * novelty + self.plausibility_weight * plausibility + self.usefulness_weight * usefulness

            if score >= self.min_insight_score:
                self._id_counter += 1
                insight = CognitiveInsight(
                    insight_id=f"insight_{int(time.time()*1000)}_{self._id_counter:04d}",
                    method=BrainstormMethod.SLICE_HYBRIDIZATION,
                    label=f"混合认知 α={alpha:.2f}",
                    description=(
                        f"将 '{'/'.join(concepts[:3])}' 的认知以 α={alpha:.2f} 融合，"
                        f"基础相似度={base_sim:.3f}"
                    ),
                    source_slice_ids=[slice_id_a, slice_id_b],
                    source_concepts=concepts,
                    novelty_score=novelty,
                    plausibility_score=plausibility,
                    usefulness_score=usefulness,
                    composite_score=score,
                    composite_integral=hybrid.copy(),
                    generated_concept=hybrid_concept,
                )
                self._insights[insight.insight_id] = insight
                insights.append(insight)

        insights.sort(key=lambda i: i.composite_score, reverse=True)
        return insights

    def random_walk_kg(
        self,
        start_node: str,
        max_steps: int = 8,
        num_walks: int = 5,
    ) -> List[CognitiveInsight]:
        if self.kg is None:
            return []

        insights = []
        for _ in range(num_walks):
            if self._id_counter >= self.max_insights_per_session:
                break

            path = [start_node]
            current = start_node
            visited: Set[str] = {current}

            for step in range(max_steps):
                if not hasattr(self.kg, 'get_edges'):
                    break

                neighbors = self.kg.get_edges(current)
                if not neighbors:
                    break

                unvisited = [(s, t, r) for s, t, r, *_ in neighbors
                             if (t not in visited) and (s not in visited)]

                targets = unvisited if unvisited else neighbors
                if not targets:
                    break

                chosen = random.choice(targets)
                next_node = chosen[1] if chosen[0] == current else chosen[0]
                if next_node in visited:
                    next_node = chosen[0] if chosen[0] != current else chosen[1]

                path.append(f"{chosen[2]}:{next_node}")
                visited.add(next_node)
                current = next_node

            if len(path) >= 3:
                novelty = min(1.0, (len(path) - 2) / max_steps)
                plausibility = 0.5 / max(1, len(set(path)))
                usefulness = 0.3 + 0.2 * (len(path) / max_steps)

                score = self.novelty_weight * novelty + self.plausibility_weight * plausibility + self.usefulness_weight * usefulness

                if score >= self.min_insight_score:
                    self._id_counter += 1
                    insight = CognitiveInsight(
                        insight_id=f"insight_{int(time.time()*1000)}_{self._id_counter:04d}",
                        method=BrainstormMethod.KG_RANDOM_WALK,
                        label=f"知识游走: {start_node} → {path[-1].split(':')[-1]}",
                        description=f"从 '{start_node}' 随机游走 {len(path)} 步发现意外路径",
                        source_concepts=[start_node],
                        novelty_score=novelty,
                        plausibility_score=plausibility,
                        usefulness_score=usefulness,
                        composite_score=score,
                        walk_path=path,
                    )
                    self._insights[insight.insight_id] = insight
                    insights.append(insight)

        insights.sort(key=lambda i: i.composite_score, reverse=True)
        return insights

    def attention_modulation_insight(
        self,
        slice_id: str,
        dead_dim_ratio: float = 0.3,
    ) -> List[CognitiveInsight]:
        slc = self.storage.load(slice_id)
        if slc is None:
            return []

        if slc.dim_importance_snapshot is None:
            return []

        dims = np.asarray(slc.dim_importance_snapshot)
        dead_mask = dims < 0.01
        dead_indices = np.where(dead_mask)[0].tolist()

        if not dead_indices:
            return []

        insights = []
        target_count = min(len(dead_indices), 20)

        for batch_start in range(0, len(dead_indices), 10):
            if self._id_counter >= self.max_insights_per_session:
                break

            batch = dead_indices[batch_start:batch_start + 10]
            if not batch:
                continue

            novelty = min(1.0, len(batch) / target_count)
            plausibility = 0.4
            usefulness = 0.5 * (1.0 - dead_dim_ratio)

            score = self.novelty_weight * novelty + self.plausibility_weight * plausibility + self.usefulness_weight * usefulness

            if score >= self.min_insight_score:
                self._id_counter += 1
                insight = CognitiveInsight(
                    insight_id=f"insight_{int(time.time()*1000)}_{self._id_counter:04d}",
                    method=BrainstormMethod.ATTENTION_MODULATION,
                    label=f"唤醒沉睡维度 (×{len(batch)})",
                    description=(
                        f"临时激活 {len(batch)} 个长期不活跃维度"
                        f"（索引 {batch[:5]}...），可能发现新认知视角"
                    ),
                    source_slice_ids=[slice_id],
                    source_concepts=slc.key_concepts,
                    novelty_score=novelty,
                    plausibility_score=plausibility,
                    usefulness_score=usefulness,
                    composite_score=score,
                    perturbed_dims=batch,
                )
                self._insights[insight.insight_id] = insight
                insights.append(insight)

        return insights

    def adversarial_perturbation(
        self,
        slice_id: str,
        noise_scale: float = 0.05,
        num_trials: int = 5,
    ) -> List[CognitiveInsight]:
        slc = self.storage.load(slice_id)
        if slc is None or slc.feature_integral is None:
            return []

        base_vec = slc.feature_integral.astype(np.float32)
        dim = base_vec.shape[0]

        insights = []
        for trial in range(num_trials):
            if self._id_counter >= self.max_insights_per_session:
                break

            noise = np.random.randn(dim).astype(np.float32) * noise_scale
            perturbed = base_vec + noise

            raw_cos = float(np.dot(base_vec, perturbed) / (
                np.linalg.norm(base_vec) * np.linalg.norm(perturbed) + 1e-8
            ))
            displace = 1.0 - raw_cos

            novelty = min(1.0, displace * 5.0)
            plausibility = max(0.1, raw_cos)
            usefulness = 0.4 if displace > 0.1 else 0.2

            score = self.novelty_weight * novelty + self.plausibility_weight * plausibility + self.usefulness_weight * usefulness

            if score >= self.min_insight_score:
                top_dims = np.argsort(np.abs(noise))[-5:][::-1].tolist()
                self._id_counter += 1
                insight = CognitiveInsight(
                    insight_id=f"insight_{int(time.time()*1000)}_{self._id_counter:04d}",
                    method=BrainstormMethod.ADVERSARIAL_PERTURBATION,
                    label=f"对抗扰动 (σ={noise_scale}, trial={trial+1})",
                    description=(
                        f"对特征积分添加高斯噪声(σ={noise_scale})，"
                        f"位移={displace:.3f}，top_dim={top_dims[:3]}"
                    ),
                    source_slice_ids=[slice_id],
                    source_concepts=slc.key_concepts,
                    novelty_score=novelty,
                    plausibility_score=plausibility,
                    usefulness_score=usefulness,
                    composite_score=score,
                    perturbed_dims=top_dims,
                )
                self._insights[insight.insight_id] = insight
                insights.append(insight)

        insights.sort(key=lambda i: i.composite_score, reverse=True)
        return insights

    def cross_domain_analogy(
        self,
        concept_a: str,
        concept_b: str,
    ) -> List[CognitiveInsight]:
        slices_a = self.storage.search(concepts=[concept_a], limit=10)
        slices_b = self.storage.search(concepts=[concept_b], limit=10)

        if not slices_a or not slices_b:
            return []

        insights = []
        for sa in slices_a[:3]:
            for sb in slices_b[:3]:
                if self._id_counter >= self.max_insights_per_session:
                    break

                if sa.feature_integral is None or sb.feature_integral is None:
                    continue

                min_dim = min(sa.feature_integral.shape[0], sb.feature_integral.shape[0])
                fa = sa.feature_integral[:min_dim].astype(np.float32)
                fb = sb.feature_integral[:min_dim].astype(np.float32)

                diff = fa - fb
                abs_diff = np.abs(diff)

                common_dims = np.where(abs_diff < np.mean(abs_diff) * 0.5)[0].tolist()
                unique_dims = np.where(abs_diff > np.mean(abs_diff) * 2.0)[0].tolist()

                sim = float(np.dot(fa, fb) / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-8))
                novelty = 1.0 - sim
                plausibility = sim
                usefulness = len(common_dims) / max(min_dim, 1)

                score = self.novelty_weight * novelty + self.plausibility_weight * plausibility + self.usefulness_weight * usefulness

                if score >= self.min_insight_score:
                    self._id_counter += 1
                    insight = CognitiveInsight(
                        insight_id=f"insight_{int(time.time()*1000)}_{self._id_counter:04d}",
                        method=BrainstormMethod.CROSS_DOMAIN_ANALOGY,
                        label=f"跨域类比: {concept_a} ↔ {concept_b}",
                        description=(
                            f"'{concept_a}' 和 '{concept_b}' 跨域类比："
                            f"共同维度={len(common_dims)}，独特维度={len(unique_dims)}，"
                            f"相似度={sim:.3f}"
                        ),
                        source_concepts=[concept_a, concept_b],
                        novelty_score=novelty,
                        plausibility_score=plausibility,
                        usefulness_score=usefulness,
                        composite_score=score,
                        metadata={
                            "common_dims_count": len(common_dims),
                            "unique_dims_count": len(unique_dims),
                            "similarity": float(sim),
                        },
                    )
                    self._insights[insight.insight_id] = insight
                    insights.append(insight)

        insights.sort(key=lambda i: i.composite_score, reverse=True)
        return insights

    def concept_morphing_chain(
        self,
        concept_start: str,
        concept_end: str,
        num_steps: int = 5,
    ) -> List[CognitiveInsight]:
        slices_start = self.storage.search(concepts=[concept_start], limit=1)
        slices_end = self.storage.search(concepts=[concept_end], limit=1)

        if not slices_start or not slices_end:
            return []

        slc_start = slices_start[0]
        slc_end = slices_end[0]

        if slc_start.feature_integral is None or slc_end.feature_integral is None:
            return []

        min_dim = min(slc_start.feature_integral.shape[0], slc_end.feature_integral.shape[0])
        f_start = slc_start.feature_integral[:min_dim].astype(np.float32)
        f_end = slc_end.feature_integral[:min_dim].astype(np.float32)

        insights = []
        alphas = np.linspace(0.0, 1.0, num_steps)

        for alpha in alphas:
            if self._id_counter >= self.max_insights_per_session:
                break

            morphed = (1.0 - alpha) * f_start + alpha * f_end

            novelty = alpha * (1.0 - alpha) * 4.0
            plausibility = 0.7 - alpha * 0.3
            usefulness = 0.5
            score = self.novelty_weight * novelty + self.plausibility_weight * plausibility + self.usefulness_weight * usefulness

            if score >= self.min_insight_score:
                self._id_counter += 1
                insight = CognitiveInsight(
                    insight_id=f"insight_{int(time.time()*1000)}_{self._id_counter:04d}",
                    method=BrainstormMethod.CONCEPT_MORPHING,
                    label=f"概念渐变 {concept_start}→{concept_end} (t={alpha:.2f})",
                    description=(
                        f"'{concept_start}' 渐变至 '{concept_end}' 的中间态"
                        f"（比例 {1-alpha:.0%}:{alpha:.0%})"
                    ),
                    source_concepts=[concept_start, concept_end],
                    novelty_score=novelty,
                    plausibility_score=plausibility,
                    usefulness_score=usefulness,
                    composite_score=score,
                    composite_integral=morphed.copy(),
                    generated_concept=f"morph_{concept_start}_{concept_end}_t{alpha:.2f}",
                )
                self._insights[insight.insight_id] = insight
                insights.append(insight)

        return insights

    def _compute_novelty(self, vector: np.ndarray) -> float:
        if not self._existing_knowledge_vectors:
            return 0.7

        max_sim = 0.0
        v_norm = np.linalg.norm(vector) + 1e-8
        for ek in self._existing_knowledge_vectors[-50:]:
            min_d = min(len(vector), len(ek))
            sim = float(np.dot(vector[:min_d], ek[:min_d]) / (
                v_norm * (np.linalg.norm(ek[:min_d]) + 1e-8)
            ))
            max_sim = max(max_sim, sim)

        return 1.0 - max_sim

    def evaluate_insight(self, insight_id: str, status: InsightStatus):
        if insight_id in self._insights:
            self._insights[insight_id].status = status

    def get_top_insights(
        self, n: int = 10, method: Optional[BrainstormMethod] = None
    ) -> List[CognitiveInsight]:
        results = list(self._insights.values())
        if method is not None:
            results = [i for i in results if i.method == method]
        results.sort(key=lambda i: i.composite_score, reverse=True)
        return results[:n]

    def get_statistics(self) -> Dict[str, Any]:
        all_insights = list(self._insights.values())
        by_method = {}
        by_status = {}
        for i in all_insights:
            m = i.method.value
            by_method[m] = by_method.get(m, 0) + 1
            s = i.status.value
            by_status[s] = by_status.get(s, 0) + 1

        scores = [i.composite_score for i in all_insights]
        return {
            "total_insights": len(all_insights),
            "by_method": by_method,
            "by_status": by_status,
            "avg_score": float(np.mean(scores)) if scores else 0.0,
            "max_score": float(max(scores)) if scores else 0.0,
            "top_3_labels": [i.label for i in self.get_top_insights(3)],
        }

    def clear(self):
        self._insights.clear()
        self._id_counter = 0


__all__ = [
    "BrainstormMethod",
    "InsightStatus",
    "CognitiveInsight",
    "CognitiveBrainstorm",
]

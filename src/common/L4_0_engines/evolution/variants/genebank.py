# -*- coding: utf-8 -*-
"""天道进化引擎 — 基因库

Evolver 种群管理: GeneBank + 预置种子基因
管理 Gene 的 CRUD + 选择 + 突变 + 持久化
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import threading
import numpy as np
from collections import defaultdict
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.types.evolution_types import (
    MutationCategory, EvolutionGene, EvolutionCapsule, EvolutionEvent,
)
from .epigenetic import EpigeneticState
from .signals import EvolutionSignal


class GeneBank(BaseModule):
    """基因库 — Evolver 种群管理"""

    def __init__(self):
        self.genes: Dict[str, EvolutionGene] = {}
        self.capsules: Dict[str, EvolutionCapsule] = {}
        self.events: List[EvolutionEvent] = []
        self.epigenetic = EpigeneticState()
        self.epigenetic.attach(self.genes)
        self._lock = threading.Lock()

    def add_gene(self, gene: EvolutionGene) -> EvolutionGene:
        with self._lock:
            self.genes[gene.id] = gene
        return gene

    def select_genes(self, signals: List[EvolutionSignal],
                     strategy: Optional[str] = None,
                     max_genes: int = 5) -> List[EvolutionGene]:
        signal_keys = set(s.key for s in signals)
        candidates = []

        for gene in self.genes.values():
            match_count = len(set(gene.signals_match) & signal_keys)
            if match_count == 0 and not any(
                    s.key in gene.signals_match for s in signals
            ):
                continue
            base_score = match_count / max(len(signal_keys), 1)
            signal_key = signals[0].key if signals else "default"
            if self.epigenetic.is_suppressed(gene, signal_key):
                continue
            boost = self.epigenetic.get_boost_factor(gene)
            final_score = base_score * boost
            if gene.success_streak >= 3:
                final_score *= 1.2
            candidates.append((gene, final_score))

        candidates.sort(key=lambda x: x[1], reverse=True)

        selected = []
        categories_used = set()
        for gene, score in candidates:
            if gene.category not in categories_used or len(selected) < 3:
                selected.append(gene)
                categories_used.add(gene.category)
            if len(selected) >= max_genes:
                break

        return selected

    def record_capsule(self, gene_id: str, signals: List[str],
                       score: float, status: str = "success",
                       blast_files: int = 0, blast_lines: int = 0,
                       summary: str = ""):
        capsule = EvolutionCapsule(
            id=f"cap_{len(self.capsules):06d}",
            gene_id=gene_id,
            trigger_signals=signals,
            outcome_score=score,
            outcome_status=status,
            blast_radius_files=blast_files,
            blast_radius_lines=blast_lines,
            summary=summary,
        )
        signal_key = ":".join(sorted(signals)) if signals else "default"
        if status == "success" and score >= 0.5:
            self.epigenetic.record_success(gene_id, signal_key, score)
        else:
            self.epigenetic.record_failure(gene_id, signal_key)
        with self._lock:
            self.capsules[capsule.id] = capsule
            self.events.append(EvolutionEvent(
                run_id=f"run_{len(self.events):06d}",
                gene_id=gene_id,
                mutation_category=self.genes.get(gene_id, EvolutionGene(
                    id=gene_id, name="unknown", category=MutationCategory.OPTIMIZE
                )).category,
                signals=signals,
                outcome_score=score,
                blast_radius_files=blast_files,
                summary=summary,
            ))

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            by_category = defaultdict(int)
            by_success = defaultdict(int)
            for g in self.genes.values():
                by_category[g.category.value] += 1
                if g.success_streak >= 3:
                    by_success["high_streak"] += 1
                if g.epigenetic_score <= -0.3:
                    by_success["suppressed"] += 1
            return {
                "genes": len(self.genes),
                "capsules": len(self.capsules),
                "events": len(self.events),
                "by_category": dict(by_category),
                "by_status": dict(by_success),
                "best_gene": max(
                    self.genes.values(),
                    key=lambda g: g.best_score,
                    default=None
                ).name if self.genes else "",
            }

    @property
    def population_size(self) -> int:
        return len(self.genes)


def seed_default_genes() -> GeneBank:
    """创建默认种子基因库 — Evolver seed genes"""
    bank = GeneBank()

    genes = [
        EvolutionGene(
            id="gene_repair_colors",
            name="修复颜色匹配",
            category=MutationCategory.REPAIR,
            description="当颜色检测失败时, 重新校准颜色采样",
            signals_match=["painting_error", "high_entropy"],
            strategy_steps=["重新采样画布像素", "颜色聚类", "修正色域"],
            max_files=5,
        ),
        EvolutionGene(
            id="gene_repair_stuck",
            name="突破停滞",
            category=MutationCategory.REPAIR,
            description="绘画停滞时放大笔触并增加随机扰动",
            signals_match=["convergence_stuck"],
            strategy_steps=["放大笔触2x", "添加随机方向扰动", "增加压力"],
            max_files=3,
        ),
        EvolutionGene(
            id="gene_optimize_cognitive",
            name="优化认知参数",
            category=MutationCategory.OPTIMIZE,
            description="根据清晰度诊断结果调整认知四轴",
            signals_match=["high_entropy", "perf_bottleneck"],
            strategy_steps=["诊断认知状态", "计算自然梯度", "应用Fisher信息矩阵"],
            max_files=5,
        ),
        EvolutionGene(
            id="gene_optimize_path",
            name="优化画图路径",
            category=MutationCategory.OPTIMIZE,
            description="优化笔触执行顺序减少无意义移动",
            signals_match=["perf_bottleneck"],
            strategy_steps=["分析笔触顺序", "路径最短化", "合并相邻笔触"],
            max_files=10,
        ),
        EvolutionGene(
            id="gene_innovate_style",
            name="创新绘画风格",
            category=MutationCategory.INNOVATE,
            description="在稳定平台期引入新风格探索",
            signals_match=["stable_success_plateau"],
            strategy_steps=["分析当前风格", "生成风格变体", "应用新风格模板"],
            max_files=15,
        ),
        EvolutionGene(
            id="gene_innovate_decompose",
            name="创新分解策略",
            category=MutationCategory.INNOVATE,
            description="将复杂物体分解为子部件逐个绘制",
            signals_match=["capability_gap", "user_feature_request"],
            strategy_steps=["物体分解为部件", "构建部件图", "按顺序逐个绘制"],
            max_files=20,
        ),
        EvolutionGene(
            id="gene_explore_objects",
            name="探索新物体",
            category=MutationCategory.EXPLORE,
            description="在闲置时探索知识图谱中的新物体",
            signals_match=["idle_window", "evolution_saturation"],
            strategy_steps=["查询WorldKG", "随机选择新物体", "生成画图测试"],
            max_files=5,
        ),
    ]

    for gene in genes:
        bank.add_gene(gene)

    return bank

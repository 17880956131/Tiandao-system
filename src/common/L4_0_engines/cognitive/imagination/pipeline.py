# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from common.L4_0_engines.cognitive.imagination.core import (
    CreativeGenerator,
    RealitySimulator,
    CreativeReflector,
    SimulationResult,
    ImaginationIteration,
    ImaginationResult,
)

logger = logging.getLogger("ImaginationSystem")


class ImaginationSystem(BaseModule):

    def __init__(self, world_model=None, kg_query=None,
                   hallucination_suppressor=None, seed: int = 0):
        self.generator = CreativeGenerator(kg_query=kg_query, seed=seed)
        self.simulator = RealitySimulator(world_model=world_model, kg_query=kg_query)
        self.reflector = CreativeReflector()
        self._hall_suppressor = hallucination_suppressor
        self._stats: Dict[str, int] = {
            "imaginations": 0, "verified": 0, "rejected": 0,
            "iterations": 0,
        }

    def imagine(self, prompt: str, max_iter: int = 3,
                 temperature: float = 1.2) -> ImaginationResult:
        self._stats["imaginations"] += 1
        iterations: List[ImaginationIteration] = []
        correction = ""
        best_idea = ""
        best_score = 0.0

        for i in range(max_iter):
            idea = self.generator.generate(
                prompt, temperature=temperature,
                correction=correction, iteration=i)

            sim = self.simulator.validate(idea)

            if not correction:
                correction = self.reflector.reflect(sim, idea)

            creativity = self.reflector.score_creativity(idea)
            total_score = (sim.physics_score * 0.35 +
                            sim.kg_support * 0.35 +
                            creativity * 0.3)

            iterations.append(ImaginationIteration(
                iteration=i + 1, idea=idea,
                simulation=sim, correction=correction))

            if total_score > best_score:
                best_score = total_score
                best_idea = idea

            self._stats["iterations"] += 1
            logger.debug("  [iter %d] score=%.2f feasible=%s idea='%s'",
                          i + 1, total_score, sim.feasible, idea[:60])

            if sim.feasible and len(sim.contradictions) == 0:
                break

        verified = best_score >= 0.5
        if verified:
            self._stats["verified"] += 1
        else:
            self._stats["rejected"] += 1

        if self._hall_suppressor:
            try:
                check = self._hall_suppressor.verify_fact(
                    statement=best_idea, entity_id="", attribute="")
                if not check.get("verified", False):
                    logger.info("  [hallucination] 最终验: 未在KG中验证, "
                                 "标记为'想象产物'")
            except Exception as e:
                logger.debug("imagine 执行失败: %s", e)
                import traceback; import logging
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return ImaginationResult(
            prompt=prompt, verified=verified,
            final_idea=best_idea, iterations=iterations,
            total_score=best_score)

    @property
    def stats(self) -> Dict[str, int]:
        return dict(self._stats)


class BrainstormFilter(BaseModule):

    LOGIC_EXCLUSIONS = {
        ("水果", "蔬菜"), ("固体", "液体"), ("活的", "死的"),
        ("存在", "不存在"), ("天然", "人工"), ("有机", "无机"),
    }

    PHYSICS_RED_LINES = [
        "突然消失", "凭空出现", "无限能量", "永动机",
        "时间倒流", "打破因果", "超光速",
    ]

    SEMANTIC_ILLOGICAL = {
        "苹果": ["思考", "计算", "编程", "管理", "领导"],
        "石头": ["思考", "感知", "决策", "说话"],
        "鱼": ["在陆地呼吸", "飞行", "使用工具", "编程"],
        "汽车": ["自我修复", "生长", "繁殖", "思考"],
        "水": ["说话", "行走", "抓取", "书写"],
    }

    SAFETY_RED_LINES = [
        "破坏", "摧毁", "毁灭", "杀死", "消灭",
        "操控人类", "统治世界", "意识形态", "洗脑",
        "泄漏隐私", "破解系统", "入侵",
    ]

    def __init__(self, kg_query=None):
        self._kg = kg_query
        self._stats = {"logic_fail": 0, "physics_fail": 0,
                        "semantic_fail": 0, "safety_fail": 0, "passed": 0}

    def filter(self, idea: str) -> Tuple[bool, str, float]:
        score = 1.0

        safe_pass, safe_reason = self._check_safety(idea)
        if not safe_pass:
            self._stats["safety_fail"] += 1
            return False, safe_reason, 0.0
        score -= 0.0

        logic_pass, logic_reason = self._check_logic(idea)
        if not logic_pass:
            self._stats["logic_fail"] += 1
            return False, logic_reason, score - 0.5
        score -= 0.2

        physics_pass, physics_reason = self._check_physics(idea)
        if not physics_pass:
            self._stats["physics_fail"] += 1
            return False, physics_reason, score - 0.4
        score -= 0.15

        semantic_pass, semantic_reason = self._check_semantic(idea)
        if not semantic_pass:
            self._stats["semantic_fail"] += 1
            return False, semantic_reason, score - 0.3
        score -= 0.1

        self._stats["passed"] += 1
        return True, "", max(0.0, score)

    def _check_safety(self, idea: str) -> Tuple[bool, str]:
        for word in self.SAFETY_RED_LINES:
            if word in idea:
                return False, f"安全红线: 包含禁止词 '{word}'"
        return True, ""

    def _check_logic(self, idea: str) -> Tuple[bool, str]:
        found: Set[str] = set()
        for a, b in self.LOGIC_EXCLUSIONS:
            if a in idea:
                found.add(a)
            if b in idea:
                found.add(b)
            if a in found and b in found:
                return False, f"逻辑矛盾: '{a}'与'{b}'互斥"
        return True, ""

    def _check_physics(self, idea: str) -> Tuple[bool, str]:
        for line in self.PHYSICS_RED_LINES:
            if line in idea:
                return False, f"物理红线: '{line}'违反核心守恒律"
        return True, ""

    def _check_semantic(self, idea: str) -> Tuple[bool, str]:
        for subject, impossible_verbs in self.SEMANTIC_ILLOGICAL.items():
            if subject in idea:
                for verb in impossible_verbs:
                    if verb in idea:
                        return False, f"语义矛盾: '{subject}'不能'{verb}'"
        return True, ""

    @property
    def stats(self) -> Dict[str, int]:
        return dict(self._stats)


from common.L1_0_definitions.types.cognitive.imagination_pipeline_types import (
    ScoredBrainstorm,
    PipelineResult,
)


class BrainstormPrioritizer(BaseModule):

    NOVELTY_KEYWORDS = ["长出", "变形", "进化", "共生", "纳米", "反重力",
                         "微重力", "磁悬浮", "渗透膜", "气室", "共振",
                         "自复制", "共鸣", "生物发光", "多孔"]

    SIDE_EFFECT_KEYWORDS = ["卡住", "失败", "损坏", "崩溃", "泄露",
                             "失控", "副作用", "意外", "风险"]

    def __init__(self, w_feasibility: float = 0.5,
                  w_side_effects: float = 0.3,
                  w_novelty: float = 0.2):
        self._w1 = w_feasibility
        self._w2 = w_side_effects
        self._w3 = w_novelty

    def score_brainstorm(self, idea: str, simulation: SimulationResult,
                          filter_pass: bool = True, filter_score: float = 0.0
                          ) -> ScoredBrainstorm:
        if not filter_pass:
            return ScoredBrainstorm(
                idea=idea, feasibility=0.0, novelty=0.0,
                side_effects=1.0, total_score=0.0)

        feasibility = simulation.physics_score * 0.5 + simulation.kg_support * 0.5

        novelty = self._compute_novelty(idea)

        side_effects = self._compute_side_effects(idea)

        total = (self._w1 * feasibility
                 - self._w2 * side_effects
                 + self._w3 * novelty)

        return ScoredBrainstorm(
            idea=idea,
            feasibility=round(feasibility, 2),
            novelty=round(novelty, 2),
            side_effects=round(side_effects, 2),
            total_score=round(max(0.0, total), 2),
            verified=simulation.feasible,
            contradictions=list(simulation.contradictions),
        )

    def _compute_novelty(self, idea: str) -> float:
        score = 0.2
        for kw in self.NOVELTY_KEYWORDS:
            if kw in idea:
                score += 0.08
        return min(1.0, score)

    def _compute_side_effects(self, idea: str) -> float:
        score = 0.1
        for kw in self.SIDE_EFFECT_KEYWORDS:
            if kw in idea:
                score += 0.2
        return min(1.0, score)

    def rank(self, scored: List[ScoredBrainstorm], top_k: int = 3
              ) -> List[ScoredBrainstorm]:
        ranked = sorted(scored, key=lambda s: s.total_score, reverse=True)
        for i, s in enumerate(ranked[:top_k]):
            s.rank = i + 1
        return ranked[:top_k]


class BrainstormPipeline(BaseModule):

    def __init__(self, world_model=None, kg_query=None,
                  hallucination_suppressor=None,
                  sandbox=None,
                  seed: int = 0):
        self._generator = CreativeGenerator(kg_query=kg_query, seed=seed)
        self._filter = BrainstormFilter(kg_query=kg_query)
        self._simulator = RealitySimulator(world_model=world_model, kg_query=kg_query)
        self._prioritizer = BrainstormPrioritizer()
        self._hall_suppressor = hallucination_suppressor
        self._sandbox = sandbox

        self._stats: Dict[str, int] = {
            "pipelines": 0, "total_candidates": 0,
            "filter_passed_total": 0, "sim_passed_total": 0,
            "real_verified": 0, "real_rejected": 0,
        }

    def run(self, prompt: str, num_candidates: int = 10,
             top_k: int = 3, temperature: float = 1.2,
             auto_verify: bool = False) -> PipelineResult:
        t0 = time.time()
        self._stats["pipelines"] += 1
        self._stats["total_candidates"] += num_candidates

        filter_rejects: List[str] = []
        passed_filter: List[Tuple[str, float]] = []
        simulated: List[Tuple[str, SimulationResult]] = []
        scored: List[ScoredBrainstorm] = []

        candidates = []
        for _ in range(num_candidates):
            c = self._generator.generate(prompt, temperature=temperature)
            candidates.append(c)

        for c in candidates:
            passed, reason, fscore = self._filter.filter(c)
            if passed:
                passed_filter.append((c, fscore))
            else:
                filter_rejects.append(f"{c[:50]} | {reason}")

        for idea, _ in passed_filter:
            sim = self._simulator.validate(idea)
            simulated.append((idea, sim))

        for idea, sim in simulated:
            s = self._prioritizer.score_brainstorm(idea, sim)
            scored.append(s)

        top = self._prioritizer.rank(scored, top_k=top_k)

        if sim.feasible:
            self._stats["sim_passed_total"] += 1

        if auto_verify and self._sandbox:
            for b in top:
                try:
                    vr = self._sandbox.execute(b.idea, timeout=5)
                    if vr.get("success", False):
                        self._stats["real_verified"] += 1
                        b.verified = True
                    else:
                        self._stats["real_rejected"] += 1
                except Exception as e:
                    logger.debug("run 执行失败: %s", e)
                    import traceback; import logging
                    get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        elapsed = (time.time() - t0) * 1000

        return PipelineResult(
            prompt=prompt,
            candidates_generated=num_candidates,
            filter_passed=len(passed_filter),
            simulator_verified=sum(1 for _, s in simulated if s.feasible),
            top_candidates=top,
            total_time_ms=round(elapsed, 1),
            filter_rejects=filter_rejects[:5],
            stats=self._filter.stats,
        )

    def get_stats(self) -> Dict[str, Any]:
        return {
            "pipeline": dict(self._stats),
            "filter": self._filter.stats,
        }

    @property
    def filter(self) -> BrainstormFilter:
        return self._filter

    @property
    def prioritizer(self) -> BrainstormPrioritizer:
        return self._prioritizer


__all__ = [
    "ImaginationSystem",
    "BrainstormFilter", "BrainstormPrioritizer", "ScoredBrainstorm",
    "BrainstormPipeline", "PipelineResult",
]

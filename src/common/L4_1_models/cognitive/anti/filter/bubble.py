# -*- coding: utf-8 -*-
import time
import uuid
import random
from typing import Dict, Optional, Any, List
from collections import Counter
import logging
from common.L1_0_definitions.brand import get_logger

from common.L3_0_base.models_cognitive.monitoring.diversity import (
    InformationDiversityMonitor, BubbleSeverity, DiversityReport,
)
from common.L3_0_base.models_cognitive.kg.source_layer import KGSourceLayerRegistry
from common.L3_0_base.models_cognitive.kg.conflict_arbiter import KGConflictArbiter

from common.L1_0_definitions.types.cognitive.anti_filter_types import (
    ExploreMode,
    ExplorationPlan,
    StressTestReport,
)
_logger = logging.getLogger(__name__)


class ExplorationEngine:
    """(P37 审计：项目共约100个Engine类。ExplorationEngine是探索引擎，主动打破认知闭环，通过多样性/对立/跨域三种策略促进认知探索。)
    探索引擎 — 主动打破认知闭环

    核心机制：
    1. 多样性增益查询  — 在搜索时追加跨域概念，稀释单一来源偏差
    2. 对立观点检索    — 对每个核心概念，检索相反立场的知识
    3. 跨域联想        — 从当前概念随机跳跃到不相关领域
    4. 探索-利用平衡   — 动态调整已知知识巩固 vs 未知领域探索比例
    """

    def __init__(
        self,
        diversity_monitor=None,
        source_registry: Optional[KGSourceLayerRegistry] = None,
        web_storage: Optional[Any] = None,
        kg: Optional[Any] = None,
        default_mode: ExploreMode = ExploreMode.BALANCED,
    ):
        super().__init__(name='ExplorationEngine')
        self.monitor = diversity_monitor
        self.source_registry = source_registry
        self.web_storage = web_storage
        self.kg = kg
        self.default_mode = default_mode

        self._exploration_history: List[ExplorationPlan] = []
        self._cross_domain_map: Dict[str, List[str]] = self._init_cross_domain()

        self._epsilon = 0.3  # 探索率

    def _init_cross_domain(self) -> Dict[str, List[str]]:
        return {
            "科技": ["人文", "自然"],
            "人文": ["自然", "生活"],
            "自然": ["科技", "社会"],
            "社会": ["人文", "生活"],
            "生活": ["科技", "自然"],
            "数学": ["音乐", "建筑", "哲学"],
            "生物": ["计算机", "经济学", "艺术"],
            "物理": ["认知科学", "语言学", "游戏"],
            "经济": ["生态学", "心理学", "历史"],
        }

    def generate_exploration_plan(
        self,
        current_concepts: Optional[List[str]] = None,
        mode: Optional[ExploreMode] = None,
    ) -> ExplorationPlan:
        if mode is None:
            mode = self.default_mode

        report = self.monitor.assess()
        plan = ExplorationPlan(
            plan_id=f"expl_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}",
            mode=mode,
            created_at=time.time(),
        )

        if mode == ExploreMode.ADVERSARIAL:
            plan.suggested_queries = self._generate_adversarial_queries(current_concepts or [])
        elif mode == ExploreMode.RANDOM_WALK:
            plan.suggested_queries = self._generate_random_walk_queries(current_concepts or [])
        elif mode == ExploreMode.AGGRESSIVE:
            plan.suggested_queries = self._generate_aggressive_queries(report)
        elif mode == ExploreMode.CONSERVATIVE:
            plan.suggested_queries = self._generate_conservative_queries(report)
        else:
            plan.suggested_queries = self._generate_balanced_queries(report, current_concepts or [])

        plan.target_domains = self._domains_with_low_coverage(report)
        plan.diversity_gain_estimated = self._estimate_diversity_gain(plan, report)
        plan.energy_cost = min(0.5, 0.05 * len(plan.suggested_queries))

        self._exploration_history.append(plan)
        if len(self._exploration_history) > 50:
            self._exploration_history.pop(0)

        return plan

    def _domains_with_low_coverage(self, report: DiversityReport) -> List[str]:
        domains = report.domain_distribution
        if not domains:
            return list(self._cross_domain_map.keys())
        threshold = 0.3
        return [d for d, v in domains.items() if v < threshold]

    def _generate_balanced_queries(
        self, report: DiversityReport, current_concepts: List[str],
    ) -> List[str]:
        queries = []

        weak_domains = self._domains_with_low_coverage(report)
        for domain in weak_domains[:2]:
            queries.append(f"{domain}领域的基础知识")

        if current_concepts:
            main = current_concepts[0]
            for domain in weak_domains[:2]:
                queries.append(f"{main} 与 {domain} 有什么关联？")

        if report.source_count < 3:
            queries.append("从多个独立来源验证关键事实")

        return queries[:8]

    def _generate_adversarial_queries(self, concepts: List[str]) -> List[str]:
        queries = []
        for c in concepts[:3]:
            queries.append(f"{c} 的反对观点是什么？")
            queries.append(f"对 {c} 的批评与质疑")
            queries.append(f"{c} 失效或错误的案例")
        return queries[:10]

    def _generate_random_walk_queries(self, concepts: List[str]) -> List[str]:
        queries = []
        if concepts:
            main = concepts[0]
            for domain, links in self._cross_domain_map.items():
                if any(kw in main for kw in domain.split()):
                    for target in links[:2]:
                        queries.append(f"{main} 与 {target} 的跨领域应用")
                    break
            else:
                picked = random.choice(list(self._cross_domain_map.values()))
                queries.append(f"{main} 与 {picked[0]} 之间的意外联系")
        return queries[:5]

    def _generate_aggressive_queries(self, report: DiversityReport) -> List[str]:
        queries = []
        dominant_source = max(report.source_distribution, key=report.source_distribution.get, default="")
        queries.append(f"从非 {dominant_source} 来源重新验证所有核心知识")
        queries.append("挑战我对世界的根本假设")
        queries.append("寻找与我现有知识体系完全对立的证据")
        return queries[:8]

    def _generate_conservative_queries(self, report: DiversityReport) -> List[str]:
        weak = self._domains_with_low_coverage(report)
        queries = []
        for d in weak[:1]:
            queries.append(f"{d}领域入门知识")
        return queries[:3]

    def _estimate_diversity_gain(
        self, plan: ExplorationPlan, report: DiversityReport,
    ) -> float:
        n_queries = len(plan.suggested_queries)
        n_domains = len(plan.target_domains)
        return min(1.0, n_queries * 0.05 + n_domains * 0.1 + (2 if plan.mode == ExploreMode.ADVERSARIAL else 0) * 0.2)

    def diversity_boost_query(self, base_query: str, num_views: int = 3) -> List[str]:
        boosted = [base_query]

        viewpoint_modifiers = [
            "从历史角度解析",
            "持反对意见的学者认为",
            "在非西方文化视角下",
            "如果这个结论是错的呢",
            "普通人（非专家）对此的看法",
            "相关领域交叉研究",
        ]

        for mod in viewpoint_modifiers[:num_views]:
            boosted.append(f"{base_query} — {mod}")

        return boosted

    def get_should_explore(self) -> bool:
        return random.random() < self._epsilon

    def adjust_exploration_rate(self, bubble_score: float):
        if bubble_score > 0.7:
            self._epsilon = min(0.8, self._epsilon + 0.1)
        elif bubble_score < 0.3:
            self._epsilon = max(0.1, self._epsilon - 0.05)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_plans": len(self._exploration_history),
            "current_epsilon": self._epsilon,
            "default_mode": self.default_mode.value,
            "cross_domain_links": len(self._cross_domain_map),
        }


class CognitiveStressTester:
    """
    认知压力测试器 — 定期挑战核心结论

    流程：
    1. 从知识图谱中选出一个高置信度概念
    2. 搜索与之对立或质疑的观点
    3. 比较双方证据，评估是否应该修正原有置信度
    4. 生成对抗性报告
    """

    def __init__(
        self,
        kg: Any,
        source_registry=None,
        conflict_arbiter=None,
        exploration_engine=None,
        stress_interval: float = 3600.0,
        max_concepts_per_test: int = 5,
    ):
        super().__init__(name='CognitiveStressTester')
        self.kg = kg
        self.source_registry = source_registry
        self.arbiter = conflict_arbiter
        self.explorer = exploration_engine
        self.stress_interval = stress_interval
        self.max_concepts_per_test = max_concepts_per_test

        self._test_history: List[StressTestReport] = []
        self._last_test_time: float = 0.0

    def tick(self) -> List[StressTestReport]:
        now = time.time()
        if now - self._last_test_time < self.stress_interval:
            return []
        self._last_test_time = now
        return self.run_stress_test()

    def run_stress_test(self, concepts: Optional[List[str]] = None) -> List[StressTestReport]:
        if concepts is None:
            concepts = self._select_core_concepts()

        reports = []
        for concept in concepts[:self.max_concepts_per_test]:
            report = self._challenge_concept(concept)
            if report:
                reports.append(report)
                self._test_history.append(report)

        if len(self._test_history) > 200:
            self._test_history.pop(0)

        return reports

    def _select_core_concepts(self) -> List[str]:
        if not self.kg:
            return []

        all_nodes = self.kg.get_all_nodes()
        if not all_nodes:
            return []

        scored = []
        for nid in all_nodes:
            node = self.kg.get_node(nid)
            conf = node.get("confidence", 0.5) if isinstance(node, dict) else 0.5
            scored.append((nid, conf))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [c for c, _ in scored[:self.max_concepts_per_test]]

    def _challenge_concept(self, concept: str) -> Optional[StressTestReport]:
        edges = self.kg.get_edges(concept) if hasattr(self.kg, 'get_edges') else []

        if not edges:
            return None

        best_edge = None
        best_conf = 0
        for item in edges:
            if isinstance(item, (list, tuple)) and len(item) >= 4:
                s2, t2, r2, a2 = item[0], item[1], item[2], item[3]
            elif isinstance(item, dict):
                s2, t2, r2 = item.get("source",""), item.get("target",""), item.get("relation","")
                a2 = item.get("attrs", item)
            else:
                continue
            conf = a2.get("confidence", 0.5) if isinstance(a2, dict) else 0.5
            if conf > best_conf:
                best_conf = conf
                best_edge = (s2, t2, r2, a2)

        if best_edge is None:
            return None

        s, t, r, a = best_edge
        original_belief = f"{concept} -{r}→ {t}（置信度={best_conf:.2f}）"

        merged = self.source_registry.query_merged(concept, r)

        opposing_sources = []
        for candidate in merged:
            if candidate["object"] != t:
                opposing_sources.append(candidate)

        if not opposing_sources:
            plan = self.explorer.generate_exploration_plan(
                current_concepts=[concept], mode=ExploreMode.ADVERSARIAL,
            )
            return StressTestReport(
                test_id=f"stress_{int(time.time() * 1000)}",
                concept_challenged=concept,
                original_belief=original_belief,
                opposing_view="未找到对立观点",
                sources_for_opposing=[],
                confidence_shift=0.0,
                conclusion="当前无对立信息。建议执行对立查询：",
                action="trigger_exploration",
                created_at=time.time(),
                details={"suggested_queries": plan.suggested_queries},
            )

        best_opposing = max(opposing_sources, key=lambda o: o["best_confidence"])
        confidence_shift = -(best_opposing["best_confidence"] * 0.3)

        if best_opposing["best_confidence"] > 0.5:
            action = "mark_for_review"
            conclusion = f"存在可信对立观点({best_opposing['source_name']})，建议重新审视{concept}"
        elif best_opposing["best_confidence"] > 0.3:
            action = "lower_confidence"
            conclusion = f"对立观点有一定可信度，建议降低对{concept}原始结论的置信度"
        else:
            action = "note_only"
            conclusion = "对立观点可信度较低，暂无需修改。但应保持关注。"

        return StressTestReport(
            test_id=f"stress_{int(time.time() * 1000)}",
            concept_challenged=concept,
            original_belief=original_belief,
            opposing_view=f"{best_opposing['source_name']}: {best_opposing['object']}（置信度={best_opposing['best_confidence']:.2f}）",
            sources_for_opposing=opposing_sources[:5],
            confidence_shift=confidence_shift,
            conclusion=conclusion,
            action=action,
            created_at=time.time(),
        )

    def get_statistics(self) -> Dict[str, Any]:
        actions = Counter(r.action for r in self._test_history)
        return {
            "total_tests": len(self._test_history),
            "by_action": dict(actions),
            "last_test_time": self._last_test_time,
        }


class AntiFilterBubbleOrchestrator:
    """(P37 审计：项目共61个Orchestrator类。AntiFilterBubbleOrchestrator是反信息茧房编排器，五层统一协调：战略/监测/算法/知识/行动/惯性层。)

    反信息茧房编排器 — 五层统一协调

    战略层: 从被动投喂 → 主动求知（ExplorationEngine 驱动）
    监测层: 量化评估信息健康度（InformationDiversityMonitor）
    算法层: 多样性增益 + 探索-利用平衡（ExplorationEngine）
    知识层: 版本共存 + 冲突检测（KGSliceManager + KGConflictArbiter）
    行动层: 压力测试 + 跨源验证（CognitiveStressTester）
    惯性层: 动态调节认知惯性（CognitiveInertiaSystem + auto_regulate）
    """

    def __init__(
        self,
        diversity_monitor=None,
        exploration_engine=None,
        stress_tester=None,
        source_registry=None,
        conflict_arbiter=None,
        web_engine: Optional[Any] = None,
        inertia_system: Optional[Any] = None,
        auto_explore: bool = True,
        auto_stress_test: bool = True,
        auto_inertia_regulate: bool = True,
    ):
        super().__init__(name='AntiFilterBubbleOrchestrator')
        self.monitor = diversity_monitor
        self.explorer = exploration_engine
        self.stress_tester = stress_tester
        self.source_registry = source_registry
        self.arbiter = conflict_arbiter
        self.web_engine = web_engine
        self.inertia = inertia_system
        self.auto_explore = auto_explore
        self.auto_stress_test = auto_stress_test
        self.auto_inertia_regulate = auto_inertia_regulate

        self._last_full_cycle_time: float = 0.0
        self._full_cycle_interval: float = 1800.0
        self._cycle_count = 0

    def tick(self, user_query: str = "", concept_name: str = "") -> Dict[str, Any]:
        self._cycle_count += 1
        now = time.time()

        result = {"cycle": self._cycle_count, "timestamp": now, "actions_taken": []}

        if concept_name:
            self.monitor.track_interaction(concept_name, source_type="user_interaction")

        if now - self._last_full_cycle_time >= self._full_cycle_interval:
            self._last_full_cycle_time = now
            return self._run_full_cycle()
        else:
            report = self.monitor.assess()
            result["bubble_score"] = report.bubble_score
            result["severity"] = report.bubble_severity.value

            if report.bubble_severity in (BubbleSeverity.SEVERE, BubbleSeverity.CRITICAL):
                if self.auto_explore:
                    plan = self.explorer.generate_exploration_plan(mode=ExploreMode.ADVERSARIAL)
                    result["actions_taken"].append("triggered_adversarial_exploration")
                    result["plan"] = plan.suggested_queries

            self.explorer.adjust_exploration_rate(report.bubble_score)

            if self.inertia and self.auto_inertia_regulate:
                reg_result = self.inertia.auto_regulate(
                    bubble_severity=report.bubble_severity,
                )
                result["inertia"] = reg_result
                if reg_result.get("action") == "force_agile":
                    result["actions_taken"].append("inertia_force_agile")
            return result

    def _run_full_cycle(self) -> Dict[str, Any]:
        result = {
            "cycle": self._cycle_count,
            "timestamp": time.time(),
            "actions_taken": [],
            "layers": {},
        }

        diversity_report = self.monitor.assess()
        result["diversity"] = {
            "bubble_score": diversity_report.bubble_score,
            "severity": diversity_report.bubble_severity.value,
            "source_entropy": round(diversity_report.source_entropy, 3),
            "concept_entropy": round(diversity_report.concept_entropy, 3),
            "dominant_source_ratio": round(diversity_report.dominant_source_ratio, 3),
            "warnings": diversity_report.warnings,
            "recommendations": diversity_report.recommendations,
        }

        self.explorer.adjust_exploration_rate(diversity_report.bubble_score)

        if self.auto_explore and diversity_report.bubble_severity != BubbleSeverity.NONE:
            mode = self._select_mode_for_severity(diversity_report.bubble_severity)
            plan = self.explorer.generate_exploration_plan(mode=mode)
            result["exploration"] = {
                "mode": plan.mode.value,
                "queries": plan.suggested_queries,
                "target_domains": plan.target_domains,
                "estimated_gain": plan.diversity_gain_estimated,
            }
            result["actions_taken"].append("exploration_plan_generated")

            if self.web_engine and plan.suggested_queries:
                executed = []
                for q in plan.suggested_queries[:3]:
                    try:
                        self.web_engine.learn(q, trigger_reason="anti_bubble_explore")
                        executed.append(q[:50])
                    except Exception as e:
                        _logger.debug("_run_full_cycle 执行失败: %s", e)
                        import traceback; import logging
                        get_logger("anti_filter_bubble").debug('skip: %s', traceback.format_exc()[-120:])
                result["exploration"]["executed_queries"] = executed

        if self.auto_stress_test:
            stress_reports = self.stress_tester.run_stress_test()
            result["stress_test"] = {
                "concepts_tested": len(stress_reports),
                "actions": [r.action for r in stress_reports],
                "any_challenged": any(r.action != "note_only" for r in stress_reports),
            }
            result["actions_taken"].append("stress_test_executed")

        conflicts = self.arbiter.get_conflicting_pairs()
        result["knowledge"] = {
            "total_conflicts": len(conflicts),
            "unresolved": sum(
                1 for c in conflicts
                if self.arbiter.query(c["subject"], c["predicate"]).status.value == "unresolved"
            ),
        }

        result["actions_taken"].extend(diversity_report.recommendations[:3])

        return result

    def _select_mode_for_severity(self, severity: BubbleSeverity) -> ExploreMode:
        return {
            BubbleSeverity.NONE: ExploreMode.CONSERVATIVE,
            BubbleSeverity.MILD: ExploreMode.BALANCED,
            BubbleSeverity.MODERATE: ExploreMode.AGGRESSIVE,
            BubbleSeverity.SEVERE: ExploreMode.ADVERSARIAL,
            BubbleSeverity.CRITICAL: ExploreMode.ADVERSARIAL,
        }.get(severity, ExploreMode.BALANCED)

    def force_break_bubble(self) -> Dict[str, Any]:
        plan = self.explorer.generate_exploration_plan(mode=ExploreMode.ADVERSARIAL)
        result = {
            "action": "forced_bubble_break",
            "queries": plan.suggested_queries,
            "executed": [],
        }

        if self.web_engine:
            for q in plan.suggested_queries[:5]:
                try:
                    self.web_engine.learn(q, trigger_reason="forced_anti_bubble")
                    result["executed"].append(q[:50])
                except Exception as e:
                    _logger.debug("force_break_bubble 执行失败: %s", e)
                    import traceback; import logging
                    get_logger("anti_filter_bubble").debug('skip: %s', traceback.format_exc()[-120:])
        if self.inertia:
            self.inertia.force_agile()
            result["inertia"] = "force_agile"
            self.logger.info("强制破茧: 认知惯性临时降至敏捷模式")

        return result

    def get_health_report(self) -> Dict[str, Any]:
        div = self.monitor.assess()
        stats = self.monitor.get_statistics()
        return {
            "current_bubble_score": div.bubble_score,
            "severity": div.bubble_severity.value,
            "bias_indicators": div.bias_indicators,
            "warnings": div.warnings,
            "recommendations": div.recommendations,
            "history_avg_score": stats["avg_bubble_score"],
            "total_cycles": self._cycle_count,
            "exploration_epsilon": self.explorer._epsilon,
        }


__all__ = [
    "ExploreMode",
    "ExplorationPlan",
    "StressTestReport",
    "ExplorationEngine",
    "CognitiveStressTester",
    "AntiFilterBubbleOrchestrator",
]

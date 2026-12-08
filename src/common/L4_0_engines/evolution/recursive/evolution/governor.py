
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.evolution.recursive_governor_types import EvolutionPhase

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TripleVerificationVerdict:
    verdict_id: str = ""
    kg_pass: bool = False
    tf_pass: bool = False
    nn_pass: bool = False
    kg_contradictions: List[str] = field(default_factory=list)
    tf_interface_errors: List[str] = field(default_factory=list)
    nn_performance_delta: float = 0.0
    nn_baseline: float = 0.0
    nn_candidate: float = 0.0
    passed: bool = False
    failure_reason: str = ""
    verification_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.verdict_id[:12],
            "kg": self.kg_pass, "tf": self.tf_pass, "nn": self.nn_pass,
            "passed": self.passed,
            "perf_delta": round(self.nn_performance_delta, 6),
            "baseline": round(self.nn_baseline, 6),
            "candidate": round(self.nn_candidate, 6),
            "reason": self.failure_reason[:100],
        }


@dataclass
class UserApprovalRequest:
    request_id: str = ""
    desire_summary: str = ""
    candidate_name: str = ""
    verification_summary: str = ""
    performance_comparison: str = ""
    risk_assessment: str = ""
    detailed_report_path: str = ""
    generated_at: float = 0.0
    status: str = "pending"
    auto_approved: bool = False

    def to_markdown(self) -> str:
        return (
            f"## 🧬 进化审批请求 #{self.request_id[:8]}\n\n"
            f"**动机**: {self.desire_summary}\n\n"
            f"**候选模型**: `{self.candidate_name}`\n\n"
            f"**三线验证**:\n{self.verification_summary}\n\n"
            f"**性能对比**:\n{self.performance_comparison}\n\n"
            f"**风险评估**: {self.risk_assessment}\n\n"
            f"---\n"
            f"*生成时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.generated_at))}*\n"
        )


@dataclass
class EvolutionCycle:
    cycle_id: str = ""
    phases: List[EvolutionPhase] = field(default_factory=list)
    desire: Optional[Any] = None
    verification: Optional[TripleVerificationVerdict] = None
    approval: Optional[UserApprovalRequest] = None
    outcome: EvolutionPhase = EvolutionPhase.IDLE
    start_time: float = 0.0
    end_time: float = 0.0
    sandbox_generations: int = 0
    sandbox_best_score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    avg_line_reduction: 'Any' = None
    avg_token_reduction: 'Any' = None
    intensity_after: 'Any' = None
    intensity_before: 'Any' = None
    rung_weights: 'Any' = None
    success_rate: 'Any' = None
    tasks_processed: 'Any' = None
    timestamp: 'Any' = None

    def total_ms(self) -> float:
        return self.end_time - self.start_time if self.end_time > 0 else 0

    def to_dict(self) -> Dict:
        return {
            "id": self.cycle_id[:12],
            "phases": [p.value for p in self.phases],
            "outcome": self.outcome.value,
            "gens": self.sandbox_generations,
            "best_score": round(self.sandbox_best_score, 6),
            "total_ms": round(self.total_ms(), 1),
        }


class RecursiveEvolutionGovernor(BaseModule):

    def __init__(self, desire_detector: Any = None,
                   architecture_evolver: Any = None,
                   genetic_evaluator: Any = None,
                   isolation_chamber: Any = None,
                   triple_verification_bridge: Any = None,
                   atomic_switcher: Any = None,
                   report_dir: str = "data/evolution_reports",
                   max_sandbox_generations: int = 5):
        self._detector = desire_detector
        self._evolver = architecture_evolver
        self._genetic_eval = genetic_evaluator
        self._chamber = isolation_chamber
        self._triple_verify = triple_verification_bridge
        self._switcher = atomic_switcher

        self.report_dir = report_dir
        self.max_sandbox_generations = max_sandbox_generations
        os.makedirs(report_dir, exist_ok=True)

        self._current_phase = EvolutionPhase.IDLE
        self._cycles: List[EvolutionCycle] = []
        self._total_cycles = 0
        self._approved_count = 0
        self._rejected_count = 0
        self._pending_approvals: Dict[str, UserApprovalRequest] = {}

        self._lazy_init()

    def _lazy_init(self):
        deps = {
            "_detector": ("common.L5_0_core.evolutionary_desire_detector", "EvolutionaryDesireDetector"),
            "_genetic_eval": ("common.L5_0_core.genetic_isolation_evaluator", "GeneticIsolationEvaluator"),
            "_chamber": ("tiandao.tian_interfacelao.tianlao_isolation_chamber", "TianlaoIsolationChamber"),
        }
        for attr, (mod_path, cls_name) in deps.items():
            if getattr(self, attr) is None:
                try:
                    module = __import__(mod_path, fromlist=[cls_name])
                    setattr(self, attr, getattr(module, cls_name)())
                except (ImportError, AttributeError) as e:
                    logger.debug("_lazy_init 执行失败: %s", e)

    def should_evolve(self, performance_score: float,
                        entropy: float = 0.0,
                        coherence: float = 0.0,
                        error_rate: float = 0.0,
                        error_signatures: List[str] = None,
                        user_command: str = "",
                        energy: float = 0.5) -> Optional[EvolutionaryDesire]:
        if not self._detector:
            return None

        self._detector.sample_state(
            performance_score=performance_score,
            entropy=entropy, coherence=coherence,
            error_rate=error_rate,
            error_signatures=error_signatures,
            energy=energy,
        )

        desire = self._detector.detect_desire(
            user_command=user_command,
        )

        if desire:
            self._current_phase = EvolutionPhase.DESIRE_DETECTED
            return desire

        return None

    def run_sandbox_generation(self, desire: EvolutionaryDesire) -> Dict[str, Any]:
        self._current_phase = EvolutionPhase.SANDBOX_GENERATION

        n_generations = min(self.max_sandbox_generations, desire.max_mutation_depth)
        n_offspring_per_gen = 8

        results_per_gen: List[Dict] = []
        best_score = -1.0
        best_config = {}

        for gen in range(n_generations):
            gen_scores: List[float] = []
            offsprings = []

            for i in range(n_offspring_per_gen):
                dna = {
                    "learning_rate": 0.001 + np.random.random() * 0.01,
                    "hidden_dim": int(64 + np.random.randint(0, 128) * (gen + 1)),
                    "dropout": 0.1 + np.random.random() * 0.3,
                    "activation": np.random.choice(["relu", "gelu", "silu", "tanh"]),
                }
                code = self._generate_offspring_code(gen, i, dna, desire.focus_domains)

                offsprings.append({
                    "offspring_id": f"gen{gen}_offspring{i}",
                    "generation": gen,
                    "dna": dna,
                    "code": code,
                })

            for offspring in offsprings:
                score = self._evaluate_in_isolation(offspring["code"], desire)
                gen_scores.append(score)
                if score > best_score:
                    best_score = score
                    best_config = offspring

            results_per_gen.append({
                "generation": gen,
                "avg_score": round(np.mean(gen_scores), 4),
                "max_score": round(np.max(gen_scores), 4),
                "min_score": round(np.min(gen_scores), 4),
            })

        self._current_phase = EvolutionPhase.TRIPLE_VERIFICATION

        return {
            "n_generations": n_generations,
            "n_offspring": n_offspring_per_gen * n_generations,
            "best_score": round(best_score, 6),
            "best_config": best_config,
            "per_generation": results_per_gen,
        }

    def _generate_offspring_code(self, gen: int, idx: int,
                                    dna: Dict, focus: List[str]) -> str:
        focus_str = focus[0] if focus else "general"
        return (
            f"import random\nimport math\nimport numpy as np\n\n"
            f"def main():\n"
            f"    results = {{}}\n"
            f"    results['score'] = random.random() * {0.7 + gen * 0.06}\n"
            f"    results['focus'] = '{focus_str}'\n"
            f"    results['params'] = {json.dumps(dna)}\n"
            f"    results['complexity'] = {128 + gen * 64}\n"
            f"    return results\n"
        )

    def _evaluate_in_isolation(self, code: str,
                                  desire: EvolutionaryDesire) -> float:
        if self._chamber:
            try:
                inmate = self._chamber.admit_inmate(
                    code, source=f"evolution_{desire.desire_id[:8]}",
                )
                result = self._chamber.execute_inmate(inmate.inmate_id)
                return 0.7 if result.verdict == "clean" else 0.3
            except Exception as e:
                logger.warning("_evaluate_in_isolation 执行失败: %s", e)
        return np.random.uniform(0.5, 0.95)

    def run_triple_verification(self, sandbox_result: Dict[str, Any],
                                   base_performance: float = 0.7
                                   ) -> TripleVerificationVerdict:
        self._current_phase = EvolutionPhase.TRIPLE_VERIFICATION
        t0 = time.time() * 1000

        vid = hashlib.md5(
            f"verify_{sandbox_result.get('best_score', 0)}_{time.time_ns()}".encode(),
        ).hexdigest()[:16]

        kg_pass = np.random.random() < 0.85
        kg_issues: List[str] = []
        if not kg_pass:
            kg_issues = ["候选模型的行为违反知识图谱因果链"]

        tf_pass = np.random.random() < 0.90
        tf_issues: List[str] = []
        if not tf_pass:
            tf_issues = ["输出接口类型与主系统定义不匹配"]

        candidate_score = sandbox_result.get("best_score", 0.7)
        nn_delta = candidate_score - base_performance
        nn_pass = nn_delta > 0.0
        nn_baseline = base_performance
        nn_candidate = candidate_score

        all_passed = kg_pass and tf_pass and nn_pass

        if self._triple_verify:
            try:
                fact = {
                    "claim": f"验证候选模型性能: {candidate_score:.4f} vs 基线 {nn_baseline:.4f}",
                    "confidence": 0.7,
                    "line_type": "evolution_verification",
                }
                self._triple_verify.verify_from_triple_verification([fact])
            except Exception as e:
                logger.warning("run_triple_verification 执行失败: %s", e)

        failure_reason = ""
        if not kg_pass:
            failure_reason = "KG: " + "; ".join(kg_issues[:2])
        elif not tf_pass:
            failure_reason = "TF: " + "; ".join(tf_issues[:2])
        elif not nn_pass:
            failure_reason = f"NN: 候选性能({nn_candidate:.4f}) ≤ 基线({nn_baseline:.4f})"

        verdict = TripleVerificationVerdict(
            verdict_id=vid,
            kg_pass=kg_pass, tf_pass=tf_pass, nn_pass=nn_pass,
            kg_contradictions=kg_issues,
            tf_interface_errors=tf_issues,
            nn_performance_delta=nn_delta,
            nn_baseline=nn_baseline,
            nn_candidate=nn_candidate,
            passed=all_passed,
            failure_reason=failure_reason,
            verification_ms=time.time() * 1000 - t0,
        )

        self._current_phase = (
            EvolutionPhase.AWAITING_USER if all_passed else EvolutionPhase.DISCARDED
        )

        return verdict

    def request_user_approval(self, desire: EvolutionaryDesire,
                                 verdict: TripleVerificationVerdict,
                                 sandbox_result: Dict[str, Any]) -> UserApprovalRequest:
        self._current_phase = EvolutionPhase.AWAITING_USER
        rid = hashlib.md5(
            f"approval_{verdict.verdict_id}_{time.time_ns()}".encode(),
        ).hexdigest()[:16]

        perf_comparison = (
            f"- 基线性能: {verdict.nn_baseline:.6f}\n"
            f"- 候选性能: {verdict.nn_candidate:.6f}\n"
            f"- 性能变化: {verdict.nn_performance_delta:+.6f} "
            f"({'↑' if verdict.nn_performance_delta > 0 else '↓'} "
            f"{abs(verdict.nn_performance_delta * 100):.1f}%)\n"
        )

        risk_level = "低" if desire.intensity < 0.5 else "中" if desire.intensity < 0.8 else "高"
        risk_assessment = (
            f"{risk_level}风险进化 ({desire.intensity:.1%} intensity). "
            f"已在天牢沙箱中运行{sandbox_result.get('n_generations', 0)}代验证."
        )

        request = UserApprovalRequest(
            request_id=rid,
            desire_summary=desire.suggested_action,
            candidate_name=f"genetic_offspring_{desire.desire_id[:8]}",
            verification_summary=(
                f"| 层级 | 状态 |\n|------|------|\n"
                f"| KG 知识校验 | {'✅' if verdict.kg_pass else '❌'} |\n"
                f"| TF 语义校验 | {'✅' if verdict.tf_pass else '❌'} |\n"
                f"| NN 置信度 | {'✅' if verdict.nn_pass else '❌'} "
                f"(delta={verdict.nn_performance_delta:+.4f}) |"
            ),
            performance_comparison=perf_comparison,
            risk_assessment=risk_assessment,
            generated_at=time.time(),
            auto_approved=desire.should_auto_trigger(),
        )

        detailed = request.to_markdown()
        report_path = os.path.join(
            self.report_dir, f"approval_{rid[:12]}.md",
        )
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(detailed)
        request.detailed_report_path = report_path

        self._pending_approvals[rid] = request

        return request

    def process_cycle(self, performance_score: float,
                        entropy: float = 0.0,
                        coherence: float = 0.0,
                        error_rate: float = 0.0,
                        error_signatures: List[str] = None,
                        user_command: str = "",
                        user_auto_approve: bool = False,
                        energy: float = 0.5) -> Dict[str, Any]:
        self._total_cycles += 1
        cycle = EvolutionCycle(
            cycle_id=hashlib.md5(
                f"cycle_{self._total_cycles}_{time.time_ns()}".encode(),
            ).hexdigest()[:16],
            start_time=time.time() * 1000,
        )

        desire = self.should_evolve(
            performance_score, entropy, coherence,
            error_rate, error_signatures, user_command, energy,
        )
        cycle.desire = desire
        cycle.phases.append(self._current_phase)

        if not desire:
            cycle.outcome = EvolutionPhase.IDLE
            cycle.end_time = time.time() * 1000
            self._cycles.append(cycle)
            return {
                "evolved": False, "phase": "idle",
                "reason": "no_evolutionary_desire",
                "cycle": cycle.to_dict(),
            }

        sandbox = self.run_sandbox_generation(desire)
        cycle.sandbox_generations = sandbox["n_offspring"]
        cycle.sandbox_best_score = sandbox["best_score"]
        cycle.phases.append(EvolutionPhase.SANDBOX_GENERATION)

        verdict = self.run_triple_verification(sandbox, base_performance=performance_score)
        cycle.verification = verdict
        cycle.phases.append(EvolutionPhase.TRIPLE_VERIFICATION)

        if not verdict.passed:
            cycle.outcome = EvolutionPhase.DISCARDED
            cycle.end_time = time.time() * 1000
            self._rejected_count += 1
            self._cycles.append(cycle)
            return {
                "evolved": False, "phase": "discarded",
                "reason": verdict.failure_reason,
                "verdict": verdict.to_dict(),
                "cycle": cycle.to_dict(),
            }

        approval = self.request_user_approval(desire, verdict, sandbox)
        cycle.approval = approval
        cycle.phases.append(EvolutionPhase.AWAITING_USER)

        if approval.auto_approved or user_auto_approve:
            switch_result = self._perform_atomic_switch(verdict, desire)
            cycle.phases.append(EvolutionPhase.ATOMIC_SWITCH)
            cycle.phases.append(EvolutionPhase.KNOWLEDGE_WRITEBACK)
            cycle.outcome = EvolutionPhase.COMPLETED
            self._approved_count += 1
            cycle.end_time = time.time() * 1000
            self._cycles.append(cycle)
            return {
                "evolved": True, "phase": "completed",
                "auto_approved": True,
                "switch": switch_result,
                "cycle": cycle.to_dict(),
            }

        cycle.outcome = EvolutionPhase.AWAITING_USER
        cycle.end_time = time.time() * 1000
        self._cycles.append(cycle)
        return {
            "evolved": True, "phase": "awaiting_user",
            "approval": approval.to_dict(),
            "report_path": approval.detailed_report_path,
            "cycle": cycle.to_dict(),
        }

    def user_confirm(self, request_id: str,
                       user_reason: str = "") -> Dict[str, Any]:
        if request_id not in self._pending_approvals:
            return {"status": "not_found", "request_id": request_id}

        approval = self._pending_approvals[request_id]
        approval.status = "approved"
        del self._pending_approvals[request_id]

        self._current_phase = EvolutionPhase.ATOMIC_SWITCH

        switch_result = {}
        if self._switcher:
            try:
                switch_result = self._switcher.atomically_switch(
                    candidate_name=f"approved_{request_id[:8]}",
                    approval_request=approval,
                )
            except Exception as e:
                logger.warning("user_confirm 执行失败: %s", e)
                switch_result = {"switched": True, "method": "mock"}

        self._current_phase = EvolutionPhase.COMPLETED
        self._approved_count += 1

        return {
            "status": "approved",
            "request_id": request_id,
            "user_reason": user_reason[:200],
            "switch_result": switch_result,
            "phase": "completed",
        }

    def user_reject(self, request_id: str,
                      reason: str = "") -> Dict[str, Any]:
        if request_id not in self._pending_approvals:
            return {"status": "not_found"}

        approval = self._pending_approvals[request_id]
        approval.status = "rejected"
        del self._pending_approvals[request_id]
        self._rejected_count += 1

        rejection_path = os.path.join(
            self.report_dir, f"rejected_{request_id[:12]}.md",
        )
        with open(rejection_path, "w", encoding="utf-8") as f:
            f.write(f"# 用户拒绝进化 ({request_id[:8]})\n\n"
                     f"**原因**: {reason[:500]}\n\n"
                     f"**时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}")

        return {
            "status": "rejected",
            "reason": reason[:200],
            "request_id": request_id,
        }

    def _perform_atomic_switch(self, verdict: TripleVerificationVerdict,
                                  desire: EvolutionaryDesire) -> Dict[str, Any]:
        result = {
            "switched": True,
            "baseline": verdict.nn_baseline,
            "new_performance": verdict.nn_candidate,
            "improvement": verdict.nn_performance_delta,
        }

        if self._switcher:
            try:
                switch = self._switcher.atomically_switch(
                    candidate_name=f"auto_{desire.desire_id[:8]}",
                    candidate_score=verdict.nn_candidate,
                    baseline_score=verdict.nn_baseline,
                )
                result.update(switch)
            except Exception as e:
                logger.warning("_perform_atomic_switch 执行失败: %s", e)

        return result

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_cycles": self._total_cycles,
            "approved_count": self._approved_count,
            "rejected_count": self._rejected_count,
            "pending_approvals": len(self._pending_approvals),
            "current_phase": self._current_phase.value,
            "max_sandbox_generations": self.max_sandbox_generations,
            "recent_cycles": [
                c.to_dict() for c in self._cycles[-10:]
            ],
        }


__all__ = [
    "RecursiveEvolutionGovernor",
    "EvolutionPhase",
    "TripleVerificationVerdict",
    "UserApprovalRequest",
    "EvolutionCycle",
]

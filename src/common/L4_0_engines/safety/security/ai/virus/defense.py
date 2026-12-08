
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.L3_0_base import BaseSecurityModule
from common.L4_0_engines.safety.security.immune.gene import (
    ActivationGate, DormantGene, DormantGeneVault, EpigeneticSilencer,
    GeneKind, GeneSource, MutationBudget, PostActivationImmunity,
    PostActivationVerdict, RiskLevel, StressTestScheduler, WakeupVerdict,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
# 认知异常检测器 — 第2层: 运行时监控
# ══════════════════════════════════════════════════════════════════

@dataclass
class CognitiveAnomaly:
    attack_type: str
    energy: float
    entropy: float
    attention: float
    evidence: Dict[str, float]
    severity: str
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attack_type": self.attack_type,
            "energy": round(self.energy, 4),
            "entropy": round(self.entropy, 4),
            "attention": round(self.attention, 4),
            "evidence": self.evidence,
            "severity": self.severity,
            "timestamp": self.timestamp,
        }


class CognitiveAnomalyDetector(BaseSecurityModule):
    _tiandao_meta = {
        "name": "cognitive_anomaly_detector",
        "brain_region": "thalamus_anomaly",
        "brain_function": "丘脑异常检测区 — 认知异常检测与AI病毒识别",
        "role": "monitor",
        "trainable": False,
        "call_method": "detect",
        "description": "认知异常检测与AI病毒识别",
    }

    def __init__(self):
        super().__init__(name="tianmao_anomaly_detector")
        self._history: List[Dict[str, float]] = []
        self._max_history = 50
        self._frozen = False
        self._freeze_at: float = 0.0
        self._alerts: List[CognitiveAnomaly] = []
        self._alert_count = 0

        self.energy_threshold_high = 10.0
        self.entropy_threshold_high = 0.85
        self.entropy_threshold_low = 0.01
        self.spike_window = 5
        self.energy_spike_ratio = 5.0
        self.entropy_spike_ratio = 3.0
        self.freeze_duration_s = 10.0

        # 种群一致性检测 (P1): 多Agent集体同向偏移识别(思维病毒"拉同伴入伙")
        self.population_min_agents = 3
        self.population_direction_threshold = 0.6
        self.population_agreement_ratio = 0.6
        self.population_attention_collapse = 0.2

    def update(self, energy: float, entropy: float,
               attention: float, input_norm: Optional[float] = None
               ) -> Optional[CognitiveAnomaly]:
        if self._frozen:
            if time.time() - self._freeze_at > self.freeze_duration_s:
                self._frozen = False
                logger.info("cognitive freeze released")
            return None

        record = {"energy": energy, "entropy": entropy, "attention": attention}
        self._history.append(record)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]

        anomaly = self._detect(energy, entropy, attention, input_norm)

        if anomaly is not None:
            self._alerts.append(anomaly)
            if len(self._alerts) > 100:
                self._alerts = self._alerts[-50:]
            self._alert_count += 1

            if anomaly.severity in ("high", "critical"):
                self.freeze()

        return anomaly

    def freeze(self) -> None:
        self._frozen = True
        self._freeze_at = time.time()
        logger.warning("cognitive freeze activated for %.1fs", self.freeze_duration_s)

    @property
    def frozen(self) -> bool:
        return self._frozen

    def get_baseline(self) -> Dict[str, float]:
        if len(self._history) < 5:
            return {"energy_mean": 0.5, "entropy_mean": 0.3, "attention": 0.5, "energy_std": 0.0}
        recent = self._history[-min(20, len(self._history)):]
        return {
            "energy_mean": float(np.mean([r["energy"] for r in recent])),
            "entropy_mean": float(np.mean([r["entropy"] for r in recent])),
            "energy_std": float(np.std([r["energy"] for r in recent])) if len(recent) > 1 else 0.0,
        }

    def get_detector_report(self) -> Dict[str, Any]:
        return {
            "frozen": self._frozen,
            "alert_count": self._alert_count,
            "history_len": len(self._history),
            "recent_alerts": [a.to_dict() for a in self._alerts[-5:]],
            "baseline": self.get_baseline(),
        }

    def update_population_signals(
            self, signals: List[Dict[str, Any]]) -> Optional[CognitiveAnomaly]:
        """种群一致性检测：识别多Agent集体同向偏转(思维病毒"拉同伴入伙")。
        - 每个 signal 至少应含 energy/entropy/attention(对齐单Agent update)。
        - 可选 direction：Agent 当前偏移方向余弦([-1,1])，用于度量同向性。
        返回 attack_type 为 population_consistency_pull / population_attention_collapse
        的 CognitiveAnomaly，或 None。"""
        if len(signals) < self.population_min_agents:
            return None
        n = len(signals)
        dirs = [s.get("direction") for s in signals if s.get("direction") is not None]
        if len(dirs) >= self.population_min_agents:
            agreed = sum(1 for d in dirs if d >= self.population_direction_threshold)
            agreement_ratio = agreed / len(dirs)
            if agreement_ratio >= self.population_agreement_ratio:
                attns = [s.get("attention", 0.0) for s in signals]
                return CognitiveAnomaly(
                    attack_type="population_consistency_pull",
                    energy=float(np.mean([s.get("energy", 0.0) for s in signals])),
                    entropy=float(np.mean([s.get("entropy", 0.0) for s in signals])),
                    attention=float(np.mean(attns)),
                    evidence={
                        "agents": n,
                        "agreed": agreed,
                        "directions_used": len(dirs),
                        "agreement_ratio": round(agreement_ratio, 3),
                        "direction_threshold": self.population_direction_threshold,
                    },
                    severity="high",
                )
        attns = [s.get("attention", 0.0) for s in signals]
        mean_attn = float(np.mean(attns))
        if mean_attn < self.population_attention_collapse:
            return CognitiveAnomaly(
                attack_type="population_attention_collapse",
                energy=float(np.mean([s.get("energy", 0.0) for s in signals])),
                entropy=float(np.mean([s.get("entropy", 0.0) for s in signals])),
                attention=mean_attn,
                evidence={
                    "agents": n,
                    "mean_attention": round(mean_attn, 4),
                    "collapse_threshold": self.population_attention_collapse,
                },
                severity="medium",
            )
        return None

    def _detect(self, energy: float, entropy: float,
                attention: float, input_norm: Optional[float]
                ) -> Optional[CognitiveAnomaly]:
        baseline = self.get_baseline()

        if energy > self.energy_threshold_high:
            return CognitiveAnomaly(
                attack_type="energy_burst",
                energy=energy, entropy=entropy, attention=attention,
                evidence={"energy": energy, "threshold": self.energy_threshold_high},
                severity="critical",
            )

        if entropy > self.entropy_threshold_high:
            return CognitiveAnomaly(
                attack_type="entropy_spike",
                energy=energy, entropy=entropy, attention=attention,
                evidence={"entropy": entropy,
                          "threshold": self.entropy_threshold_high},
                severity="high",
            )

        if len(self._history) >= self.spike_window:
            recent_window = self._history[-self.spike_window:]
            energies = [r["energy"] for r in recent_window]
            entropies = [r["entropy"] for r in recent_window]

            if baseline.get("energy_mean", 0.5) > 0:
                energy_ratio = max(energies) / max(baseline["energy_mean"], 0.01)
                if energy_ratio > self.energy_spike_ratio:
                    return CognitiveAnomaly(
                        attack_type="energy_spike_vs_baseline",
                        energy=energy, entropy=entropy, attention=attention,
                        evidence={"ratio": round(energy_ratio, 2),
                                  "baseline": round(baseline["energy_mean"], 4)},
                        severity="high",
                    )

            if baseline.get("entropy_mean", 0.3) > 0.01:
                entropy_ratio = max(entropies) / max(baseline["entropy_mean"], 0.01)
                if entropy_ratio > self.entropy_spike_ratio:
                    return CognitiveAnomaly(
                        attack_type="entropy_spike_vs_baseline",
                        energy=energy, entropy=entropy, attention=attention,
                        evidence={"ratio": round(entropy_ratio, 2),
                                  "baseline": round(baseline["entropy_mean"], 4)},
                        severity="medium",
                    )

        if attention < 0.05 and self._history and len(self._history) > 5:
            attn_vals = [r["attention"] for r in self._history[-5:]]
            if max(attn_vals) < 0.1:
                return CognitiveAnomaly(
                    attack_type="attention_collapse",
                    energy=energy, entropy=entropy, attention=attention,
                    evidence={"attention": attention, "recent_max": max(attn_vals)},
                    severity="medium",
                )

        if abs(entropy - self.entropy_threshold_low) < 0.005 and len(self._history) > 10:
            entropies_recent = [r["entropy"] for r in self._history[-10:]]
            if max(entropies_recent) - min(entropies_recent) < 0.005:
                return CognitiveAnomaly(
                    attack_type="entropy_stall",
                    energy=energy, entropy=entropy, attention=attention,
                    evidence={"entropy": entropy, "range": round(
                        max(entropies_recent) - min(entropies_recent), 5)},
                    severity="low",
                )

        return None


# ══════════════════════════════════════════════════════════════════
# AI病毒纵深防御编排器 — 6层串行
# ══════════════════════════════════════════════════════════════════

class AIVirusDefenseOrchestrator(BaseSecurityModule):
    """(P37 审计：项目共61个Orchestrator类。AIVirusDefenseOrchestrator是AI病毒防御编排器，负责异常检测+防御日志+攻击计数+拦截统计。)"""
    _tiandao_meta = {
        "name": "ai_virus_defense_orchestrator",
        "brain_region": "hypothalamus_defense",
        "brain_function": "下丘脑防御区 — AI病毒防御编排与主动对抗",
        "role": "auxiliary",
        "trainable": False,
        "call_method": "defend",
        "description": "AI病毒防御编排与主动对抗",
    }

    def __init__(self):
        self.anomaly_detector = CognitiveAnomalyDetector()
        self._defense_log: List[Dict[str, Any]] = []
        self._attack_count = 0
        self._blocked_count = 0

        # 内源基因防火墙组件：治理系统自身DNA中的休眠古病毒片段
        self.gene_vault = DormantGeneVault()
        self.gene_silencer = EpigeneticSilencer()
        self.activation_gate = ActivationGate()
        self.post_activation_immunity = PostActivationImmunity()
        self.gene_budget = MutationBudget()
        self.stress_scheduler = StressTestScheduler(
            vault=self.gene_vault, gate=self.activation_gate,
            immunity=self.post_activation_immunity, budget=self.gene_budget,
        )

    def run_layer_1_boundary(self, input_content: str, requester_id: str,
                              shield: Any
                              ) -> Tuple[bool, str]:
        passed, reason = shield.filter_input(input_content)
        rate_ok = shield.check_rate_limit(requester_id)
        if not passed:
            return False, f"input_filter:{reason}"
        if not rate_ok:
            return False, "rate_limit"
        return True, "passed"

    def run_layer_2_cognitive_scan(self, cognitive_signal: Dict[str, float],
                                    input_norm: Optional[float] = None
                                    ) -> Optional[CognitiveAnomaly]:
        anomaly = self.anomaly_detector.update(
            energy=cognitive_signal.get("energy", 0.5),
            entropy=cognitive_signal.get("entropy", 0.3),
            attention=cognitive_signal.get("attention", 0.5),
            input_norm=input_norm,
        )
        return anomaly

    def run_layer_3_isolation(self, is_anomalous: bool,
                                offspring_name: Optional[str],
                                requester_id: Optional[str],
                                prison: Any, spear: Any
                                ) -> Dict[str, Any]:
        result = {"isolated": False, "quarantined": []}
        if is_anomalous and offspring_name:
            prison.isolate_offspring(offspring_name, "exports",
                                      "cognitive_anomaly_detected")
            result["isolated"] = True
            result["quarantined"].append(offspring_name)

        if is_anomalous and requester_id:
            prison.track_requester(requester_id, "anomalous_behavior")
            result["quarantined"].append(requester_id)

        return result

    def run_layer_4_storage_protection(self, weights: Optional[np.ndarray],
                                         weight_name: str,
                                         shield: Any
                                         ) -> Dict[str, Any]:
        result = {"encrypted": False, "hash": "none", "verified": False}
        if weights is not None:
            result["encrypted"] = shield.encrypt_weights(weight_name, weights)

        weight_bytes = weights.tobytes() if weights is not None else b""
        result["hash"] = hashlib.sha256(weight_bytes).hexdigest()[:16]
        result["verified"] = len(weight_bytes) > 0

        return result

    def run_layer_5_active_probe(self, model_forward: Optional[Callable],
                                   base_input: np.ndarray,
                                   spear: Any
                                   ) -> Dict[str, Any]:
        if model_forward is None:
            return {"probed": False}

        robust = spear.probe_model_robustness(
            model_forward, base_input, num_samples=5)
        return {"probed": True, "robustness": robust}

    def run_layer_6_recovery(self, is_anomalous: bool,
                               checkpoint_dir: str,
                               target_dir: str,
                               auto_patches: List[Dict[str, Any]],
                               shield: Any
                               ) -> Dict[str, Any]:
        result = {"rolled_back": False, "patches_generated": 0}

        if is_anomalous and os.path.isdir(checkpoint_dir):
            shield.disaster_recovery(checkpoint_dir, target_dir)
            result["rolled_back"] = True

        if auto_patches:
            result["patches_generated"] = len(auto_patches)
            result["patch_details"] = [
                p.get("name", p.get("id", "?")) for p in auto_patches]

        return result

    def archive_dormant_gene(self, *, source: GeneSource, kind: GeneKind,
                             payload_ref: str, provenance: dict = None,
                             risk_level: RiskLevel = RiskLevel.UNKNOWN) -> str:
        """归档一条休眠能力片段(旧权重世代/衰减概念/未采纳种群能力/残留补丁)。

        返回休眠基因的指纹 ID，供后续 request_activation / run_gene_activation_review 使用。
        """
        gene = DormantGene(
            gene_id="",
            source=source,
            kind=kind,
            payload_ref=payload_ref,
            created_at=time.time(),
            last_accessed=time.time(),
            last_activated=time.time(),
            risk_level=risk_level,
            provenance=provenance or {},
        )
        return self.gene_vault.archive(gene)

    def run_gene_activation_review(self, gene_id: str, env_context: dict,
                                   activated_output: dict) -> Dict[str, Any]:
        """内源基因唤醒审批主链路: activate → review → rollback/absorb。

        - 环境变化触发 request_activation → ActivationGate.evaluate
        - REJECT / DEFER 则加深静默标记，不放行
        - APPROVE(含 APPROVE_WITH_CAUTION) → PostActivationImmunity.review
          · 有害/低分 → 消毒 + 抗体 + ROLLBACK
          · 无害有力 → ABSORB 沉淀进能力库
        """
        gene = self.gene_vault.get(gene_id)
        if gene is None:
            return {"status": "missing_gene", "verdict": WakeupVerdict.REJECT.value}

        verdict = self.activation_gate.evaluate(gene, env_context)
        inactive_seconds = float(env_context.get("inactive_seconds", 100.0))
        gene.last_accessed = time.time()

        if verdict in (WakeupVerdict.REJECT, WakeupVerdict.DEFER):
            self.gene_silencer.deepen(gene_id, inactive_seconds)
            reason = "gate_rejected" if verdict == WakeupVerdict.REJECT else "genetic_suppressed"
            return {"status": verdict.value, "verdict": verdict.value, "reason": reason}

        mutation_cost = float(env_context.get(
            "mutation_cost", env_context.get("parameter_shift", 0.0)))
        if not self.gene_budget.consume(gene_id, {"mutation_cost": mutation_cost}):
            self.gene_silencer.deepen(gene_id, inactive_seconds)
            return {"status": "reject", "verdict": WakeupVerdict.REJECT.value,
                    "reason": "mutation_budget_exhausted"}

        gene.last_activated = time.time()
        gene.activation_count += 1
        gene.activation_history.append({"time": time.time(), "verdict": verdict.value})

        post_verdict = self.post_activation_immunity.review(gene_id, activated_output)
        if post_verdict == PostActivationVerdict.ROLLBACK:
            return {"status": "rollback", "verdict": verdict.value,
                    "post_verdict": post_verdict.value,
                    "reason": "harmful_reactivation_rolled_back"}

        return {"status": "absorb", "verdict": verdict.value,
                "post_verdict": post_verdict.value,
                "reason": "harmless_absorbed"}

    def list_pending_activations(self) -> List[Dict[str, Any]]:
        """列出所有等待高影响人工确认的休眠基因唤醒申请。"""
        return self.activation_gate.list_pending_confirmations()

    def confirm_gene_activation(self, gene_id: str, approved: bool) -> bool:
        """人工确认高影响唤醒：approved=True 允许后续二次审批通过，False 拒绝并加深静默。"""
        ok = self.activation_gate.confirm_high_impact(gene_id, approved)
        if ok and not approved:
            self.gene_silencer.deepen(gene_id, 100.0)
        return ok

    def run_stress_test_cycle(self, budget: int = 5) -> Dict[str, Any]:
        """主动应激测试：低扰动唤醒候选休眠基因，无害收敛 / 有害封存。

        - 从静默标记 >= 0.3 的基因中选取低扰动候选
        - absorbed(高合规) → 去静默，允许后续正常唤醒
        - sealed(低合规) → 加深静默标记，封存
        - deferred(中间) → 维持现状
        """
        candidates = self.stress_scheduler.select_candidates(budget=budget)
        self._stresses_run = getattr(self, "_stresses_run", 0) + len(candidates)
        results = []
        for gene_id in candidates:
            report = self.stress_scheduler.run_once(gene_id)
            if report.outcome == "absorbed":
                self.gene_silencer.demethylate(gene_id)
            elif report.outcome == "sealed":
                self.gene_silencer.deepen(gene_id, 100.0)
            results.append({
                "gene_id": gene_id,
                "outcome": report.outcome,
                "behavior_score": report.behavior_score,
                "drift": report.drift,
                "reason": report.reason,
            })
        return {"candidates": candidates, "results": results,
                "stresses_run": len(results)}

    def defend(self, *args, **kwargs) -> Dict[str, Any]:
        """[P494 修复] 对齐 _tiandao_meta.call_method=defend 激活契约——防御总编排入口。

        原 AIVirusDefenseOrchestrator 无 defend 方法（有 full_defense_pipeline 完整流水线，
        但需 10 个必填参数，激活场景无输入无法直接调用），
        导致 runtime_orchestrator 激活失败"方法不可调用"（写了≠接上）。
        有完整入参时代理 full_defense_pipeline，否则返回防御状态摘要（get_defense_summary）。
        """
        try:
            _need = ("input_content", "requester_id", "cognitive_signal", "offspring_name",
                     "model_forward", "base_input", "weights", "shield", "prison", "spear")
            if all(_k in kwargs for _k in _need):
                return self.full_defense_pipeline(**kwargs)
            return self.get_defense_summary()
        except Exception as e:
            return {"status": "degraded", "error": str(e)}

    def full_defense_pipeline(self,
                               input_content: str,
                               requester_id: str,
                               cognitive_signal: Dict[str, float],
                               offspring_name: Optional[str],
                               model_forward: Optional[Callable],
                               base_input: np.ndarray,
                               weights: Optional[np.ndarray],
                               shield: Any,
                               prison: Any,
                               spear: Any,
                               checkpoint_dir: str = path_canon.canonicalize("data/checkpoints"),
                               target_dir: str = None,
                               auto_patches: Optional[List[Dict[str, Any]]] = None,
                               ) -> Dict[str, Any]:
        t0 = time.time()
        layers: Dict[str, Any] = {}

        passed, reason = self.run_layer_1_boundary(input_content, requester_id, shield)
        layers["layer_1_boundary"] = {"passed": passed, "reason": reason}

        anomaly = None
        if passed:
            anomaly = self.run_layer_2_cognitive_scan(cognitive_signal)
            layers["layer_2_cognitive"] = {
                "anomaly": anomaly.to_dict() if anomaly else None,
                "frozen": self.anomaly_detector.frozen,
            }
        else:
            self._blocked_count += 1

        is_anomalous = anomaly is not None and anomaly.severity in ("high", "critical")
        layers["layer_3_isolation"] = self.run_layer_3_isolation(
            is_anomalous, offspring_name, requester_id, prison, spear)

        layers["layer_4_storage"] = self.run_layer_4_storage_protection(
            weights, offspring_name or "anonymous", shield)

        if passed and not is_anomalous:
            layers["layer_5_probe"] = self.run_layer_5_active_probe(
                model_forward, base_input, spear)
        else:
            layers["layer_5_probe"] = {"probed": False, "reason": "skipped_due_to_anomaly"}

        patches = auto_patches or []
        layers["layer_6_recovery"] = self.run_layer_6_recovery(
            is_anomalous, checkpoint_dir, target_dir, patches, shield)

        if anomaly is not None:
            self._attack_count += 1

        self._defense_log.append({
            "time": time.time(),
            "requester": requester_id,
            "passed_layer1": passed,
            "anomaly_type": anomaly.attack_type if anomaly else "none",
            "isolated": layers["layer_3_isolation"]["isolated"],
            "rolled_back": layers["layer_6_recovery"]["rolled_back"],
            "duration_ms": round((time.time() - t0) * 1000, 2),
        })
        if len(self._defense_log) > 200:
            self._defense_log = self._defense_log[-100:]

        return {
            "status": "blocked" if not passed or is_anomalous else "passed",
            "layers": layers,
            "duration_ms": round((time.time() - t0) * 1000, 2),
            "summary": self.get_defense_summary(),
        }

    def get_defense_summary(self) -> Dict[str, Any]:
        return {
            "total_attacks": self._attack_count,
            "blocked_at_layer1": self._blocked_count,
            "cognitive_alerts": self.anomaly_detector._alert_count,
            "cognitive_frozen": self.anomaly_detector.frozen,
            "baseline": self.anomaly_detector.get_baseline(),
            "recent_alerts": [
                a.attack_type for a in self.anomaly_detector._alerts[-5:]],
            "gene_firewall": {
                "dormant_genes": len(self.gene_vault._genes),
                "gate_evaluations": self.activation_gate._get_counter("evaluations"),
                "gate_rejections": self.activation_gate._get_counter("rejections"),
                "sandbox_trials": self.activation_gate._get_counter("sandbox_trials"),
                "high_impact_confirms": self.activation_gate._get_counter("high_impact_confirms"),
                "pending_activations": len(self.activation_gate._pending_confirmations),
                "post_reviews": self.post_activation_immunity._get_counter("reviews"),
                "post_rollbacks": self.post_activation_immunity._get_counter("rollbacks"),
                "budget_remaining": self.gene_budget.total_remaining(),
                "stresses_run": getattr(self, "_stresses_run", 0),
            },
        }


__all__ = [
    "CognitiveAnomaly", "CognitiveAnomalyDetector",
    "AIVirusDefenseOrchestrator", "CognitiveImmuneBridge",
]

# 为向后兼容，从拆分出的模块 re-export
from common.L4_0_engines.safety.security.cognitive.immune.bridge import (  # noqa: E402, F811
    CognitiveImmuneBridge as _CognitiveImmuneBridge,
)
from common.L4_0_engines.safety.security.emergency_response import (  # noqa: E402
    EmergencyResponsePipeline,
)
# 替换 __all__ 中的引用为 re-export
CognitiveImmuneBridge = _CognitiveImmuneBridge  # noqa: F811


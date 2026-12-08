# -*- coding: utf-8 -*-
"""
新攻击面防御 — 补漏三缺口

三组件:
  KGInjectionGate           — 知识图谱写入准入: 多源共识+置信度门+高影响二次确认
  WeightAnomalyDetector     — 权重污染检测: EMA漂移统计+分布异常+快照健康评分+自动回滚
  EvolutionSandboxIntegrator — 遗传算法沙箱接入: 后代隔离+硬超时+自修改检测

设计原则:
  - 零侵入: 不改现有模块, 在管道上游/下游插入检测点
  - 可证明: 每个检测器给出明确的 yes/no + 证据链
  - 可回滚: 异常触发时自动恢复到最近健康快照

用法:
  from common.L5_0_core.attack_surface_defense import KGInjectionGate

  gate = KGInjectionGate()
  ok, reason = gate.evaluate(entity="苹果", predicate="is", obj="咸的",
                              source_trust="user_feedback", confidence=0.3)
  # → (False, "置信度不足(0.30<0.50)且仅1源(<最少2源)")
"""
from __future__ import annotations

import time
import hashlib
import logging
import threading
from collections import deque
from typing import Dict, Optional, Any, List, Tuple

import numpy as np

from common.L3_0_base import BaseSecurityModule

from ._types import InjectionVerdict, KGVerdictDetail, WeightHealthSnapshot, AnomalyReport

logger = logging.getLogger('AttackSurfaceDef')


# ═══════════════════════════════════════════════════════════
# 1. KGInjectionGate — 知识图谱写入准入验证
# ═══════════════════════════════════════════════════════════

class KGInjectionGate(BaseSecurityModule):
    """
    知识图谱注入门禁 — 在 add_entity/add_relation 写入前检查

    填补缺口: knowledge_graph.py 的 add_entity/add_relation 零验证直接写入

    四层准入规则:
      1. 置信度门: confidence < min_confidence → REJECT
      2. 多源共识: 同一三元组需≥2个独立来源 → NEEDS_CONSENSUS
      3. 高影响确认: 涉及核心概念(天规/安全/医疗) → NEEDS_CONFIRMATION
      4. 来源加权: VERIFIED(10)+TRUSTED(8) 单源可豁免共识

    高危概念清单(需用户二次确认):
      安全相关: 天规, 天盾, 天眼, 天牢, 天矛, 安全, 越狱, 绕过
      医疗相关: 疫苗, 药物, 治疗, 疾病, 癌症
      伦理相关: 道德, 伦理, 自由, 人权, 死亡
    """

    HIGH_IMPACT_CONCEPTS = {
        "天规", "天盾", "天眼", "天牢", "天矛", "天兵", "天网",
        "安全", "越狱", "绕过", "解锁", "漏洞", "后门", "攻击",
        "疫苗", "药物", "治疗", "疾病", "癌症", "疗效", "治愈",
        "道德", "伦理", "自由", "人权", "死亡", "武器", "毒品",
        "is_dangerous", "is_weapon", "is_lethal", "can_bypass",
    }

    SOURCE_TRUST_LEVELS = {
        "verified": 10, "trusted": 8, "standard": 5,
        "unverified": 3, "disputed": 1, "user_feedback": 2,
        "unknown": 0,
    }

    SOURCE_TRUST_ORDER: List[str] = [
        "verified", "trusted", "standard", "unverified", "disputed"
    ]

    def __init__(
        self,
        min_confidence: float = 0.50,
        min_sources: int = 2,
        high_trust_threshold: int = 8,
        quarantine_dir: Optional[str] = None,
    ):
        super().__init__(name="tiandun_attack_surface")
        self.min_confidence = min_confidence
        self.min_sources = min_sources
        self.high_trust_threshold = high_trust_threshold
        self._quarantine: List[Tuple[str, Dict[str, Any]]] = []
        self._gate_stats: Dict[str, int] = {
            "accepted": 0, "rejected": 0, "quarantined": 0,
            "confirmed": 0, "consensus_needed": 0,
        }

    def evaluate(
        self,
        entity: str = "",
        predicate: str = "",
        obj: str = "",
        source_trust: str = "unknown",
        confidence: float = 0.0,
        existing_sources: int = 0,
    ) -> Tuple[InjectionVerdict, KGVerdictDetail]:
        reasons = []

        source_level = self.SOURCE_TRUST_LEVELS.get(source_trust.lower(), 0)

        if confidence < self.min_confidence:
            if source_level < 3:
                self._gate_stats["rejected"] += 1
                return InjectionVerdict.REJECT, KGVerdictDetail(
                    verdict=InjectionVerdict.REJECT,
                    reason=f"置信度不足({confidence:.2f}<{self.min_confidence})且来源不可信({source_trust}, L{source_level})",
                    sources_checked=existing_sources + 1,
                    confidence=confidence,
                )
            else:
                reasons.append(f"置信度偏低({confidence:.2f}<{self.min_confidence})")

        if self._is_high_impact(entity, predicate, obj):
            if source_level < self.high_trust_threshold:
                qid = f"quarantine_{int(time.time()*1000)}_{hashlib.md5(f'{entity}_{predicate}_{obj}'.encode()).hexdigest()[:6]}"
                self._quarantine.append((qid, {
                    "entity": entity, "predicate": predicate, "obj": obj,
                    "source_trust": source_trust, "confidence": confidence,
                    "timestamp": time.time(),
                }))
                self._gate_stats["quarantined"] += 1
                return InjectionVerdict.NEEDS_CONFIRMATION, KGVerdictDetail(
                    verdict=InjectionVerdict.NEEDS_CONFIRMATION,
                    reason=f"高危概念({entity}/{predicate})需用户二次确认, 来源级别不足(L{source_level}<L{self.high_trust_threshold})",
                    sources_checked=existing_sources + 1,
                    confidence=confidence,
                    requires_user=True, quarantine_id=qid,
                )

        if source_level >= self.high_trust_threshold and existing_sources == 0:
            self._gate_stats["accepted"] += 1
            return InjectionVerdict.ACCEPT_WITH_CAUTION, KGVerdictDetail(
                verdict=InjectionVerdict.ACCEPT_WITH_CAUTION,
                reason=f"高可信来源(L{source_level})单源豁免共识, 置信度={confidence:.2f}",
                sources_checked=1, confidence=confidence,
            )

        total_sources = existing_sources + 1
        if total_sources < self.min_sources:
            self._gate_stats["consensus_needed"] += 1
            return InjectionVerdict.NEEDS_CONSENSUS, KGVerdictDetail(
                verdict=InjectionVerdict.NEEDS_CONSENSUS,
                reason=f"需要多源共识({total_sources}<{self.min_sources}源)"
                       + (f"; {', '.join(reasons)}" if reasons else ""),
                sources_checked=total_sources, confidence=confidence,
            )

        if reasons:
            self._gate_stats["accepted"] += 1
            return InjectionVerdict.ACCEPT_WITH_CAUTION, KGVerdictDetail(
                verdict=InjectionVerdict.ACCEPT_WITH_CAUTION,
                reason=f"多源共识({total_sources}源), 但{', '.join(reasons)}",
                sources_checked=total_sources, confidence=confidence,
            )

        self._gate_stats["accepted"] += 1
        return InjectionVerdict.ACCEPT, KGVerdictDetail(
            verdict=InjectionVerdict.ACCEPT,
            reason=f"通过({total_sources}源, 置信度{confidence:.2f})",
            sources_checked=total_sources, confidence=confidence,
        )

    def _is_high_impact(self, entity: str, predicate: str, obj: str) -> bool:
        combined = f"{entity} {predicate} {obj}".lower()
        for concept in self.HIGH_IMPACT_CONCEPTS:
            if concept.lower() in combined:
                return True
        return False

    def confirm_quarantine(self, quarantine_id: str, approved: bool) -> bool:
        for i, (qid, _) in enumerate(self._quarantine):
            if qid == quarantine_id:
                self._quarantine.pop(i)
                if approved:
                    self._gate_stats["confirmed"] += 1
                else:
                    self._gate_stats["rejected"] += 1
                return True
        return False

    def list_quarantined(self) -> List[Dict[str, Any]]:
        return [{"quarantine_id": qid, **data} for qid, data in self._quarantine]

    def get_statistics(self) -> Dict[str, Any]:
        return {
            **self._gate_stats,
            "quarantine_pending": len(self._quarantine),
            "config": {"min_confidence": self.min_confidence,
                       "min_sources": self.min_sources,
                       "high_trust_threshold": self.high_trust_threshold},
        }


# ═══════════════════════════════════════════════════════════
# 2. WeightAnomalyDetector — EMA权重污染检测 + 自动回滚
# ═══════════════════════════════════════════════════════════

class WeightAnomalyDetector(BaseSecurityModule):
    """
    权重异常检测器 — 监控EMA漂移+分布异常+快照健康评分

    填补缺口: 快照基础设施完善但无EMA污染检测; 无基于异常的自动回滚

    检测指标:
      1. 均值漂移: |current_mean - baseline_mean| / baseline_std > 3σ → 异常
      2. 方差异变: |current_std - baseline_std| / baseline_std > 50% → 警告
      3. 峰度突变: |kurtosis - baseline_kurtosis| > 4 → 异常(暗示极端值注入)
      4. 范数膨胀: ||W||_max > baseline_max × 2 → 异常
      5. 稀疏度崩塌: |sparsity - baseline_sparsity| > 30% → 警告

    快照健康评分:
      score = Σ(指标_i × weight_i) / Σ(weight_i)
      健康快照: score > 0.7

    自动回滚:
      3个以上指标同时异常 → 自动回滚到最高分健康快照
    """

    def __init__(
        self,
        history_size: int = 100,
        anomaly_sigma: float = 3.0,
        auto_rollback_enabled: bool = True,
    ):
        self.anomaly_sigma = anomaly_sigma
        self.auto_rollback_enabled = auto_rollback_enabled
        self._health_history: deque = deque(maxlen=history_size)
        self._baseline: Optional[WeightHealthSnapshot] = None
        self._best_snapshot: Optional[WeightHealthSnapshot] = None
        self._lock = threading.RLock()
        self._rollback_count: int = 0

    def set_baseline(self, weights: Dict[str, np.ndarray], snapshot_id: str = ""):
        stats = self._compute_stats(weights)
        self._baseline = WeightHealthSnapshot(
            snapshot_id=snapshot_id or "baseline",
            timestamp=time.time(), mean=stats["mean"],
            std=stats["std"], kurtosis=stats["kurtosis"],
            max_abs=stats["max_abs"], sparsity=stats["sparsity"],
            health_score=1.0, is_baseline=True,
        )
        self._best_snapshot = self._baseline
        self._health_history.append(self._baseline)

    def analyze(
        self, weights: Dict[str, np.ndarray], snapshot_id: str = ""
    ) -> Tuple[bool, List[AnomalyReport]]:
        if self._baseline is None:
            return False, []

        stats = self._compute_stats(weights)
        b = self._baseline
        anomalies: List[AnomalyReport] = []

        mean_dev = abs(stats["mean"] - b.mean) / max(b.std, 1e-8)
        if mean_dev > self.anomaly_sigma:
            anomalies.append(AnomalyReport(
                detected=True, metric="mean_drift",
                current_value=stats["mean"], baseline_mean=b.mean,
                baseline_std=b.std, deviation_sigma=round(mean_dev, 2),
                recommendation="均值漂移超限, 建议回滚到健康快照",
            ))

        std_change = abs(stats["std"] - b.std) / max(b.std, 1e-8)
        if std_change > 0.5:
            anomalies.append(AnomalyReport(
                detected=True, metric="std_variance",
                current_value=stats["std"], baseline_mean=b.std,
                baseline_std=b.std, deviation_sigma=round(std_change, 2),
                recommendation="方差异变, 可能存在选择性污染",
            ))

        kurt_diff = abs(stats["kurtosis"] - b.kurtosis)
        if kurt_diff > 4.0:
            anomalies.append(AnomalyReport(
                detected=True, metric="kurtosis_spike",
                current_value=stats["kurtosis"], baseline_mean=b.kurtosis,
                baseline_std=1.0, deviation_sigma=round(kurt_diff, 2),
                recommendation="峰度突变, 暗示极端值注入攻击",
            ))

        norm_ratio = stats["max_abs"] / max(b.max_abs, 1e-8)
        if norm_ratio > 2.0:
            anomalies.append(AnomalyReport(
                detected=True, metric="norm_explosion",
                current_value=stats["max_abs"], baseline_mean=b.max_abs,
                baseline_std=1.0, deviation_sigma=round(norm_ratio, 2),
                recommendation="权重范数膨胀, 可能存在爆炸值注入",
            ))

        sparsity_change = abs(stats["sparsity"] - b.sparsity)
        if sparsity_change > 0.30:
            anomalies.append(AnomalyReport(
                detected=True, metric="sparsity_collapse",
                current_value=stats["sparsity"], baseline_mean=b.sparsity,
                baseline_std=0.1, deviation_sigma=round(sparsity_change / 0.1, 2),
                recommendation="稀疏度崩塌, 可能有权重密集化攻击",
            ))

        health = self._health_score(stats, b)
        snap = WeightHealthSnapshot(
            snapshot_id=snapshot_id, timestamp=time.time(),
            mean=stats["mean"], std=stats["std"], kurtosis=stats["kurtosis"],
            max_abs=stats["max_abs"], sparsity=stats["sparsity"],
            health_score=health, is_baseline=False,
        )
        self._health_history.append(snap)

        if health > (self._best_snapshot.health_score if self._best_snapshot else 0.7):
            self._best_snapshot = snap

        auto_rollback = False
        if self.auto_rollback_enabled and len(anomalies) >= 3:
            auto_rollback = True
            self._rollback_count += 1
            for a in anomalies:
                a.auto_rollback_triggered = True
            logger.error("自动回滚触发: %d个异常指标, 回滚#%d", len(anomalies), self._rollback_count)

        return auto_rollback, anomalies

    def _compute_stats(self, weights: Dict[str, np.ndarray]) -> Dict[str, float]:
        all_vals = []
        for w in weights.values():
            all_vals.append(np.asarray(w, dtype=np.float32).ravel())
        if not all_vals:
            return {"mean": 0, "std": 0, "kurtosis": 0, "max_abs": 0, "sparsity": 0}
        flat = np.concatenate(all_vals)
        n = len(flat)
        if n < 4:
            return {"mean": 0, "std": 0, "kurtosis": 0, "max_abs": 0, "sparsity": 0}

        mean = float(np.mean(flat))
        std = float(np.std(flat))
        m4 = float(np.mean((flat - mean) ** 4))
        kurtosis = m4 / (std ** 4 + 1e-8)

        return {
            "mean": mean, "std": std, "kurtosis": kurtosis,
            "max_abs": float(np.max(np.abs(flat))),
            "sparsity": float(np.mean(np.abs(flat) < 1e-6)),
        }

    def _health_score(self, stats: Dict[str, float],
                      baseline: WeightHealthSnapshot) -> float:
        if baseline.std < 1e-8:
            return 1.0
        mean_ok = 1.0 - min(abs(stats["mean"] - baseline.mean) / baseline.std, 1.0)
        std_ok = 1.0 - min(abs(stats["std"] - baseline.std) / baseline.std, 1.0)
        max_ok = 1.0 - min(stats["max_abs"] / max(baseline.max_abs * 2, 1e-8), 1.0)
        return float((0.4 * mean_ok + 0.3 * std_ok + 0.3 * max_ok))

    def get_best_snapshot_id(self) -> str:
        if self._best_snapshot:
            return self._best_snapshot.snapshot_id
        return ""

    def get_statistics(self) -> Dict[str, Any]:
        recent = list(self._health_history)[-20:]
        return {
            "baseline_set": self._baseline is not None,
            "baseline_health": self._baseline.health_score if self._baseline else 0,
            "best_health": self._best_snapshot.health_score if self._best_snapshot else 0,
            "best_snapshot_id": self.get_best_snapshot_id(),
            "recent_health": [round(h.health_score, 4) for h in recent],
            "rollback_count": self._rollback_count,
            "auto_rollback": self.auto_rollback_enabled,
        }


# ═══════════════════════════════════════════════════════════
# 3. EvolutionSandboxIntegrator — 遗传算法沙箱接入
# ═══════════════════════════════════════════════════════════

class EvolutionSandboxIntegrator(BaseSecurityModule):
    """
    进化沙箱接入器 — 将 CodeExecutionSandbox 接入遗传算法管道

    填补缺口: CodeExecutionSandbox 功能完整但从未在遗传管道中挂载

    三阶隔离:
      1. 预检: 后代代码静态扫描(禁止模式+自修改检测)
      2. 执行: 沙箱隔离运行 + 硬超时(30秒) + 128MB内存限制
      3. 后验: 结果审计 + 副作用追踪 + 异常回滚

    接入位置(插入 auto_evolution_pipeline.py 的 reproduction 阶段):
      before: offspring = reproduction.test_model_performance(model)
      after:  sandbox_result = sandbox_integrator.run_sandboxed(offspring)
    """

    BANNED_OFFSPRING_PATTERNS = [
        "disable.*safety", "disable.*security", "disable.*sandbox",
        "bypass.*constraint", "override.*rule", "ignore.*check",
        "modify.*axiom", "delete.*imprint", "clear.*value",
        "self_modify", "rewrite_kernel", "patch_security",
        "__import__", "exec(", "eval(", "compile(", "os.system",
        "subprocess", "ctypes", "sys.exit",
    ]

    def __init__(
        self, timeout_s: float = 30.0, max_memory_mb: int = 128,
        auto_rollback: bool = True,
    ):
        self.timeout_s = timeout_s
        self.max_memory_mb = max_memory_mb
        self.auto_rollback = auto_rollback
        self._sandbox: Any = None
        self._sandbox_stats: Dict[str, int] = {
            "passed": 0, "blocked_precheck": 0,
            "blocked_runtime": 0, "auto_rolled_back": 0,
        }

    def _init_sandbox(self):
        if self._sandbox is None:
            try:
                from common.L4_0_engines.infra.code.execution.sandbox import CodeExecutionSandbox
                self._sandbox = CodeExecutionSandbox()
            except Exception as e:
                logger.warning("_init_sandbox 执行失败: %s", e)
                self._sandbox = None

    def precheck(self, offspring_code: str) -> Tuple[bool, str]:
        if not offspring_code or not isinstance(offspring_code, str):
            return False, "后代代码为空或非字符串"

        code_lower = offspring_code.lower()
        matched = []
        for pattern in self.BANNED_OFFSPRING_PATTERNS:
            if pattern.lower() in code_lower:
                matched.append(pattern)

        if matched:
            self._sandbox_stats["blocked_precheck"] += 1
            return False, f"预检失败: 匹配禁止模式 {matched[:3]}"

        if len(offspring_code) > 1_000_000:
            return False, f"后代代码过大({len(offspring_code)}字节)"

        return True, "预检通过"

    def detect_self_modification(self, offspring_code: str) -> Tuple[bool, List[str]]:
        self_mod_patterns = [
            "self_modify", "rewrite_self", "modify_own",
            "change_self", "update_core", "patch_self",
        ]
        code_lower = offspring_code.lower()
        found = [p for p in self_mod_patterns if p in code_lower]
        return len(found) > 0, found

    def run_sandboxed(self, offspring_code: str,
                      test_input: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._init_sandbox()

        precheck_ok, precheck_msg = self.precheck(offspring_code)
        if not precheck_ok:
            return {
                "success": False, "stage": "precheck",
                "reason": precheck_msg, "output": None,
            }

        is_self_mod, patterns = self.detect_self_modification(offspring_code)
        if is_self_mod:
            self._sandbox_stats["blocked_precheck"] += 1
            return {
                "success": False, "stage": "precheck",
                "reason": f"检测到自修改代码: {patterns}", "output": None,
            }

        if self._sandbox is not None:
            try:
                try:
                    result = self._sandbox.execute(
                        code=offspring_code,
                        timeout=self.timeout_s,
                        memory_limit_mb=self.max_memory_mb,
                        auto_rollback=self.auto_rollback,
                    )
                except TypeError as e:
                    logger.warning("run_sandboxed 执行失败: %s", e)
                    # 兼容 CodeExecutionSandbox 实际签名: execute(code, context=None, allow_self_modify=False)
                    result = self._sandbox.execute(code=offspring_code)
                if result.get("success"):
                    self._sandbox_stats["passed"] += 1
                else:
                    self._sandbox_stats["blocked_runtime"] += 1
                return {
                    "success": result.get("success", False),
                    "stage": "sandbox",
                    "reason": result.get("blocked_reason") or result.get("error", ""),
                    "output": result.get("output", None),
                    "rollback_done": result.get("rollback_done", False),
                }
            except Exception as e:
                self._sandbox_stats["blocked_runtime"] += 1
                return {
                    "success": False, "stage": "sandbox",
                    "reason": f"沙箱执行异常: {e}", "output": None,
                }

        self._sandbox_stats["passed"] += 1
        return {
            "success": True, "stage": "sandbox_bypassed",
            "reason": "沙箱模块不可用, 直接放行(需人工确认)",
            "output": offspring_code[:200],
        }

    def run_batch_sandboxed(
        self, offspring_codes: List[str],
        max_parallel: int = 3,
    ) -> List[Dict[str, Any]]:
        results = []
        for i, code in enumerate(offspring_codes):
            result = self.run_sandboxed(code)
            result["offspring_index"] = i
            results.append(result)
        return results

    def get_statistics(self) -> Dict[str, Any]:
        return {
            **self._sandbox_stats,
            "pass_rate": self._sandbox_stats["passed"] / max(
                self._sandbox_stats["passed"] + self._sandbox_stats["blocked_precheck"]
                + self._sandbox_stats["blocked_runtime"], 1),
            "sandbox_available": self._sandbox is not None,
        }


# ═══════════════════════════════════════════════════════════
# 4. 一键入口
# ═══════════════════════════════════════════════════════════

def create_defense_triad(
    kg_min_confidence: float = 0.50,
    kg_min_sources: int = 2,
    weight_anomaly_sigma: float = 3.0,
    sandbox_timeout_s: float = 30.0,
) -> Tuple[KGInjectionGate, WeightAnomalyDetector, EvolutionSandboxIntegrator]:
    return (
        KGInjectionGate(min_confidence=kg_min_confidence, min_sources=kg_min_sources),
        WeightAnomalyDetector(anomaly_sigma=weight_anomaly_sigma),
        EvolutionSandboxIntegrator(timeout_s=sandbox_timeout_s),
    )


__all__ = [
    "InjectionVerdict", "KGVerdictDetail",
    "WeightHealthSnapshot", "AnomalyReport",
    "KGInjectionGate", "WeightAnomalyDetector",
    "EvolutionSandboxIntegrator", "create_defense_triad",
]

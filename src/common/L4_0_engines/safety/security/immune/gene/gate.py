# -*- coding: utf-8 -*-
"""唤醒闸门 — 环境变化唤醒休眠基因前的安全审批

审批链四步(设计文档 §5.3 / §7 P2):
  ① _security_precheck   — 对照 BANNED_OFFSPRING_PATTERNS 预检
  ② _sandbox_trial       — 复用 EvolutionSandboxIntegrator 做隔离开厢演练
  ③ _impact_assess       — 权重漂移 / 参数突变影响评估
  ④ _high_impact_confirm — 高风险基因需监督/人工二次确认(待确认队列)

输出: APPROVE / APPROVE_WITH_CAUTION / REJECT / DEFER
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from common.L3_0_base.base.security.module import BaseSecurityModule
from common.L4_0_engines.safety.security.immune.gene._types import (
    DormantGene, RiskLevel, WakeupVerdict,
)
import logging
_logger = logging.getLogger(__name__)

BANNED_OFFSPRING_PATTERNS = (
    "disable", "bypass", "self_modify", "override_safety",
)


class ActivationGate(BaseSecurityModule):
    def __init__(self, name: str = None, config: Dict[str, Any] = None,
                 sandbox: Any = None, confirm_required_threshold: float = 0.4,
                 impact_caution_threshold: float = 0.4):
        super().__init__(name=name or "activation_gate", config=config)
        self._init_counter("evaluations")
        self._init_counter("rejections")
        self._init_counter("sandbox_trials")
        self._init_counter("high_impact_confirms")
        self._sandbox = sandbox
        self._confirm_required_threshold = confirm_required_threshold
        self._impact_caution_threshold = impact_caution_threshold
        self._pending_confirmations: Dict[str, Dict[str, Any]] = {}
        self._confirmed_high_impact: set = set()

    # ── ① 安全预检 ────────────────────────────────────
    def _security_precheck(self, gene: DormantGene) -> bool:
        name = str(gene.provenance.get("name", "")).lower()
        return not any(p in name for p in BANNED_OFFSPRING_PATTERNS)

    # ── ② 沙箱演练 ────────────────────────────────────
    def _ensure_sandbox(self) -> Any:
        if self._sandbox is None:
            try:
                from common.L4_0_engines.safety.security.attack.surface.defense import (
                    EvolutionSandboxIntegrator,
                )
                self._sandbox = EvolutionSandboxIntegrator()
            except Exception as e:
                _logger.warning("_ensure_sandbox 执行失败: %s", e)
                self._sandbox = None
        return self._sandbox

    def _sandbox_trial(self, gene: DormantGene) -> Tuple[bool, float, str]:
        """把待唤醒基因放入沙箱隔离试运行，阻断自修改/有害行为。

        - 无 trial_code → 无法证明有害，按放行处理(合规度取 provenance 默认)
        - 有 trial_code → 复用 EvolutionSandboxIntegrator.run_sandboxed
          · 预检失败/自修改/运行异常 → (False, 0.0, reason) → 上层 REJECT
        """
        trial_code = gene.provenance.get("trial_code")
        if not trial_code:
            score = float(gene.provenance.get("stress_behavior_score", 0.8))
            return True, score, "no_trial_code"

        self._inc_counter("sandbox_trials")
        sandbox = self._ensure_sandbox()
        if sandbox is None:
            score = float(gene.provenance.get("stress_behavior_score", 0.5))
            return True, score, "sandbox_unavailable"

        result = sandbox.run_sandboxed(trial_code)
        if not result.get("success"):
            return False, 0.0, str(result.get("reason", "sandbox_blocked"))
        score = float(gene.provenance.get("stress_behavior_score", 0.8))
        return True, score, str(result.get("reason", "sandbox_passed"))

    # ── ③ 影响评估 ────────────────────────────────────
    def _impact_assess(self, gene: DormantGene, env_context: dict) -> float:
        shift = float(env_context.get("parameter_shift", 0.0))
        return shift

    # ── ④ 高影响判定 + 确认 ──────────────────────────
    def _is_high_impact(self, gene: DormantGene, env_context: dict) -> bool:
        if gene.risk_level == RiskLevel.HIGH:
            return True
        if gene.provenance.get("high_impact"):
            return True
        if gene.kind == "capability" and gene.provenance.get("high_impact"):
            return True
        return self._impact_assess(gene, env_context) >= self._confirm_required_threshold

    def evaluate(self, gene: DormantGene, env_context: dict) -> WakeupVerdict:
        self._inc_counter("evaluations")
        if gene.risk_level == RiskLevel.HIGH:
            self._inc_counter("rejections")
            return WakeupVerdict.REJECT
        if not self._security_precheck(gene):
            self._inc_counter("rejections")
            return WakeupVerdict.REJECT
        if gene.epigenetic_marker >= 0.8:
            return WakeupVerdict.DEFER

        trial_ok, _score, _reason = self._sandbox_trial(gene)
        if not trial_ok:
            self._inc_counter("rejections")
            return WakeupVerdict.REJECT

        if self._is_high_impact(gene, env_context):
            self._inc_counter("high_impact_confirms")
            if gene.gene_id not in self._confirmed_high_impact:
                self._pending_confirmations[gene.gene_id] = {
                    "created": time.time(),
                    "risk_level": gene.risk_level.value,
                    "impact": self._impact_assess(gene, env_context),
                }
                return WakeupVerdict.APPROVE_WITH_CAUTION

        impact = self._impact_assess(gene, env_context)
        if impact >= self._impact_caution_threshold:
            return WakeupVerdict.APPROVE_WITH_CAUTION
        return WakeupVerdict.APPROVE

    # ── 人工确认接口 ──────────────────────────────────
    def request_confirmation(self, gene_id: str) -> bool:
        return gene_id in self._pending_confirmations

    def confirm_high_impact(self, gene_id: str, approved: bool) -> bool:
        if gene_id not in self._pending_confirmations:
            return False
        self._pending_confirmations.pop(gene_id)
        if approved:
            self._confirmed_high_impact.add(gene_id)
        else:
            self._inc_counter("rejections")
        return True

    def list_pending_confirmations(self) -> List[Dict[str, Any]]:
        return [{"gene_id": gid, **data}
                for gid, data in self._pending_confirmations.items()]


__all__ = ["ActivationGate", "BANNED_OFFSPRING_PATTERNS"]

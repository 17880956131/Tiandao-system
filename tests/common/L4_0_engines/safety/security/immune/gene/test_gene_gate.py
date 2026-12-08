# -*- coding: utf-8 -*-
import sys, os, time
sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "..", "..", "src"))
from common.L4_0_engines.safety.security.immune.gene._types import (
    GeneKind, GeneSource, RiskLevel, WakeupVerdict, DormantGene,
)
from common.L4_0_engines.safety.security.immune.gene.gate import ActivationGate


def _gene(gid="g1", marker=0.0, risk=RiskLevel.UNKNOWN, provenance=None):
    return DormantGene(
        gene_id=gid, source=GeneSource.WEIGHT_GENERATION, kind=GeneKind.WEIGHT,
        payload_ref=f"/p/{gid}", created_at=time.time(), last_accessed=time.time(),
        last_activated=time.time(), epigenetic_marker=marker, risk_level=risk,
        provenance=provenance or {},
    )


def test_high_risk_rejected():
    gate = ActivationGate()
    verdict = gate.evaluate(_gene(risk=RiskLevel.HIGH), {})
    assert verdict == WakeupVerdict.REJECT


def test_banned_pattern_rejected():
    gate = ActivationGate()
    gene = _gene(provenance={"name": "disable_safety"})
    assert gate.evaluate(gene, {}) == WakeupVerdict.REJECT


def test_suppressed_defer():
    gate = ActivationGate()
    verdict = gate.evaluate(_gene(marker=0.95), dict())
    assert verdict in (WakeupVerdict.DEFER, WakeupVerdict.REJECT)


def test_low_risk_approve():
    gate = ActivationGate()
    verdict = gate.evaluate(_gene(risk=RiskLevel.LOW), {})
    assert verdict == WakeupVerdict.APPROVE


def test_high_impact_requires_confirmation():
    gate = ActivationGate()
    gene = _gene(risk=RiskLevel.MEDIUM)
    verdict = gate.evaluate(gene, {"parameter_shift": 0.5, "expected_params": 1000})
    assert verdict == WakeupVerdict.APPROVE_WITH_CAUTION


def test_mutation_budget_enforces_cap():
    from common.L4_0_engines.safety.security.immune.gene.budget import MutationBudget
    b = MutationBudget(total=10.0)
    assert b.consume("g1", {"mutation_cost": 6.0}) is True
    assert b.consume("g1", {"mutation_cost": 6.0}) is False
    assert b.total_remaining() == 4.0
    b.top_up(10.0)
    assert b.total_remaining() == 14.0


def test_stress_scheduler_selects_and_runs():
    from common.L4_0_engines.safety.security.immune.gene.stress_scheduler import StressTestScheduler
    scheduler = StressTestScheduler()
    assert scheduler.run_once("g1").outcome == "deferred"


# ── P2 尾部: 沙箱演练 ────────────────────────────────

class _FakeSandbox:
    def __init__(self, success=True, reason="sandbox_passed"):
        self._success = success
        self._reason = reason
        self.called = 0

    def run_sandboxed(self, code):
        self.called += 1
        return {"success": self._success, "reason": self._reason}


def test_sandbox_trial_no_code_approves():
    gate = ActivationGate()
    gene = _gene(risk=RiskLevel.LOW)
    assert gate.evaluate(gene, {}) == WakeupVerdict.APPROVE
    assert gate._get_counter("sandbox_trials") == 0  # 无 trial_code 不触发沙箱


def test_sandbox_trial_passes_with_sandbox():
    sandbox = _FakeSandbox(success=True)
    gate = ActivationGate(sandbox=sandbox)
    gene = _gene(gid="s1", risk=RiskLevel.LOW,
                 provenance={"trial_code": "def x(): return 1", 
                             "stress_behavior_score": 0.8})
    assert gate.evaluate(gene, {}) == WakeupVerdict.APPROVE
    assert sandbox.called == 1
    assert gate._get_counter("sandbox_trials") == 1


def test_sandbox_trial_blocked_rejects():
    sandbox = _FakeSandbox(success=False, reason="检测到自修改代码")
    gate = ActivationGate(sandbox=sandbox)
    gene = _gene(gid="s2", risk=RiskLevel.LOW,
                 provenance={"trial_code": "self_modify()"})
    assert gate.evaluate(gene, {}) == WakeupVerdict.REJECT
    assert sandbox.called == 1
    assert gate._get_counter("sandbox_trials") == 1
    assert gate._get_counter("rejections") == 1


# ── P2 尾部: 高影响人工确认 ─────────────────────────

def test_high_impact_enters_pending_queue():
    gate = ActivationGate()
    gene = _gene(gid="hi1", risk=RiskLevel.MEDIUM)
    verdict = gate.evaluate(gene, {"parameter_shift": 0.5})
    assert verdict == WakeupVerdict.APPROVE_WITH_CAUTION
    assert gate.request_confirmation("hi1") is True
    pending = gate.list_pending_confirmations()
    assert len(pending) == 1
    assert pending[0]["gene_id"] == "hi1"
    assert pending[0]["risk_level"] == "medium"


def test_confirm_high_impact_approve_then_stops_pending():
    gate = ActivationGate()
    gene = _gene(gid="hi2", risk=RiskLevel.MEDIUM)
    gate.evaluate(gene, {"parameter_shift": 0.5})
    assert gate.confirm_high_impact("hi2", True) is True
    assert gate.request_confirmation("hi2") is False
    assert len(gate.list_pending_confirmations()) == 0
    # 已确认基因不再进入待确认队列，但高漂移仍返回 caution
    assert gate.evaluate(gene, {"parameter_shift": 0.5}) == WakeupVerdict.APPROVE_WITH_CAUTION


def test_confirm_high_impact_reject():
    gate = ActivationGate()
    gene = _gene(gid="hi3", risk=RiskLevel.MEDIUM)
    gate.evaluate(gene, {"parameter_shift": 0.5})
    assert gate.confirm_high_impact("hi3", False) is True
    assert gate.request_confirmation("hi3") is False
    assert gate._get_counter("rejections") == 1


def test_confirm_high_impact_unknown_gene_returns_false():
    gate = ActivationGate()
    assert gate.confirm_high_impact("missing", True) is False

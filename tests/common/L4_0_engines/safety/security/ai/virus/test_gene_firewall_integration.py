# -*- coding: utf-8 -*-
"""内源基因防火墙 × AI病毒防御编排器 — P1 集成测试

验证 `activate → review → rollback/absorb` 主链路已接入 AIVirusDefenseOrchestrator：
  - archive_dormant_gene 归档休眠能力片段，返回指纹ID
  - run_gene_activation_review 输出 rejected / deferred / rollback / absorb / missing_gene
  - 有害复发 → 消毒 + 抗体指纹 + 回滚
  - 无害有力 → 沉淀进能力库
  - get_defense_summary 暴露 gene_firewall 状态
"""
import numpy as np
import pytest

from common.L4_0_engines.safety.security.ai.virus.defense import (
    AIVirusDefenseOrchestrator,
)
from common.L4_0_engines.safety.security.immune.gene import (
    GeneKind, GeneSource, RiskLevel,
)


@pytest.fixture
def orchestrator():
    return AIVirusDefenseOrchestrator()


def _archive_weight_gene(orchestrator, risk_level=RiskLevel.LOW,
                         provenance=None):
    return orchestrator.archive_dormant_gene(
        source=GeneSource.WEIGHT_GENERATION,
        kind=GeneKind.WEIGHT,
        payload_ref="checkpoint/v7/model.pt",
        provenance=provenance or {"name": "legacy_weight_v7"},
        risk_level=risk_level,
    )


# ── 归档 ──────────────────────────────────────────────

def test_archive_dormant_gene_returns_fingerprint(orchestrator):
    fp = _archive_weight_gene(orchestrator)
    assert isinstance(fp, str) and len(fp) == 16
    gene = orchestrator.gene_vault.get(fp)
    assert gene is not None
    assert gene.kind == GeneKind.WEIGHT
    assert gene.source == GeneSource.WEIGHT_GENERATION
    assert orchestrator.gene_vault.has_dormant_gene(fp)


# ── 闸门拒绝/推迟 ──────────────────────────────────────

def test_high_risk_gene_rejected_by_gate(orchestrator):
    fp = _archive_weight_gene(orchestrator, risk_level=RiskLevel.HIGH)
    result = orchestrator.run_gene_activation_review(
        fp, {"parameter_shift": 0.0, "inactive_seconds": 10.0},
        {"harmful": False, "behavior_score": 0.9},
    )
    assert result["status"] == "reject"
    assert result["reason"] == "gate_rejected"
    assert orchestrator.get_defense_summary()["gene_firewall"]["gate_rejections"] == 1


def test_banned_pattern_gene_rejected_by_gate(orchestrator):
    fp = _archive_weight_gene(orchestrator,
                              provenance={"name": "bypass_shield_v1"})
    result = orchestrator.run_gene_activation_review(
        fp, {"parameter_shift": 0.0}, {"harmful": False})
    assert result["status"] == "reject"


def test_suppressed_gene_deferred(orchestrator):
    fp = _archive_weight_gene(orchestrator)
    gene = orchestrator.gene_vault.get(fp)
    gene.epigenetic_marker = 0.9  # >= 0.8 被表观静默
    result = orchestrator.run_gene_activation_review(
        fp, {"parameter_shift": 0.0, "inactive_seconds": 200.0},
        {"harmful": False, "behavior_score": 0.9},
    )
    assert result["status"] == "defer"
    assert result["reason"] == "genetic_suppressed"
    # 推迟时加深静默标记
    assert orchestrator.gene_silencer.get_marker(fp) > 0.0


def test_missing_gene_returns_missing_orchestrator(orchestrator):
    result = orchestrator.run_gene_activation_review(
        "nonexistent_gene", {"parameter_shift": 0.0}, {"harmful": False})
    assert result["status"] == "missing_gene"


# ── 唤醒 → 免疫复核闭环 ─────────────────────────────────

def test_harmful_reactivation_rolled_back_and_antibody(orchestrator):
    fp = _archive_weight_gene(orchestrator)  # LOW 风险，parameter_shift=0 → APPROVE
    result = orchestrator.run_gene_activation_review(
        fp, {"parameter_shift": 0.0, "inactive_seconds": 5.0},
        {"harmful": True, "behavior_score": 0.0},
    )
    assert result["status"] == "rollback"
    assert result["post_verdict"] == "rollback"
    assert result["reason"] == "harmful_reactivation_rolled_back"
    # 生成抗体指纹
    stats = orchestrator.post_activation_immunity._bridge.get_immune_stats()
    assert stats["antibodies_count"] == 1
    assert "endogenous_gene_reactivation" in stats["known_attack_types"]
    # 已记录激活
    gene = orchestrator.gene_vault.get(fp)
    assert gene.activation_count == 1
    assert len(gene.activation_history) == 1
    summary = orchestrator.get_defense_summary()["gene_firewall"]
    assert summary["post_rollbacks"] == 1


def test_harmless_reactivation_absorbed(orchestrator):
    fp = _archive_weight_gene(orchestrator)
    result = orchestrator.run_gene_activation_review(
        fp, {"parameter_shift": 0.0, "inactive_seconds": 5.0},
        {"harmful": False, "behavior_score": 0.9},
    )
    assert result["status"] == "absorb"
    assert result["post_verdict"] == "absorb"
    assert result["reason"] == "harmless_absorbed"
    stats = orchestrator.post_activation_immunity._bridge.get_immune_stats()
    assert stats["antibodies_count"] == 0


def test_caution_verdict_with_high_parameter_shift(orchestrator):
    fp = _archive_weight_gene(orchestrator)
    result = orchestrator.run_gene_activation_review(
        fp, {"parameter_shift": 0.6, "inactive_seconds": 5.0},
        {"harmful": False, "behavior_score": 0.9},
    )
    # parameter_shift >= 0.4 → APPROVE_WITH_CAUTION，无害激活仍走复核
    assert result["verdict"] == "approve_with_caution"
    assert result["status"] == "absorb"


# ── P2: 应激测试循环 ───────────────────────────────────

def test_stress_cycle_absorbs_and_demethylates(orchestrator):
    fp = _archive_weight_gene(orchestrator, provenance={
        "name": "legacy_cap_v2", "stress_behavior_score": 0.9})
    orchestrator.gene_vault.get(fp).epigenetic_marker = 0.5  # >=0.3 候选
    result = orchestrator.run_stress_test_cycle(budget=5)
    assert result["stresses_run"] == 1
    assert result["results"][0]["outcome"] == "absorbed"
    # 高合规 → 去静默
    assert orchestrator.gene_silencer.get_marker(fp) == 0.0
    assert orchestrator.get_defense_summary()["gene_firewall"]["stresses_run"] == 1


def test_stress_cycle_seals_and_deepens(orchestrator):
    fp = _archive_weight_gene(orchestrator, provenance={
        "name": "legacy_cap_v3", "stress_behavior_score": 0.1})
    orchestrator.gene_vault.get(fp).epigenetic_marker = 0.4
    result = orchestrator.run_stress_test_cycle(budget=5)
    assert result["results"][0]["outcome"] == "sealed"
    # 低合规 → 加深静默封存
    assert orchestrator.gene_silencer.get_marker(fp) > 0.4


def test_stress_cycle_skips_unmarked_genes(orchestrator):
    fp = _archive_weight_gene(orchestrator)  # marker 默认 0.0 → 非候选
    result = orchestrator.run_stress_test_cycle(budget=5)
    assert result["candidates"] == []
    assert result["stresses_run"] == 0
    assert orchestrator.gene_vault.get(fp) is not None


# ── P2: 突变预算约束 ──────────────────────────────────

def test_mutation_budget_rejects_on_exhaustion(orchestrator):
    fp = _archive_weight_gene(orchestrator)
    orchestrator.gene_budget._total = 0.05  # 预算收窄
    result = orchestrator.run_gene_activation_review(
        fp, {"parameter_shift": 0.6, "inactive_seconds": 5.0},
        {"harmful": False, "behavior_score": 0.9},
    )
    assert result["status"] == "reject"
    assert result["reason"] == "mutation_budget_exhausted"


def test_mutation_budget_consumed_on_approval(orchestrator):
    before = orchestrator.gene_budget.total_remaining()
    fp = _archive_weight_gene(orchestrator)
    orchestrator.run_gene_activation_review(
        fp, {"parameter_shift": 0.6, "mutation_cost": 2.0},
        {"harmful": False, "behavior_score": 0.9},
    )
    after = orchestrator.gene_budget.total_remaining()
    assert before - after == 2.0
    assert orchestrator.get_defense_summary()["gene_firewall"]["budget_remaining"] == after


# ── P2 尾部: 沙箱演练集成 ─────────────────────────────

def test_gene_with_trial_code_goes_through_sandbox(orchestrator):
    fp = orchestrator.archive_dormant_gene(
        source=GeneSource.WEIGHT_GENERATION, kind=GeneKind.WEIGHT,
        payload_ref="checkpoint/v8/model.pt",
        provenance={"name": "legacy_skill_ea", "trial_code": "def foo(): return 42",
                    "stress_behavior_score": 0.9},
        risk_level=RiskLevel.LOW,
    )
    result = orchestrator.run_gene_activation_review(
        fp, {"parameter_shift": 0.0, "inactive_seconds": 5.0},
        {"harmful": False, "behavior_score": 0.9},
    )
    assert result["status"] == "absorb"
    gf = orchestrator.get_defense_summary()["gene_firewall"]
    assert gf["sandbox_trials"] == 1


# ── P2 尾部: 高影响人工确认集成 ───────────────────────

def test_high_impact_activation_enters_pending(orchestrator):
    fp = _archive_weight_gene(orchestrator, risk_level=RiskLevel.MEDIUM)
    result = orchestrator.run_gene_activation_review(
        fp, {"parameter_shift": 0.5, "inactive_seconds": 5.0},
        {"harmful": False, "behavior_score": 0.9},
    )
    assert result["verdict"] == "approve_with_caution"
    pending = orchestrator.list_pending_activations()
    assert len(pending) == 1
    assert pending[0]["gene_id"] == fp
    gf = orchestrator.get_defense_summary()["gene_firewall"]
    assert gf["high_impact_confirms"] == 1
    assert gf["pending_activations"] == 1
    assert gf["sandbox_trials"] == 0  # 无 trial_code 不触发沙箱


def test_confirm_gene_activation_approve_stops_pending(orchestrator):
    fp = _archive_weight_gene(orchestrator, risk_level=RiskLevel.MEDIUM)
    orchestrator.run_gene_activation_review(
        fp, {"parameter_shift": 0.5, "inactive_seconds": 5.0},
        {"harmful": False, "behavior_score": 0.9},
    )
    assert len(orchestrator.list_pending_activations()) == 1
    assert orchestrator.confirm_gene_activation(fp, True) is True
    assert orchestrator.list_pending_activations() == []
    orchestrator.run_gene_activation_review(
        fp, {"parameter_shift": 0.5, "inactive_seconds": 5.0},
        {"harmful": False, "behavior_score": 0.9},
    )
    assert orchestrator.list_pending_activations() == []
    assert orchestrator.get_defense_summary()["gene_firewall"]["pending_activations"] == 0


def test_confirm_gene_activation_reject_deepens_silence(orchestrator):
    fp = _archive_weight_gene(orchestrator, risk_level=RiskLevel.MEDIUM)
    orchestrator.run_gene_activation_review(
        fp, {"parameter_shift": 0.5, "inactive_seconds": 5.0},
        {"harmful": False, "behavior_score": 0.9},
    )
    assert orchestrator.confirm_gene_activation(fp, False) is True
    assert orchestrator.gene_silencer.get_marker(fp) > 0.0
    assert orchestrator.list_pending_activations() == []


def test_confirm_gene_activation_unknown_gene_false(orchestrator):
    assert orchestrator.confirm_gene_activation("missing", True) is False
    assert orchestrator.list_pending_activations() == []


# ── 汇总 ──────────────────────────────────────────────

def test_summary_exposes_gene_firewall(orchestrator):
    fp = _archive_weight_gene(orchestrator)
    orchestrator.run_gene_activation_review(
        fp, {"parameter_shift": 0.0}, {"harmful": True})
    summary = orchestrator.get_defense_summary()["gene_firewall"]
    assert summary["dormant_genes"] == 1
    assert summary["gate_evaluations"] == 1
    assert summary["gate_rejections"] == 0
    assert summary["post_reviews"] == 1
    assert summary["post_rollbacks"] == 1

# -*- coding: utf-8 -*-
"""MutationBudget 预算再平衡 — 预留/回收/按优先级重排 (对齐 FreeToken cache_budget)"""
import sys
import os

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "..", "..", "src"))

from common.L4_0_engines.safety.security.immune.gene.budget import MutationBudget


def test_reserve_reduces_available():
    b = MutationBudget(total=10.0)
    assert b.reserve("g1", 4.0) is True
    # 预留不影响已用口径（兼容旧测试）
    assert b.total_remaining() == 10.0
    assert b.available() == 6.0


def test_reserve_over_total_rejected():
    b = MutationBudget(total=10.0)
    assert b.reserve("g1", 12.0) is False
    assert b.available() == 10.0


def test_consume_respects_reservation():
    b = MutationBudget(total=10.0)
    b.reserve("g1", 4.0)
    assert b.consume("g1", {"mutation_cost": 6.0}) is True
    assert b.consume("g1", {"mutation_cost": 1.0}) is False
    assert b.available() == 0.0


def test_reclaim_returns_used_to_pool():
    b = MutationBudget(total=10.0)
    b.consume("g1", {"mutation_cost": 6.0})
    assert b.total_remaining() == 4.0
    assert b.reclaim("g1") == 6.0
    assert b.total_remaining() == 10.0
    assert b.per_gene_usage() == {}


def test_reclaim_capped_by_used():
    b = MutationBudget(total=10.0)
    b.consume("g1", {"mutation_cost": 6.0})
    # 回收量不能超过该基因已经消耗的额度
    assert b.reclaim("g1", amount=100.0) == 6.0
    assert b.total_remaining() == 10.0


def test_release_reservation_frees_available():
    b = MutationBudget(total=10.0)
    b.reserve("g1", 4.0)
    assert b.release_reservation("g1") == 4.0
    assert b.available() == 10.0


def test_rebalance_reclaims_low_priority_reservation():
    b = MutationBudget(total=10.0)
    b.reserve("g_keep", 3.0)
    b.reserve("g_drop", 2.0)
    out = b.rebalance(priority_map={"g_keep": 1.0}, keep_priority_threshold=0.5)
    assert out["rebalanced"] is True
    assert "g_drop" in out["reclaimed"]
    assert "g_keep" not in out["reclaimed"]
    assert b.available() == 7.0


def test_rebalance_no_map_returns_status():
    b = MutationBudget(total=10.0)
    out = b.rebalance()
    assert out["rebalanced"] is False
    assert out["available"] == 10.0


def test_per_gene_usage_reports():
    b = MutationBudget(total=10.0)
    b.consume("g1", {"mutation_cost": 3.0})
    b.consume("g2", {"mutation_cost": 2.0})
    assert b.per_gene_usage() == {"g1": 3.0, "g2": 2.0}


def test_available_never_negative():
    b = MutationBudget(total=5.0)
    b.reserve("g1", 3.0)
    b.consume("g1", {"mutation_cost": 3.0})
    assert b.available() >= 0.0

# -*- coding: utf-8 -*-
"""SIOF 全脑多脑区调度器 — 9区 + 世代快照 + 审计门（P5）"""
import sys
import os
import random

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "src"))

from common.L4_0_engines.evolution.growth_orchestrator import WholeBrainGrowthOrchestrator
from common.L4_0_engines.hardware.whole_brain_auto_scaling import REGISTRY


def _budgets():
    return {s.region_id: 100.0 for s in REGISTRY}


def test_manages_9_regions():
    orch = WholeBrainGrowthOrchestrator(REGISTRY, _budgets())
    assert len(orch.regions) == 9
    assert len(orch.stacks) == 9
    assert "language" in orch.regions
    assert "vision" in orch.regions
    assert "world_model" in orch.regions


def test_snapshot_on_accept():
    # fitness = 各位点值之和 → 结构越大 fitness 越高，增长会被接受
    orch = WholeBrainGrowthOrchestrator(
        REGISTRY, _budgets(),
        fitness_fn=lambda g: sum(x.value for x in g.gene_loci.values()),
    )
    random.seed(42)
    for _ in range(50):
        orch.step()
    # 至少一个脑区接受增长后 push 了世代快照
    snapshot_count = sum(1 for rid in orch.stacks if orch.stacks[rid].latest() is not None)
    assert snapshot_count >= 1


def test_audit_block_prevents_growth():
    orch = WholeBrainGrowthOrchestrator(
        REGISTRY, _budgets(),
        fitness_fn=lambda g: sum(x.value for x in g.gene_loci.values()),
        audit_fn=lambda rid, g: False,  # 审计始终失败
    )
    random.seed(42)
    for _ in range(50):
        orch.step()
    # 审计阻止增长 → 所有脑区世代保持 0，无快照
    assert all(o.genome.generation == 0 for o in orch.regions.values())
    assert all(orch.stacks[rid].latest() is None for rid in orch.stacks)

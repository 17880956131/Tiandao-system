# -*- coding: utf-8 -*-
"""SIOF 元编排器最小闭环 — 测量/变异/约束/评估/选择/收敛（P4）"""
import sys
import os
import random

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "src"))

from common.L4_0_engines.evolution.growth_orchestrator import SelfIncrementalOrchestrator
from common.L4_0_engines.evolution.growth_bounds import derive_bounds
from common.L4_0_engines.hardware.whole_brain_auto_scaling import LanguageRegionSpec


def test_build_genome_from_region_spec():
    orch = SelfIncrementalOrchestrator(LanguageRegionSpec(), budget_params_m=100.0)
    assert orch.genome.region_id == "language"
    assert len(orch.genome.gene_loci) == 5          # num_layers/d_model/num_heads/embed_dim/state_dim
    assert orch.genome.gene_loci["d_model"].value == 512


def test_mutate_within_bounds():
    spec = LanguageRegionSpec()
    orch = SelfIncrementalOrchestrator(spec, budget_params_m=100.0)
    growth_cfg = orch.policy.get("growth", {}) or {}
    for _ in range(50):
        child = orch._mutate(orch.genome)
        if child is None:
            continue
        for key, g in child.gene_loci.items():
            orig = orch.genome.gene_loci[key]
            lo, hi = derive_bounds(orig, spec, 100.0, growth_cfg)
            assert lo <= g.value <= hi


def test_step_saturates_on_no_improvement():
    orch = SelfIncrementalOrchestrator(
        LanguageRegionSpec(), budget_params_m=100.0,
        fitness_fn=lambda g: 0.5,  # 恒定 fitness → 永不改善
    )
    for _ in range(10):
        orch.step()
    assert orch.saturated is True
    assert orch.genome.generation == 0               # 从未接受增长


def test_step_accepts_improvement():
    # fitness = 各基因位点值之和 → 结构越大 fitness 越高，模拟"容量提升带来改善"
    orch = SelfIncrementalOrchestrator(
        LanguageRegionSpec(), budget_params_m=100.0,
        fitness_fn=lambda g: sum(x.value for x in g.gene_loci.values()),
    )
    random.seed(42)
    accepted = False
    for _ in range(30):
        r = orch.step()
        if r["accepted"]:
            accepted = True
            break
    assert accepted is True
    assert orch.genome.generation >= 1               # 增长已被接受，世代推进

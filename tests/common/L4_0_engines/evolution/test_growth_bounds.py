# -*- coding: utf-8 -*-
"""derive_bounds 动态边界推导 — 增长系数 + 预算约束回退（P2）"""
import sys
import os

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "src"))

from common.L1_0_definitions.types.evolution.growth_genome_types import Gene
from common.L4_0_engines.evolution.growth_bounds import derive_bounds, load_growth_policy
from common.L4_0_engines.hardware.whole_brain_auto_scaling import LanguageRegionSpec

GROWTH = {"growth_coef": 2.0, "shrink_ratio": 0.5, "min_floor": 1}


def test_no_region_spec_uses_growth_coef():
    gene = Gene(key="num_layers", value=12, step=1)
    lo, hi = derive_bounds(gene, None, budget_params_m=100.0, growth_config=GROWTH)
    assert lo == 6          # 12 × 0.5
    assert hi == 24         # 12 × 2.0


def test_budget_sufficient_keeps_growth_hi():
    gene = Gene(key="d_model", value=512, step=128)
    lo, hi = derive_bounds(gene, LanguageRegionSpec(),
                           budget_params_m=100.0, growth_config=GROWTH)
    assert lo == 256        # 512 × 0.5
    assert hi == 1024       # 512 × 2.0，预算充足不回退


def test_budget_tight_caps_hi():
    gene = Gene(key="d_model", value=512, step=128)
    lo, hi = derive_bounds(gene, LanguageRegionSpec(),
                           budget_params_m=3.0, growth_config=GROWTH)
    assert lo == 256
    assert hi == 512        # 预算不足，回退到当前值（无法增长）


def test_load_growth_policy_has_growth():
    cfg = load_growth_policy()
    assert "growth" in cfg
    assert cfg["growth"]["growth_coef"] == 2.0

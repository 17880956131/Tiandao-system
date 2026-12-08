# -*- coding: utf-8 -*-
"""SIOF 组件可增长规格自动提取 + 覆盖验证（P6）"""
import sys
import os

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "src"))

from common.L4_0_engines.evolution.growth_component_specs import (
    build_component_specs,
    reflect_init_params,
)
from common.L4_0_engines.evolution.growth_orchestrator import WholeBrainGrowthOrchestrator
from common.L4_0_engines.hardware.whole_brain_auto_scaling import REGISTRY


def test_build_component_specs_extracts_components():
    specs = build_component_specs()
    # 至少覆盖 20 个有显式 kwargs 结构参数的组件（50+ 组件里 kwargs 显式暴露的部分）
    assert len(specs) >= 20
    # 每个规格都有可调结构参数
    assert all(len(s.tunable_params) >= 1 for s in specs)
    # 抽查：视觉脉冲编码器含 dim/steps
    ids = {s.region_id for s in specs}
    assert "visual_spike_train" in ids


def test_reflection_extracts_empty_kwargs_components():
    """方向1：kwargs 为空的组件经反射构造函数默认值补齐可增长参数。"""
    # UniversalSubspace(subspace_dim=512, num_heads=8, projection_depth=2)
    params = reflect_init_params(
        "common.L4_1_models.neural.subspace.universal", "UniversalSubspace")
    assert "subspace_dim" in params
    assert params["subspace_dim"]["current"] == 512

    # 反射后覆盖率显著提升（原 24 → 40+），且含原本空 kwargs 的组件
    specs = build_component_specs()
    assert len(specs) >= 35
    ids = {s.region_id for s in specs}
    assert "universal_subspace" in ids  # 原 kwargs: {} → 反射补齐


def test_reflection_degrades_gracefully_on_bad_class():
    """L8：非法 class_path / 无默认结构参数 → 返回 {} 不崩溃。"""
    assert reflect_init_params("", "") == {}
    assert reflect_init_params("no.such.module", "Nope") == {}


def test_component_specs_consumable_by_whole_brain():
    specs = build_component_specs()
    # REGISTRY 9 区 + 自动提取组件合并，作为全脑可增长集合
    all_specs = list(REGISTRY) + specs
    budgets = {s.region_id: 100.0 for s in all_specs}
    orch = WholeBrainGrowthOrchestrator(
        all_specs, budgets,
        fitness_fn=lambda g: sum(x.value for x in g.gene_loci.values()),
    )
    # 至少跑一步不崩溃，且所有脑区/组件都进入闭环
    result = orch.step()
    assert len(result) == len(all_specs)
    assert len(orch.regions) >= 33  # 9 区 + 24 组件

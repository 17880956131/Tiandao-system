# -*- coding: utf-8 -*-
"""SIOF 运行态接入（方向2）— 真实训练信号驱动全脑自我递增闭环（端到端）"""
import sys
import os

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "src"))

import torch

from common.L4_1_models.world_model.models.lecun.world.model import JEPAWorldModel
from common.L4_0_engines.cognitive.loss_source_monitor import LossSourceMonitor
from common.L4_0_engines.cognitive.utility_signal import UtilitySignal
from common.L4_0_engines.evolution.growth_fitness import compute_fitness, normalize_loss
from common.L4_0_engines.evolution.growth_runtime import SelfIncrementalRuntime
from common.L4_0_engines.hardware.whole_brain_auto_scaling import WorldModelRegionSpec


def _install_monitors(real_loss, utility=0.8, source="world_model", n=5):
    """注入启用的 LossSourceMonitor + UtilitySignal 单例（模拟 run_unified_step 写入）。"""
    LossSourceMonitor.reset_instance()
    mon = LossSourceMonitor(config={"enabled": True, "window": 50, "nan_check": True})
    LossSourceMonitor._instance = mon
    UtilitySignal.reset_instance()
    us = UtilitySignal.get_instance()
    for _ in range(n):
        mon.record(source, real_loss)
        us.record(utility, source=source)


def test_runtime_disabled_by_default():
    """默认关 → on_train_step 恒 None（零回归）。"""
    SelfIncrementalRuntime.reset_instance()
    rt = SelfIncrementalRuntime(config={"enabled": False})
    assert rt.enabled is False
    assert rt.on_train_step(50) is None
    assert rt.maybe_step(50) is None


def test_runtime_interval_gating():
    """按 interval 周期性触发（非整步返回 None，整步执行一代）。"""
    _install_monitors(0.2)
    rt = SelfIncrementalRuntime(
        config={"enabled": True, "interval": 5, "include_components": False,
                "loss_source_map": {"world_model": "world_model"}},
        region_specs=[WorldModelRegionSpec()], budgets={"world_model": 50.0})
    assert rt.on_train_step(1) is None
    assert rt.on_train_step(4) is None
    r = rt.on_train_step(5)
    assert r is not None and r["regions"] == 1


def test_runtime_end_to_end_real_training_drives_fitness():
    """端到端：真实模型训练 loss → LossSourceMonitor → SIOF fitness 由真实信号驱动。"""
    # 1) 真实训练产生真实 loss（非模拟值）
    model = JEPAWorldModel()
    real_loss = model.train_sensory_step(torch.rand(1, 64))["jepa_loss"]
    assert real_loss is not None and abs(real_loss) < 1e6

    # 2) 注入真实信号源
    _install_monitors(real_loss, utility=0.8)

    # 3) 运行态 SIOF：世界模型区，loss 映射到真实世界模型 loss 源
    rt = SelfIncrementalRuntime(
        config={"enabled": True, "interval": 1, "include_components": False,
                "loss_source_map": {"world_model": "world_model"}},
        region_specs=[WorldModelRegionSpec()], budgets={"world_model": 50.0})
    summary = rt.on_train_step(1)
    assert summary is not None and summary["regions"] == 1
    assert rt.stats["runs"] == 1

    # 4) 验证 fitness = 真实 loss/utility 的混合（与 region_fitness 一致）
    orch = rt._orchestrator.regions["world_model"]
    g = orch.genome
    params_m = orch._params_m(g)
    expected = compute_fitness(
        utility=0.8, loss_norm=normalize_loss(real_loss, scale=1.0),
        params_m=params_m, budget_params_m=50.0,
        fitness_config=rt._policy["fitness"])
    assert abs(orch.fitness(g) - expected) < 1e-6


def test_runtime_degrades_when_signals_missing():
    """L8：信号源缺失（monitor 关/无记录）→ 回退中性，不崩溃。"""
    LossSourceMonitor.reset_instance()
    LossSourceMonitor._instance = LossSourceMonitor(
        config={"enabled": False})  # 未启用 → 无窗口均值
    UtilitySignal.reset_instance()   # 空信号池
    rt = SelfIncrementalRuntime(
        config={"enabled": True, "interval": 1, "include_components": False},
        region_specs=[WorldModelRegionSpec()], budgets={"world_model": 50.0})
    r = rt.on_train_step(1)
    assert r is not None and r["regions"] == 1   # 闭环仍可跑（fitness 回退中性）


def test_runtime_population_style_uses_population_orchestrator():
    """方向3 接线：population_style=true → 用种群级进化调度器（含审计门注入）。"""
    from common.L4_0_engines.evolution.growth_population import (
        WholeBrainPopulationOrchestrator,
    )
    _install_monitors(0.2)
    rt = SelfIncrementalRuntime(
        config={"enabled": True, "interval": 1, "include_components": False,
                "population_style": True, "population_size": 4,
                "loss_source_map": {"world_model": "world_model"}},
        region_specs=[WorldModelRegionSpec()], budgets={"world_model": 50.0})
    assert isinstance(rt._orchestrator, WholeBrainPopulationOrchestrator)
    assert rt.on_train_step(1)["regions"] == 1
    assert rt.on_train_step(2)["regions"] == 1


def test_runtime_budgets_proportional_to_importance():
    """预算按 importance_weight 比例分配（非均分）。"""
    from common.L4_0_engines.hardware.whole_brain_auto_scaling import (
        LanguageRegionSpec, VisualRegionSpec,
    )
    rt = SelfIncrementalRuntime(
        config={"enabled": False, "include_components": False,
                "budget_params_m": 100.0},
        region_specs=[LanguageRegionSpec(), VisualRegionSpec()])
    b = rt._budgets
    # language 权重 0.50 / vision 权重 0.12 → 预算比 = 0.50/0.12
    assert abs(b["language"] / b["vision"] - 0.50 / 0.12) < 1e-6
    assert b["language"] > b["vision"]  # 重要脑区分更多预算

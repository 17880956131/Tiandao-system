# -*- coding: utf-8 -*-
"""认知坍塌主动再生 — CognitiveRegenerationController 测试

对齐《学习机制六问与长期运行风险专项记录》P0 病灶:
  - 🔴 P0 坍塌/萎缩无主动干预: detect_cognitive_regression 只度量不纠正
    → 本模块提供 revive(主动纠正)，振荡回归/萎缩时实际校正并登记策略
  - 🔴 P0 认知再生缺失 (growth_enabled=false): 剪掉的神经元不会长回
    → 本模块提供独立再生桥接路径，不依赖机制层 growth_enabled

覆盖面:
  - assess() 健康分类 (HEALTHY / OSCILLATING / COLLAPSED / INSUFFICIENT)
  - should_regenerate() 是否应主动干预
  - revive() 实际校正 (blend 回健康世代) 并登记复苏策略
  - growth_enabled=False 仍可再生的桥接路径
  - 最大再生次数上限 / 统计
"""
import os
import sys

import numpy as np
import torch
import pytest

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "..", "src"))

from common.L2_0_tools.modeling.weights.cognitive_stack import (
    CognitiveWeightStack,
    classify_direction_cosine,
)
from common.L4_0_engines.training.whole_brain.cognitive_regeneration_mixin import (
    CognitiveRegenerationController,
    CollapseState,
    RegenerationReport,
)


# ── 辅助：按标量序列构筑确定性权重堆栈 ──────────────────────────

def _push_seq(stack: CognitiveWeightStack, values, start_gen: int = 1):
    for i, v in enumerate(values, start=start_gen):
        stack.push({"w": torch.tensor([float(v)], dtype=torch.float32)},
                   phase=f"g{i}", loss=float(len(values) - i))
    return list(range(start_gen, start_gen + len(values)))


def _stack(values, max_generations=5):
    stack = CognitiveWeightStack(max_generations=max_generations)
    _push_seq(stack, values)
    return stack


# ── 测试用例 ──────────────────────────────────────────────

def test_import_controller():
    ctl = CognitiveRegenerationController()
    assert ctl is not None


def test_assess_healthy():
    """线性进化 (0→1→2): 方向一致，无坍塌，判为 HEALTHY"""
    stack = _stack([0.0, 1.0, 2.0])
    ctl = CognitiveRegenerationController()
    assert ctl.assess(stack) == CollapseState.HEALTHY


def test_assess_oscillating():
    """振荡回归 (0→1→0): cosine=-1 → OSCILLATING"""
    stack = _stack([0.0, 1.0, 0.0])
    ctl = CognitiveRegenerationController()
    assert ctl.assess(stack) == CollapseState.OSCILLATING


def test_assess_collapsed():
    """萎缩 (0→1→1.01): 最新梯度范数骤降 (<collapse_ratio) → COLLAPSED"""
    stack = _stack([0.0, 1.0, 1.01])
    ctl = CognitiveRegenerationController(collapse_ratio=0.5)
    assert ctl.assess(stack) == CollapseState.COLLAPSED


def test_assess_insufficient_generations():
    """不足 3 代 → INSUFFICIENT，不误报为坍塌"""
    stack = _stack([0.0, 1.0])
    ctl = CognitiveRegenerationController()
    assert ctl.assess(stack) == CollapseState.INSUFFICIENT


def test_should_regenerate_oscillating():
    """振荡回归 → 应主动干预"""
    stack = _stack([0.0, 1.0, 0.0])
    ctl = CognitiveRegenerationController()
    assert ctl.should_regenerate(stack) is True


def test_should_regenerate_healthy_no_action():
    """健康 → 不干预"""
    stack = _stack([0.0, 1.0, 2.0])
    ctl = CognitiveRegenerationController()
    assert ctl.should_regenerate(stack) is False


def test_revive_active_correction_on_oscillation():
    """振荡回归时 revive 实际校正: corrected = healthy_ratio*healthy + (1-healthy_ratio)*latest
    健康世代=gen[-2]=1.0, 最新=gen[-1]=0.0, healthy_ratio=0.5 → corrected w = 0.5
    """
    stack = _stack([0.0, 1.0, 0.0])
    ctl = CognitiveRegenerationController()
    report = ctl.revive(stack, healthy_ratio=0.5)

    assert report.regen is True
    assert report.strategy == "revive_blend"
    assert report.corrected_weights is not None
    assert report.corrected_weights["w"].item() == pytest.approx(0.5, abs=1e-6)
    # 登记了复苏策略
    assert len(ctl.get_recovery_log()) == 1


def test_revive_healthy_no_correction():
    """健康时 revive 不校正，regenerated=False"""
    stack = _stack([0.0, 1.0, 2.0])
    ctl = CognitiveRegenerationController()
    report = ctl.revive(stack)

    assert report.regen is False
    assert report.strategy == "none"
    assert report.corrected_weights is None


def test_revive_insufficient_no_correction():
    """不足 3 代不校正"""
    stack = _stack([0.0, 1.0])
    ctl = CognitiveRegenerationController()
    report = ctl.revive(stack)

    assert report.regen is False
    assert report.strategy == "none"


def test_revive_bridges_growth_disabled():
    """认知再生桥接: 机制层 growth_enabled=False 时仍能主动再生逆向补偿"""
    stack = _stack([0.0, 1.0, 0.0])
    ctl = CognitiveRegenerationController(growth_enabled=False)
    report = ctl.revive(stack, healthy_ratio=0.6)

    assert report.regen is True
    # 明确的"生长关闭下桥接再生"策略
    assert report.strategy in ("revive_blend", "regrowth_bridge")
    assert report.growth_bridged is True


def test_revive_regrowth_disabled_no_correction():
    """regrowth_enabled=False → 仅度量不纠正（登记为 measure_only）"""
    stack = _stack([0.0, 1.0, 0.0])
    ctl = CognitiveRegenerationController(regrowth_enabled=False)
    report = ctl.revive(stack)

    assert report.regen is False
    assert report.strategy == "measure_only"


def test_revive_max_regeneration_cap():
    """达到 max_regenerations 上限后不再校正"""
    stack = _stack([0.0, 1.0, 0.0])
    ctl = CognitiveRegenerationController(max_regenerations=1)
    r1 = ctl.revive(stack)
    assert r1.regen is True
    # 再次触发，已超上限
    r2 = ctl.revive(stack)
    assert r2.regen is False
    assert r2.reason == "max_regenerations"


def test_get_stats_tracks_regen():
    stack = _stack([0.0, 1.0, 0.0])
    ctl = CognitiveRegenerationController()
    ctl.revive(stack)
    stats = ctl.get_stats()
    assert stats["regenerations"] == 1
    assert stats["last_strategy"] == "revive_blend"

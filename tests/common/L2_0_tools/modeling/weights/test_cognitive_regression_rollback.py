# -*- coding: utf-8 -*-
"""认知坍塌“坏死 → 坍塌 → 回滚”集成测试 (detect_cognitive_regression)

背景：神经元病毒/免疫返祖导致认知方向在世代间急剧反转（cosine < -0.5），
detect_cognitive_regression 必须：
  - 识别出“振荡回归”（oscillation_regression）并给出 alert=True
  - 在 allow_rollback=True 时附带可回滚的目标世代权重快照

本测试用确定性的权重序列驱动整条判定路径：
  - 方向反转序列 → alert=True + 回滚快照指向坍缩前的健康世代
  - 线性进化序列 → 不告警、无回滚
  - 弱世代（<3 代）→ 判为 insufficient_generations，不误报
  - 正交偏移 → 不告警
  - allow_rollback=False → 仍告警但只读告警，不携带回滚权重
"""
import torch
import pytest

from common.L2_0_tools.modeling.weights.cognitive_stack import (
    CognitiveWeightStack,
    classify_direction_cosine,
)


# ── 辅助：按标量序列构筑确定性权重堆栈 ──────────────────────────

def _push_seq(stack: CognitiveWeightStack, values, start_gen: int = 1):
    """按 values 逐代压入 {"w": tensor([v])}，返回起止世代索引列表"""
    for i, v in enumerate(values, start=start_gen):
        stack.push({"w": torch.tensor([float(v)], dtype=torch.float32)},
                   phase=f"g{i}", loss=float(len(values) - i))
    return list(range(start_gen, start_gen + len(values)))


def _stack(values, max_generations=5):
    stack = CognitiveWeightStack(max_generations=max_generations)
    _push_seq(stack, values)
    return stack


# ── 测试用例 ──────────────────────────────────────────────

def test_oscillation_regression_triggers_alert_and_rollback():
    """坏死：方向急剧反转 (0 → 1 → 0)，cosine=-1 → alert + 回滚快照指向世代 g2"""
    stack = _stack([0.0, 1.0, 0.0])

    report = stack.detect_cognitive_regression()

    assert report["cosine"] == pytest.approx(-1.0, abs=1e-6)
    assert classify_direction_cosine(report["cosine"]) == "oscillation_regression"
    assert report["state"] == "oscillation_regression"
    assert report["alert"] is True
    assert report["rollback_available"] is True
    assert report["rollback_weights"] is not None
    # 回滚快照 = 世代 g2（索引1）的权重，即坍缩前的健康世代
    assert report["rollback_weights"]["w"].item() == pytest.approx(1.0, abs=1e-6)


def test_rollback_weights_restore_pre_collapse_generation():
    """回滚：快照目标世代与坍缩前世代（gen2_from）权重逐元素一致"""
    stack = _stack([0.5, 2.0, 0.25])
    report = stack.detect_cognitive_regression(gen2_from=-2, gen2_to=-1)

    assert report["alert"] is True
    target = stack._generations[-2].weights["w"]
    assert torch.allclose(report["rollback_weights"]["w"], target)


def test_linear_evolution_no_alert():
    """健康：方向一致递增 (0 → 1 → 2)，cosine=1 → 不告警、无回滚"""
    stack = _stack([0.0, 1.0, 2.0])
    report = stack.detect_cognitive_regression()

    assert report["cosine"] == pytest.approx(1.0, abs=1e-6)
    assert report["state"] == "linear_evolution"
    assert report["alert"] is False
    assert report["rollback_available"] is False
    assert report["rollback_weights"] is None


def test_orthogonal_shift_no_alert():
    """正交偏移：梯度退化（grad2 范数为零）→ cosine=0，不告警"""
    stack = _stack([0.0, 1.0, 1.0])
    report = stack.detect_cognitive_regression()

    assert report["cosine"] == pytest.approx(0.0, abs=1e-6)
    assert report["state"] == "orthogonal_shift"
    assert report["alert"] is False


def test_insufficient_generations_no_false_positive():
    """弱世代：不足 3 代 → 判为 insufficient_generations，不误报"""
    stack = _stack([0.0, 1.0])
    report = stack.detect_cognitive_regression()

    assert report["state"] == "insufficient_generations"
    assert report["alert"] is False
    assert report["cosine"] == 0.0
    assert report["rollback_available"] is False
    assert report["rollback_weights"] is None


def test_allow_rollback_false_keeps_alert_without_snapshot():
    """只读告警：allow_rollback=False 时仍 alert，但不携带回滚快照"""
    stack = _stack([0.0, 1.0, 0.0])
    report = stack.detect_cognitive_regression(allow_rollback=False)

    assert report["alert"] is True
    assert report["state"] == "oscillation_regression"
    assert report["rollback_available"] is False
    assert report["rollback_weights"] is None


def test_rollback_weights_is_actual_generation_reference():
    """回滚快照指向真实世代对象，而非新分配副本（坍缩后可直接恢复）"""
    stack = _stack([1.0, 3.0, 0.5])
    report = stack.detect_cognitive_regression()
    target_generation = stack._generations[-2]
    assert report["alert"] is True
    # 快照应等于目标世代的权重对象（内容一致性足以用于恢复）
    assert torch.equal(report["rollback_weights"]["w"], target_generation.weights["w"])

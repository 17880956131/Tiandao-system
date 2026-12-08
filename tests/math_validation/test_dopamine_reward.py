# -*- coding: utf-8 -*-
"""
L2 子系统级动力学验证 — 多巴胺奖励系统 DopamineRewardSystem

验证项目：
  DOP-01 ~ DOP-06：TD(0)误差计算、价值函数、奖励复合、多巴胺信号、
                  唤醒度映射、时序一致性

数学基础：
  - TD(0): δ = r + γ V(s') - V(s)
  - 奖励复合: r = explicit + loss_improvement*2 + novelty*0.5 + baseline
  - 多巴胺: sigmoid(RPE × 5)，基线0.1

运行方式：
  python -m pytest tests/math_validation/test_dopamine_reward.py -v -s
"""

import sys
import os
import math
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_1_models.neural.brain_core import DopamineRewardSystem


class TestRPEComputation:
    """DOP-01: RPE计算 — TD误差结构正确。"""

    def test_DOP01_rpe_returns_expected_keys(self):
        """DOP-01a: RPE返回所有预期字段"""
        drs = DopamineRewardSystem(gamma=0.9, alpha=0.1)
        result = drs.compute_rpe(
            current_state_features=np.ones(32, dtype=np.float32),
            actual_reward=0.5,
        )
        for key in ['rpe', 'dopamine', 'expected_value', 'actual_reward', 'value_estimate']:
            assert key in result

    def test_DOP01_rpe_sign_positive_reward(self):
        """DOP-01b: 正奖励产生正RPE"""
        drs = DopamineRewardSystem(gamma=0.9, alpha=0.1)
        result = drs.compute_rpe(
            current_state_features=np.zeros(32, dtype=np.float32),
            actual_reward=1.0,
        )
        assert result['rpe'] > 0

    def test_DOP01_rpe_sign_negative(self):
        """DOP-01c: 零奖励时RPE可正可负"""
        drs = DopamineRewardSystem(gamma=0.9, alpha=0.1)
        for i in range(5):
            result = drs.compute_rpe(
                current_state_features=np.ones(32, dtype=np.float32),
                actual_reward=0.0,
            )
        assert -1.0 <= result['rpe'] <= 1.0

    def test_DOP01_rpe_clipped(self):
        """DOP-01d: RPE被裁剪到[-1, 1]"""
        drs = DopamineRewardSystem(gamma=0.9, alpha=0.1)
        for _ in range(10):
            result = drs.compute_rpe(
                current_state_features=np.random.randn(32).astype(np.float32) * 10,
                actual_reward=100.0,
            )
            assert -1.0 <= result['rpe'] <= 1.0


class TestValueFunction:
    """DOP-02: 价值函数 — V(s) MLP近似正确。"""

    def test_DOP02_value_estimate_finite(self):
        """DOP-02a: V(s)输出有限值"""
        drs = DopamineRewardSystem(gamma=0.9, alpha=0.1)
        result = drs.compute_rpe(
            current_state_features=np.ones(32, dtype=np.float32),
            actual_reward=0.5,
        )
        assert np.isfinite(result['value_estimate'])

    def test_DOP02_expected_value_updates(self):
        """DOP-02b: expected_value随学习更新"""
        drs = DopamineRewardSystem(gamma=0.9, alpha=0.5)
        initial = drs.expected_value
        for _ in range(10):
            drs.compute_rpe(
                current_state_features=np.ones(32, dtype=np.float32),
                actual_reward=1.0,
            )
        assert drs.expected_value != initial


class TestRewardComposite:
    """DOP-03: 奖励复合 — 多种奖励成分求和。"""

    def test_DOP03_baseline_reward_even_without_input(self):
        """DOP-03a: 无显式奖励时仍有基线奖励"""
        drs = DopamineRewardSystem(gamma=0.9, baseline_reward=0.1)
        result = drs.compute_rpe(
            current_state_features=np.zeros(32, dtype=np.float32),
        )
        assert result['actual_reward'] > 0

    def test_DOP03_novelty_boosts_reward(self):
        """DOP-03b: 新颖度增加奖励"""
        drs1 = DopamineRewardSystem(gamma=0.9, baseline_reward=0.0)
        drs2 = DopamineRewardSystem(gamma=0.9, baseline_reward=0.0)
        r1 = drs1.compute_rpe(np.zeros(32, dtype=np.float32), novelty=0.0)
        r2 = drs2.compute_rpe(np.zeros(32, dtype=np.float32), novelty=1.0)
        assert r2['actual_reward'] > r1['actual_reward']

    def test_DOP03_loss_improvement_boosts_reward(self):
        """DOP-03c: loss下降增加奖励"""
        drs = DopamineRewardSystem(gamma=0.9, baseline_reward=0.0)
        r1 = drs.compute_rpe(np.zeros(32, dtype=np.float32), loss_improvement=0.0)
        r2 = drs.compute_rpe(np.zeros(32, dtype=np.float32), loss_improvement=0.5)
        assert r2['actual_reward'] > r1['actual_reward']


class TestDopamineSignal:
    """DOP-04: 多巴胺信号 — sigmoid输出。"""

    def test_DOP04_dopamine_in_range(self):
        """DOP-04a: 多巴胺在[0,1]范围"""
        drs = DopamineRewardSystem(gamma=0.9, alpha=0.1)
        for _ in range(20):
            result = drs.compute_rpe(
                current_state_features=np.random.randn(32).astype(np.float32) * 2,
                actual_reward=np.random.randn() * 0.5,
            )
            assert 0.0 <= result['dopamine'] <= 1.0

    def test_DOP04_dopamine_positive_for_positive_rpe(self):
        """DOP-04b: 正RPE→高多巴胺"""
        drs = DopamineRewardSystem(gamma=0.9, alpha=0.1)
        result = drs.compute_rpe(np.zeros(32, dtype=np.float32), actual_reward=2.0)
        assert result['dopamine'] >= 0.5


class TestArousalMapping:
    """DOP-05: 唤醒度映射 — RPE→arousal。"""

    def test_DOP05_arousal_default_no_history(self):
        """DOP-05a: 无历史时返回默认值"""
        drs = DopamineRewardSystem(gamma=0.9)
        a = drs.get_arousal_from_dopamine()
        assert a == pytest.approx(0.5, abs=0.01)

    def test_DOP05_arousal_in_range(self):
        """DOP-05b: 有历史后唤醒度在[0.3, 1]范围"""
        drs = DopamineRewardSystem(gamma=0.9, alpha=0.1)
        for _ in range(10):
            drs.compute_rpe(np.random.randn(32).astype(np.float32) * 0.5,
                            actual_reward=np.random.randn() * 0.3)
        a = drs.get_arousal_from_dopamine()
        assert 0.3 <= a <= 1.0


class TestTemporalConsistency:
    """DOP-06: 时序一致性 — 数据正确记录。"""

    def test_DOP06_value_history_length(self):
        """DOP-06a: value_history增长"""
        drs = DopamineRewardSystem(gamma=0.9, alpha=0.1)
        for i in range(5):
            drs.compute_rpe(np.ones(32, dtype=np.float32) * i * 0.1,
                            actual_reward=0.1)
        assert len(drs.value_history) == 5
        assert len(drs.rpe_history) == 5

    def test_DOP06_history_capped(self):
        """DOP-06b: 历史长度被限制"""
        drs = DopamineRewardSystem(gamma=0.9, alpha=0.1)
        for i in range(120):
            drs.compute_rpe(np.ones(32, dtype=np.float32) * 0.1,
                            actual_reward=0.1)
        assert len(drs.value_history) <= 100


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])

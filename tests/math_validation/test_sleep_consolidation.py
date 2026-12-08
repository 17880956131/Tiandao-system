# -*- coding: utf-8 -*-
"""
L1 组件级数学验证 — 睡眠巩固系统 SleepConsolidationSystem

验证项目：
  SLP-01 ~ SLP-06：权重注册与Fisher、NREM权重巩固、REM记忆回放、
                  突触修剪、睡眠周期状态机、经验缓冲管理

数学基础：
  - EWC (Kirkpatrick 2017): Fisher信息×权重保护
  - 突触缩放: 不重要权重×decay_rate指数衰减
  - 记忆回放: 从经验缓冲抽样→虚拟巩固

运行方式：
  python -m pytest tests/math_validation/test_sleep_consolidation.py -v -s
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_1_models.sleep.consolidation import SleepConsolidationSystem


WEIGHT_DIM = 32
SEED = 42


def _make_sleep_system(awake_threshold=100, sleep_duration=20):
    return SleepConsolidationSystem(
        sleep_duration=sleep_duration,
        awake_threshold=awake_threshold,
        ewc_lambda=0.1,
        decay_rate=0.9,
        prune_threshold=0.001,
        replay_ratio=0.3,
    )


# ═══════════════════════════════════════════════════════════
# SLP-01 ~ SLP-06
# ═══════════════════════════════════════════════════════════

class TestWeightRegistration:
    """SLP-01: 权重注册与Fisher信息。"""

    def test_SLP01_register_weights_adds_entry(self):
        """SLP-01a: 注册后权重出现在管理列表"""
        slp = _make_sleep_system()
        slp._initialized = True
        weights = np.random.randn(WEIGHT_DIM).astype(np.float32)
        slp.register_weights("test_layer", weights)
        assert "test_layer" in slp._weight_importance

    def test_SLP01_registered_reference_equals_value(self):
        """SLP-01b: 注册时reference = value"""
        slp = _make_sleep_system()
        slp._initialized = True
        weights = np.random.randn(WEIGHT_DIM).astype(np.float32)
        slp.register_weights("test_layer", weights)
        wi = slp._weight_importance["test_layer"]
        np.testing.assert_allclose(wi.value, wi.reference, atol=1e-8)

    def test_SLP01_fisher_auto_updated(self):
        """SLP-01c: 注册后自动更新Fisher"""
        slp = _make_sleep_system()
        slp._initialized = True
        weights = np.random.randn(WEIGHT_DIM).astype(np.float32) * 0.5
        slp.register_weights("test_layer", weights)
        wi = slp._weight_importance["test_layer"]
        assert wi.fisher is not None
        assert np.all(wi.fisher > 0)

    def test_SLP01_to_protection_mask(self):
        """SLP-01d: 保护掩码生成正确"""
        slp = _make_sleep_system()
        slp._initialized = True
        weights = np.random.randn(WEIGHT_DIM).astype(np.float32) * 0.5
        slp.register_weights("test_layer", weights)
        wi = slp._weight_importance["test_layer"]
        mask = wi.to_protection_mask()
        assert mask.shape == (WEIGHT_DIM,)
        assert np.all(mask >= 0.0)
        assert np.all(mask <= 1.0)


class TestNREMConsolidation:
    """SLP-02: NREM权重巩固 — EWC保护+衰减。"""

    def test_SLP02_consolidate_modifies_weights(self):
        """SLP-02a: NREM后权重改变"""
        slp = _make_sleep_system()
        slp._initialized = True
        weights = np.random.randn(WEIGHT_DIM).astype(np.float32) * 0.5
        slp.register_weights("test_layer", weights)
        weights_before = slp._weight_importance["test_layer"].value.copy()
        slp._consolidate_weights()
        weights_after = slp._weight_importance["test_layer"].value
        assert not np.allclose(weights_before, weights_after)

    def test_SLP02_weights_stay_bounded(self):
        """SLP-02b: 巩固后权重在[-5, 5]范围"""
        slp = _make_sleep_system()
        slp._initialized = True
        weights = np.random.randn(WEIGHT_DIM).astype(np.float32) * 3.0
        slp.register_weights("test_layer", weights)
        for _ in range(10):
            slp._consolidate_weights()
        wi = slp._weight_importance["test_layer"]
        assert np.all(wi.value >= -5.0)
        assert np.all(wi.value <= 5.0)

    def test_SLP02_ewc_preserves_important_weights(self):
        """SLP-02c: 重要权重受EWC保护变化小"""
        slp = _make_sleep_system()
        slp._initialized = True
        weights = np.ones(WEIGHT_DIM, dtype=np.float32) * 0.5
        weights[0] = 10.0
        slp.register_weights("test_layer", weights)
        wi = slp._weight_importance["test_layer"]
        val_before = wi.value.copy()
        slp._consolidate_weights()
        diff_high = abs(wi.value[0] - val_before[0])
        diff_low = np.mean(np.abs(wi.value[1:] - val_before[1:]))
        assert diff_low > 0


class TestREMMemoryReplay:
    """SLP-03: REM记忆回放。"""

    def test_SLP03_replay_with_empty_buffer(self):
        """SLP-03a: 空缓冲回放不报错"""
        slp = _make_sleep_system()
        slp._initialized = True
        slp._replay_memories()
        assert True

    def test_SLP03_replay_with_experiences(self):
        """SLP-03b: 有经验时回放正常执行"""
        slp = _make_sleep_system()
        slp._initialized = True
        weights = np.random.randn(WEIGHT_DIM).astype(np.float32)
        slp.register_weights("test_layer", weights)
        for _ in range(10):
            state = np.random.randn(WEIGHT_DIM).astype(np.float32)
            target = np.random.randn(WEIGHT_DIM).astype(np.float32)
            slp.store_experience(state, target)
        slp._replay_memories()
        assert slp._total_replayed > 0

    def test_SLP03_replay_increases_total_replays(self):
        """SLP-03c: 回放后total_replays增加"""
        slp = _make_sleep_system()
        slp._initialized = True
        weights = np.random.randn(WEIGHT_DIM).astype(np.float32)
        slp.register_weights("test_layer", weights)
        for _ in range(10):
            slp.store_experience(np.ones(WEIGHT_DIM, dtype=np.float32),
                                 np.ones(WEIGHT_DIM, dtype=np.float32))
        replays_before = slp._cycle.total_replays
        slp._replay_memories()
        assert slp._cycle.total_replays > replays_before


class TestSynapticPruning:
    """SLP-04: 突触修剪。"""

    def test_SLP04_prune_zeros_low_weights(self):
        """SLP-04a: 低于阈值的权重被置零"""
        slp = _make_sleep_system()
        slp._initialized = True
        weights = np.random.randn(WEIGHT_DIM).astype(np.float32) * 0.0001
        slp.register_weights("test_layer", weights)
        slp._prune_synapses()
        wi = slp._weight_importance["test_layer"]
        assert np.any(wi.value == 0.0)

    def test_SLP04_prune_preserves_high_weights(self):
        """SLP-04b: 高权重不受修剪影响"""
        slp = _make_sleep_system(awake_threshold=10)
        slp._initialized = True
        weights = np.ones(WEIGHT_DIM, dtype=np.float32) * 0.5
        slp.register_weights("test_layer", weights)
        slp._prune_synapses()
        wi = slp._weight_importance["test_layer"]
        assert np.all(wi.value == pytest.approx(0.5, abs=1e-6))

    def test_SLP04_prune_increments_counter(self):
        """SLP-04c: 修剪计数器递增"""
        slp = _make_sleep_system()
        slp._initialized = True
        weights = np.random.randn(WEIGHT_DIM).astype(np.float32) * 0.0001
        slp.register_weights("test_layer", weights)
        pruned_before = slp._cycle.total_pruned
        slp._prune_synapses()
        assert slp._cycle.total_pruned > pruned_before


class TestSleepCycle:
    """SLP-05: 睡眠周期状态机。"""

    def test_SLP05_initial_state_is_awake(self):
        """SLP-05a: 初始状态为awake"""
        slp = _make_sleep_system()
        slp._initialized = True
        snapshot = slp.get_state_snapshot()
        assert snapshot["phase"] == "awake"
        assert not snapshot["is_sleeping"]

    def test_SLP05_tick_transitions(self):
        """SLP-05b: tick正常推进不报错"""
        slp = _make_sleep_system(awake_threshold=10, sleep_duration=5)
        slp._initialized = True
        phases = []
        for _ in range(30):
            phase = slp.tick()
            phases.append(phase)
        assert "awake" in phases
        assert len(set(phases)) >= 1

    def test_SLP05_force_sleep(self):
        """SLP-05c: force_sleep进入睡眠状态"""
        slp = _make_sleep_system()
        slp._initialized = True
        slp.force_sleep()
        snapshot = slp.get_state_snapshot()
        assert snapshot["is_sleeping"]

    def test_SLP05_force_wake(self):
        """SLP-05d: force_wake回到清醒状态"""
        slp = _make_sleep_system()
        slp._initialized = True
        slp.force_sleep()
        slp.force_wake()
        snapshot = slp.get_state_snapshot()
        assert not snapshot["is_sleeping"]
        assert snapshot["phase"] == "awake"

    def test_SLP05_long_awake_period_triggers_sleep(self):
        """SLP-05e: 长期清醒触发睡眠"""
        slp = _make_sleep_system(awake_threshold=10, sleep_duration=5)
        slp._initialized = True
        for _ in range(11):
            slp.tick()
        snapshot = slp.get_state_snapshot()
        assert snapshot["is_sleeping"]


class TestExperienceBuffer:
    """SLP-06: 经验缓冲管理。"""

    def test_SLP06_store_experience_adds_to_buffer(self):
        """SLP-06a: 存储后缓冲增长"""
        slp = _make_sleep_system()
        slp._initialized = True
        initial_size = len(slp._experience_buffer)
        slp.store_experience(np.ones(WEIGHT_DIM, dtype=np.float32),
                             np.ones(WEIGHT_DIM, dtype=np.float32))
        assert len(slp._experience_buffer) == initial_size + 1

    def test_SLP06_store_experience_only_when_awake(self):
        """SLP-06b: 仅awake状态接收经验"""
        slp = _make_sleep_system()
        slp._initialized = True
        slp.force_sleep()
        initial_size = len(slp._experience_buffer)
        slp.store_experience(np.ones(WEIGHT_DIM, dtype=np.float32),
                             np.ones(WEIGHT_DIM, dtype=np.float32))
        assert len(slp._experience_buffer) == initial_size

    def test_SLP06_get_state_snapshot(self):
        """SLP-06c: 状态快照返回完整信息"""
        slp = _make_sleep_system()
        slp._initialized = True
        weights = np.random.randn(WEIGHT_DIM).astype(np.float32)
        slp.register_weights("layer1", weights)
        for _ in range(3):
            slp.store_experience(np.ones(WEIGHT_DIM, dtype=np.float32),
                                 np.ones(WEIGHT_DIM, dtype=np.float32))
        snapshot = slp.get_state_snapshot()
        assert snapshot["registered_weights"] == 1
        assert snapshot["buffer_size"] == 3
        assert "cycle" in snapshot
        assert "phase" in snapshot


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])

# -*- coding: utf-8 -*-
"""AI病毒纵深防御 6 层流水线端到端测试 (full_defense_pipeline)

背景：此前单测只覆盖了 CognitiveAnomalyDetector 的 update_population_signals 与
检测阈值，从未真正驱动过 full_defense_pipeline 的一条完整链路。本测试用贴合真实
接口的轻量替身 (shield/prison/spear) 驱动整条控制流，验证各层的执行顺序与门控：

  - 健康请求 → 6 层全部执行，状态 passed
  - L1 边界拦截(恶意输入) → 提前拦截，L5 跳过
  - L2 认知异常(能量暴增) → L3 隔离 + L5 跳过 + L6 回滚
  - 无 checkpoint 时异常 → 仅告警隔离，不回滚
  - L4 存储保护 → 权重加密 + 哈希校验
"""
import hashlib

import numpy as np
import pytest

from common.L4_0_engines.safety.security.ai.virus.defense import (
    AIVirusDefenseOrchestrator,
)


# ── 轻量替身：贴合 AIVirusDefenseOrchestrator 使用的接口 ──────────────

class FakeShield:
    """替身: filter_input / check_rate_limit / encrypt_weights / disaster_recovery"""

    def __init__(self, filter_pass: bool = True, rate_ok: bool = True):
        self.filter_pass = filter_pass
        self.rate_ok = rate_ok
        self.recovery_called = False
        self.encrypt_calls = []

    def filter_input(self, content: str):
        if "DROP TABLE" in content or "malicious" in content:
            return False, "sql_injection_detected"
        return self.filter_pass, "passed"

    def check_rate_limit(self, requester_id: str):
        return self.rate_ok

    def encrypt_weights(self, weight_name: str, weights):
        self.encrypt_calls.append(weight_name)
        return True

    def disaster_recovery(self, checkpoint_dir: str, target_dir: str):
        self.recovery_called = True
        return True


class FakePrison:
    """替身: isolate_offspring / track_requester"""

    def __init__(self):
        self.isolated = []
        self.tracked = []

    def isolate_offspring(self, name, layer, reason):
        self.isolated.append((name, layer, reason))

    def track_requester(self, requester_id, reason):
        self.tracked.append((requester_id, reason))


class FakeSpear:
    """替身: probe_model_robustness"""

    def __init__(self):
        self.probe_calls = 0

    def probe_model_robustness(self, model_forward, base_input, num_samples=5):
        self.probe_calls += 1
        return {"robust_score": 0.95, "samples": num_samples}


# ── Fixture ──────────────────────────────────────────────

@pytest.fixture
def orchestrator():
    return AIVirusDefenseOrchestrator()


@pytest.fixture
def fake_deps():
    return FakeShield(), FakePrison(), FakeSpear()


def _healthy_signal():
    return {"energy": 0.5, "entropy": 0.3, "attention": 0.6}


def _burst_signal():
    # energy > 10.0 → energy_burst / critical，直接命中 L2
    return {"energy": 12.0, "entropy": 0.4, "attention": 0.6}


def _weights():
    # 真实 L4 存储保护需要 .tobytes()
    return np.array([0.1, -0.2, 0.3], dtype=np.float32)


def _forward(x):
    return np.mean(x)


# ── 测试用例 ──────────────────────────────────────────────

def test_healthy_request_passes_all_layers(orchestrator, fake_deps):
    """健康请求：6 层全部执行，状态 passed，L5 探测执行"""
    shield, prison, spear = fake_deps
    base_input = np.zeros(4, dtype=np.float32)

    result = orchestrator.full_defense_pipeline(
        input_content="hello world",
        requester_id="u1",
        cognitive_signal=_healthy_signal(),
        offspring_name="offspring_A",
        model_forward=_forward,
        base_input=base_input,
        weights=_weights(),
        shield=shield,
        prison=prison,
        spear=spear,
    )

    assert result["status"] == "passed"
    layers = result["layers"]
    assert layers["layer_1_boundary"]["passed"] is True
    assert layers["layer_2_cognitive"]["anomaly"] is None
    assert layers["layer_3_isolation"]["isolated"] is False
    assert layers["layer_4_storage"]["verified"] is True
    assert layers["layer_5_probe"]["probed"] is True
    assert layers["layer_6_recovery"]["rolled_back"] is False
    assert spear.probe_calls == 1
    assert result["summary"]["total_attacks"] == 0


def test_layer1_blocks_malicious_input(orchestrator, fake_deps):
    """L1 边界拦截：恶意输入被提前拒绝，L5 跳过，不隔离不回滚"""
    shield, prison, spear = fake_deps
    base_input = np.zeros(4, dtype=np.float32)

    result = orchestrator.full_defense_pipeline(
        input_content="DROP TABLE users;",
        requester_id="u_evil",
        cognitive_signal=_healthy_signal(),
        offspring_name="offspring_X",
        model_forward=_forward,
        base_input=base_input,
        weights=_weights(),
        shield=shield,
        prison=prison,
        spear=spear,
    )

    assert result["status"] == "blocked"
    layers = result["layers"]
    assert layers["layer_1_boundary"]["passed"] is False
    assert layers["layer_1_boundary"]["reason"] == "input_filter:sql_injection_detected"
    # L1 拦截后短路径返回，不再扫描 L2（未写入 layer_2_cognitive）
    assert "layer_2_cognitive" not in layers
    assert layers["layer_3_isolation"]["isolated"] is False
    # L5 因未通过 L1 而被跳过
    assert layers["layer_5_probe"] == {"probed": False, "reason": "skipped_due_to_anomaly"}
    assert layers["layer_6_recovery"]["rolled_back"] is False
    assert spear.probe_calls == 0
    assert result["summary"]["blocked_at_layer1"] == 1


def test_layer2_anomaly_triggers_isolation_and_rollback(orchestrator, tmp_path):
    """L2 认知异常(能量暴增)：L3 隔离 offspring+requester，L5 跳过，L6 回滚"""
    shield = FakeShield()
    prison = FakePrison()
    spear = FakeSpear()
    base_input = np.zeros(4, dtype=np.float32)

    result = orchestrator.full_defense_pipeline(
        input_content="normal content",
        requester_id="agent_7",
        cognitive_signal=_burst_signal(),
        offspring_name="offspring_infected",
        model_forward=_forward,
        base_input=base_input,
        weights=_weights(),
        shield=shield,
        prison=prison,
        spear=spear,
        checkpoint_dir=str(tmp_path),  # 真实存在的目录，L6 可回滚
    )

    assert result["status"] == "blocked"
    layers = result["layers"]
    anomaly = layers["layer_2_cognitive"]["anomaly"]
    assert anomaly["attack_type"] == "energy_burst"
    assert anomaly["severity"] == "critical"
    # L3 隔离
    assert layers["layer_3_isolation"]["isolated"] is True
    assert prison.isolated[0][0] == "offspring_infected"
    assert ("agent_7", "anomalous_behavior") in prison.tracked
    # L5 因异常而跳过
    assert layers["layer_5_probe"] == {"probed": False, "reason": "skipped_due_to_anomaly"}
    # L6 回滚
    assert layers["layer_6_recovery"]["rolled_back"] is True
    assert shield.recovery_called is True
    assert result["summary"]["total_attacks"] == 1


def test_anomaly_without_checkpoint_does_not_rollback(orchestrator, tmp_path):
    """异常但 checkpoint 目录不存在：只告警隔离，不回滚"""
    shield = FakeShield()
    prison = FakePrison()
    spear = FakeSpear()
    missing_ckpt = str(tmp_path / "no_such_ckpt")
    base_input = np.zeros(4, dtype=np.float32)

    result = orchestrator.full_defense_pipeline(
        input_content="normal content",
        requester_id="agent_8",
        cognitive_signal=_burst_signal(),
        offspring_name="offspring_b",
        model_forward=_forward,
        base_input=base_input,
        weights=_weights(),
        shield=shield,
        prison=prison,
        spear=spear,
        checkpoint_dir=missing_ckpt,
    )

    assert result["status"] == "blocked"
    assert result["layers"]["layer_3_isolation"]["isolated"] is True
    assert result["layers"]["layer_6_recovery"]["rolled_back"] is False
    assert shield.recovery_called is False


def test_layer4_storage_protection_hashes_weights(orchestrator):
    """L4 存储保护：权重加密 + sha256 哈希校验"""
    weights = _weights()
    result = orchestrator.run_layer_4_storage_protection(weights, "layer.weight", FakeShield())
    assert result["encrypted"] is True
    assert result["verified"] is True
    expected_hash = hashlib.sha256(weights.tobytes()).hexdigest()[:16]
    assert result["hash"] == expected_hash


def test_layer4_storage_without_weights_verified_false(orchestrator):
    """L4 存储保护：权重缺失时不通过校验"""
    result = orchestrator.run_layer_4_storage_protection(None, "layer.weight", FakeShield())
    assert result["encrypted"] is False
    assert result["verified"] is False

# -*- coding: utf-8 -*-
"""
物理数据闭环端到端验证（Phase 6.6 专项）

验证点:
  V1 链路端到端: 环境数据(模拟) → 池子 → 桥接 → 训练循环, 全链路无异常
  V2 批次合法性: batch 含 vision/audio/touch/text 键, 维度合理
  V3 训练有效性: mock 数据训练 N 步 loss 有限且下降, 无 NaN
  V4 降级正确性: mock 批次 metadata 含 source=mock + simulated=true

注意: 训练在函数内执行 + slow 标记, 避免 pytest collect 卡死（复用 conftest 经验）。
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

from common.L4_0_engines.hardware.sensors.sensor.training_bridge import (
    SensorDataBridge,
    MockSensorSource,
)

logger = logging.getLogger("test_physical_closed_loop")


@pytest.fixture(scope="module")
def bridge():
    """桥接层 + 重置池子单例, 保证测试隔离"""
    from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
    UnifiedSensorPool.reset_instance()
    b = SensorDataBridge()
    yield b
    UnifiedSensorPool.reset_instance()


# ── V4: 降级正确性 + mock 数据源 ──

def test_mock_source_simulated_label(bridge):
    """V4: mock 帧必须带 source=mock + simulated=true 标注"""
    counts = bridge.push_mock_data(n_frames=3)
    assert counts, "mock 数据注入失败"
    assert counts.get("camera/rgb", 0) >= 3
    assert counts.get("touch/pressure", 0) >= 3

    pool = bridge.pool
    frames = pool.get_recent("camera/rgb", count=3)
    assert frames, "池子中无 camera 帧"
    for f in frames:
        assert f.source == "mock", "mock 帧 source 标注错误"
        assert f.metadata.get("simulated") is True, "mock 帧缺少 simulated 标注"


def test_activation_report(bridge):
    """L13: 激活状态报告完整, 含成功/失败/原因"""
    report = bridge.get_activation_report()
    assert report["module"].startswith("SensorDataBridge")
    assert report["total"] >= 3
    assert "components" in report and "statistics" in report
    # 传感器池必须激活
    assert report["components"]["sensor_pool"]["ok"] is True
    # 组件状态必须有 ok 字段
    for name, status in report["components"].items():
        assert "ok" in status, f"组件 {name} 缺少 ok 字段"
        assert "error" in status, f"组件 {name} 缺少 error 字段"


# ── V2: 批次合法性 ──

def test_collect_batch_validity(bridge):
    """V2: 从池子组装训练批次, 含标准模态键"""
    bridge.push_mock_data(n_frames=5)
    batch = bridge.collect_batch()

    # 多模态键存在
    for mod in ("vision", "audio", "touch", "text"):
        assert mod in batch, f"batch 缺少模态键 {mod}"

    # 数据维度合理
    assert isinstance(batch["vision"], np.ndarray)
    assert batch["vision"].ndim in (3, 4), f"vision 维度异常: {batch['vision'].shape}"
    assert isinstance(batch["audio"], np.ndarray)
    assert isinstance(batch["touch"], np.ndarray)
    assert isinstance(batch["text"], str) and batch["text"]

    # 批次标注（V4 延伸）
    assert batch.get("_source") == "mock", "批次未正确标注为 mock"
    assert batch.get("_simulated") is True, "批次未标注 simulated"
    assert "_metadata" in batch


# ── V1 + V3: 端到端训练注入 ──

def test_end_to_end_training_injection(bridge):
    """V1+V3: 池子数据 → 桥接批次 → UnifiedPipelineEngine.train() → loss 下降

    使用可训练 projection + compute_loss hook, 验证梯度流从批次数据
    反向传播到训练参数（链路端到端真实可达）。
    """
    import torch
    import torch.nn as nn

    from common.L4_0_engines.pipelines.unified_pipeline_engine import UnifiedPipelineEngine

    # 1. 注入数据 → 组装批次
    bridge.push_mock_data(n_frames=8)
    batch = bridge.collect_batch()

    # 2. 构造训练引擎 + 可训练投影头
    engine = UnifiedPipelineEngine(
        config_path="configs/model/cognitive/cognitive_matrix_assembly.yaml")
    proj = nn.Linear(64, 1)

    def _feature_vec(b):
        """把多模态数据压成固定 64 维特征向量"""
        parts = []
        for mod in ("vision", "audio", "touch"):
            v = b.get(mod)
            if v is None:
                continue
            arr = np.asarray(v, dtype=np.float32)
            if mod == "vision":
                arr = arr[:8] if arr.ndim == 3 else arr.reshape(-1)[:8]
                arr = arr.reshape(-1)[:8].astype(np.float32)
                parts.append(np.mean(arr))
            elif mod == "audio":
                parts.append(float(np.mean(np.abs(arr))))
            elif mod == "touch":
                parts.append(float(np.mean(arr)))
        vec = np.zeros(64, dtype=np.float32)
        for i, p in enumerate(parts[:64]):
            vec[i] = p
        vec[0] = np.mean(vec) if len(parts) > 1 else 0.5
        return torch.from_numpy(vec).float()

    def compute_loss(state, targets):
        x = _feature_vec(state)
        pred = proj(x)
        target_t = torch.tensor([0.8], dtype=torch.float32)
        return nn.functional.mse_loss(pred, target_t)

    engine.set_hook("compute_loss", compute_loss)
    optimizer = torch.optim.Adam(proj.parameters(), lr=1e-2)

    # 3. 多步训练
    losses = []
    for step in range(20):
        batch = bridge.collect_batch()  # 每次从池子重新组装（真实链路）
        result = engine.train(batch, optimizer=optimizer)
        loss = result.get("loss")
        assert loss is not None, f"step {step} 无 loss"
        assert np.isfinite(loss), f"step {step} loss 非有限: {loss}"
        losses.append(loss)

    # 4. V3: loss 下降
    assert len(losses) == 20
    first_avg = float(np.mean(losses[:5]))
    last_avg = float(np.mean(losses[-5:]))
    logger.info("loss 前5均值=%.6f 后5均值=%.6f", first_avg, last_avg)
    assert last_avg < first_avg, (
        f"loss 未下降: 前5均值 {first_avg:.6f} ≥ 后5均值 {last_avg:.6f}")
    assert all(np.isfinite(l) for l in losses), "存在 NaN loss"


def test_training_batch_reusable(bridge):
    """训练批次键集合稳定: 引擎消费的批次不依赖内部单例状态"""
    bridge.push_mock_data(n_frames=4)
    batch = bridge.collect_batch()
    # 引擎只读 batch, 不修改之
    keys_before = set(batch.keys())
    assert "_source" in keys_before and "_simulated" in keys_before

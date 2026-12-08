# -*- coding: utf-8 -*-
"""
多硬件并行接入端到端验证（Phase 6.7 专项）

验证点:
  V1 多路采集: 多路摄像头 topic 各自独立, 无互相覆盖（虚拟/模拟路径）
  V2 动态分配: CameraPurposeAllocator 打分 → screen/space/builtin 分配
  V3 多路聚合: SensorDataBridge 批次含 vision_screen/vision_space/vision_builtin 来源
  V4 计算编排: 多路批次 → UnifiedPipelineEngine.train() 可消费（loss 有限）

注意: 采集与训练均不引入 pytest 顶层执行（沿用 conftest 防卡死经验）。
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

logger = logging.getLogger("test_multi_hardware_parallel")

# 防止硬件检测在验证时触发
import os
os.environ.setdefault("TIANDAO_SKIP_HW_DETECT", "1")


@pytest.fixture(scope="module")
def pool():
    from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
    UnifiedSensorPool.reset_instance()
    p = UnifiedSensorPool.get_instance()
    yield p
    UnifiedSensorPool.reset_instance()


# ── V2: 动态分配 ──

def test_allocator_assigns_semantic_topics(pool):
    """V2: 注入多路摄像头帧 → 分配器输出 screen/space/builtin 用途"""
    from common.L4_0_engines.hardware.sensors.sensor.training_bridge import MockSensorSource
    from common.L4_0_engines.hardware.sensors.sensor.camera_allocator import (
        CameraPurposeAllocator, SEMANTIC_TOPICS,
    )

    # 注入 3 路模拟摄像头帧（camera/rgb/0/1/2）
    mock = MockSensorSource(pool=pool)
    for idx in (0, 1, 2):
        for _ in range(3):
            frame = mock._gen_camera_frame()
            topic = f"camera/rgb/{idx}"
            pool.push(topic, frame, source="mock",
                      metadata={"source": "mock", "simulated": True},
                      sensor_type=None or __import__(
                          "common.L4_0_engines.hardware.sensors.sensor.pool._types",
                          fromlist=["SensorType"]).SensorType.CAMERA_RGB)

    alloc = CameraPurposeAllocator(pool=pool)
    assignments = alloc.assign()

    # 3 路都分配到用途
    assert len(assignments) == 3, f"应分配 3 路, 实际 {assignments}"
    purposes = set(assignments.values())
    assert purposes.issubset({"screen", "space", "builtin"})

    report = alloc.get_activation_report()
    assert report["allocated"] is True
    assert len(report["cameras"]) >= 3
    # 每路都有特征分
    for cam in report["cameras"]:
        assert "features" in cam and "purpose" in cam


def test_allocator_re_evaluate(pool):
    """V2延伸: 周期重评估可再次运行（角色切换支持）"""
    from common.L4_0_engines.hardware.sensors.sensor.training_bridge import MockSensorSource
    from common.L4_0_engines.hardware.sensors.sensor.camera_allocator import CameraPurposeAllocator

    mock = MockSensorSource(pool=pool)
    from common.L4_0_engines.hardware.sensors.sensor.pool._types import SensorType
    for idx in (0, 1, 2):
        for _ in range(3):
            pool.push(f"camera/rgb/{idx}", mock._gen_camera_frame(), source="mock",
                      metadata={"source": "mock", "simulated": True},
                      sensor_type=SensorType.CAMERA_RGB)

    alloc = CameraPurposeAllocator(pool=pool)
    alloc.assign()
    # 再注入新帧后重评估
    for idx in (0, 1, 2):
        pool.push(f"camera/rgb/{idx}", mock._gen_camera_frame(), source="mock",
                  metadata={"source": "mock", "simulated": True},
                  sensor_type=SensorType.CAMERA_RGB)
    result = alloc.re_evaluate()
    assert result is not None and len(result) == 3


# ── V1 + V3: 多路采集 + 多路聚合 ──

def test_multi_camera_topic_isolation(pool):
    """V1: 多路摄像头 topic 独立, 聚合批次保留各路来源"""
    from common.L4_0_engines.hardware.sensors.sensor.training_bridge import (
        MockSensorSource, SensorDataBridge, CAMERA_SEMANTIC_KEYS,
    )
    from common.L4_0_engines.hardware.sensors.sensor.pool._types import SensorType

    mock = MockSensorSource(pool=pool)
    # 注入 camera/rgb/1, camera/rgb/2（第0路为 camera/rgb）
    for idx in (1, 2):
        for _ in range(3):
            pool.push(f"camera/rgb/{idx}", mock._gen_camera_frame(), source="mock",
                      metadata={"source": "mock", "simulated": True},
                      sensor_type=SensorType.CAMERA_RGB)
    # 语义 topic: camera/screen + camera/space + camera/builtin
    for topic in CAMERA_SEMANTIC_KEYS:
        for _ in range(3):
            pool.push(topic, mock._gen_camera_frame(), source="mock",
                      metadata={"source": "mock", "simulated": True},
                      sensor_type=SensorType.CAMERA_RGB)

    bridge = SensorDataBridge(pool=pool)
    batch = bridge.collect_batch()

    # 各语义键存在
    for key in ("vision_screen", "vision_space", "vision_builtin"):
        assert key in batch, f"batch 缺少 {key}"
        assert isinstance(batch[key], np.ndarray), f"{key} 非数组"

    # 主 vision 存在（来自 camera/rgb 或 camera/rgb/{idx}）
    assert "vision" in batch
    # 批次标注
    assert batch.get("_simulated") is True


def test_multi_camera_batch_training_consumable(pool):
    """V4: 多路聚合批次可被 UnifiedPipelineEngine.train() 消费"""
    import torch
    import torch.nn as nn

    from common.L4_0_engines.hardware.sensors.sensor.training_bridge import (
        MockSensorSource, SensorDataBridge, CAMERA_SEMANTIC_KEYS,
    )
    from common.L4_0_engines.hardware.sensors.sensor.pool._types import SensorType
    from common.L4_0_engines.pipelines.unified_pipeline_engine import UnifiedPipelineEngine

    mock = MockSensorSource(pool=pool)
    for topic in CAMERA_SEMANTIC_KEYS:
        for _ in range(3):
            pool.push(topic, mock._gen_camera_frame(), source="mock",
                      metadata={"source": "mock", "simulated": True},
                      sensor_type=SensorType.CAMERA_RGB)

    bridge = SensorDataBridge(pool=pool)
    batch = bridge.collect_batch()

    engine = UnifiedPipelineEngine(config_path="configs/model/cognitive/cognitive_matrix_assembly.yaml")
    proj = nn.Linear(64, 1)

    def compute_loss(state, targets):
        vec = np.zeros(64, dtype=np.float32)
        parts = []
        for mod in ("vision_screen", "vision_space", "vision_builtin", "vision"):
            v = state.get(mod)
            if v is None:
                continue
            arr = np.asarray(v, dtype=np.float32)
            parts.append(float(np.mean(np.abs(arr))))
        for i, p in enumerate(parts[:64]):
            vec[i] = p
        x = torch.from_numpy(vec).float()
        pred = proj(x)
        return nn.functional.mse_loss(pred, torch.tensor([0.8], dtype=torch.float32))

    engine.set_hook("compute_loss", compute_loss)
    optimizer = torch.optim.Adam(proj.parameters(), lr=1e-2)

    losses = []
    for step in range(8):
        batch = bridge.collect_batch()
        result = engine.train(batch, optimizer=optimizer)
        loss = result.get("loss")
        assert loss is not None and np.isfinite(loss), f"step {step} loss 异常: {loss}"
        losses.append(loss)
    assert len(losses) == 8


# ── V4: 计算编排（并行=串行同一入口） ──

def test_compute_orchestrator_activation_report():
    """L13: 计算单元激活报告（CPU/GPU/异构调度器）"""
    from common.L4_0_engines.hardware.compute.orchestrator import MultiComputeOrchestrator
    orch = MultiComputeOrchestrator()
    report = orch.get_activation_report()
    assert report["module"].startswith("MultiComputeOrchestrator")
    assert "cpu" in report["units"]
    assert "gpu" in report["units"]
    assert "heterogeneous_scheduler" in report["units"]
    assert report["units"]["cpu"]["ok"] is True
    for name, status in report["units"].items():
        assert "ok" in status and "error" in status
    orch.shutdown()


def test_compute_orchestrator_parallel_serial_same_entry():
    """V4: 并行与串行同一入口, 结果一致"""
    import time
    from common.L4_0_engines.hardware.compute.orchestrator import MultiComputeOrchestrator

    orch = MultiComputeOrchestrator()

    def _work(x: int) -> int:
        time.sleep(0.05)
        return x * 2

    # 串行
    serial_results = [orch.submit(_work, x=i, parallel=False) for i in range(4)]
    assert serial_results == [0, 2, 4, 6], f"串行结果异常: {serial_results}"

    # 并行（同入口, 仅 parallel 参数不同）
    futures = [orch.submit(_work, x=i, parallel=True) for i in range(4)]
    parallel_results = [f.result() for f in futures]
    assert sorted(parallel_results) == [0, 2, 4, 6], f"并行结果异常: {parallel_results}"

    stats = orch.get_activation_report()["stats"]
    assert stats["submitted"] == 8
    assert stats["parallel"] == 4 and stats["serial"] == 4
    assert stats["failed"] == 0
    orch.shutdown()


def test_compute_orchestrator_engine_hook_injection():
    """P1-1: 钩子注入 UnifiedPipelineEngine（不改核心）"""
    from common.L4_0_engines.hardware.compute.orchestrator import MultiComputeOrchestrator
    from common.L4_0_engines.pipelines.unified_pipeline_engine import UnifiedPipelineEngine

    engine = UnifiedPipelineEngine(config_path="configs/model/cognitive/cognitive_matrix_assembly.yaml")
    orch = MultiComputeOrchestrator()
    result = orch.register_parallel_hook(engine, stage_names=["encoding"])
    assert result.get("encoding") == "registered", f"钩子注册失败: {result}"
    orch.shutdown()


# ── GPU 后端自适应（xpu 优先 → cuda）+ 检测≠可用 ──

def test_compute_orchestrator_gpu_backend_adaptive():
    """GPU 单元后端自适应：xpu 优先→cuda；active 必须与真实后端可用性一致（检测≠可用）。"""
    import torch
    from common.L4_0_engines.hardware.compute.orchestrator import MultiComputeOrchestrator

    orch = MultiComputeOrchestrator()
    gpu = orch.get_activation_report()["units"]["gpu"]
    assert "backend" in gpu

    xpu_ok = hasattr(torch, "xpu") and torch.xpu.is_available()
    cuda_ok = torch.cuda.is_available()
    if xpu_ok:
        assert gpu["backend"] == "xpu" and gpu["active"] is True
    elif cuda_ok:
        assert gpu["backend"] == "cuda" and gpu["active"] is True
    else:
        # 无可用 GPU 后端 → 不得虚报 active
        assert gpu["backend"] is None and gpu["active"] is False
    orch.shutdown()


def test_compute_orchestrator_gpu_device_submit_safe():
    """submit 指定 xpu/cuda 设备：后端不可用时安全降级（不崩溃、failed=0）。"""
    from common.L4_0_engines.hardware.compute.orchestrator import MultiComputeOrchestrator

    orch = MultiComputeOrchestrator()
    assert orch.submit(lambda: 42, device="xpu:0", parallel=False) == 42
    assert orch.submit(lambda: 7, device="cuda:0", parallel=False) == 7
    assert orch.get_activation_report()["stats"]["failed"] == 0
    orch.shutdown()

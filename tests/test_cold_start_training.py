# -*- coding: utf-8 -*-
"""
全脑无权重冷启动训练验证（Phase 7 专项）

验证点:
  V1 全脑梯度覆盖: 训练后所有可训练参数 .grad 非零率 ≥95%
  V2 训练稳定性: ≥1000 步无 NaN/爆炸中断
  V3 训练有效性: loss 下降 ≥10%
  V5 冷启动可行性: 无权重状态可启动训练 + 组件动态激活报告

注意: 训练在函数内执行 + slow 标记, 避免 pytest collect 卡死（复用 conftest 经验）。
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

from common.L2_0_tools.training.cold_start import (
    ColdStartDataPipeline,
    ColdStartInitializer,
    ColdStartTrainer,
)

logger = logging.getLogger("test_cold_start_training")


# ── 基础 fixture ──

@pytest.fixture(scope="module")
def initializer():
    """无权重冷启动初始化（动态激活 + 优雅降级）"""
    return ColdStartInitializer().initialize()


@pytest.fixture(scope="module")
def data_pipeline():
    return ColdStartDataPipeline()


# ── V5: 冷启动可行性 + 无权重初始化 ──

def test_cold_start_initialization(initializer):
    """V5: 无权重状态初始化成功, 组件动态激活, 失败记录原因"""
    report = initializer.get_activation_report()
    assert report["ok"] is True
    assert report["no_weight_cold_start"] is True
    assert "failed" in report  # 失败组件记录原因（L13）
    assert report["trainable_params"] >= 10  # 全脑多组件可训练参数
    assert "cognitive_matrix" in report["activated"]
    assert "visual_spike_train" in report["activated"]
    assert "output_head" in report["activated"]


def test_requires_grad_all(initializer):
    """P0-1 验收: 所有可训练参数 requires_grad=True"""
    assert initializer.requires_grad_all() is True


# ── 数据管道（P0-2） ──

def test_data_pipeline_local_source(data_pipeline):
    """P0-2: 本地真实数据批次, 带 _source=local + _simulated=False 标注"""
    if not data_pipeline.has_local_data():
        pytest.skip("本地语料不存在, 跳过本地数据源验证")
    b = data_pipeline.local_batch()
    assert b is not None
    assert b["_source"] == "local"
    assert b["_simulated"] is False
    for mod in ("vision", "audio", "touch", "text"):
        assert mod in b, f"批次缺少模态键 {mod}"


def test_data_pipeline_simulated_label(data_pipeline):
    """P0-2: 模拟数据明确标注 _simulated=True（不静默混合, 用户硬约束）"""
    b = data_pipeline.simulated_batch()
    assert b["_source"] == "mock"
    assert b["_simulated"] is True
    assert "模拟" in b["text"] or "simulated" in b["text"]


# ── V1: 全脑梯度覆盖（快速小步验证） ──

def test_gradient_coverage_short_run(initializer, data_pipeline):
    """V1 快速版: 训练 50 步后全脑可训练参数梯度非零率 ≥95%"""
    trainer = ColdStartTrainer(initializer, data_pipeline)
    report = trainer.run(max_steps=50, log_interval=25)
    assert report["V1_grad_cover_ge_95"] is True, (
        f"梯度覆盖率不足: {report['grad_cover_final']:.2%}")
    assert report["all_finite"] is True
    assert report["V5_cold_start_ok"] is True


# ── V2 + V3: 完整训练循环（P0-3，≥1000 步） ──

@pytest.mark.slow
def test_full_cold_start_training_1000_steps():
    """V2+V3 完整版: ≥1000 步训练无 NaN/爆炸, loss 下降 ≥10%

    自建 fresh initializer（不共享 module fixture）：避免前序短训练已使参数收敛
    （loss≈0 → 梯度≈0），导致全脑梯度覆盖统计失真。
    """
    init = ColdStartInitializer().initialize()
    dp = ColdStartDataPipeline()
    trainer = ColdStartTrainer(init, dp)
    report = trainer.run(max_steps=1000, log_interval=200)
    logger.info("训练报告: steps=%d loss %.4f→%.4f 下降%.1f%% 梯度覆盖%.1f%%",
                report["steps"], report["loss_first_avg"], report["loss_last_avg"],
                report["loss_drop_ratio"] * 100, report["grad_cover_final"] * 100)
    # V2: 1000 步无 NaN/爆炸
    assert report["steps"] == 1000, f"训练步数不足: {report['steps']}"
    assert report["all_finite"] is True, f"存在非有限 loss: {report['nan_steps']} 步"
    # V3: loss 下降 ≥10%
    assert report["loss_drop_ratio"] >= 0.10, (
        f"loss 未下降 ≥10%: {report['loss_drop_ratio']:.2%}")
    # V1: 全脑梯度覆盖 ≥95%
    assert report["V1_grad_cover_ge_95"] is True
    # V5: 无权重冷启动
    assert report["V5_cold_start_ok"] is True


# ── 数据批次合法性（对齐 Phase 6.6 批次格式） ──

def test_batch_format_compatible(data_pipeline):
    """批次格式与 Phase 6.6 SensorDataBridge 对齐: 标准模态键 + 标注键"""
    b = data_pipeline.next_batch(prefer="auto")
    assert "_source" in b and "_simulated" in b
    assert isinstance(b["text"], str)
    assert isinstance(b["vision"], np.ndarray)
    assert isinstance(b["audio"], np.ndarray)
    assert isinstance(b["touch"], np.ndarray)


# ── P1-2: checkpoint 生命周期 ──

def test_checkpoint_lifecycle(tmp_path):
    """P1-2: checkpoint ≤500MB + 按 (model_id, version) 注册 ModelVersionRegistry"""
    init = ColdStartInitializer().initialize()
    dp = ColdStartDataPipeline()
    trainer = ColdStartTrainer(init, dp)
    # 短训练使组件状态可保存（训练本身非本验证目标）
    trainer.run(max_steps=10, log_interval=100)

    from common.L4_1_models.base.registry.model_version_registry import ModelVersionRegistry
    ModelVersionRegistry.reset_instance()  # 隔离测试

    result = trainer.save_checkpoint(
        model_id="whole_brain",
        version="1.5-coldstart-test",
        checkpoint_dir=str(tmp_path),
        status="experimental",
    )
    assert result["ok_size_under_500mb"] is True, f"checkpoint 超限: {result['size_mb']}MB"
    assert result["size_mb"] < 50.0  # 冷启动训练组件远小于 500MB 限制
    assert result["registered"] is True
    registry = ModelVersionRegistry()
    record = registry.get("whole_brain", "1.5-coldstart-test")
    assert record is not None
    assert record.status == "experimental"
    ModelVersionRegistry.reset_instance()


# ── P1-3: 训练后推理（对齐 /api/brain/think 响应结构） ──

def test_inference_output(initializer, data_pipeline):
    """P1-3: 训练后模型推理输出非空且有限, 响应结构对齐 BrainThinkResponse"""
    init = ColdStartInitializer().initialize()
    dp = ColdStartDataPipeline()
    trainer = ColdStartTrainer(init, dp)
    trainer.run(max_steps=10, log_interval=100)
    resp = trainer.inference(input_text="测试输入")
    assert resp["text"] and "冷启动" in resp["text"]
    assert resp["degraded"] is False  # 输出有限
    for key in ("consciousness", "emotion", "latency_ms", "model", "version"):
        assert key in resp, f"推理响应缺少字段 {key}"
    assert np.isfinite(resp["raw_output"])


# ── P1-1: 训练后认知涌现指标优于训练前 ──

@pytest.mark.slow
def test_emergence_metrics_improve_after_training():
    """P1-1: 训练后涌现指标优于训练前（目标对齐 + 响应稳定性）"""
    init_before = ColdStartInitializer().initialize()
    before = init_before.emergence_metrics()

    init_after = ColdStartInitializer().initialize()
    dp = ColdStartDataPipeline()
    trainer = ColdStartTrainer(init_after, dp)
    trainer.run(max_steps=300, log_interval=100)
    after = init_after.emergence_metrics()

    logger.info("涌现指标 训练前 %s → 训练后 %s",
                {k: round(v, 4) for k, v in before.items() if k != "level_outputs"},
                {k: round(v, 4) for k, v in after.items() if k != "level_outputs"})
    # 目标对齐显著下降（学习有效）：训练后输出更接近目标 0.8
    assert after["target_alignment"] < before["target_alignment"], (
        f"目标对齐未改善: {before['target_alignment']:.4f} → {after['target_alignment']:.4f}")
    # 响应稳定性提升（同强度加噪输入输出更稳定/收敛）
    assert after["response_stability"] <= before["response_stability"] + 1e-6, (
        f"响应稳定性未改善: {before['response_stability']:.4f} → {after['response_stability']:.4f}")

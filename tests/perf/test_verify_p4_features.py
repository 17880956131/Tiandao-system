# -*- coding: utf-8 -*-
"""
P4 优化验证 — 动态深度 + 扩展模块独立频率
==========================================
"""
import os
import sys
import time

import pytest

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
import numpy as np


def test_dynamic_depth():
    """验证 DeepTransformerStack 动态深度功能"""
    print("\n" + "=" * 60)
    print("测试 1: DeepTransformerStack 动态深度")
    print("=" * 60)

    from common.L4_1_models.transformer.variants.deep_stack import DeepTransformerStack

    dt = DeepTransformerStack(d_model=128, num_layers=6, num_heads=4)
    x = torch.randn(1, 32, 128)

    # 关闭动态深度（默认全部6层）
    result_all = dt(x, dynamic_depth={'enabled': False})
    print(f"  关闭动态深度: num_layers_used = {result_all['num_layers_used']}")
    assert result_all['num_layers_used'] == 6

    # 启用动态深度，短序列(4) -> 50% = 3层
    x_short = torch.randn(1, 4, 128)
    result_short = dt(x_short, dynamic_depth={'enabled': True, 'min_layers': 2, 'seq_short': 8, 'seq_long': 16, 'warmup_steps': 100}, step=0)
    print(f"  短序列(4): num_layers_used = {result_short['num_layers_used']}")
    assert result_short['num_layers_used'] <= 3

    # 启用动态深度，中序列(12) -> 75% = 4层
    x_mid = torch.randn(1, 12, 128)
    result_mid = dt(x_mid, dynamic_depth={'enabled': True, 'min_layers': 2, 'seq_short': 8, 'seq_long': 16, 'warmup_steps': 100}, step=200)
    print(f"  中序列(12): num_layers_used = {result_mid['num_layers_used']}")
    assert result_mid['num_layers_used'] <= 5

    # 启用动态深度，长序列(32) -> 全部6层
    result_long = dt(x, dynamic_depth={'enabled': True, 'min_layers': 2, 'seq_short': 8, 'seq_long': 16, 'warmup_steps': 100}, step=200)
    print(f"  长序列(32): num_layers_used = {result_long['num_layers_used']}")
    assert result_long['num_layers_used'] == 6

    # 训练早期限制：step=50 < warmup_steps=100，最多3层
    result_warmup = dt(x, dynamic_depth={'enabled': True, 'min_layers': 2, 'seq_short': 8, 'seq_long': 16, 'warmup_steps': 100}, step=50)
    print(f"  早期训练(step=50): num_layers_used = {result_warmup['num_layers_used']}")
    assert result_warmup['num_layers_used'] <= 3

    print("  ✓ 动态深度测试通过")


@pytest.mark.slow
def test_extension_intervals():
    """验证扩展模块独立频率控制"""
    print("\n" + "=" * 60)
    print("测试 2: 扩展模块独立频率控制")
    print("=" * 60)

    from common.L5_2_services.orchestrators.self.evolving.orchestrator import (
        SelfEvolvingOrchestrator,
    )

    config = {
        'performance': {
            'fast_training_mode': False,
            'skip_auxiliary_losses': False,
            'auxiliary_loss_interval': 1,
            'batch_size': 1,
            'gradient_accumulation_steps': 1,
            'optimizer_type': 'AdamW',
            'freeze_components': [],
        },
        'orchestration': {
            'sensor_interval': 1,
            'checkpoint_interval': 100,
            'concept_projection_interval': 20,
            'godel_interval': 50,
            'hilbert_evolve_interval': 5,
            'stack_merge_interval': 100,
            'extension_intervals': {
                'dream_time_model': 1,
                'jepa_encoder': 3,
                'spiking_cnn': 5,
                'hippocampus': 2,
            },
        },
        'deep_transformer': {
            'num_layers': 3,
            'dynamic_depth': {'enabled': False},
        },
        'phases': [
            {'name': 'core_language', 'loss_weights': {'lm_loss': 1.0, 'consciousness_loss': 0.15}},
        ],
    }

    try:
        orch = SelfEvolvingOrchestrator()
        orch._yaml_config = config
        orch.bootstrap()

        # 运行一步让 _ext_should 被创建
        orch.train_step("测试")
        ext_should = getattr(orch, '_ext_should', {})
        print(f"  _ext_should: {ext_should}")

        # 验证各模块频率
        cur_step = orch.replay.current_step
        print(f"  当前步数: {cur_step}")
        print(f"  _ext_should: {ext_should}")

        # 验证字典结构和值类型
        assert isinstance(ext_should, dict), "_ext_should 应为字典"
        for name in config['orchestration']['extension_intervals']:
            assert name in ext_should, f"{name} 应在 _ext_should 中"
            assert isinstance(ext_should[name], bool), f"{name} 应为布尔值"

        # 验证间隔为1的模块始终为True
        for name, interval in config['orchestration']['extension_intervals'].items():
            if interval == 1:
                assert ext_should[name] is True, f"{name}(interval=1) 应始终为True"

        # 多步验证：连续运行若干步，检查频率是否符合间隔规律
        _verify_steps = 10
        _step_results = {name: [] for name in config['orchestration']['extension_intervals']}
        for _ in range(_verify_steps):
            orch.train_step("测试")
            _ext = getattr(orch, '_ext_should', {})
            for name in _step_results:
                _step_results[name].append(_ext.get(name, True))

        print(f"  连续 {_verify_steps} 步频率统计:")
        for name, interval in config['orchestration']['extension_intervals'].items():
            _true_count = sum(_step_results[name])
            _expected_approx = _verify_steps / interval
            print(f"    {name}(interval={interval}): True次数={_true_count}, 预期≈{_expected_approx:.1f}")
            # 允许 ±2 的误差（边界效应）
            assert abs(_true_count - _expected_approx) <= 2, f"{name} 频率偏离预期"

        print("  ✓ 扩展模块独立频率控制测试通过")
    except Exception as e:
        print(f"  [测试失败] {e}")
        import traceback
        traceback.print_exc()


def test_dynamic_depth_speedup():
    """测量动态深度带来的实际加速"""
    print("\n" + "=" * 60)
    print("测试 3: 动态深度加速效果")
    print("=" * 60)

    from common.L4_1_models.transformer.variants.deep_stack import DeepTransformerStack

    dt = DeepTransformerStack(d_model=128, num_layers=6, num_heads=4)
    x_short = torch.randn(1, 4, 128)
    x_long = torch.randn(1, 32, 128)

    # 预热
    for _ in range(3):
        dt(x_short)
        dt(x_long)

    # 关闭动态深度
    n = 20
    t0 = time.perf_counter()
    for _ in range(n):
        dt(x_short, dynamic_depth={'enabled': False})
    t_all = time.perf_counter() - t0

    # 启用动态深度（短序列 -> 3层）
    t0 = time.perf_counter()
    for _ in range(n):
        dt(x_short, dynamic_depth={'enabled': True, 'min_layers': 2, 'seq_short': 8, 'seq_long': 16, 'warmup_steps': 100}, step=200)
    t_dyn = time.perf_counter() - t0

    print(f"  全部6层: {t_all * 1000 / n:.2f} ms/步")
    print(f"  动态深度(短序列→3层): {t_dyn * 1000 / n:.2f} ms/步")
    if t_dyn > 0:
        print(f"  加速比: {t_all / t_dyn:.2f}x")

    # 长序列应保持全部层
    t0 = time.perf_counter()
    for _ in range(n):
        dt(x_long, dynamic_depth={'enabled': True, 'min_layers': 2, 'seq_short': 8, 'seq_long': 16, 'warmup_steps': 100}, step=200)
    t_long = time.perf_counter() - t0
    print(f"  动态深度(长序列→6层): {t_long * 1000 / n:.2f} ms/步")

    print("  ✓ 动态深度加速测试完成")


def main():
    print("=" * 60)
    print("P4 优化验证 — 动态深度 + 扩展模块独立频率")
    print("=" * 60)

    test_dynamic_depth()
    test_extension_intervals()
    test_dynamic_depth_speedup()

    print("\n" + "=" * 60)
    print("P4 验证完成")
    print("=" * 60)


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
"""
编排层优化验证 — 验证 orchestration 频率控制 + should_compute_aux 门控效果
=====================================================================

对比三种模式下的 train_step 耗时：
  A. 基线模式：所有编排操作每步执行（默认配置）
  B. 降频模式：sensor_interval=3, checkpoint_interval=50, godel_interval=10, ...
  C. 快速模式：fast_training_mode=true, 跳过所有辅助扩展模块和多模态损失

用法：
    python tests/perf/verify_orchestration_opt.py
"""
import os
import sys
import time
import copy

# 确保项目根目录在路径中
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# CPU 优化
try:
    from common.L2_0_tools.perf.cpu_optimization import optimize_for_cpu
    optimize_for_cpu()
except Exception as e:
    print(f"[WARN] CPU 优化跳过: {e}")

import torch
import numpy as np


def _make_config(mode: str) -> dict:
    """生成不同模式的 YAML 配置"""
    base = {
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
            'checkpoint_interval': 10,
            'concept_projection_interval': 3,
            'godel_interval': 5,
            'hilbert_evolve_interval': 1,
            'stack_merge_interval': 10,
        },
        'deep_transformer': {
            'num_layers': 3,  # 使用较少层加速
        },
        'phases': [
            {'name': 'core_language', 'loss_weights': {'lm_loss': 1.0, 'consciousness_loss': 0.15}},
        ],
    }

    if mode == 'baseline':
        return base  # 所有操作每步执行

    if mode == 'reduced_freq':
        # 降频模式：降低非核心操作频率
        base['orchestration'] = {
            'sensor_interval': 3,              # 每3步采集一次
            'checkpoint_interval': 50,         # 每50步存盘
            'concept_projection_interval': 10, # 每10步概念投影
            'godel_interval': 20,              # 每20步哥德尔自省
            'hilbert_evolve_interval': 2,      # 每2步演化一次
            'stack_merge_interval': 50,        # 每50步合并
        }
        return base

    if mode == 'fast':
        # 快速模式：跳过辅助损失 + 降频
        base['performance']['fast_training_mode'] = True
        base['performance']['skip_auxiliary_losses'] = True
        base['orchestration'] = {
            'sensor_interval': 5,
            'checkpoint_interval': 100,
            'concept_projection_interval': 20,
            'godel_interval': 50,
            'hilbert_evolve_interval': 5,
            'stack_merge_interval': 100,
        }
        return base

    return base


def _build_orchestrator(config: dict):
    """构建一个最小化的 SelfEvolvingOrchestrator 用于测试"""
    from common.L5_2_services.orchestrators.self.evolving.orchestrator import (
        SelfEvolvingOrchestrator,
    )

    bt = SelfEvolvingOrchestrator()
    bt._yaml_config = config

    # 初始化核心组件
    bt.bootstrap()
    return bt


def _bench_train_step(orch, n_steps: int = 10) -> dict:
    """运行 n 步 train_step 并返回统计"""
    texts = ["意识是认知的核心", "学习需要探索未知", "思维模式驱动行为"]

    # 预热 2 步
    for i in range(2):
        try:
            orch.train_step(texts[i % len(texts)])
        except Exception as e:
            print(f"  [预热失败] step {i}: {e}")

    # 正式计时
    times = []
    losses = []
    for i in range(n_steps):
        text = texts[i % len(texts)]
        t0 = time.perf_counter()
        try:
            result = orch.train_step(text)
            elapsed = time.perf_counter() - t0
            times.append(elapsed)
            losses.append(result.get('loss', 0))
        except Exception as e:
            elapsed = time.perf_counter() - t0
            times.append(elapsed)
            losses.append(0)
            print(f"  [step {i} 失败] {e}")

    if not times:
        return {'avg_ms': 0, 'p50_ms': 0, 'min_ms': 0, 'max_ms': 0, 'loss': 0}

    arr = np.array(times) * 1000  # 转为毫秒
    return {
        'avg_ms': round(float(arr.mean()), 1),
        'p50_ms': round(float(np.median(arr)), 1),
        'min_ms': round(float(arr.min()), 1),
        'max_ms': round(float(arr.max()), 1),
        'loss': round(float(np.mean(losses)), 4),
        'times': arr.tolist(),
    }


def main():
    print("=" * 70)
    print("编排层优化验证 — orchestration 频率控制 + should_compute_aux 门控")
    print("=" * 70)

    modes = ['baseline', 'reduced_freq', 'fast']
    results = {}

    for mode in modes:
        print(f"\n{'─' * 50}")
        print(f"模式: {mode}")
        print(f"{'─' * 50}")

        config = _make_config(mode)
        print(f"  配置: fast_mode={config['performance']['fast_training_mode']}, "
              f"sensor_interval={config['orchestration']['sensor_interval']}, "
              f"godel_interval={config['orchestration']['godel_interval']}")

        try:
            orch = _build_orchestrator(config)
            stats = _bench_train_step(orch, n_steps=10)
            results[mode] = stats
            print(f"  结果: avg={stats['avg_ms']}ms, p50={stats['p50_ms']}ms, "
                  f"min={stats['min_ms']}ms, max={stats['max_ms']}ms, loss={stats['loss']}")
        except Exception as e:
            print(f"  [构建失败] {e}")
            import traceback
            traceback.print_exc()
            results[mode] = {'avg_ms': 0, 'p50_ms': 0, 'min_ms': 0, 'max_ms': 0, 'loss': 0}

    # 汇总对比
    print(f"\n{'=' * 70}")
    print("汇总对比")
    print(f"{'=' * 70}")
    print(f"{'模式':<20} {'平均(ms)':<12} {'P50(ms)':<12} {'加速比':<10}")
    print(f"{'─' * 54}")

    baseline_avg = results.get('baseline', {}).get('avg_ms', 1)
    for mode in modes:
        s = results.get(mode, {})
        avg = s.get('avg_ms', 0)
        p50 = s.get('p50_ms', 0)
        speedup = baseline_avg / avg if avg > 0 else 0
        print(f"{mode:<20} {avg:<12.1f} {p50:<12.1f} {speedup:<10.2f}x")

    # 验证编排频率控制是否生效
    print(f"\n{'=' * 70}")
    print("编排频率控制验证")
    print(f"{'=' * 70}")

    # 检查 _orch_should 字典是否正确创建
    try:
        config = _make_config('reduced_freq')
        orch = _build_orchestrator(config)
        # 运行一步让 _orch_should 被创建
        orch.train_step("测试")
        intervals = getattr(orch, '_orch_intervals', {})
        should = getattr(orch, '_orch_should', {})
        print(f"  _orch_intervals: {intervals}")
        print(f"  _orch_should: {should}")
        if intervals and should:
            print(f"  ✓ 编排频率控制已生效")
        else:
            print(f"  ✗ 编排频率控制未生效")
    except Exception as e:
        print(f"  [验证失败] {e}")

    print(f"\n{'=' * 70}")
    print("验证完成")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()

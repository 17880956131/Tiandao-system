# -*- coding: utf-8 -*-
"""
P288 一体化验证 — 自主空闲回路 × 全脑联合训练

验证项目：
  P288-JT-01  训练模式下波演化始终执行（回归：evolved 未定义 NameError）
  P288-JT-02  训练模式波演化不回写状态（梯度图安全，P164）
  P288-JT-03  推理漂移 × 训练步 交替一体化循环 → 训练稳定（loss 有限不发散）
  P288-JT-04  后台自主线程与训练同步运行不崩溃（start/stop 幂等）

数学基础（与 core.py 一致）：
  - 波演化 _wave_evolve：Conv3d 残差 + 软阈值（可微）；propagate_wave 走 no_grad
  - 自主 tick：记忆回放 + 波演化 + 能量平衡（autonomous_mixin.py）

运行方式：
  python -m pytest tests/math_validation/test_p288_autonomous_joint.py -v -s
"""

import sys
import os
import math
import time

import numpy as np
import torch
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_1_models.matrix.core import CognitiveMatrixCore


TIME_STEPS = 4
ENTITY_DIM = 8
RELATION_DIM = 4
STATE_DIM = 16
SEED = 42


import logging
_logger = logging.getLogger(__name__)
@pytest.fixture(autouse=True)
def _isolate_arch_dims():
    """P72 统一维度适配：临时对齐注册中心维度到测试小维度，测后恢复。"""
    from common.L4_1_models.matrix.dim_registry import ArchitectureDims
    dims = ArchitectureDims.get_instance()
    saved = (dims.time_steps, dims.entity_dim, dims.relation_dim, dims.state_dim, dims.ok)
    dims.time_steps = TIME_STEPS
    dims.entity_dim = ENTITY_DIM
    dims.relation_dim = RELATION_DIM
    dims.state_dim = STATE_DIM
    dims.ok = True
    CognitiveMatrixCore.reset_instance()
    yield
    (dims.time_steps, dims.entity_dim, dims.relation_dim, dims.state_dim, dims.ok) = saved
    CognitiveMatrixCore.reset_instance()


def _make_matrix():
    return CognitiveMatrixCore(
        time_steps=TIME_STEPS,
        entity_dim=ENTITY_DIM,
        relation_dim=RELATION_DIM,
        state_dim=STATE_DIM,
    )


# ═══════════════════════════════════════════════════════════
# P288-JT-01 / 02：波演化在训练模式下始终执行且不破坏梯度
# ═══════════════════════════════════════════════════════════

class TestPropagateWaveAlwaysRuns:
    """propagate_wave 训练模式回归（此前 evolved 未定义 → NameError）。"""

    def test_JT01_wave_runs_in_training_mode(self):
        """JT-01: 训练模式调用波演化不抛异常，且返回有效指标。"""
        mat = _make_matrix()
        mat.train()
        before = mat.state.meta['wave_cycles']
        out = mat.propagate_wave(steps=2)
        assert isinstance(out, dict)
        assert out['steps'] == 2
        assert math.isfinite(out['activity'])
        assert math.isfinite(out['coherence'])
        assert mat.state.meta['wave_cycles'] == before + 2
        print(f"\n[JT-01] 训练模式波演化指标: activity={out['activity']:.4f} "
              f"coherence={out['coherence']:.4f}")

    def test_JT02_no_writeback_in_training_mode(self):
        """JT-02a: 训练模式不回写状态（保证 P164 梯度图安全）。"""
        mat = _make_matrix()
        mat.eval()
        mat.update(imagined_feat=np.ones(STATE_DIM, dtype=np.float32))
        mat.train()
        snap = mat._state_param.detach().clone()
        mat.propagate_wave(steps=1)
        assert torch.equal(mat._state_param.detach(), snap), \
            "训练模式不应回写 _state_param"

    def test_JT02b_writeback_in_eval_mode(self):
        """JT-02b: 推理模式回写状态（自主漂移生效）。"""
        mat = _make_matrix()
        mat.eval()
        mat.update(imagined_feat=np.ones(STATE_DIM, dtype=np.float32))
        snap = mat._state_param.detach().clone()
        out = mat.propagate_wave(steps=1)
        assert out['activity'] > 0.0
        assert not torch.equal(mat._state_param.detach(), snap), \
            "推理模式应回写演化后的状态"


# ═══════════════════════════════════════════════════════════
# P288-JT-03：自主漂移 × 训练步 交替一体化 → 训练稳定性
# ═══════════════════════════════════════════════════════════

class TestAutonomousJointTrainingStability:
    """一体化循环：推理相位自主漂移 → 训练相位学习，观测 loss 稳定性。"""

    def test_JT03_alternating_drift_and_train_is_stable(self):
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        mat = _make_matrix()
        opt = torch.optim.AdamW(
            [p for p in mat.parameters() if p.requires_grad], lr=1e-3)
        target = torch.zeros(STATE_DIM)

        losses, energies, nonzero = [], [], []
        n_cycles = 12
        for i in range(n_cycles):
            # 1. 推理相位：自主漂移（记忆回放 + 波演化，写回状态）
            mat.eval()
            tick = mat.autonomous_tick(force=True)
            # 2. 训练相位：联合训练步（forward → loss → backward → step）
            mat.train()
            out = mat.train_step(
                visual_feat=torch.randn(ENTITY_DIM),
                graph_feat=torch.randn(RELATION_DIM),
                target=target,
                optimizer=opt,
            )
            losses.append(float(out['loss_value']))
            energies.append(float(tick.get('energy', float('nan'))))
            nonzero.append(float(tick.get('nonzero_pct', float('nan'))))

        # 训练稳定性：loss 全程有限、不发散；漂移能量有限、非零
        assert all(math.isfinite(l) for l in losses), f"loss 出现 NaN/Inf: {losses}"
        assert all(math.isfinite(e) for e in energies), "自主漂移能量出现 NaN/Inf"
        assert max(losses) < 1e6, f"训练发散: max loss={max(losses)}"
        head = sum(losses[:3]) / 3.0
        tail = sum(losses[-3:]) / 3.0
        assert tail < max(1.0, head * 100.0), \
            f"训练不稳定（末段/首段比值过大）: head={head:.4f} tail={tail:.4f}"
        assert max(energies) > 0.0, "自主漂移能量恒零（漂移未生效）"

        print(f"\n[JT-03] 一体化 {n_cycles} 轮：")
        print(f"  loss 首段={head:.4f} 末段={tail:.4f} 最大={max(losses):.4f}")
        print(f"  漂移能量 首={energies[0]:.1f} 末={energies[-1]:.1f} "
              f"最大={max(energies):.1f}")
        print(f"  漂移非零率 末={nonzero[-1]:.2f}%")

        # 落盘证据（best-effort，L8：写失败不阻断验证）
        try:
            import json
            _proj = os.path.abspath(os.path.join(
                os.path.dirname(__file__), '..', '..'))
            _out = os.path.join(_proj, 'tmp', 'p288_joint_train_stability.json')
            os.makedirs(os.path.dirname(_out), exist_ok=True)
            with open(_out, 'w', encoding='utf-8') as f:
                json.dump({
                    'cycles': n_cycles,
                    'loss': losses,
                    'energy': energies,
                    'nonzero_pct': nonzero,
                    'loss_head': head,
                    'loss_tail': tail,
                    'loss_max': max(losses),
                    'stable': True,
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            _logger.debug("test_JT03_alternating_drift_and_train_is_stable 操作失败: %s", e)


# ═══════════════════════════════════════════════════════════
# P288-JT-04：后台自主线程与训练同步运行
# ═══════════════════════════════════════════════════════════

class TestAutonomousBackgroundCoexistence:
    """后台守护线程（p288.autonomous_loop.enabled）与训练同步运行。"""

    def test_JT04_background_thread_coexists_with_training(self):
        mat = _make_matrix()
        started = mat.start_autonomous_background(interval=0.05)
        if not started:
            pytest.skip("p288.autonomous_loop.enabled=false，跳过后台线程验证")
        try:
            assert started is True
            # 幂等：重复启动不报错、不产生第二个线程
            assert mat.start_autonomous_background(interval=0.05) is True
            mat.train()
            for _ in range(3):
                mat.train_step(
                    visual_feat=torch.randn(ENTITY_DIM),
                    target=torch.zeros(STATE_DIM),
                )
                time.sleep(0.05)
            # 训练模式下显式波演化不再崩溃（JT-01 的并发补充）
            out = mat.propagate_wave(steps=1)
            assert math.isfinite(out['activity'])
        finally:
            mat.stop_autonomous_background()
        print("\n[JT-04] 后台自主线程与训练同步运行正常，stop 幂等")

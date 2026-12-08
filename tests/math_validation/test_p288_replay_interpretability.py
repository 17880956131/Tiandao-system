# -*- coding: utf-8 -*-
"""
P288-α 验证 — 自主漂移回放链的"内容可解读性"监测

验证项目：
  P288-RI-01  聚类记忆库 → 回放链形成可解码的概念序列（concept 一致度
              显著高于随机基线；链连贯度高于随机配对）
  P288-RI-02  退化（无结构）记忆库 → 判别为不可解码（辨别力）
  P288-RI-03  空库 / 单条记忆 → L8 安全降级（不 crash）
  P288-RI-04  监测只读、不破坏训练计算图；配置开启时 tick 集成返回监测指标

数学基础（与 autonomous_mixin.py 一致）：
  - 回放链 _sample_replay_chain：活性加权锚点 + 余弦最相关 dream 链延续
  - 解码器 _decode_concept：主导维度签名（特征绝对值最大分量索引 = 概念 id）
  - 监测指标：concept_consistency（链上相邻概念 id 相同比例）vs 随机基线；
             coherence（链上相邻特征余弦）vs 随机配对
  - 判定：decodable ⟺ concept_gain > 0.05（概念序列稳定、可解读）

运行方式：
  python -m pytest tests/math_validation/test_p288_replay_interpretability.py -v -s
"""

import sys
import os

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
FEAT_DIM = 128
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


def _clustered_history(n_per=20, dim=FEAT_DIM, seed=0):
    """两簇语义记忆：簇 A 主方向 = 维度 0，簇 B 主方向 = 维度 5。

    同簇记忆余弦≈1、异簇≈0 —— 存在可被 dream 链捕捉的语义结构。
    """
    rng = np.random.RandomState(seed)
    bases = []
    for c, idx in enumerate((0, 5)):
        base = np.zeros(dim, dtype=np.float32)
        base[idx] = 5.0
        bases.append(base)
    hist = []
    for c in range(2):
        for _ in range(n_per):
            v = (bases[c] + 0.05 * rng.randn(dim)).astype(np.float32)
            hist.append({'graph': v.copy(), 'imagined': v.copy()})
    return hist


def _orthogonal_history(n=40, dim=FEAT_DIM):
    """退化（无结构）记忆库：各条记忆彼此正交（唯一主导维度）、无聚类。

    任意两条都无语义延续可言，回放链无法形成稳定的概念序列。
    """
    hist = []
    for i in range(n):
        v = np.zeros(dim, dtype=np.float32)
        v[i] = 1.0
        hist.append({'graph': v.copy(), 'imagined': v.copy()})
    return hist


# ═══════════════════════════════════════════════════════════
# P288-RI-01：聚类库 → 回放链形成可解码的概念序列
# ═══════════════════════════════════════════════════════════

class TestReplayChainDecodable:
    """有语义结构时，自主漂移回放链应形成可解读的概念序列。"""

    def test_RI01_clustered_history_is_decodable(self):
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        mat = _make_matrix()
        mat._history = _clustered_history()

        res = mat.monitor_replay_interpretability(n_trials=40)

        assert res['n_trials'] > 0, "未采到有效回放链"
        assert res['mean_chain_len'] >= 2.0, "回放链长度不足 2"
        # 概念序列可解码：链上概念 id 一致度显著高于随机配对
        assert res['concept_consistency'] > res['random_consistency']
        assert res['concept_gain'] > 0.2, f"概念一致度增益过低: {res['concept_gain']:.3f}"
        assert res['decodable'] is True
        # 语义连贯度同样高于随机配对基线
        assert res['coherence'] > res['baseline_coherence']
        # 解码出的概念序列可读且长度≥2
        seqs = res['sample_concept_sequences']
        assert seqs and all(len(s) >= 2 for s in seqs)

        print("\n[RI-01] 聚类记忆库回放链可解读性:")
        print(f"  n_trials={res['n_trials']} 链长={res['mean_chain_len']:.1f}")
        print(f"  概念一致度 chain={res['concept_consistency']:.3f} "
              f"random={res['random_consistency']:.3f} gain={res['concept_gain']:.3f}")
        print(f"  连贯度 chain={res['coherence']:.3f} "
              f"random={res['baseline_coherence']:.3f}")
        print(f"  概念词表={res['concept_vocab_size']} "
              f"样例序列={seqs[:2]} decodable={res['decodable']}")

        _dump({
            'case': 'clustered',
            'n_trials': res['n_trials'],
            'concept_consistency': res['concept_consistency'],
            'random_consistency': res['random_consistency'],
            'concept_gain': res['concept_gain'],
            'coherence': res['coherence'],
            'baseline_coherence': res['baseline_coherence'],
            'decodable': res['decodable'],
            'sample_concept_sequences': seqs[:3],
        })


# ═══════════════════════════════════════════════════════════
# P288-RI-02：退化库 → 判别为不可解码（辨别力）
# ═══════════════════════════════════════════════════════════

class TestReplayChainNotDecodable:
    """无语义结构时，监测应判定回放链不可解码（不虚报）。"""

    def test_RI02_orthogonal_history_not_decodable(self):
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        mat = _make_matrix()
        mat._history = _orthogonal_history()

        res = mat.monitor_replay_interpretability(n_trials=40)

        assert res['n_trials'] > 0, "未采到有效回放链"
        # 各条记忆彼此正交且无聚类 → 链上概念无稳定延续
        assert res['concept_gain'] <= 0.05, \
            f"退化库不应判为可解码: gain={res['concept_gain']:.3f}"
        assert res['decodable'] is False

        print("\n[RI-02] 退化记忆库辨别:")
        print(f"  n_trials={res['n_trials']} "
              f"概念一致度 chain={res['concept_consistency']:.3f} "
              f"random={res['random_consistency']:.3f} "
              f"gain={res['concept_gain']:.3f} decodable={res['decodable']}")

        _dump({
            'case': 'orthogonal',
            'n_trials': res['n_trials'],
            'concept_consistency': res['concept_consistency'],
            'random_consistency': res['random_consistency'],
            'concept_gain': res['concept_gain'],
            'decodable': res['decodable'],
        })


# ═══════════════════════════════════════════════════════════
# P288-RI-03：空库 / 单条 → L8 安全降级
# ═══════════════════════════════════════════════════════════

class TestInterpretabilityL8:
    """无足够历史时监测安全降级（不 crash、不误报 decodable）。"""

    def test_RI03_empty_and_singleton_history(self):
        mat = _make_matrix()

        mat._history = []
        r0 = mat.monitor_replay_interpretability()
        assert r0['n_trials'] == 0
        assert r0['decodable'] is False
        assert r0.get('reason') == 'history_insufficient'

        mat._history = [{'imagined': np.ones(FEAT_DIM, dtype=np.float32)}]
        r1 = mat.monitor_replay_interpretability()
        assert r1['n_trials'] == 0
        assert r1['decodable'] is False

        print(f"\n[RI-03] L8 降级正常: 空库={r0.get('reason')} 单条={r1.get('reason')}")


# ═══════════════════════════════════════════════════════════
# P288-RI-04：监测只读 + 训练安全 + tick 集成
# ═══════════════════════════════════════════════════════════

class TestMonitorSideEffectFree:
    """监测不得改动状态 / 破坏梯度图；配置开启时 tick 集成返回指标。"""

    def test_RI04_readonly_and_tick_integration(self):
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        mat = _make_matrix()
        mat._history = _clustered_history()
        mat.train()

        snap = mat._state_param.detach().clone()
        rg = mat._state_param.requires_grad

        res = mat.monitor_replay_interpretability(n_trials=5)
        assert res['n_trials'] > 0

        # 只读：状态未被修改、requires_grad 不变、未产生游离梯度
        assert torch.equal(mat._state_param.detach(), snap), \
            "监测不应修改 _state_param"
        assert mat._state_param.requires_grad == rg
        assert mat._state_param.grad is None

        # tick 集成：配置开启 monitor_interpretability 时返回监测指标
        mat._load_autonomous_config = lambda: {
            **mat._AUTONOMOUS_DEFAULTS,
            'enabled': True, 'replay_prob': 1.0,
            'monitor_interpretability': True, 'monitor_trials': 5,
        }
        tick = mat.autonomous_tick(force=True)
        assert 'interpretability' in tick, "tick 未返回监测指标"
        assert tick['interpretability']['n_trials'] > 0
        assert tick['interpretability']['decodable'] is True

        # 默认配置（监测关闭）时 tick 不含监测字段 —— 零额外开销
        mat._load_autonomous_config = lambda: {
            **mat._AUTONOMOUS_DEFAULTS,
            'enabled': True, 'replay_prob': 1.0,
        }
        tick2 = mat.autonomous_tick(force=True)
        assert 'interpretability' not in tick2

        print("\n[RI-04] 监测只读、训练安全；tick 集成（开=含指标 / 关=零开销）正常")


def _dump(payload):
    """落盘证据（best-effort，L8：写失败不阻断验证）。"""
    try:
        import json
        _proj = os.path.abspath(os.path.join(
            os.path.dirname(__file__), '..', '..'))
        _out = os.path.join(_proj, 'tmp', 'p288_replay_interpretability.json')
        os.makedirs(os.path.dirname(_out), exist_ok=True)
        _all = []
        if os.path.exists(_out):
            try:
                with open(_out, 'r', encoding='utf-8') as f:
                    _all = json.load(f)
                    if not isinstance(_all, list):
                        _all = [_all]
            except Exception:  # noqa: BLE001 — L8
                _all = []
        _all = [p for p in _all if p.get('case') != payload.get('case')]
        _all.append(payload)
        with open(_out, 'w', encoding='utf-8') as f:
            json.dump(_all, f, ensure_ascii=False, indent=2)
    except Exception as e:
        _logger.debug("_dump 操作失败: %s", e)

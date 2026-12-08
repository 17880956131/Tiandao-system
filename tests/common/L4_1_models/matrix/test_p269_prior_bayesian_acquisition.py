# -*- coding: utf-8 -*-
"""P269 神经贝叶斯先验概念习得 — 回归测试

验证 VocabGrowth 新增的「先验贝叶斯概念习得」通道（映射北大/北师大 2026
神经贝叶斯模型：皮层先验 × 海马样例的双分离）：
  - 默认关（prior_acquire.enabled=false）行为逐位不变：仍按 growth_threshold 习得；
  - 开启后先验契合度高 → 习得阈值下调（少暴露即可习得，快速学习）；
  - L8：无知识源/无先验中心 → 先验分 0 → 回退纯频率通道（不 crash）；
  - 阈值调制数学正确（cos↔boost↔effective_threshold）与先验权重增益。

安全背景（P96）：训练时词表漂移会造成 checkpoint 训练/推理不一致。故本通道
默认关，且不改变初始容量/上限语义；测试全部使用 tmp_path 词表，绝不触碰生产词表。
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "src"))

import pytest
import torch

from common.L4_1_models.matrix.vocab_growth import VocabGrowth, _load_config


def _write_vocab(tmp_path) -> str:
    """写一份最小词表到 tmp_path（避免 save() 触碰生产词表）"""
    p = tmp_path / "vocab.json"
    p.write_text(json.dumps({
        "tokens": {"0": "的", "1": "一"},
        "next_id": 2,
        "frequency": {"0": 100, "1": 80},
    }, ensure_ascii=False), encoding="utf-8")
    return str(p)


@pytest.fixture()
def make_vg(tmp_path):
    """构造 VocabGrowth 实例（单例，逐测试重置）"""
    def _make(**prior_acquire):
        VocabGrowth.reset_instance()
        cfg = {
            "enabled": True,
            "vocab_file": _write_vocab(tmp_path),
            "initial_capacity": 2048,
            "max_capacity": 64,
            "growth_threshold": 3,
            "forget_enabled": False,
            "prior_acquire": prior_acquire,
        }
        vg = VocabGrowth(cfg)
        # 隔离：单元测试不依赖生产知识源产物是否存在（char_2048_knowledge.pt 已重建）。
        # 需要真实取数路径的用例在测试内显式注入 _knowledge。
        vg._knowledge = None
        return vg
    yield _make
    VocabGrowth.reset_instance()


def _install_prior(vg, cos_target: float) -> None:
    """注入确定性先验：kv 与中心构成目标余弦（用正交基构造）"""
    vg._prior_centroid = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
    if cos_target >= 1.0:
        v = torch.tensor([1.0, 0.0, 0.0])
    elif cos_target <= -1.0:
        v = torch.tensor([-1.0, 0.0, 0.0])
    else:  # cos=0：正交
        v = torch.tensor([0.0, 1.0, 0.0])
    vg._knowledge_vec = lambda ch: v


# ── Rule E：配置默认关 ──

def test_rule_e_config_default_disabled():
    """configs/model/language_vocab.yaml 的 prior_acquire 默认 enabled=false（P96 安全）"""
    cfg = _load_config()
    pa = cfg.get("prior_acquire", {}) or {}
    assert pa.get("enabled", False) is False
    assert cfg.get("enabled", False) is False  # vocab 本体亦默认关（P96）


# ── 默认关零回归 ──

def test_default_off_zero_regression(make_vg):
    """默认关：阈值恒为 growth_threshold，1 次暴露不习得、3 次才习得"""
    vg = make_vg()
    assert vg.prior_enabled is False
    assert vg._effective_threshold("龙") == vg.growth_threshold

    vg.observe("龙")
    assert vg.maybe_learn() == []          # 1 < 3 → 不习得（与改造前一致）

    vg.observe("龙")
    vg.observe("龙")
    learned = vg.maybe_learn()             # 3 >= 3 → 习得
    assert len(learned) == 1
    assert vg._prior_stats == {"prior_fast": 0, "freq_slow": 0}


def test_default_off_prior_weight_is_one(make_vg):
    """默认关：概念注册先验权重恒 1.0（与改造前一致）"""
    vg = make_vg()
    assert vg._prior_weight_of("龙") == 1.0


# ── 先验快速习得（开启）──

def test_prior_enables_fast_learning(make_vg):
    """先验契合度=1 → 阈值 3→1：单次暴露即习得（神经贝叶斯快速学习）"""
    vg = make_vg(enabled=True, prior_max_boost=0.6, weight_gain=1.0, min_exposures=1)
    _install_prior(vg, cos_target=1.0)

    assert vg._prior_score("龙") == pytest.approx(1.0, abs=1e-6)
    assert vg._effective_threshold("龙") == 1     # round(3*(1-0.6))=1

    vg.observe("龙")
    learned = vg.maybe_learn()
    assert len(learned) == 1
    assert vg._prior_stats["prior_fast"] == 1
    assert vg._prior_stats["freq_slow"] == 0


def test_prior_weight_gain(make_vg):
    """先验最强 → 概念注册权重 = 1.0 + weight_gain"""
    vg = make_vg(enabled=True, prior_max_boost=0.6, weight_gain=1.0)
    _install_prior(vg, cos_target=1.0)
    assert vg._prior_weight_of("龙") == pytest.approx(2.0, abs=1e-6)


def test_prior_threshold_modulation_math(make_vg):
    """阈值调制数学：cos=0 → score 0.5 → boost 0.3 → 阈值 3→2"""
    vg = make_vg(enabled=True, prior_max_boost=0.6, min_exposures=1)
    _install_prior(vg, cos_target=0.0)
    assert vg._prior_score("龙") == pytest.approx(0.5, abs=1e-6)
    assert vg._effective_threshold("龙") == 2


def test_prior_min_exposures_floor(make_vg):
    """阈值下限：先验最强也不会把门槛压到 min_exposures 以下"""
    vg = make_vg(enabled=True, prior_max_boost=0.95, min_exposures=2)
    _install_prior(vg, cos_target=1.0)
    assert vg._effective_threshold("龙") == 2


# ── L8 回退 ──

def test_l8_no_prior_centroid_falls_back(make_vg):
    """L8：无先验中心 → 先验分 0 → 回退纯频率（单次暴露不习得）"""
    vg = make_vg(enabled=True, prior_max_boost=0.6)
    assert vg._prior_centroid is None
    assert vg._prior_score("龙") == 0.0
    assert vg._effective_threshold("龙") == vg.growth_threshold

    vg.observe("龙")
    assert vg.maybe_learn() == []
    assert vg._prior_stats == {"prior_fast": 0, "freq_slow": 0}


def test_l8_knowledge_unavailable_no_crash(make_vg):
    """L8：知识源缺失（_knowledge=None）→ _knowledge_vec 返回 None（不 crash）"""
    vg = make_vg(enabled=True, prior_max_boost=0.6)
    vg._prior_centroid = torch.tensor([1.0, 0.0, 0.0])
    assert vg._knowledge is None
    assert vg._knowledge_vec("龙") is None      # 缺失知识源 → None（降级）
    assert vg._prior_score("龙") == 0.0


def test_l8_dim_mismatch_score_zero(make_vg):
    """L8：先验中心与知识向量维度不匹配 → 先验分 0（不 crash）"""
    vg = make_vg(enabled=True, prior_max_boost=0.6)
    vg._prior_centroid = torch.tensor([1.0, 0.0])
    vg._knowledge_vec = lambda ch: torch.tensor([1.0, 0.0, 0.0])
    assert vg._prior_score("龙") == 0.0


# ── 取数口径回归（穿透真实 _knowledge_vec，不 monkeypatch）──

def test_knowledge_vec_char_mode_indexes_by_char_vocab_id(make_vg):
    """char 模式：按 char 词表 id 取行（P96 训练-推理词表口径一致）

    旧实现误用 BPE 子词 id（如 "的"→9370）索引 2048 行 char 知识表 → 越界 → None，
    使先验通道恒为 0。本用例锁死修复后的正确取数口径与端到端效果。
    """
    vg = make_vg(enabled=True, prior_max_boost=0.6, min_exposures=1)
    assert vg.mode == "char"
    know = torch.zeros(2048, 128)
    know[0] = 1.0
    know[1] = 0.5
    vg._knowledge = know
    assert vg._id_of["的"] == 0 and vg._id_of["一"] == 1

    assert torch.allclose(vg._knowledge_vec("的"), know[0])   # 旧实现此处为 None
    assert torch.allclose(vg._knowledge_vec("一"), know[1])

    vg._prior_centroid = know[0]                             # 与 "的" 同向 → cos=1
    assert vg._prior_score("的") == pytest.approx(1.0, abs=1e-6)
    assert vg._effective_threshold("的") == 1                # 快速学习被真正解锁


def test_knowledge_vec_char_mode_oov_returns_none(make_vg):
    """L8：char 模式未登录字 → None（回退纯频率）"""
    vg = make_vg(enabled=True, prior_max_boost=0.6)
    vg._knowledge = torch.zeros(2048, 128)
    assert vg._knowledge_vec("龙") is None


def test_knowledge_vec_bpe_mode_keeps_subword_mean(make_vg):
    """qwen_bpe 模式：维持 BPE 子词行均值口径（越界 id 被过滤）"""
    class _FakeBPE:
        def encode(self, ch):
            return [3, 5, 99999]

    vg = make_vg(enabled=True, prior_max_boost=0.6)
    vg.mode = "qwen_bpe"
    know = torch.zeros(2048, 128)
    know[3] = 1.0
    know[5] = 3.0
    vg._knowledge = know
    vg._bpe = _FakeBPE()
    assert torch.allclose(vg._knowledge_vec("x"), (know[3] + know[5]) / 2)


# ── 激活报告 ──

def test_activation_report_contains_prior_section(make_vg):
    """L13：激活报告暴露 prior_acquire 子段（可观测）"""
    vg = make_vg(enabled=True, prior_max_boost=0.6)
    rep = vg.get_activation_report()
    pa = rep["prior_acquire"]
    assert pa["enabled"] is True
    assert pa["mode"] == "char"
    assert pa["centroid_ready"] is False
    assert pa["fast_slow"] == {"prior_fast": 0, "freq_slow": 0}

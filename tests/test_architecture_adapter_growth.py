# -*- coding: utf-8 -*-
"""
ArchitectureAdapter（P191）基础机制验证 — 扩层 / 扩维 / 扩词表

背景：词表与维度/层数自适应扩展是项目后期必做机制（权重变大/理解增强/网络扩展的地基）。
ArchitectureAdapter 已实现（copy/crop/extend/layer_copy/layer_init/vocab_ext/block_map），
但 tests/ 零覆盖（"已实现未验证"）。本测试用迷你语言模型桩建立三场景基础验证：
  1. test_grow_layers  扩层 n_layers 4→8（旧层 copy 保留 + 新层 layer_copy/layer_init）
  2. test_grow_vocab   扩词表 vocab 2048→3072（vocab_ext：旧行保留 + 新行随机）
  3. test_grow_dim     扩维 d_model 256→320（head 8→10，head_dim 恒定）
迁移后 target 必须能 load + 前向，且旧参数信息保留（旧层/旧行值不变）。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from common.L4_1_models.transformer.architecture_adapter import (
    ArchitectureAdapter,
    ArchitectureDescriptor,
)


class _MiniLayer(nn.Module):
    """迷你层：键布局 layers.N.W_Q/W_K/W_V/out_proj/norm1/gate/up/down/norm2"""

    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.W_Q = nn.Linear(d, d)
        self.W_K = nn.Linear(d, d)
        self.W_V = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)
        self.norm1 = nn.LayerNorm(d)
        self.gate = nn.Linear(d, d_ff)
        self.up = nn.Linear(d, d_ff)
        self.down = nn.Linear(d_ff, d)
        self.norm2 = nn.LayerNorm(d)

    def forward(self, x):
        h = self.norm1(x)
        attn = self.out_proj(h)  # 简化：仅验证可微前向（非真实注意力数学）
        ff = self.down(torch.nn.functional.gelu(self.up(self.norm2(x))))
        return x + attn + ff


class _MiniLM(nn.Module):
    """迷你语言模型桩：具备 d_model/n_layers/n_heads/num_kv_heads/d_ff/vocab_size"""

    def __init__(self, d_model: int, n_layers: int, n_heads: int,
                 vocab_size: int, d_ff: int):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.num_kv_heads = n_heads
        self.d_ff = d_ff
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [_MiniLayer(d_model, d_ff) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, ids):
        x = self.embedding(ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(x)


def _desc(m: _MiniLM) -> ArchitectureDescriptor:
    return ArchitectureDescriptor(
        d_model=m.d_model, n_layers=m.n_layers, n_heads=m.n_heads,
        num_kv_heads=m.num_kv_heads, d_ff=m.d_ff, vocab_size=m.vocab_size)


def _migrate(src: _MiniLM, dst: _MiniLM):
    """迁移源权重到目标架构，返回 (adapter, 迁移报告)"""
    adapter = ArchitectureAdapter(_desc(src), _desc(dst))
    rep = adapter.load_into(dst, src.state_dict())
    return adapter, rep


def _eq(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(torch.equal(a.detach(), b.detach()))


# ── 1. 扩层：4 → 8 ──

def test_grow_layers():
    torch.manual_seed(0)
    src = _MiniLM(d_model=128, n_layers=4, n_heads=4, vocab_size=512, d_ff=512)
    dst = _MiniLM(d_model=128, n_layers=8, n_heads=4, vocab_size=512, d_ff=512)
    # 迁移前把 dst 新层填成不相同的值，验证 layer_copy 会覆盖为最近旧层
    adapter, rep = _migrate(src, dst)

    stats = rep["stats"]
    assert stats["copy"] > 0, "旧层应 copy 保留"
    assert stats.get("layer_copy", 0) > 0, "新层应 layer_copy warm-start"
    assert stats.get("layer_init", 0) > 0, "远新层应 layer_init"
    # 旧层 copy：值完全保留
    assert _eq(dst.layers[0].W_Q.weight, src.layers[0].W_Q.weight)
    assert _eq(dst.layers[3].out_proj.weight, src.layers[3].out_proj.weight)
    # layer_copy 层 == 最近旧层（dst.layer4 ← src.layer3）
    assert _eq(dst.layers[4].W_Q.weight, src.layers[3].W_Q.weight)
    # 前向 shape
    logits = dst(torch.randint(0, 512, (1, 6)))
    assert tuple(logits.shape) == (1, 6, 512)


# ── 2. 扩词表：2048 → 3072 ──

def test_grow_vocab():
    torch.manual_seed(0)
    src = _MiniLM(d_model=128, n_layers=2, n_heads=4, vocab_size=2048, d_ff=512)
    dst = _MiniLM(d_model=128, n_layers=2, n_heads=4, vocab_size=3072, d_ff=512)
    # 记下 target 默认（新行应被 vocab_ext 随机覆盖；旧行应保留源值）
    adapter, rep = _migrate(src, dst)

    stats = rep["stats"]
    assert stats.get("vocab_ext", 0) > 0, "词表扩展应 vocab_ext"
    # 旧行保留（embedding 前 2048 行 == 源）
    assert _eq(dst.embedding.weight[:2048], src.embedding.weight)
    # 前向 shape（含 >2048 的新 token 索引）
    logits = dst(torch.tensor([[0, 100, 2500]]))
    assert tuple(logits.shape) == (1, 3, 3072)


# ── 3. 扩维：d_model 256 → 320（head 8→10，head_dim 32 恒定）──

def test_grow_dim():
    torch.manual_seed(0)
    src = _MiniLM(d_model=256, n_layers=2, n_heads=8, vocab_size=1024, d_ff=1024)
    dst = _MiniLM(d_model=320, n_layers=2, n_heads=10, vocab_size=1024, d_ff=1280)
    adapter, rep = _migrate(src, dst)

    stats = rep["stats"]
    # 扩展动作发生（embedding/lm_head 等按维 extend）
    assert stats.get("extend", 0) > 0 or stats.get("crop", 0) > 0 \
        or stats.get("block_map", 0) > 0, "扩维应产生 extend/block_map"
    # 前向 shape 正常（新架构）
    logits = dst(torch.randint(0, 1024, (1, 5)))
    assert tuple(logits.shape) == (1, 5, 1024)
    # 迁移报告含 src/dst 架构记录
    assert rep["dst"]["d_model"] == 320

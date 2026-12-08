# -*- coding: utf-8 -*-
"""ArchitectureFingerprint 单元测试。

覆盖自组装模型语言区“兼容任意架构”的关键路径：
  - GGUF 权威元数据 general.architecture 的识别与 bytes 解码（P0 修复点）
  - 各架构族（Qwen/Llama/Mistral/Gemma/Phi/GPT-2）的正确归类与置信度
  - unknown 短路（user_confirmation_required）仅在真正未知时触发
  - 结构参数解析与层数硬约束（raw 保留 + ≤6 裁剪）
"""
import pytest
from common.L2_0_tools.seeds.arch_fingerprint import (
    ArchitectureFingerprint,
    _gguf_arch,
    _map_gguf_arch_to_family,
)

LLAMA_LIKE_NAMES = [
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.self_attn.v_proj.weight",
    "model.layers.0.self_attn.o_proj.weight",
    "model.layers.0.mlp.gate_proj.weight",
]


# ---------------------------------------------------------------------------
# _map_gguf_arch_to_family
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "arch,expected",
    [
        ("qwen2", "qwen"),
        ("qwen3", "qwen"),
        ("qwen2.5", "qwen"),
        ("gemma3", "gemma"),
        ("phi3", "phi"),
        ("gpt2", "gpt2"),
        ("llama", "llama"),
        ("mistral", "mistral"),
        ("deepseek2", None),  # 未知族 → None，交由启发式兜底，避免误标
        ("", None),
        (None, None),
    ],
)
def test_map_gguf_arch_to_family(arch, expected):
    assert _map_gguf_arch_to_family(arch) == expected


def test_gguf_arch_reads_authoritative_field():
    assert _gguf_arch({"general.architecture": "qwen3"}) == "qwen3"
    assert _gguf_arch({"general.arch": "llama"}) == "llama"
    assert _gguf_arch({"general.architecture": " gemma3 "}) == "gemma3"
    assert _gguf_arch({}) is None


# ---------------------------------------------------------------------------
# 各架构族识别（基于 general.architecture + 结构参数）
# ---------------------------------------------------------------------------
def test_identify_qwen():
    fp = ArchitectureFingerprint.identify(weights_np={}, config={
        "general.architecture": "qwen2",
        "qwen2.block_count": 28,
        "qwen2.embedding_length": 896,
        "qwen2.attention.head_count": 14,
        "qwen2.attention.head_count_kv": 2,
        "qwen2.vocab_size": 151936,
        "qwen2.context_length": 8192,
    })
    assert fp["arch_family"] == "qwen"
    assert fp["confidence"] >= 0.95
    assert fp["user_confirmation_required"] is False
    assert fp["hidden_dim"] == 896
    assert fp["num_heads"] == 14
    assert fp["num_kv_heads"] == 2
    assert fp["vocab_size"] == 151936


def test_identify_llama():
    fp = ArchitectureFingerprint.identify(weights_np={}, config={
        "general.architecture": "llama",
        "llama.block_count": 32,
        "llama.embedding_length": 4096,
        "llama.attention.head_count": 32,
        "llama.attention.head_count_kv": 8,
    })
    assert fp["arch_family"] == "llama"
    assert fp["user_confirmation_required"] is False
    assert fp["hidden_dim"] == 4096


def test_identify_mistral_via_sliding_window():
    # GGUF 通常将 Mistral 标为 "llama"，需 sliding_window>0 修正为 Mistral
    fp = ArchitectureFingerprint.identify(weights_np={}, config={
        "general.architecture": "llama",
        "llama.attention.sliding_window": 8192,
        "llama.block_count": 32,
    })
    assert fp["arch_family"] == "mistral"
    assert "sliding_window" in fp["special_features"]
    assert fp["user_confirmation_required"] is False


def test_identify_gemma():
    fp = ArchitectureFingerprint.identify(weights_np={}, config={
        "general.architecture": "gemma3",
        "gemma3.block_count": 27,
        "gemma3.embedding_length": 2048,
        "gemma3.attention.head_count": 8,
        "gemma3.attention.head_count_kv": 1,
    })
    assert fp["arch_family"] == "gemma"
    assert fp["user_confirmation_required"] is False
    assert fp["hidden_dim"] == 2048


def test_identify_phi():
    fp = ArchitectureFingerprint.identify(weights_np={}, config={
        "general.architecture": "phi3",
        "phi.block_count": 32,
        "phi.embedding_length": 3072,
    })
    assert fp["arch_family"] == "phi"
    assert fp["user_confirmation_required"] is False


def test_identify_gpt2_from_weights():
    fp = ArchitectureFingerprint.identify(weights_np={
        "transformer.h.0.attn.c_attn.weight": None,
        "transformer.h.0.attn.c_proj.weight": None,
    }, config={})
    assert fp["arch_family"] == "gpt2"
    assert fp["user_confirmation_required"] is False


# ---------------------------------------------------------------------------
# unknown 短路：仅在真正无信号时触发
# ---------------------------------------------------------------------------
def test_unknown_requires_confirmation():
    fp = ArchitectureFingerprint.identify(weights_np={}, config={})
    assert fp["arch_family"] == "unknown"
    assert fp["user_confirmation_required"] is True
    assert fp["confidence"] < 0.50
    # 层数应回落默认并裁剪到硬约束范围内
    assert 6 >= fp["num_layers"] >= 1


# ---------------------------------------------------------------------------
# 硬约束：层数裁剪但保留 raw
# ---------------------------------------------------------------------------
def test_layer_clamp_preserves_raw():
    fp = ArchitectureFingerprint.identify(weights_np={}, config={
        "general.architecture": "qwen2",
        "qwen2.block_count": 28,
    })
    assert fp["num_layers_raw"] == 28
    assert fp["num_layers"] == 6


# ---------------------------------------------------------------------------
# _probe_gguf：bytes 字段解码（P0 修复点）
# ---------------------------------------------------------------------------
class _FakeField:
    def __init__(self, val):
        self._val = val

    def contents(self):
        return self._val


class _FakeTensor:
    def __init__(self, name):
        self.name = name


class _FakeReader:
    def __init__(self, fields, tensors):
        self.fields = fields
        self.tensors = tensors


def test_probe_gguf_decodes_bytes(monkeypatch):
    import sys
    import types
    import common.L2_0_tools.seeds.arch_fingerprint as af

    fake_reader_cls = _FakeReader
    fake_fields = {
        "general.architecture": _FakeField(b"qwen3"),
        "qwen3.block_count": _FakeField(28),
        "some.array": _FakeField([1, 2, 3]),  # 非标量应被丢弃
    }
    fake_tensors = [_FakeTensor("blk.0.attn_q.weight")]
    fake_gguf = types.ModuleType("gguf")
    fake_gguf.GGUFReader = lambda *a, **k: fake_reader_cls(fake_fields, fake_tensors)
    monkeypatch.setitem(sys.modules, "gguf", fake_gguf)

    cfg, names = af.ArchitectureFingerprint._probe_gguf("dummy.gguf")
    assert cfg.get("general.architecture") == "qwen3"
    assert cfg.get("qwen3.block_count") == 28
    assert names == ["blk.0.attn_q.weight"]
    # list 类型不进入 cfg，避免 config 被数组污染
    assert "some.array" not in cfg

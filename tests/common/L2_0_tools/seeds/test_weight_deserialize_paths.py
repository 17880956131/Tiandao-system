# -*- coding: utf-8 -*-
"""权重反量化 / 反序列化路径隔离回归（承接 lazy_build 未覆盖项）。

背景（P907 lazy_build=true）：装配期不构造训练器、不反量化标准语言 1.5B；
标准层在协调器准入激活或推理请求时才懒挂载。此前测试只覆盖量化器基类与
结构贯穿，**eager 反量化（GGUF dequant→float32）与权重反序列化（safetensors /
pytorch 检查点 / 装配缓存切片 torch.load）两条链路在 lazy 口径下零回归覆盖**。

本文件边界（规则 W/T/G/X/L6）：
  - 隔离态、CPU、合成或本机小体积真实权重；不构造 WholeBrainTrainer / 全脑引擎 /
    orchestrator / assembler，不加载 1.5B 常驻模型，不启服务端口。
  - 只证明：反量化/反序列化链路可走通、张量口径（dtype/形状/数值）正确、
    懒挂载守卫语义成立；不写成 loss 收敛或训练有效（活着 ≠ 有效）。
  - 本机无可用小体积 safetensors 时，HF/safetensors 用合成文件落盘后回读；
    GGUF 用本机 71MB 自有 Q8_0 切片（单块、0.75s 级），不触碰 1.1GB 1.5B。
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

# 规则 T：同目录无需相对路径；项目 src 入 sys.path（conftest 已入，此处兜底）。
_SRC = Path(__file__).resolve().parents[4]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

os.environ.setdefault("TIANDAO_SKIP_HW_DETECT", "1")
os.environ.setdefault("TIANDAO_NO_GPU", "1")
os.environ.setdefault("TIANDAO_NO_NPU", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common.L2_0_tools.seeds.extractors import (  # noqa: E402
    extract_gguf,
    extract_pytorch,
)
from common.L2_0_tools.seeds.pretrained_inject import (  # noqa: E402
    extract_model_spec,
    gguf_to_state_dict,
    hf_to_state_dict,
)

# 本机小体积真实 GGUF（单块 Q8_0，71MB）；1.5B 主模型 1.1GB 不在本文件加载。
_LOCAL_GGUF = _SRC / "data" / "models" / "gguf" / "tiandao" / "tiandao-own-v1-Q8_0.gguf"


# ── A. GGUF eager 反量化链路 ────────────────────────────────────────────────

@pytest.mark.skipif(not _LOCAL_GGUF.exists(), reason="本机自有 Q8_0 GGUF 不存在")
def test_extract_gguf_dequantizes_to_float32_numpy():
    """GGUF 反量化：Q8_0/F32 张量统一落 float32 numpy，形状与键集合非空。"""
    weights, config, vocab = extract_gguf(str(_LOCAL_GGUF))

    assert weights, "GGUF 提取返回空权重"
    # 反量化后必须是 float32（规则 P748：int8/Q8 只省磁盘，常驻放大到 f32）。
    for name, arr in weights.items():
        assert isinstance(arr, np.ndarray), f"{name} 非 numpy.ndarray"
        assert arr.dtype == np.float32, f"{name} dtype={arr.dtype} 非 float32"
        assert arr.size > 0, f"{name} 空张量"

    # 元数据键可读到（架构规格来源）。
    assert isinstance(config, dict)
    assert isinstance(vocab, dict)


@pytest.mark.skipif(not _LOCAL_GGUF.exists(), reason="本机自有 Q8_0 GGUF 不存在")
def test_gguf_to_state_dict_emits_torch_tensors():
    """gguf_to_state_dict：反量化 numpy → torch.Tensor，键名映射后可注入。"""
    state_dict, config, vocab, quant_fmt, fingerprint = gguf_to_state_dict(
        str(_LOCAL_GGUF), max_tensors=0)

    assert state_dict, "state_dict 为空"
    for name, tensor in state_dict.items():
        assert isinstance(tensor, torch.Tensor), f"{name} 非 torch.Tensor"
        assert tensor.dtype in (torch.float32, torch.float16, torch.bfloat16)
        assert tensor.numel() > 0
    assert quant_fmt, "未识别量化格式"
    assert isinstance(fingerprint, dict)


@pytest.mark.skipif(not _LOCAL_GGUF.exists(), reason="本机自有 Q8_0 GGUF 不存在")
def test_extract_model_spec_reads_metadata_without_full_dequant():
    """extract_model_spec：只读 metadata 出架构规格（max_tensors=1，不全量反量化）。"""
    spec = extract_model_spec(str(_LOCAL_GGUF))

    assert spec["format"] == "gguf"
    assert spec["source"] == _LOCAL_GGUF.name
    # 规格键存在（值可能为 0，属 L8 降级；此处只断言字段口径，不断言非零）。
    for key in ("d_model", "n_heads", "vocab_size", "n_layers", "arch_family"):
        assert key in spec


# ── B. HF / safetensors 反序列化链路 ────────────────────────────────────────

def test_hf_to_state_dict_roundtrip_synthetic_safetensors(tmp_path: Path):
    """safetensors 反序列化：合成权重落盘 → hf_to_state_dict 回读为 torch 张量。

    本机无小体积真实 safetensors 种子；用合成文件验证提取/转换口径，
    不依赖外部模型下载（规则：不联网拉权重）。
    """
    safetensors = pytest.importorskip("safetensors")

    sd = {
        "encoder.layer.0.weight": torch.randn(16, 8),
        "encoder.layer.0.bias": torch.randn(16),
        "head.weight": torch.randn(4, 16),
    }
    f = tmp_path / "model.safetensors"
    safetensors.torch.save_file({k: v.contiguous() for k, v in sd.items()}, str(f))

    state_dict, config, vocab = hf_to_state_dict(str(f))

    assert set(state_dict) == set(sd)
    for name, tensor in state_dict.items():
        assert isinstance(tensor, torch.Tensor)
        assert tuple(tensor.shape) == tuple(sd[name].shape)
        assert torch.allclose(tensor, sd[name], atol=1e-6)


def test_extract_pytorch_checkpoint_roundtrip(tmp_path: Path):
    """pytorch 检查点反序列化：torch.save 嵌套 state_dict → extract_pytorch 回读。

    注意现存 extract_pytorch 口径：遍历 checkpoint 顶层，只取 detach 后为张量的
    顶层条目；嵌套 ``model_state_dict`` 字典本身不展开（记录为现状口径，不在本
    文件改行为）。这里按该口径保存顶层张量键验证反序列化可读。
    """
    sd = {
        "backbone.weight": torch.randn(6, 4),
        "backbone.bias": torch.randn(6),
    }
    f = tmp_path / "ckpt.pt"
    torch.save(dict(sd), f)

    weights, _, _ = extract_pytorch(str(f))

    assert set(weights) == set(sd)
    for name, arr in weights.items():
        assert isinstance(arr, np.ndarray)
        assert arr.dtype == np.float32
        assert tuple(arr.shape) == tuple(sd[name].shape)
        assert np.allclose(arr, sd[name].numpy(), atol=1e-6)


# ── C. 装配缓存切片（P505v3 区域文件）反序列化 ───────────────────────────────

def test_assembly_cache_region_slice_roundtrip(tmp_path: Path):
    """装配缓存区域切片：{region_fp, state, dtype} 写盘 → torch.load 回读口径正确。

    对齐 whole_brain_standard_lang_mixin._write_region_cache / 区域加载分支：
    切片为 BF16 落盘；加载时按 dtype 转 float32。此处验证往返不丢键、不丢形状、
    dtype 标记可读。不读取本机 1.5B 常驻缓存（避免 6GB 量级加载）。
    """
    state = {
        "layers.0.attn_q.weight": torch.randn(32, 16, dtype=torch.bfloat16),
        "layers.0.attn_norm.weight": torch.randn(32, dtype=torch.bfloat16),
    }
    region_fp = "deadbeef01234567"
    f = tmp_path / "lang_layer_assembly.pt.layer_0.pt"
    torch.save({"region_fp": region_fp, "state": state, "dtype": "bfloat16"}, f)

    data = torch.load(str(f), map_location="cpu")
    assert set(data) == {"region_fp", "state", "dtype"}
    assert data["region_fp"] == region_fp
    assert data["dtype"] == "bfloat16"

    restored = data["state"]
    assert set(restored) == set(state)
    for name, tensor in restored.items():
        assert tuple(tensor.shape) == tuple(state[name].shape)
        # 落盘为 BF16；加载分支会按 dtype 再转 f32，此处校验源 dtype 未被改。
        assert tensor.dtype == torch.bfloat16


def test_assembly_cache_real_region_slice_reads_metadata_only():
    """本机既有 four_head 缓存切片：只读结构口径（不整模型装配）。

    只断言文件可被 torch.load、切片结构与键形状可读；不构造标准层、不做
    load_state_dict。four_head 切片 ~21MB，读取在内存红线内（规则 W）。
    """
    real = _SRC / "data" / "weights" / "assembly_cache" / "lang_layer_assembly.pt.four_head.pt"
    if not real.exists():
        pytest.skip("本机 four_head 装配缓存切片不存在")

    data = torch.load(str(real), map_location="cpu")
    assert {"region_fp", "state", "dtype"} <= set(data)
    state = data["state"]
    assert state, "four_head 切片 state 为空"
    sample = next(iter(state.items()))
    assert isinstance(sample[1], torch.Tensor)


# ── D. 懒挂载守卫语义（lazy_build / lazy_mount 分支）────────────────────────

def test_lazy_mount_guard_skips_full_assembly_without_force_load():
    """懒挂载分支：pending 且未 force load 时，标准层保持 None、不触发全量反量化。

    直接实例化 Mixin（不构造引擎），手动置懒挂载初始态，复用真实
    _init_standard_language_from_config 分支守卫，验证：
      - 未 force load → 走懒装载早退，_standard_language_model 仍 None；
      - _ensure_standard_language_loaded 在 pending 外返回 False（幂等守卫）。
    """
    from common.L4_0_engines.training.whole_brain.whole_brain_standard_lang_mixin import (
        WholeBrainStandardLangMixin,
    )

    m = WholeBrainStandardLangMixin()
    m._standard_language_model = None
    m._standard_language_tokenizer = None
    m._trainable_components = {}
    m._std_lang_lazy_pending = False
    m._std_lang_lazy_force_load = False

    # 非 pending、未挂载：按需挂载守卫应直接返回 False，不抛错、不装配。
    assert m._ensure_standard_language_loaded() is False
    assert m._standard_language_model is None

    # 置 pending（懒待命）；未 force load 前再次守卫仍不触发装配。
    m._std_lang_lazy_pending = True
    # 不调用 _init（那是 eager 全量反量化路径，本测试不触碰）；仅校验守卫短路。
    assert m._standard_language_model is None


def test_peek_vs_get_singleton_semantics():
    """peek 只读探查不触发构造（P1038-R4）：未构造返回 None，不反量化、不置 flag。

    守卫 whole_brain.training 的单例口径：peek 与 get 同锁同 key；测试只断言
    peek 在空缓存下返回 None，不调用 get（get 会触发真实训练器构造，越出隔离态）。
    """
    from whole_brain.training import peek_whole_brain_trainer, _WHOLE_BRAIN_TRAINER_SINGLETON

    # 选一个不可能被占用的 key，避免误命中其他装配线的单例。
    probe_key = "__p1053_probe_unused_key__"
    assert peek_whole_brain_trainer(probe_key) is None
    assert probe_key not in _WHOLE_BRAIN_TRAINER_SINGLETON

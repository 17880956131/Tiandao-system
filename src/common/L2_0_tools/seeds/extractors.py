# -*- coding: utf-8 -*-
"""种子模型格式提取器 - Seed Model Extractors

从各种外部模型格式（HuggingFace, GGUF, PyTorch, NumPy）
提取和适配权重到天道系统。
由 seed_model_adapter.py 导入使用。
"""

from __future__ import annotations

import json
import logging
from common.L1_0_definitions.brand import get_logger
from common.L1_0_definitions.strict_init import handle_init_error
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np

logger = get_logger("seed_adapter")


def extract_huggingface(model_path: str) -> Tuple[Dict[str, np.ndarray],
                                                    Dict[str, Any], Dict[str, int]]:
    """从 HuggingFace 格式提取权重

    支持:
      - 目录（包含 config.json + model.safetensors / pytorch_model.bin）
      - 单个 .safetensors 文件
      - 单个 .pt / .pth / .bin 文件
    """
    weights: Dict[str, np.ndarray] = {}
    config: Dict[str, Any] = {}
    vocab: Dict[str, int] = {}

    p = Path(model_path)

    if p.is_file():
        suffix = p.suffix.lower()
        if suffix == ".safetensors":
            try:
                from safetensors.numpy import load_file as safe_load
                tensors = safe_load(str(p))
                for key, val in tensors.items():
                    weights[key] = np.asarray(val, dtype=np.float32)
            except ImportError:
                logger.warning("safetensors 不可用，跳过单文件加载")
        elif suffix in (".pt", ".pth", ".bin"):
            try:
                import torch
                data = torch.load(str(p), map_location="cpu")
                if isinstance(data, dict) and "model_state_dict" in data:
                    data = data["model_state_dict"]
                if isinstance(data, dict):
                    for key, val in data.items():
                        if hasattr(val, "detach"):
                            weights[key] = np.asarray(
                                val.detach().cpu().numpy(), dtype=np.float32)
                        elif isinstance(val, (np.ndarray, list)):
                            weights[key] = np.asarray(val, dtype=np.float32)
            except ImportError:
                logger.error("PyTorch 不可用，跳过单文件加载")
        return weights, config, vocab

    config_path = p / "config.json"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

    use_safe = any(f.suffix == ".safetensors" for f in p.glob("*"))
    if use_safe:
        try:
            from safetensors.numpy import load_file as safe_load
        except ImportError:
            logger.warning("safetensors 不可用")
            use_safe = False

    if use_safe:
        for fpath in sorted(p.glob("*.safetensors")):
            tensors = safe_load(str(fpath))
            for key, val in tensors.items():
                weights[key] = np.asarray(val, dtype=np.float32)
    else:
        try:
            import torch
        except ImportError:
            logger.error("PyTorch 不可用")
            return weights, config, vocab

        for fpath in sorted(p.glob("pytorch_model*.bin")):
            data = torch.load(str(fpath), map_location="cpu")
            for key, val in data.items():
                if hasattr(val, "detach"):
                    weights[key] = np.asarray(
                        val.detach().cpu().numpy(), dtype=np.float32)
                else:
                    weights[key] = np.asarray(val, dtype=np.float32)

    tokenizer_path = p / "tokenizer.json"
    if tokenizer_path.exists():
        with open(tokenizer_path, "r", encoding="utf-8") as f:
            tok_data = json.load(f)
        model_vocab = tok_data.get("model", {}).get("vocab", {})
        if model_vocab:
            vocab = {k: v for k, v in model_vocab.items()}

    if not vocab:
        vocab_path = p / "vocab.json"
        if vocab_path.exists():
            with open(vocab_path, "r", encoding="utf-8") as f:
                vocab = json.load(f)

    return weights, config, vocab


def extract_gguf(model_path: str, max_tensors: int = 0) -> Tuple[Dict[str, np.ndarray],
                                            Dict[str, Any], Dict[str, int]]:
    """从 GGUF 格式提取权重

    Args:
        model_path: .gguf 文件或包含 .gguf 的目录
        max_tensors: >0 时仅提取前 N 个张量（用于大模型的机制验证/采样加载）
    """
    p = Path(model_path)
    if p.is_dir():
        gguf_files = list(p.glob("*.gguf"))
        if not gguf_files:
            return {}, {}, {}
        p = gguf_files[0]

    weights: Dict[str, np.ndarray] = {}
    config: Dict[str, Any] = {}
    vocab: Dict[str, int] = {}

    try:
        from llm_model_loaders.gguf import load_gguf
    except ImportError:
        try:
            from gguf import GGUFReader
        except ImportError:
            logger.error("GGUF 加载库不可用 (需要 gguf 或 llm_model_loaders)")
            return weights, config, vocab

        try:
            from gguf import dequantize as _gguf_dequantize
            from gguf import GGMLQuantizationType as _QType
        except ImportError:
            _gguf_dequantize = None
            _QType = None

        _SKIP_FIELDS = {
            "tokenizer.ggml.tokens", "tokenizer.ggml.merges",
            "tokenizer.ggml.token_type", "tokenizer.ggml.scores",
        }

        try:
            reader = GGUFReader(str(p))

            for key, field in reader.fields.items():
                if key in _SKIP_FIELDS:
                    continue
                try:
                    val = field.contents()
                except Exception as e:  # noqa: BLE001
                    handle_init_error("seed_extractors", e, logger=logger)
                    continue
                if isinstance(val, (str, int, float, bool)):
                    config[key] = val

            for t in reader.tensors:
                if max_tensors and len(weights) >= max_tensors:
                    break
                qtype = t.tensor_type
                try:
                    if (_gguf_dequantize is not None and _QType is not None
                            and qtype != _QType.F32):
                        arr = _gguf_dequantize(t.data, qtype)
                    else:
                        arr = t.data
                    weights[t.name] = np.asarray(arr, dtype=np.float32)
                except Exception as e:  # noqa: BLE001
                    handle_init_error("seed_extractors", e, logger=logger)
                    logger.warning("张量 %s 反量化失败(%s): %s", t.name, qtype, e)

            tok_field = reader.fields.get("tokenizer.ggml.tokens")
            if tok_field is not None:
                try:
                    tokens = tok_field.contents()
                    if tokens:
                        vocab = {str(tok): i for i, tok in enumerate(tokens)}
                except Exception as e:  # noqa: BLE001
                    handle_init_error("seed_extractors", e, logger=logger)
                    logger.debug("extract_gguf 操作失败: %s", e)

            return weights, config, vocab
        except Exception as e:  # noqa: BLE001
            handle_init_error("seed_extractors", e, logger=logger)
            logger.error("GGUF 提取失败: %s", e)
            return weights, config, vocab

    try:
        result = load_gguf(str(p))
        if hasattr(result, "tensors") and hasattr(result, "metadata"):
            for key, tensor in result.tensors.items():
                weights[key] = np.asarray(tensor, dtype=np.float32)
            config = dict(result.metadata)
        return weights, config, vocab
    except Exception as e:  # noqa: BLE001
        handle_init_error("seed_extractors", e, logger=logger)
        logger.error("GGUF 加载失败: %s", e)
        return weights, config, vocab


def extract_pytorch(model_path: str) -> Tuple[Dict[str, np.ndarray],
                                               Dict[str, Any], Dict[str, int]]:
    """从 PyTorch Checkpoint 格式提取权重"""
    try:
        import torch
    except ImportError:
        logger.error("PyTorch 不可用")
        return {}, {}, {}

    weights: Dict[str, np.ndarray] = {}
    data = torch.load(model_path, map_location="cpu")

    if isinstance(data, dict):
        for key, val in data.items():
            if hasattr(val, "detach"):
                weights[key] = np.asarray(
                    val.detach().cpu().numpy(), dtype=np.float32)
            elif isinstance(val, (np.ndarray, list)):
                weights[key] = np.asarray(val, dtype=np.float32)

    return weights, {}, {}


def extract_numpy(model_path: str) -> Tuple[Dict[str, np.ndarray],
                                             Dict[str, Any], Dict[str, int]]:
    """从 NumPy Archive 格式提取权重"""
    weights: Dict[str, np.ndarray] = {}
    data = np.load(model_path, allow_pickle=True)

    if hasattr(data, "files"):
        for key in data.files:
            weights[key] = np.asarray(data[key], dtype=np.float32)
    elif isinstance(data, dict):
        for key, val in data.item().items():
            weights[key] = np.asarray(val, dtype=np.float32)

    return weights, {}, {}


def adapt_to_whole_brain(weights: Dict[str, np.ndarray],
                     target_dim: int = None) -> Dict[str, np.ndarray]:
    """适配权重到天道系统格式

    执行操作:
      - 统一 float32 类型
      - 重命名 HuggingFace 约定 → 天道内部名称
      - 可选降维/升维
    """
    adapted: Dict[str, np.ndarray] = {}
    rename_map = {
        "model.embed_tokens.weight": "embedding.weight",
        "lm_head.weight": "output.weight",
        "model.norm.weight": "layer_norm.weight",
    }

    for key, array in weights.items():
        arr = np.asarray(array, dtype=np.float32)

        new_key = key
        for hf_name, td_name in rename_map.items():
            if key == hf_name:
                new_key = td_name
                break

        adapted[new_key] = arr

    return adapted


EXTRACTOR_REGISTRY = {
    "huggingface": extract_huggingface,
    "gguf": extract_gguf,
    "pytorch": extract_pytorch,
    "numpy": extract_numpy,
    "safetensors": extract_huggingface,
}

adapt_to_tiandao = adapt_to_whole_brain  # [品牌兼容] 旧名别名指向同一函数（新代码请用 adapt_to_whole_brain）

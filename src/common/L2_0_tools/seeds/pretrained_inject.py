# -*- coding: utf-8 -*-
"""预训练种子注入模块 — GGUF/HuggingFace → nn.Module state_dict 桥接

打通 import_mode: hybrid 的完整链路：
  1. 检测模型格式（GGUF / HF / safetensors / PyTorch）
  2. 提取权重 + 反量化 → float32 numpy
  3. Qwen 参数名 → SelfAssemblingModel 参数名映射
  4. numpy → torch.Tensor state_dict
  5. load_state_dict(strict=False) 注入
  6. 注册来源追溯（gen0 种子）

自适应量化：GGUF 的 Q2_K/Q3_K_M/Q4_K_M/Q5_K_M/Q8_0/F16 等格式
通过 gguf.dequantize() 统一反量化为 float32，无需感知具体量化类型。
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_logger = logging.getLogger("PretrainedInject")


# [P168] GGUF 解析组已提取到 pretrained_inject_gguf.py，re-import 保持向后兼容
from common.L2_0_tools.seeds.pretrained_inject_gguf import (  # noqa: F401
    detect_gguf_quant_format,
    _resolve_config_int,
    build_qwen_to_whole_brain_mapping,
    _build_qwen_to_whole_brain_mapping_legacy,
    build_universal_mapping,
    gguf_to_state_dict,
)

# [品牌兼容] 旧名别名指向同一函数（新代码请用 build_qwen_to_whole_brain_mapping）
build_qwen_to_tiandao_mapping = build_qwen_to_whole_brain_mapping  # noqa: F401
_build_qwen_to_tiandao_mapping_legacy = _build_qwen_to_whole_brain_mapping_legacy  # noqa: F401


def hf_to_state_dict(model_path: str) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, int]]:
    """从 HuggingFace/safetensors 加载并转换为 state_dict"""
    import torch

    from common.L2_0_tools.seeds.extractors import extract_huggingface

    weights_np, config, vocab = extract_huggingface(model_path)
    state_dict = {k: torch.from_numpy(v.copy()) for k, v in weights_np.items()}
    return state_dict, config, vocab


# [P168] state_dict 适配组已提取到 pretrained_inject_adapt.py
from common.L2_0_tools.seeds.pretrained_inject_adapt import (  # noqa: F401
    _adapt_weight_to_shape,
    _build_semantic_key_mapping,
    _preprocess_external_state_dict,
    _merge_qkv_to_in_proj,
    _adapt_gqa_kv_heads,
    adapt_state_dict_to_model,
)



def _post_process_cycle_weights(model: Any, state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """[P228] 循环维度后处理：将 state_dict 中的 W_Q/q_norm 拆分成多组，赋值给 W_Q_cycle_{i}/q_norm_cycle_{i}

    Qwen3 的 W_Q 形状是 [q_dim=2*d_model, d_model]（PyTorch nn.Linear格式，已转置），
    需要按行拆分成 num_cycles 组 [d_model, d_model]。
    q_norm 形状是 [q_norm_dim=2*head_dim]，需要拆分成 num_cycles 组 [head_dim]。

    Args:
        model: 已加载权重的模型
        state_dict: 已反量化的预训练权重字典（键名为模型风格）

    Returns:
        拆分统计 dict
    """
    import re
    import numpy as np
    import torch

    stats = {"processed": 0, "wq_split": 0, "qn_split": 0, "outproj_split": 0, "errors": []}

    # 检测模型是否有循环维度参数
    has_cycle = any("W_Q_cycle_" in n for n, _ in model.named_parameters())
    if not has_cycle:
        return stats

    # 从 state_dict 构建原始权重字典（键名: layers.core_encoder.{i}.fha._inner.W_Q.weight）
    raw_wq = {}  # layer_idx -> np.ndarray [q_dim, d_model]
    raw_qnorm = {}  # layer_idx -> np.ndarray [q_norm_dim]
    raw_outproj = {}  # layer_idx -> np.ndarray [d_model, q_dim]  (PyTorch: out, in)
    for key, val in state_dict.items():
        m = re.match(r"layers\.core_encoder\.(\d+)\.fha\._inner\.W_Q\.weight", key)
        if m:
            layer_idx = int(m.group(1))
            if isinstance(val, torch.Tensor):
                val = val.detach().cpu().numpy()
            raw_wq[layer_idx] = np.array(val)
            continue
        m = re.match(r"layers\.core_encoder\.(\d+)\.fha\._inner\.q_norm\.weight", key)
        if m:
            layer_idx = int(m.group(1))
            if isinstance(val, torch.Tensor):
                val = val.detach().cpu().numpy()
            raw_qnorm[layer_idx] = np.array(val)
            continue
        m = re.match(r"layers\.core_encoder\.(\d+)\.fha\._inner\.out_proj\.weight", key)
        if m:
            layer_idx = int(m.group(1))
            if isinstance(val, torch.Tensor):
                val = val.detach().cpu().numpy()
            raw_outproj[layer_idx] = np.array(val)
            continue

    if not raw_wq:
        stats["errors"].append("未找到 W_Q 权重")
        return stats

    # 遍历模型参数，拆分赋值
    model_params = dict(model.named_parameters())
    for name, param in model_params.items():
        # W_Q_cycle: layers.core_encoder.0.fha._inner.W_Q_cycle_1.weight
        m = re.match(r"layers\.core_encoder\.(\d+)\.fha\._inner\.W_Q_cycle_(\d+)\.weight", name)
        if m:
            layer_idx = int(m.group(1))
            cycle_idx = int(m.group(2))
            if layer_idx in raw_wq:
                wq = raw_wq[layer_idx]  # [q_dim, d_model]
                q_dim = wq.shape[0]
                d_model = wq.shape[1]
                num_cycles = max(1, (q_dim + d_model - 1) // d_model)
                if cycle_idx < num_cycles:
                    start = cycle_idx * d_model
                    end = min(start + d_model, q_dim)
                    chunk = wq[start:end, :]  # [d_model, d_model]
                    if chunk.shape[0] < d_model:
                        pad = np.zeros((d_model - chunk.shape[0], d_model), dtype=chunk.dtype)
                        chunk = np.vstack([chunk, pad])
                    with torch.no_grad():
                        param.copy_(torch.from_numpy(chunk.astype(np.float32)))
                    stats["wq_split"] += 1
                    stats["processed"] += 1
            continue

        # q_norm_cycle: layers.core_encoder.0.fha._inner.q_norm_cycle_1.weight
        # [P228-opt6] 头分组循环：head_dim=128，每个循环共享同一 q_norm 权重（不拆分）
        m = re.match(r"layers\.core_encoder\.(\d+)\.fha\._inner\.q_norm_cycle_(\d+)\.weight", name)
        if m:
            layer_idx = int(m.group(1))
            if layer_idx in raw_qnorm:
                qn = raw_qnorm[layer_idx]  # [head_dim=128]
                target_dim = param.shape[0]
                if qn.shape[0] == target_dim:
                    with torch.no_grad():
                        param.copy_(torch.from_numpy(qn.astype(np.float32)))
                    stats["qn_split"] += 1
                    stats["processed"] += 1
                elif qn.shape[0] > target_dim:
                    # 适配：取前 target_dim
                    with torch.no_grad():
                        param.copy_(torch.from_numpy(qn[:target_dim].astype(np.float32)))
                    stats["qn_split"] += 1
                    stats["processed"] += 1
            continue

        # out_proj_cycle: layers.core_encoder.0.fha._inner.out_proj_cycle_1.weight
        # [P228-opt6] 头分组循环：列拆分 attn_output [1024,2048] → [1024,1024]×2
        m = re.match(r"layers\.core_encoder\.(\d+)\.fha\._inner\.out_proj_cycle_(\d+)\.weight", name)
        if m:
            layer_idx = int(m.group(1))
            cycle_idx = int(m.group(2))
            if layer_idx in raw_outproj:
                op = raw_outproj[layer_idx]  # [out=d_model, in=q_dim]
                out_dim = op.shape[0]
                in_dim = op.shape[1]
                d_model = out_dim
                num_cycles = max(1, (in_dim + d_model - 1) // d_model)
                if cycle_idx < num_cycles:
                    start = cycle_idx * d_model
                    end = min(start + d_model, in_dim)
                    chunk = op[:, start:end]  # [d_model, d_model]
                    if chunk.shape[1] < d_model:
                        pad = np.zeros((d_model, d_model - chunk.shape[1]), dtype=chunk.dtype)
                        chunk = np.hstack([chunk, pad])
                    with torch.no_grad():
                        param.copy_(torch.from_numpy(chunk.astype(np.float32)))
                    stats["outproj_split"] += 1
                    stats["processed"] += 1
            continue

    return stats


def inject_pretrained_weights(model: Any, model_path: str,
                              format_hint: str = "auto",
                              max_tensors: int = 0,
                              enable_adaptation: bool = True) -> Dict[str, Any]:
    """将预训练权重注入 nn.Module

    自动检测格式 → 提取 → 转换 → [架构适配] → load_state_dict(strict=False)

    Args:
        model: nn.Module 实例
        model_path: 模型文件路径
        format_hint: 格式提示 ("auto"|"gguf"|"hf"|"safetensors"|"pytorch")
        max_tensors: 0=全量加载
        enable_adaptation: True=启用架构适配层（维度不匹配时自动降维）

    Returns:
        注入结果报告 dict
    """
    import torch
    from common.L2_0_tools.seeds.model_adapter import SeedModelAdapter

    model_path_str = str(model_path)
    report = {
        "success": False,
        "format": format_hint,
        "model_path": model_path_str,
        "quant_format": None,
        "tensor_count": 0,
        "param_count": 0,
        "mapped_count": 0,
        "loaded_count": 0,
        "adapted_count": 0,
        "skipped_keys": [],
        "error": None,
        "fingerprint": None,  # 2026-08-01: 架构指纹结果
    }

    try:
        if format_hint == "auto":
            try:
                adapter = SeedModelAdapter()
                detected = adapter.detect_format(model_path_str)
                # detect_format 返回 (format_name, metadata_dict)
                if isinstance(detected, tuple):
                    format_hint = detected[0]
                else:
                    format_hint = detected
            except Exception:
                p = Path(model_path_str)
                if p.suffix == ".gguf":
                    format_hint = "gguf"
                elif p.suffix in (".safetensors",):
                    format_hint = "safetensors"
                elif p.is_dir():
                    format_hint = "hf"
                else:
                    format_hint = "pytorch"

        report["format"] = format_hint

        if format_hint == "gguf":
            # 2026-08-01: gguf_to_state_dict 新增第 5 返回值 fingerprint
            _res = gguf_to_state_dict(model_path_str, max_tensors=max_tensors)
            state_dict, config, vocab, quant_fmt, fingerprint = _res
            report["quant_format"] = quant_fmt
            report["vocab_size"] = len(vocab)
            report["fingerprint"] = fingerprint

            # [兜底 §3.3] unknown 或需要用户确认 → 跳过权重注入，仅保留空白模型
            need_confirm = bool(fingerprint.get("user_confirmation_required", False))
            if need_confirm:
                _logger.warning(
                    "[Inject] 指纹需要用户确认(arch=%s confidence=%.2f source=%s)。"
                    "按自组装方案 §3.3 兜底：跳过权重注入，仅自组装空白模型。"
                    "如需强制注入，请把 fingerprint 的 user_confirmation_required 置 False 后重试。",
                    fingerprint.get("arch_family", "?"),
                    fingerprint.get("confidence", 0.0),
                    fingerprint.get("source", ""),
                )
                report["success"] = True  # 空注入也是成功（不崩溃）
                report["skipped_reason"] = "unknown_arch_or_low_confidence"
                report["loaded_count"] = 0
                report["mapped_count"] = 0
                report["adapted_count"] = 0
                report["missing_keys"] = []
                report["unexpected_keys"] = []
                return report
        elif format_hint in ("safetensors", "hf", "huggingface"):
            state_dict, config, vocab = hf_to_state_dict(model_path_str)
            report["vocab_size"] = len(vocab)
        elif format_hint == "pytorch":
            checkpoint = torch.load(model_path_str, map_location="cpu")
            state_dict = checkpoint.get("model_state_dict", checkpoint)
        else:
            raise ValueError(f"不支持的格式: {format_hint}")

        report["tensor_count"] = len(state_dict)
        report["param_count"] = sum(
            t.numel() if hasattr(t, "numel") else int(np.prod(t.shape))
            for t in state_dict.values()
        )
        _logger.info("[Inject][P505] 反量化+统计完成: %d张量 %.1fM参数, 开始 key 集合/适配",
                     len(state_dict), report["param_count"] / 1e6)

        # [P505-装配收敛] 统一强制 torch 类型：GGUF→state_dict 的某些键（如
        # layers.core_encoder.N.fha._inner.W_Q/W_K/W_V.bias）是 numpy.ndarray，
        # 直接 load_state_dict 会报 "expected torch.Tensor but received numpy.ndarray"
        # → report.success=False → 权重未装配 + _use_standard_language=False（SFT 钩子
        # 虽触发但训练空白模型，restart_sft9/10 实测）。此处 load 前统一把所有
        # numpy 键转 torch，覆盖直接加载(line 307)与架构适配(line 321)两条路径，
        # 不依赖 numpy 具体来源（GGUF 反量化残留或适配中间量）。
        _state_np_keys = 0
        for _k, _t in list(state_dict.items()):
            if isinstance(_t, np.ndarray):
                state_dict[_k] = torch.from_numpy(_t.copy())
                _state_np_keys += 1
        if _state_np_keys:
            _logger.info("[Inject][P505] 反量化 numpy→torch 统一转换: %d 个键", _state_np_keys)

        model_keys = set(dict(model.named_parameters()).keys())
        sd_keys = set(state_dict.keys())
        direct_match = model_keys & sd_keys
        _logger.info("[Inject][P505] key 集合完成: 模型参数=%d 注入张量=%d 直配=%d",
                     len(model_keys), len(sd_keys), len(direct_match))

        if direct_match and not enable_adaptation:
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            report["loaded_count"] = len(direct_match)
            report["missing_keys"] = list(missing)[:20]
            report["unexpected_keys"] = list(unexpected)[:20]
            _logger.info("[Inject][P505] 直接加载完成: loaded=%d", len(direct_match))
        else:
            _logger.info("[Inject][P505] 开始架构适配(逐层): %d张量", len(state_dict))
            adapted_sd = adapt_state_dict_to_model(state_dict, model)
            stats = adapted_sd.pop("_adapt_stats", {})
            report["adapted_count"] = stats.get("adapted", 0)
            _logger.info("[Inject][P505] 架构适配完成: adapted=%d", report["adapted_count"])

            clean_sd = {k: v for k, v in adapted_sd.items()
                        if not k.startswith("_")}
            # [P505-装配收敛] adapt_state_dict_to_model 偶发在 adapted_sd 残留 numpy 键
            # （restart_sft9/10/11 load_state_dict 均报 "expected torch.Tensor but received
            # numpy.ndarray"，尽管原始 state_dict 层已统一转 torch）→ load 前再兜底
            # 强制 torch，覆盖 adapt 中间量残留，保证 load_state_dict 成功（权重真正装配，
            # SFT 训练真实权重而非空白模型）。
            _adapt_np_keys = sum(1 for _v in clean_sd.values() if isinstance(_v, np.ndarray))
            if _adapt_np_keys:
                _logger.warning("[Inject][P505] adapted_sd 残留 %d 个 numpy 键, load 前统一转 torch", _adapt_np_keys)
                clean_sd = {_k: (torch.from_numpy(_v.copy()) if isinstance(_v, np.ndarray) else _v)
                            for _k, _v in clean_sd.items()}
            missing, unexpected = model.load_state_dict(clean_sd, strict=False)
            report["loaded_count"] = len(clean_sd) - len(unexpected)
            report["mapped_count"] = stats.get("mapped", 0) + stats.get("direct", 0)
            report["missing_keys"] = list(missing)[:20]
            report["unexpected_keys"] = list(unexpected)[:20]
            report["adapt_stats"] = stats

        report["success"] = report["loaded_count"] > 0

        # [P228] 循环维度后处理：拆分 W_Q/q_norm 到 W_Q_cycle_{i}/q_norm_cycle_{i}
        if format_hint == "gguf":
            try:
                cycle_stats = _post_process_cycle_weights(model, state_dict)
                if cycle_stats.get("processed", 0) > 0:
                    report["cycle_weight_split"] = cycle_stats
                    _logger.info(
                        "[P228] 循环维度权重拆分: W_Q=%d组, q_norm=%d组, out_proj=%d组",
                        cycle_stats.get("wq_split", 0),
                        cycle_stats.get("qn_split", 0),
                        cycle_stats.get("outproj_split", 0),
                    )
            except Exception as _ce:
                _logger.warning("[P228] 循环维度后处理失败(不影响主流程): %s", _ce)

        _logger.info(
            "预训练注入完成: 格式=%s 量化=%s 张量=%d 加载=%d 适配=%d 缺失=%d",
            format_hint, report.get("quant_format", "N/A"),
            report["tensor_count"], report["loaded_count"],
            report.get("adapted_count", 0),
            len(report.get("missing_keys", [])),
        )

    except Exception as e:
        report["error"] = str(e)
        _logger.error("预训练注入失败: %s", e)

    return report


def inject_mmproj_weights(vision_encoder: Any, mmproj_path: str) -> Dict[str, Any]:
    """将 mmproj 视觉权重注入视觉编码器

    支持 Qwen-VL mmproj 格式，包含:
      - v.patch_embd: Patch嵌入
      - v.blk.0~11: 12层ViT
      - v.post_ln: 后层归一化
      - mm.0, mm.2: 多模态投影层

    Args:
        vision_encoder: 视觉编码器（需支持 load_mmproj_weights 方法
        mmproj_path: mmproj.gguf 文件路径

    Returns:
        注入结果报告 dict
    """
    report = {
        "success": False,
        "mmproj_path": str(mmproj_path),
        "loaded_count": 0,
        "total_params": 0,
        "skipped": [],
        "error": None,
    }

    try:
        if hasattr(vision_encoder, 'load_mmproj_weights'):
            stats = vision_encoder.load_mmproj_weights(str(mmproj_path))
            report["loaded_count"] = stats.get("loaded", 0)
            report["total_params"] = stats.get("total", 0)
            report["skipped"] = stats.get("skipped", [])
            report["success"] = report["loaded_count"] > 0
        else:
            _logger.warning("视觉编码器不支持 load_mmproj_weights")
            report["error"] = "vision_encoder does not support mmproj loading"

    except Exception as e:
        report["error"] = str(e)
        _logger.error("mmproj注入失败: %s", e)

    _logger.info(
        "mmproj注入完成: 加载=%d 总张量=%d 成功=%s",
        report["loaded_count"], report["total_params"], report["success"],
    )
    return report


def find_mmproj_path(model_path: str) -> Optional[str]:
    """从语言模型路径查找对应的 mmproj 文件

    命名约定: 同目录下 mmproj-*.gguf / 同名 mmproj 文件
    """
    p = Path(model_path)
    candidates = [
        p.parent / "mmproj-Qwen_Qwen3.5-0.8B-f16.gguf",
        p.parent / "mmproj-qwen2.5-vl-0.5b-f16.gguf",
        p.parent / "mmproj.gguf",
        p.parent / "mmproj-f16.gguf",
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand)

    for f in list(p.parent.glob("mmproj*.gguf")):
        if f:
            return str(f)

    return None


def extract_model_spec(model_path: str,
                       format_hint: str = "auto") -> Dict[str, Any]:
    """从预训练模型文件中提取架构规格

    返回 dict 包含: d_model, n_heads, vocab_size, n_layers, format
    用于模型驱动组装（方案3）。
    """
    import numpy as np

    p = Path(model_path)
    if format_hint == "auto":
        if p.suffix == ".gguf":
            format_hint = "gguf"
        elif p.suffix == ".safetensors":
            format_hint = "safetensors"
        elif p.is_dir():
            format_hint = "hf"
        else:
            format_hint = "pytorch"

    spec = {
        "d_model": 0, "n_heads": 0, "vocab_size": 0,
        "n_layers": 0, "format": format_hint,
        "source": p.name,
    }

    try:
        if format_hint == "gguf":
            # [2026-07-27] max_tensors=0 会全量加载并反量化所有张量，对于大模型极慢。
            # extract_model_spec 只需要 metadata（config），无需加载权重。
            # 使用 max_tensors=1 快速获取 config，同时保留一个张量作为 fallback。
            # [2026-08-01] gguf_to_state_dict 返回 5 项（新增 fingerprint）。
            # [P294] 保留 fingerprint，暴露 arch_family 供 build_language_model_tree 汇总。
            _res = gguf_to_state_dict(model_path, max_tensors=1)
            weights, config, vocab, _fmt, *_fp = _res
            if _fp and isinstance(_fp[0], dict):
                spec["arch_family"] = _fp[0].get("arch_family", "unknown")
                spec["arch_confidence"] = _fp[0].get("confidence", 0.0)
        elif format_hint in ("safetensors", "hf", "huggingface"):
            weights, config, vocab = hf_to_state_dict(model_path)
        else:
            return spec

        if config:
            # [2026-07-27] 统一使用 _resolve_config_int 支持 Qwen2.5/3.0/3.5 及 HF 格式
            spec["d_model"] = _resolve_config_int(
                config,
                [
                    "hidden_size", "d_model", "dim",
                    "qwen35.embedding_length", "qwen3.embedding_length",
                    "qwen2.embedding_length", "qwen.embedding_length",
                    "llama.embedding_length",
                ],
                0,
            )
            spec["n_heads"] = _resolve_config_int(
                config,
                [
                    "num_attention_heads", "n_heads",
                    "qwen35.attention.head_count", "qwen3.attention.head_count",
                    "qwen2.attention.head_count", "qwen.attention.head_count",
                    "llama.attention.head_count",
                ],
                0,
            )
            spec["n_layers"] = _resolve_config_int(
                config,
                [
                    "num_hidden_layers", "n_layers",
                    "qwen35.block_count", "qwen3.block_count",
                    "qwen2.block_count", "qwen.block_count",
                    "llama.block_count",
                ],
                0,
            )
            spec["vocab_size"] = _resolve_config_int(
                config, ["vocab_size", "tokenizer.ggml.tokens"], 0
            )

        # [2026-07-18] GGUF 的 vocab 在独立 dict 中，补充探测
        if spec["vocab_size"] == 0 and vocab:
            spec["vocab_size"] = len(vocab)

        if spec["d_model"] == 0 and weights:
            for k, v in weights.items():
                if "token_embd" in k.lower() or "embed_tokens" in k.lower() or k == "embedding.weight":
                    arr = v.numpy() if hasattr(v, "numpy") else np.asarray(v)
                    if len(arr.shape) == 2:
                        spec["d_model"] = arr.shape[1]
                        spec["vocab_size"] = arr.shape[0]
                    break

        if spec["n_layers"] == 0 and weights:
            import re
            layer_indices = set()
            for k in weights:
                m = re.match(r'^(v?\.)?blk\.(\d+)\.', k)
                if m:
                    layer_indices.add(int(m.group(2)))
            if layer_indices:
                spec["n_layers"] = max(layer_indices) + 1

        if spec["n_heads"] == 0 and spec["d_model"] > 0 and weights:
            for k, v in weights.items():
                lower = k.lower()
                if "attn_qkv" in lower and len(v.shape) == 2:
                    arr = v.numpy() if hasattr(v, "numpy") else np.asarray(v)
                    q_dim = arr.shape[0] // 3
                    head_dim = max(64, spec["d_model"] // 16)
                    spec["n_heads"] = max(1, q_dim // head_dim)
                    break
                elif "attn_q" in lower and len(v.shape) == 2:
                    arr = v.numpy() if hasattr(v, "numpy") else np.asarray(v)
                    q_dim = arr.shape[0]
                    head_dim = max(64, spec["d_model"] // 16)
                    spec["n_heads"] = max(1, q_dim // head_dim)
                    break

        if spec["vocab_size"] == 0:
            spec["vocab_size"] = len(vocab) if vocab else 0

    except Exception as e:
        _logger.debug("提取模型 spec 失败: %s", e)

    return spec


def evaluate_model_compatibility(model_path: str, model: Any,
                                 format_hint: str = "auto") -> Dict[str, Any]:
    """评估模型文件与目标模型的架构匹配度

    返回匹配度评分，用于选择最优种子模型。
    """
    import torch
    result = {
        "path": model_path,
        "format": format_hint,
        "match_score": 0.0,
        "matched_keys": 0,
        "total_model_keys": 0,
        "total_candidate_keys": 0,
        "shape_matched": 0,
        "sample_mismatches": [],
    }

    try:
        model_keys = dict(model.named_parameters())
        result["total_model_keys"] = len(model_keys)

        if format_hint == "auto":
            suffix = Path(model_path).suffix.lower()
            if suffix == ".gguf":
                format_hint = "gguf"
            elif suffix == ".safetensors":
                format_hint = "safetensors"
            elif suffix in (".pt", ".pth", ".bin"):
                format_hint = "pytorch"

        result["format"] = format_hint

        candidate_keys = {}

        if format_hint == "gguf":
            try:
                from common.L2_0_tools.seeds.extractors import extract_gguf
                weights, _, _ = extract_gguf(model_path, max_tensors=50)
                candidate_keys = {k: v.shape for k, v in weights.items()}
            except Exception:
                candidate_keys = {}
        elif format_hint == "safetensors":
            try:
                from safetensors import safe_open
                with safe_open(model_path, framework="pt", device="cpu") as f:
                    for key in f.keys():
                        t = f.get_tensor(key)
                        candidate_keys[key] = tuple(t.shape)
            except Exception:
                candidate_keys = {}
        elif format_hint == "pytorch":
            try:
                sd = torch.load(model_path, map_location="cpu")
                if isinstance(sd, dict) and "model_state_dict" in sd:
                    sd = sd["model_state_dict"]
                candidate_keys = {k: tuple(v.shape) for k, v in sd.items()}
            except Exception:
                candidate_keys = {}

        result["total_candidate_keys"] = len(candidate_keys)
        if not candidate_keys:
            return result

        matched = 0
        shape_matched = 0
        mismatches = []

        for mk, mp in model_keys.items():
            if mk in candidate_keys:
                matched += 1
                if tuple(mp.shape) == candidate_keys[mk]:
                    shape_matched += 1
                elif len(mismatches) < 5:
                    mismatches.append(f"{mk}: model{tuple(mp.shape)} vs cand{candidate_keys[mk]}")

        result["matched_keys"] = matched
        result["shape_matched"] = shape_matched
        result["sample_mismatches"] = mismatches

        if len(model_keys) > 0:
            result["match_score"] = shape_matched / len(model_keys)

    except Exception as e:
        _logger.debug("evaluate_model_compatibility 操作失败: %s", e)

    return result


def calculate_max_models(ram_mb: int = None,
                          avg_model_gb: float = 1.0,
                          reserve_ratio: float = 0.6,
                          max_limit: int = 8) -> int:
    """根据 RAM 大小计算可加载的最大模型数

    算法:
      可用内存 = RAM * (1 - reserve_ratio)
      max_models = 可用内存 / avg_model_gb
      最终取 min(max_models, max_limit)

    Args:
        ram_mb: 可用内存 (MB)，None 时自动检测
        avg_model_gb: 平均每个模型占的显存/内存 (GB)
        reserve_ratio: 预留内存预留比例（系统+训练占用）
        max_limit: 硬性上限（防止 RAM 很大时也不无限加载）

    Returns:
        最大可加载模型数量
    """
    if ram_mb is None:
        try:
            if os.name == "nt":
                # [P515 修复] Windows ctypes 直读（去 psutil）
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                ram_mb = (_st[0] // (1024 * 1024)) if _st else 4096
            else:
                import psutil
                ram_mb = psutil.virtual_memory().total // (1024 * 1024)
        except Exception:
            ram_mb = 4096

    available_gb = (ram_mb / 1024) * (1 - reserve_ratio)
    max_models = int(available_gb / max(avg_model_gb, 0.1))
    return max(1, min(max_models, max_limit))


# ──────────────────────────────────────────────────────────────────
# 语言模型树（Language Model Tree）— 多预训练模型架构叠加合并
# ──────────────────────────────────────────────────────────────────

# 模型方向特征识别（根据模型名/路径推断其优化方向）
_MODEL_DIRECTION_PATTERNS = {
    "code": ["code", "coder", "coding", "starcoder", "deepseek-coder"],
    "chat": ["chat", "instruct", "dialogue", "conversation", "rlhf"],
    "embedding": ["embed", "bge", "e5", "gemma-300m", "embeddinggemma"],
    "reasoning": ["reason", "math", "cot", "qwq"],
    "vision": ["vl", "vision", "visual", "mmproj"],
    "audio": ["audio", "whisper", "tts"],
    # general 兜底(所有基础架构名都算), 但不覆盖更具体的方向(chat/code等)
    "general": ["qwen", "llama", "mistral", "gemma", "baichuan", "qwen2", "qwen3", "qwen35"],
}


def _infer_model_direction(model_name: str) -> List[str]:
    """根据模型名推断其优化方向（可能多方向，具体方向在前）"""
    lower = model_name.lower()
    directions = []
    # 先匹配更具体的方向（chat/code/...），最后是 general（兜底）
    priority_order = ["code", "chat", "embedding", "reasoning", "vision", "audio", "general"]
    for direction in priority_order:
        patterns = _MODEL_DIRECTION_PATTERNS.get(direction, [])
        if any(p in lower for p in patterns):
            directions.append(direction)
    if not directions:
        directions = ["general"]
    # [P1-fix 2026-07-30] 去重(保持顺序), 避免 "qwen"匹配到 general + "qwen2"再次匹配
    _seen = set()
    _dedup = []
    for d in directions:
        if d not in _seen:
            _seen.add(d)
            _dedup.append(d)
    return _dedup



# [P168] 语言模型树组已提取到 pretrained_inject_tree.py，re-export 保持向后兼容
from common.L2_0_tools.seeds.pretrained_inject_tree import (  # noqa: F401
    build_language_model_tree,
    _describe_branch_contribution,
    inject_language_model_tree_weights,
    _fill_breakpoints,
    scan_pretrained_models,
    register_seed_in_registry,
)

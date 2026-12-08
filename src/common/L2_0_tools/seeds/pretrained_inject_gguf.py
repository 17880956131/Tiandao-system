# -*- coding: utf-8 -*-
"""
预训练注入 — GGUF 格式解析子模块（P168 拆分）

从 pretrained_inject.py 提取：
  - detect_gguf_quant_format
  - _resolve_config_int
  - build_qwen_to_whole_brain_mapping / _build_qwen_to_whole_brain_mapping_legacy
  - build_universal_mapping
  - gguf_to_state_dict
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_logger = logging.getLogger("PretrainedInject")


def detect_gguf_quant_format(model_path: str) -> Optional[str]:
    """检测 GGUF 文件的量化格式

    策略：优先从文件名解析（Q3_K_M、Q4_K_M 等），
    回退到读取第一个张量的 tensor_type。
    """
    import re
    name = Path(model_path).stem
    match = re.search(r'(Q[2-8]_[A-Z0-9_]+|[Ff]16|[Ff]32)', name)
    if match:
        return match.group(1).upper()

    try:
        from gguf import GGUFReader
        reader = GGUFReader(model_path)
        tensors = list(reader.tensors)
        if tensors:
            qtype = tensors[0].tensor_type
            qtype_name = str(qtype).split('.')[-1] if '.' in str(qtype) else str(qtype)
            return qtype_name
    except Exception as e:
        _logger.debug("detect_gguf_quant_format 操作失败: %s", e)
    return None


def _resolve_config_int(config: Dict[str, Any], keys: List[str], default: int) -> int:
    """按优先级从配置中解析整数值，支持多版本 GGUF 元数据键。"""
    for k in keys:
        val = config.get(k)
        if val is not None:
            try:
                return int(val)
            except Exception:
                continue
    return default


def build_qwen_to_whole_brain_mapping(gguf_weights: Dict[str, np.ndarray],
                                   model_config: Dict[str, Any]) -> Dict[str, str]:
    """构建 Qwen GGUF 参数名 → SelfAssemblingModel 参数名映射

    [2026-08-01] 向后兼容别名：新代码优先使用 build_universal_mapping()。
    该函数内部等价于：
        fp = identify_architecture(weights_np=gguf_weights, config=model_config)
        return build_universal_mapping(fp)

    保持签名不变（weights_np, model_config），外部不受影响。
    """
    try:
        from common.L2_0_tools.seeds.arch_fingerprint import identify_architecture
        fp = identify_architecture(weights_np=gguf_weights, config=model_config)
        return build_universal_mapping(fp)
    except Exception as _e:
        _logger.debug(
            "[BuildMap] fallback 旧 Qwen 映射路径（universal 不可用：%s）", _e,
        )
    return _build_qwen_to_whole_brain_mapping_legacy(gguf_weights, model_config)


# ---- 内部旧实现（保留，防止 universal 路径异常时彻底断链）----
def _build_qwen_to_whole_brain_mapping_legacy(gguf_weights: Dict[str, np.ndarray],
                                           model_config: Dict[str, Any]) -> Dict[str, str]:
    mapping = {}

    n_layers = _resolve_config_int(
        model_config,
        [
            "qwen35.block_count", "qwen3.block_count", "qwen2.block_count",
            "qwen.block_count", "llama.block_count",
            "num_hidden_layers", "n_layers",
        ],
        24,
    )
    n_heads = _resolve_config_int(
        model_config,
        [
            "qwen35.attention.head_count", "qwen3.attention.head_count",
            "qwen2.attention.head_count", "qwen.attention.head_count",
            "llama.attention.head_count", "num_attention_heads", "n_heads",
        ],
        14,
    )
    n_kv_heads = _resolve_config_int(
        model_config,
        [
            "qwen35.attention.head_count_kv", "qwen3.attention.head_count_kv",
            "qwen2.attention.head_count_kv", "qwen.attention.head_count_kv",
            "llama.attention.head_count_kv", "num_key_value_heads",
        ],
        2,
    )

    for key in gguf_weights:
        if key == "token_embd.weight":
            mapping[key] = "embedding.weight"
        elif key == "output.weight":
            mapping[key] = "lm_head.weight"
        elif key == "output_norm.weight":
            mapping[key] = "transformer.norm.weight"

    for i in range(n_layers):
        prefix = f"blk.{i}."
        target_prefix = f"transformer.layers.{i}."

        layer_map = {
            f"{prefix}attn_norm.weight": f"{target_prefix}input_layernorm.weight",
            f"{prefix}ffn_norm.weight": f"{target_prefix}post_attention_layernorm.weight",
            f"{prefix}attn_q.weight": f"{target_prefix}self_attn.q_proj.weight",
            f"{prefix}attn_k.weight": f"{target_prefix}self_attn.k_proj.weight",
            f"{prefix}attn_v.weight": f"{target_prefix}self_attn.v_proj.weight",
            f"{prefix}attn_output.weight": f"{target_prefix}self_attn.o_proj.weight",
            f"{prefix}ffn_gate.weight": f"{target_prefix}mlp.gate_proj.weight",
            f"{prefix}ffn_up.weight": f"{target_prefix}mlp.up_proj.weight",
            f"{prefix}ffn_down.weight": f"{target_prefix}mlp.down_proj.weight",
        }
        mapping.update(layer_map)

    return mapping


# ---------------------------------------------------------------------------
# 自组装 Phase 1-3：通用架构映射 build_universal_mapping + GGUF 指纹接入
# ---------------------------------------------------------------------------
def build_universal_mapping(fingerprint: Dict[str, Any],
                            target_namespace: str = "self_assembling") -> Dict[str, str]:
    """基于 ArchitectureFingerprint 构建 GGUF 参数名 → 目标模型参数名映射。

    Args:
        fingerprint: 架构指纹（arch_family / num_layers / ...）。
        target_namespace: 目标参数命名空间（[P408] 配置驱动，P363）：
            - "self_assembling"（默认）→ 旧 SelfAssemblingModel 命名
              （layers.embedding / layers.core_encoder.N.fha._inner.*），
              与历史行为逐键一致，零回归。
            - "four_head" → 当前 FourHeadLanguageModel 命名
              （embedding.weight / layers.N.W_Q.weight / output_norm.weight /
              lm_head.weight），与 L4_1_models.transformer.gguf_weight_loader
              的 KEY_MAPPING/LAYER_KEY_MAPPING 逐键对齐。

    覆盖架构族：Qwen / Llama / Mistral / Gemma / Phi / GPT-2 / unknown
      - Qwen/Llama/Mistral/Gemma/Phi: 统一使用 blk.N.* → transformer.layers.N.* 标准命名
      - GPT-2: 识别 transformer.h.N.attn.c_attn 等 GPT-2 权重命名，但 c_attn 本身
        是 fused QKV，不在此处拆；拆分会在 _preprocess_external_state_dict 的
        GPT-2 拆分钩子中完成。build_universal_mapping 只做「参数位置」对齐。
      - unknown: 不做映射（identity），权重注入阶段会按 user_confirmation_required
        跳过仅自组装空白模型，降级策略完全对齐自组装方案 §3.3。

    硬约束（方案 + project_memory.md）：
      - L36: num_layers 最大映射 32 层（原6层限制已于2026-08-31解除，
        以支持全量预训练权重注入；超出32层的极深模型仍需手动确认）
      - L22: W_I / intent_* / cognitive_* 绝对不出现在映射结果里（由空白映射+后续
        adapt_state_dict_to_model 里 _merge_qkv_to_in_proj 的 W_I 不注入双重保证）
    """
    arch = str(fingerprint.get("arch_family", "unknown")).lower()
    n_layers = max(1, int(fingerprint.get("num_layers", 1)))
    # 硬约束 L36：最多 32 层（原6层限制已解除）
    n_layers = min(n_layers, 32)

    mapping: Dict[str, str] = {}

    if arch == "unknown":
        # unknown 架构：不映射（identity），后续 inject_pretrained_weights 会按
        # user_confirmation_required 决定跳过权重注入
        _logger.info(
            "[BuildMap] arch=unknown fingerprint confidence=%.2f source=%s "
            "→ identity map，权重注入阶段按兜底策略处理。",
            fingerprint.get("confidence", 0.0), fingerprint.get("source", ""),
        )
        return mapping

    # ---- [P408] 四头目标命名空间：配置驱动独立分支（默认 self_assembling 零回归）----
    # 与 L4_1_models.transformer.gguf_weight_loader 的 KEY_MAPPING/LAYER_KEY_MAPPING
    # 逐键对齐，使 Phase1.5 装配种子路径可注入当前 FourHeadLanguageModel（layers.N.*），
    # 而非旧 SelfAssemblingModel（layers.core_encoder.N.fha._inner.*）。
    if target_namespace == "four_head":
        mapping.update({
            "token_embd.weight": "embedding.weight",
            "output.weight": "lm_head.weight",       # Qwen 系通常 tied，GGUF 无此键时跳过
            "output_norm.weight": "output_norm.weight",
        })
        for i in range(n_layers):
            src = f"blk.{i}."
            tgt = f"layers.{i}."
            mapping.update({
                f"{src}attn_norm.weight": f"{tgt}norm1.weight",
                f"{src}attn_q.weight": f"{tgt}W_Q.weight",
                f"{src}attn_q.bias": f"{tgt}W_Q.bias",
                f"{src}attn_k.weight": f"{tgt}W_K.weight",
                f"{src}attn_k.bias": f"{tgt}W_K.bias",
                f"{src}attn_v.weight": f"{tgt}W_V.weight",
                f"{src}attn_v.bias": f"{tgt}W_V.bias",
                f"{src}attn_output.weight": f"{tgt}out_proj.weight",
                f"{src}ffn_norm.weight": f"{tgt}norm2.weight",
                f"{src}ffn_gate.weight": f"{tgt}gate_proj.weight",
                f"{src}ffn_up.weight": f"{tgt}up_proj.weight",
                f"{src}ffn_down.weight": f"{tgt}down_proj.weight",
            })
        return mapping

    # ---- GPT-2：transformer.h.N.* 形式的权重命名 ----
    if arch == "gpt2":
        mapping.update({
            "transformer.wte.weight": "layers.embedding.weight",
            "transformer.wpe.weight": None,  # WPE 注入不强制（Tiandao 用 RoPE/ALiBi）
            "lm_head.weight": "layers.lm_head.weight",
            # ln_f 在自组装模型中无独立顶层norm，跳过
        })
        for i in range(n_layers):
            # GPT-2 用 ln_1/attn + ln_2/mlp，且注意 c_attn 是 fused QKV
            # （拆分会在 _preprocess_external_state_dict 钩子完成）
            src_prefix = f"transformer.h.{i}."
            tgt_prefix = f"layers.core_encoder.{i}."
            attn_prefix = f"{tgt_prefix}fha._inner."
            gpt2_map = {
                f"{src_prefix}ln_1.weight": f"{tgt_prefix}norm1.weight",
                f"{src_prefix}ln_2.weight": f"{tgt_prefix}norm2.weight",
                f"{src_prefix}attn.c_attn.weight": f"{attn_prefix}_c_attn.weight",  # hook 会拆
                f"{src_prefix}attn.c_attn.bias":   f"{attn_prefix}_c_attn.bias",
                f"{src_prefix}attn.c_proj.weight": f"{attn_prefix}out_proj.weight",
                # GPT-2 MLP: c_fc(gelu(new)) + c_proj → ff1/ff2
                f"{src_prefix}mlp.c_fc.weight":    f"{tgt_prefix}ff1.weight",
                f"{src_prefix}mlp.c_proj.weight":  f"{tgt_prefix}ff2.weight",
            }
            for k, v in gpt2_map.items():
                if v is None:
                    continue
                mapping[k] = v
        return mapping

    # ---- Qwen / Llama / Mistral / Gemma / Phi：统一 blk.N.* 命名 ----
    # [2026-08-31] 修正目标参数名为 SelfAssemblingModel 实际命名：
    #   顶层: layers.embedding / layers.lm_head
    #   每层: layers.core_encoder.N.fha._inner.W_Q/W_K/W_V/out_proj
    #         layers.core_encoder.N.norm1/norm2
    #         layers.core_encoder.N.ff1/ff2 (FFN: ff1=up_proj, ff2=down_proj)
    # 统一顶层
    mapping.update({
        "token_embd.weight": "layers.embedding.weight",
        "output.weight": "layers.lm_head.weight",
        "output_norm.weight": "layers.output_norm.weight",  # [2026-08-31] 添加 output_norm 映射（RMSNorm）
    })
    # 注意：Gemma 有最终 norm 使用 RMSNorm 特殊后缀，若 GGUF 中存在额外的
    # final_norm/.../ln_f，暂不强制映射，等 semantic mapping 阶段兜底。

    for i in range(n_layers):
        src_prefix = f"blk.{i}."
        tgt_prefix = f"layers.core_encoder.{i}."
        attn_prefix = f"{tgt_prefix}fha._inner."
        layer_map = {
            f"{src_prefix}attn_norm.weight": f"{tgt_prefix}norm1.weight",
            f"{src_prefix}ffn_norm.weight":  f"{tgt_prefix}norm2.weight",
            f"{src_prefix}attn_q.weight":    f"{attn_prefix}W_Q.weight",
            f"{src_prefix}attn_k.weight":    f"{attn_prefix}W_K.weight",
            f"{src_prefix}attn_v.weight":    f"{attn_prefix}W_V.weight",
            f"{src_prefix}attn_output.weight": f"{attn_prefix}out_proj.weight",
            # [P227] Qwen3 QK-Norm: 对Q/K投影后做RMSNorm
            f"{src_prefix}attn_q_norm.weight": f"{attn_prefix}q_norm.weight",
            f"{src_prefix}attn_k_norm.weight": f"{attn_prefix}k_norm.weight",
            # FFN: SwiGLU — gate_proj + up_proj(ff1) + down_proj(ff2)
            # [2026-08-31] 添加 gate_proj 层，完整支持 SwiGLU
            f"{src_prefix}ffn_gate.weight":  f"{tgt_prefix}gate_proj.weight",
            f"{src_prefix}ffn_up.weight":    f"{tgt_prefix}ff1.weight",
            f"{src_prefix}ffn_down.weight":  f"{tgt_prefix}ff2.weight",
            # bias 项（部分模型有）
            f"{src_prefix}attn_q.bias":      f"{attn_prefix}W_Q.bias",
            f"{src_prefix}attn_k.bias":      f"{attn_prefix}W_K.bias",
            f"{src_prefix}attn_v.bias":      f"{attn_prefix}W_V.bias",
            f"{src_prefix}attn_output.bias": f"{attn_prefix}out_proj.bias",
            f"{src_prefix}attn_norm.bias":   f"{tgt_prefix}norm1.bias",
            f"{src_prefix}ffn_norm.bias":    f"{tgt_prefix}norm2.bias",
            f"{src_prefix}ffn_up.bias":      f"{tgt_prefix}ff1.bias",
            f"{src_prefix}ffn_down.bias":    f"{tgt_prefix}ff2.bias",
        }
        mapping.update(layer_map)

    return mapping


def gguf_to_state_dict(model_path: str, max_tensors: int = 0,
                       fingerprint: Optional[Dict[str, Any]] = None,
                       target_namespace: str = "self_assembling"
                       ) -> Tuple[Dict[str, Any],
                                  Dict[str, Any],
                                  Dict[str, int],
                                  str,
                                  Dict[str, Any]]:
    """从 GGUF 提取权重并转换为 PyTorch state_dict

    [2026-08-01] 返回值增加第 5 项：fingerprint dict（含 arch / 需要用户确认等状态）。

    Args:
        model_path:   .gguf 文件路径
        max_tensors:  采样张量数（0=全量）
        fingerprint:  可选，外部提供的 ArchitectureFingerprint；为 None 时内部自动识别。
        target_namespace: [P408] 目标参数命名空间，透传 build_universal_mapping；
            默认 "self_assembling" 与历史一致，"four_head" 输出 FourHeadLanguageModel 键名。

    Returns:
        (state_dict, config, vocab, quant_format, fingerprint)
    """
    import torch

    from common.L2_0_tools.seeds.extractors import extract_gguf
    from common.L2_0_tools.seeds.arch_fingerprint import identify_architecture

    t0 = time.time()
    # [2026-08-20 运行效率 P1] 架构指纹前置预判：先轻量读 GGUF 文件头识别
    # （_probe_gguf 只读 metadata+前 10 个 tensor 名），unknown（need_confirm）
    # → 短路跳过全量 extract_gguf——实测 seed 均为未知架构（confidence≤0.5），
    # 原流程先加载 1.98GB 级全量再判定跳过 = 白加载（bootstrap ~29min 大头）。
    # 仅当预判明确 need_confirm 才短路（这些文件本来就不注入，零行为变更）；
    # 可识别/探测失败 → 保持原流程（extract 后用全量重新识别，零回归）。
    if fingerprint is None:
        try:
            fingerprint = identify_architecture(gguf_path=model_path)
        except Exception as _fe:  # noqa: BLE001 — L8 预判失败走原流程
            _logger.debug("架构前置预判失败(走原流程): %s", _fe)
            fingerprint = None
    if fingerprint is not None and fingerprint.get("user_confirmation_required"):
        _logger.info("架构 unknown(need_confirm) 前置预判跳过全量加载: %s", model_path)
        return {}, {}, {}, detect_gguf_quant_format(model_path) or "unknown", fingerprint

    _logger.info("提取 GGUF 权重: %s", model_path)

    weights_np, config, vocab = extract_gguf(model_path, max_tensors=max_tensors)
    if not weights_np:
        raise RuntimeError(f"GGUF 提取失败: {model_path}")

    quant_format = detect_gguf_quant_format(model_path) or "unknown"
    _logger.info("检测到量化格式: %s", quant_format)

    # ---- 指纹识别（优先级：外部传入 > 自动识别）----
    if fingerprint is None:
        fingerprint = identify_architecture(
            gguf_path=model_path, weights_np=weights_np, config=config,
        )
    _logger.info(
        "架构指纹: arch=%s confidence=%.2f layers=%s dim=%s heads=%s/%s vocab=%s need_confirm=%s",
        fingerprint.get("arch_family", "?"),
        fingerprint.get("confidence", 0.0),
        fingerprint.get("num_layers", "?"),
        fingerprint.get("hidden_dim", "?"),
        fingerprint.get("num_heads", "?"),
        fingerprint.get("num_kv_heads", "?"),
        fingerprint.get("vocab_size", "?"),
        fingerprint.get("user_confirmation_required", False),
    )

    name_map = build_universal_mapping(fingerprint, target_namespace=target_namespace)

    state_dict = {}
    mapped_count = 0
    for gguf_name, arr in weights_np.items():
        tensor = torch.from_numpy(arr.copy())
        tiandao_name = name_map.get(gguf_name, gguf_name)
        if tiandao_name is None:
            # 被显式设置为 None（如 GPT-2 的 WPE）→ 不注入
            continue
        state_dict[tiandao_name] = tensor
        if tiandao_name != gguf_name:
            mapped_count += 1

    total_params = sum(int(np.prod(arr.shape)) for arr in weights_np.values())
    _logger.info(
        "GGUF→state_dict 完成: 张量=%d 映射=%d 参数=%d 量化=%s 用时=%.1fs arch=%s",
        len(state_dict), mapped_count, total_params, quant_format, time.time() - t0,
        fingerprint.get("arch_family", "?"),
    )

    return state_dict, config, vocab, quant_format, fingerprint


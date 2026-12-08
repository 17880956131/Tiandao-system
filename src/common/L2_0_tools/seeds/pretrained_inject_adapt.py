# -*- coding: utf-8 -*-
"""
预训练注入 — state_dict 适配子模块（P168 拆分）

从 pretrained_inject.py 提取：
  - _adapt_weight_to_shape / _build_semantic_key_mapping
  - _preprocess_external_state_dict / _merge_qkv_to_in_proj
  - _adapt_gqa_kv_heads / adapt_state_dict_to_model
"""
from __future__ import annotations

import re
import logging
from typing import Any, Dict, Set

import numpy as np

from common.L2_0_tools.seeds.pretrained_inject_gguf import _resolve_config_int

_logger = logging.getLogger("PretrainedInject")


def _adapt_weight_to_shape(external_tensor: np.ndarray,
                           target_shape: tuple) -> Optional[np.ndarray]:
    """将外部权重张量适配到目标形状

    策略:
      1. 形状完全匹配 → 直接返回
      2. 2D 矩阵且维度可降维 → SVD 截断降维
      3. 1D 向量且长度可截取 → 取前 N 或均匀采样
      4. Embedding 矩阵(行数不同) → 按语义采样或截取
      5. 无法适配 → 返回 None
    """
    ext_shape = tuple(external_tensor.shape)
    if ext_shape == target_shape:
        return external_tensor

    if len(target_shape) == 1:
        target_len = target_shape[0]
        ext_len = ext_shape[0]
        if ext_len == target_len:
            return external_tensor
        if ext_len > target_len:
            if len(ext_shape) == 1:
                return external_tensor[:target_len]
            return external_tensor[:target_len]
        result = np.zeros(target_shape, dtype=external_tensor.dtype)
        result[:ext_len] = external_tensor
        return result

    if len(target_shape) == 2 and len(ext_shape) == 2:
        ext_rows, ext_cols = ext_shape
        tgt_rows, tgt_cols = target_shape

        if ext_rows == tgt_rows and ext_cols == tgt_cols:
            return external_tensor

        result = external_tensor

        if ext_cols != tgt_cols:
            if ext_cols > tgt_cols:
                # 使用 float64 计算 SVD 避免溢出
                result_f64 = result.astype(np.float64)
                U, S, Vt = np.linalg.svd(result_f64, full_matrices=False)
                k = min(tgt_cols, U.shape[1], Vt.shape[0])
                result = (U[:, :k] * S[:k]) @ Vt[:k, :tgt_cols]
                result = result.astype(external_tensor.dtype)
            else:
                pad = np.zeros((result.shape[0], tgt_cols - ext_cols),
                               dtype=result.dtype)
                result = np.hstack([result, pad])

        if result.shape[0] != tgt_rows:
            if result.shape[0] > tgt_rows:
                step = result.shape[0] / tgt_rows
                indices = [int(i * step) for i in range(tgt_rows)]
                result = result[indices]
            else:
                if tgt_rows % result.shape[0] == 0:
                    result = np.repeat(result, tgt_rows // result.shape[0], axis=0)
                else:
                    result = np.repeat(result, (tgt_rows // result.shape[0]) + 1, axis=0)[:tgt_rows]

        if result.shape == target_shape:
            return result.astype(external_tensor.dtype)

    if len(target_shape) == 1 and len(ext_shape) == 2 and ext_shape[1] == target_shape[0]:
        return external_tensor.mean(axis=0)

    return None


def _build_semantic_key_mapping(external_keys: set,
                                 model_keys: set) -> Dict[str, str]:
    """构建语义化的参数名映射（外部 → 内部）

    基于 attention/ffn/norm/embedding 等语义模式匹配，
    而非硬编码特定模型名称。
    """
    mapping = {}

    ext_by_semantic: Dict[str, List[str]] = {}
    for k in external_keys:
        lower = k.lower()
        if "token_embd" in lower or "embed_tokens" in lower or k == "embedding.weight":
            ext_by_semantic.setdefault("embedding", []).append(k)
        elif "output_norm" in lower or "model.norm" in lower or k == "transformer.norm.weight":
            ext_by_semantic.setdefault("final_norm", []).append(k)
        elif "output.weight" in lower or "lm_head" in lower:
            ext_by_semantic.setdefault("lm_head", []).append(k)
        elif "attn_q." in lower or "attn.q_proj." in lower or ".q_proj." in lower:
            if "attn_qkv" not in lower:
                ext_by_semantic.setdefault("attn_q", []).append(k)
        elif "attn_k." in lower or "attn.k_proj." in lower or ".k_proj." in lower:
            ext_by_semantic.setdefault("attn_k", []).append(k)
        elif "attn_v." in lower or "attn.v_proj." in lower or ".v_proj." in lower:
            ext_by_semantic.setdefault("attn_v", []).append(k)
        elif "attn_output" in lower or "attn_out" in lower or "attn.o_proj" in lower or ".o_proj." in lower:
            ext_by_semantic.setdefault("attn_o", []).append(k)
        elif "attn_qkv" in lower or "attn.in_proj" in lower:
            ext_by_semantic.setdefault("attn_qkv", []).append(k)
        elif "attn_gate" in lower:
            ext_by_semantic.setdefault("attn_o", []).append(k)
        elif "attn_q_norm" in lower:
            ext_by_semantic.setdefault("q_norm", []).append(k)
        elif "attn_k_norm" in lower:
            ext_by_semantic.setdefault("k_norm", []).append(k)
        elif "attn_norm" in lower or "input_layernorm" in lower or "ln1." in lower or "ln1.weight" in lower or k == "ln1.weight":
            ext_by_semantic.setdefault("attn_norm", []).append(k)
        elif "ffn_norm" in lower or "post_attention_norm" in lower or "post_attention_layernorm" in lower or "ln2." in lower or k == "ln2.weight":
            ext_by_semantic.setdefault("ffn_norm", []).append(k)
        elif "ffn_gate" in lower or "mlp.gate_proj" in lower:
            ext_by_semantic.setdefault("ffn_gate", []).append(k)
        elif "ffn_up" in lower or "mlp.up_proj" in lower:
            ext_by_semantic.setdefault("ffn_up", []).append(k)
        elif "ffn_down" in lower or "mlp.down_proj" in lower:
            ext_by_semantic.setdefault("ffn_down", []).append(k)

    mod_by_semantic: Dict[str, List[str]] = {}
    for k in model_keys:
        lower = k.lower()
        if k == "layers.embedding.weight" or k.endswith("embedding.weight"):
            mod_by_semantic.setdefault("embedding", []).append(k)
        elif "w_q." in lower or ".q_proj." in lower:
            mod_by_semantic.setdefault("attn_q", []).append(k)
        elif "w_k." in lower or ".k_proj." in lower:
            mod_by_semantic.setdefault("attn_k", []).append(k)
        elif "w_v." in lower or ".v_proj." in lower:
            mod_by_semantic.setdefault("attn_v", []).append(k)
        elif "out_proj." in lower or "w_o." in lower or ".o_proj." in lower:
            mod_by_semantic.setdefault("attn_o", []).append(k)
        elif "q_norm" in lower:
            mod_by_semantic.setdefault("q_norm", []).append(k)
        elif "k_norm" in lower:
            mod_by_semantic.setdefault("k_norm", []).append(k)
        elif "in_proj_weight" in lower:
            mod_by_semantic.setdefault("attn_qkv", []).append(k)
        elif "norm1" in lower or "input_layernorm" in lower or "attn_norm" in lower:
            mod_by_semantic.setdefault("attn_norm", []).append(k)
        elif "norm2" in lower or "post_attention" in lower or "ffn_norm" in lower:
            mod_by_semantic.setdefault("ffn_norm", []).append(k)
        elif "ff1." in lower or "gate_proj" in lower or "ffn_gate" in lower:
            mod_by_semantic.setdefault("ffn_gate", []).append(k)
        elif "ff2." in lower and "down" not in lower:
            mod_by_semantic.setdefault("ffn_up", []).append(k)
        elif "lm_head" in lower:
            mod_by_semantic.setdefault("lm_head", []).append(k)
        elif "norm" in lower and "layer" not in lower:
            mod_by_semantic.setdefault("final_norm", []).append(k)

    for semantic, ext_list in ext_by_semantic.items():
        mod_list = mod_by_semantic.get(semantic, [])
        if not mod_list:
            continue

        ext_weights = sorted([k for k in ext_list if k.endswith(".weight")])
        ext_biases = sorted([k for k in ext_list if k.endswith(".bias")])
        mod_weights = sorted([k for k in mod_list if k.endswith(".weight")])
        mod_biases = sorted([k for k in mod_list if k.endswith(".bias")])

        n_w = min(len(ext_weights), len(mod_weights))
        for i in range(n_w):
            mapping[ext_weights[i]] = mod_weights[i]

        n_b = min(len(ext_biases), len(mod_biases))
        for i in range(n_b):
            mapping[ext_biases[i]] = mod_biases[i]

    return mapping


def _preprocess_external_state_dict(state_dict: Dict[str, Any],
                                    target_n_layers: int = 0) -> Dict[str, Any]:
    """预处理外部 state_dict：拆分 QKV 合并矩阵 + 多层比例映射 + GPT-2 c_attn 拆分钩子

    [2026-08-01] 在旧逻辑之前新增 GPT-2 fused QKV 钩子：
      1) 若 state_dict 中存在 transformer.layers.N.self_attn._c_attn.weight（已通过
         build_universal_mapping(GPT-2) 映射过来），调用 split_gpt2_merged_qkv()
         拆为 Q/K/V → 再映射到 self_attn.q_proj/k_proj/v_proj.weight；
      2) bias 同理；
      3) 识别结果会被 downstream _merge_qkv_to_in_proj → q→W_Q, k→W_K, v→W_V
         最终注入（W_I 仍不注入，符合硬约束 L22）。
    """
    import numpy as np
    import re

    result = {}
    qkv_keys = [k for k in state_dict if "attn_qkv" in k.lower()]

    for k, v in state_dict.items():
        if hasattr(v, "numpy"):
            v_np = v.numpy()
        else:
            v_np = np.asarray(v)
        result[k] = v_np

    # ---- [Phase 1-2/1-3 钩子 1] GPT-2 fused c_attn 拆分 -------------------
    try:
        from common.L2_0_tools.seeds.qkv_splitter import (
            split_gpt2_merged_qkv,
            split_gpt2_merged_bias,
        )
    except Exception:  # pragma: no cover - 兜底
        split_gpt2_merged_qkv = None
        split_gpt2_merged_bias = None

    # 找隐藏 dim：从 embedding.shape[1] 或 c_attn.shape[1]
    hidden_dim = 0
    for probe in ("embedding.weight", "transformer.wte.weight"):
        if probe in result and result[probe].ndim == 2:
            hidden_dim = int(result[probe].shape[1])
            break
    if hidden_dim <= 0:
        for k, arr in result.items():
            if k.endswith("_c_attn.weight") and arr.ndim == 2:
                if arr.shape[0] % 3 == 0:
                    hidden_dim = arr.shape[1]
                    break

    if split_gpt2_merged_qkv is not None and hidden_dim > 0:
        c_attn_w_keys = [k for k in result if k.endswith("_c_attn.weight")]
        for cw in c_attn_w_keys:
            base = cw[: -len("_c_attn.weight")]  # ...layers.N.self_attn
            try:
                qkv = split_gpt2_merged_qkv(result.pop(cw), hidden_dim=hidden_dim)
                result[f"{base}.q_proj.weight"] = qkv["Q"]
                result[f"{base}.k_proj.weight"] = qkv["K"]
                result[f"{base}.v_proj.weight"] = qkv["V"]
                # bias
                cb_key = base + "._c_attn.bias"
                if cb_key in result and split_gpt2_merged_bias is not None:
                    b = split_gpt2_merged_bias(result.pop(cb_key), hidden_dim=hidden_dim)
                    result[f"{base}.q_proj.bias"] = b["Q"]
                    result[f"{base}.k_proj.bias"] = b["K"]
                    result[f"{base}.v_proj.bias"] = b["V"]
                _logger.info("[Preprocess] GPT-2 c_attn 拆分: %s (hidden_dim=%d)", base, hidden_dim)
            except Exception as _e:
                _logger.warning("[Preprocess] GPT-2 c_attn 拆分失败 %s: %s", base, _e)
                # 失败回退：保留原张量，让 semantic mapping 阶段再尝试
                if cw not in result:
                    result[cw] = state_dict.get(cw)
        # [Phase 1-3 钩子 1b] 非层形式的 GPT-2 命名：transformer.h.N.attn.c_attn（build_universal_mapping
        # 之前就存在）→ 按原规则也做一次拆分
        gpt2_attn_w = [k for k in result if ".attn.c_attn.weight" in k]
        for cw in gpt2_attn_w:
            base = cw[: -len("c_attn.weight")]  # ...transformer.h.N.attn.
            try:
                qkv = split_gpt2_merged_qkv(result.pop(cw), hidden_dim=hidden_dim)
                result[f"{base}q_proj.weight"] = qkv["Q"]
                result[f"{base}k_proj.weight"] = qkv["K"]
                result[f"{base}v_proj.weight"] = qkv["V"]
                cb_key = f"{base}c_attn.bias"
                if cb_key in result and split_gpt2_merged_bias is not None:
                    b = split_gpt2_merged_bias(result.pop(cb_key), hidden_dim=hidden_dim)
                    result[f"{base}q_proj.bias"] = b["Q"]
                    result[f"{base}k_proj.bias"] = b["K"]
                    result[f"{base}v_proj.bias"] = b["V"]
            except Exception as _e:
                _logger.warning("[Preprocess] GPT-2 (raw) c_attn 拆分失败 %s: %s", base, _e)

    for qkv_key in qkv_keys:
        qkv_tensor = result.pop(qkv_key)
        if len(qkv_tensor.shape) != 2:
            continue

        rows, cols = qkv_tensor.shape
        split_size = rows // 3

        q_part = qkv_tensor[:split_size, :]
        k_part = qkv_tensor[split_size:2*split_size, :]
        v_part = qkv_tensor[2*split_size:, :]

        base_key = qkv_key.replace("attn_qkv", "attn_q")
        result[base_key] = q_part
        result[base_key.replace("attn_q", "attn_k")] = k_part
        result[base_key.replace("attn_q", "attn_v")] = v_part

    # ── 检测源模型最大层号 ──
    # 兼容3种层前缀: blk.N / v.blk.N (旧GGUF)  以及 transformer.layers.N (新版llama.cpp)
    src_layer_indices = set()
    LAYER_RE = re.compile(r'^(v?\.)?blk\.(\d+)\.|^transformer\.layers\.(\d+)\.')
    for k in result:
        m = LAYER_RE.match(k)
        if m:
            src_layer_indices.add(int(m.group(2) if m.group(2) is not None else m.group(3)))
    if not src_layer_indices:
        return result
    src_max = max(src_layer_indices)  # 例如 24

    # ── target_n_layers=0: 不映射, 保留原始层前缀 ──
    if target_n_layers <= 0:
        return result

    target_max = target_n_layers - 1  # 例如 5 (6层)

    # ── 映射容器: {dst_key: [src_tensors...]} → 多源融合取平均 ──
    dst_buckets: Dict[str, list] = {}
    non_layer: Dict[str, Any] = {}

    def _remap_layer(match: "re.Match") -> str:
        """把任意前缀里的层号替换成比例映射后的dst_idx,统一输出为 blk.{dst_idx}. 前缀"""
        return f"blk.{dst_idx}."

    for k, v in result.items():
        m = LAYER_RE.match(k)
        if not m:
            non_layer[k] = v
            continue
        src_idx = int(m.group(2) if m.group(2) is not None else m.group(3))
        # 比例映射: 源层号 → 目标层号 (最近邻舍入)
        ratio = src_idx / src_max if src_max > 0 else 0.0
        dst_idx = int(round(ratio * target_max))
        dst_idx = max(0, min(dst_idx, target_max))
        # 替换层号: 统一归一化到 blk.{dst_idx}. 前缀, 方便 _merge_qkv 匹配
        dst_key = LAYER_RE.sub(_remap_layer, k, count=1)
        dst_buckets.setdefault(dst_key, []).append(v)

    # ── 多源映射融合(取算术平均) + 非层key直接加入 ──
    final = dict(non_layer)
    fused_from_multilayer = 0
    for dst_key, bucket in dst_buckets.items():
        if len(bucket) == 1:
            final[dst_key] = bucket[0]
        else:
            # 多个源层映射到同一目标层 → 堆叠求平均, 防止单次拉伸噪声
            stacked = np.stack([np.asarray(b, dtype=np.float32) for b in bucket], axis=0)
            final[dst_key] = stacked.mean(axis=0).astype(bucket[0].dtype)
            fused_from_multilayer += 1

    _logger.info(
        "[多层比例映射] 源层数=%d → 目标层数=%d, 保留参数=%d, 多源融合参数=%d",
        src_max + 1, target_n_layers, len(dst_buckets), fused_from_multilayer,
    )

    return final


def _merge_qkv_to_in_proj(state_dict: Dict[str, Any],
                           model: Any) -> Dict[str, Any]:
    """[P1-fix 2026-07-30] L3张量层统一分散注入: q_proj→W_Q, k_proj→W_K, v_proj→W_V

    用户核心设计: 4头transformer = Q+K+V+I(意图),I头对接认知意识矩阵。
    外部语言模型(Qwen等)只有QKV,没有I,所以:
    - q_proj → W_Q (可注入)
    - k_proj → W_K (可注入)
    - v_proj → W_V (可注入)
    - W_I → 不注入 (保留给认知意识矩阵)
    - intent_weight/intent_bias_mlp/intent_weight_net → 不注入 (认知意识专属)

    [2026-07-30 统一原则] 参考 INJECTION_UNIFICATION_CASE.md:
    - L3张量层强制采用分散注入作为唯一标准
    - 删除原策略2(合并注入in_proj_weight分支)——降级路径逼出来的临时补丁
    - 循环导入已修复(2026-07-29),4头transformer可正常加载,不再需要降级兼容
    - 分散注入无损、可扩展I头、对接认知意识矩阵、与L2迭代叠加兼容
    """
    import numpy as np
    import re

    model_params = dict(model.named_parameters()) if hasattr(model, 'named_parameters') else {}

    # ── 唯一策略: 4头transformer分散注入 (W_Q/W_K/W_V/W_I 独立投影) ──
    # 用户核心设计: 4头 = Q+K+V+I(意图), I头对接认知意识矩阵
    # 外部模型只有QKV, 映射到 W_Q/W_K/W_V, W_I 不注入
    target_wqkv_layers = {}
    for k in model_params:
        if k.endswith('W_Q.weight') or k.endswith('W_K.weight') or k.endswith('W_V.weight'):
            # 提取层前缀: layers.core_encoder.0.fha
            parts = k.split('.')
            idx = parts.index('W_Q') if 'W_Q' in parts else (parts.index('W_K') if 'W_K' in parts else parts.index('W_V'))
            prefix = '.'.join(parts[:idx])  # layers.core_encoder.0.fha
            if prefix not in target_wqkv_layers:
                target_wqkv_layers[prefix] = {}

    if target_wqkv_layers:
        result = dict(state_dict)
        _mapped_count = 0

        for prefix in target_wqkv_layers:
            # 提取层号
            layer_match = re.search(r'(\d+)', prefix)
            layer_idx = layer_match.group(1) if layer_match else '0'

            # 查找源 q/k/v 权重
            q_keys = [k for k in result if 'q_proj' in k.lower() or k.endswith('attn_q.weight')]
            k_keys = [k for k in result if 'k_proj' in k.lower() or k.endswith('attn_k.weight')]
            v_keys = [k for k in result if 'v_proj' in k.lower() or k.endswith('attn_v.weight')]

            def _filter_by_layer(keys, idx):
                matched = [k for k in keys if idx in k]
                return matched[0] if matched else (keys[0] if keys else None)

            q_key = _filter_by_layer(q_keys, layer_idx)
            k_key = _filter_by_layer(k_keys, layer_idx)
            v_key = _filter_by_layer(v_keys, layer_idx)

            if not (q_key and k_key and v_key):
                continue

            # 映射 q→W_Q, k→W_K, v→W_V (不合并,保持独立)
            for src_key, tgt_name in [(q_key, 'W_Q'), (k_key, 'W_K'), (v_key, 'W_V')]:
                tgt_weight_key = f"{prefix}.{tgt_name}.weight"
                tgt_bias_key = f"{prefix}.{tgt_name}.bias"

                if tgt_weight_key not in model_params:
                    continue

                src_w = result[src_key]
                src_np = src_w.numpy() if hasattr(src_w, 'numpy') else np.asarray(src_w)
                if src_np.ndim != 2:
                    continue

                tgt_shape = tuple(model_params[tgt_weight_key].shape)
                # 维度适配
                if src_np.shape != tgt_shape:
                    # [2026-08-31] 优先尝试 GQA → MHA KV头重复适配（W_K/W_V升维）
                    adapted = _adapt_gqa_kv_heads(src_np, tgt_shape)
                    if adapted is None:
                        adapted = _adapt_weight_to_shape(src_np, tgt_shape)
                    if adapted is not None:
                        src_np = adapted

                import torch as _torch
                result[tgt_weight_key] = _torch.from_numpy(src_np.copy())
                _mapped_count += 1

                # bias
                src_bias_key = src_key.replace('.weight', '.bias')
                if src_bias_key in result and tgt_bias_key in model_params:
                    src_b = result[src_bias_key]
                    src_b_np = src_b.numpy() if hasattr(src_b, 'numpy') else np.asarray(src_b)
                    if src_b_np.ndim == 1:
                        tgt_b_shape = tuple(model_params[tgt_bias_key].shape)
                        if src_b_np.shape[0] != tgt_b_shape[0]:
                            if src_b_np.shape[0] > tgt_b_shape[0]:
                                src_b_np = src_b_np[:tgt_b_shape[0]]
                            else:
                                padded = np.zeros(tgt_b_shape, dtype=src_b_np.dtype)
                                padded[:src_b_np.shape[0]] = src_b_np
                                src_b_np = padded
                        result[tgt_bias_key] = _torch.from_numpy(src_b_np.copy())

                _logger.info(
                    "[4头映射] %s.%s: %s → %s (shape=%s)",
                    prefix, tgt_name, src_key, tgt_weight_key, src_np.shape,
                )

            # o_proj → out_proj
            o_keys = [k for k in result if 'o_proj' in k.lower() or k.endswith('attn_o.weight')]
            o_key = _filter_by_layer(o_keys, layer_idx)
            if o_key:
                tgt_out_key = f"{prefix}.out_proj.weight"
                if tgt_out_key in model_params:
                    src_w = result[o_key]
                    src_np = src_w.numpy() if hasattr(src_w, 'numpy') else np.asarray(src_w)
                    tgt_shape = tuple(model_params[tgt_out_key].shape)
                    if src_np.shape != tgt_shape:
                        # [2026-08-31] 优先尝试 GQA 适配（o_proj通常形状匹配，此处为一致性）
                        adapted = _adapt_gqa_kv_heads(src_np, tgt_shape)
                        if adapted is None:
                            adapted = _adapt_weight_to_shape(src_np, tgt_shape)
                        if adapted is not None:
                            src_np = adapted
                    import torch as _torch
                    result[tgt_out_key] = _torch.from_numpy(src_np.copy())
                    _mapped_count += 1

        _logger.info("[4头映射] 总映射参数数: %d (W_I/intent_* 不注入,保留给认知意识矩阵)", _mapped_count)
        return result

    # [2026-07-30 统一原则] 原策略2(合并注入in_proj_weight)已废弃
    # 原因: 4头transformer循环导入已修复,不再降级到nn.MultiheadAttention
    # 合并注入会破坏L2迭代叠加的参数名一致性,且SVD降维有参数损失
    # 详见 docs/archive/tasks_completed/INJECTION_UNIFICATION_CASE.md
    # 若目标模型仍含 in_proj_weight,说明降级路径未彻底清除,应报错而非静默合并
    if any('in_proj_weight' in k for k in model_params):
        # [P494 三十一轮] 降为 debug：in_proj_weight 仅提示目标含 nn.MultiheadAttention。
        # MHA 用于标准跨注意力场景（如 self_model cross_attention）是合理的，
        # 不一定是语言区降级路径（语言区已用 ModularAttention/FourHeadAttention）。
        # 保留 debug 供诊断，避免每次装配刷 warning 噪音。
        _logger.debug(
            "[L3统一] 目标含 in_proj_weight（MHA 标准跨注意力场景，非降级故障）；"
            "语言区主注意力应加载 ModularAttention(W_Q/W_K/W_V/W_I)。"
        )
    return state_dict


def _adapt_gqa_kv_heads(ext_tensor: np.ndarray,
                         target_shape: tuple) -> Optional[np.ndarray]:
    """GQA → MHA 适配：将少 KV 头的权重重复扩展到多 Q 头维度

    Qwen2.5 等模型使用 GQA（Grouped Query Attention）：
      - num_heads=14 (Q), num_kv_heads=2 (KV), head_dim=64
      - W_Q 形状: (14*64, d_model) = (896, d_model)
      - W_K/W_V 形状: (2*64, d_model) = (128, d_model)

    自组装模型使用 MHA，期望 W_K/W_V 形状: (896, d_model)
    适配方法：将 KV 头重复 (num_heads / num_kv_heads) 次，每个 KV 头被多个 Q 头共享。

    Args:
        ext_tensor: 外部权重张量 (num_kv_heads * head_dim, d_model)
        target_shape: 目标形状 (num_heads * head_dim, d_model)

    Returns:
        扩展后的张量，或 None（不适用时）
    """
    if ext_tensor.ndim != 2 or len(target_shape) != 2:
        return None
    ext_rows, ext_cols = ext_tensor.shape
    tgt_rows, tgt_cols = target_shape
    # 只处理行数不匹配、列数匹配的情况（KV头重复）
    if ext_cols != tgt_cols or ext_rows >= tgt_rows:
        return None
    if tgt_rows % ext_rows != 0:
        return None
    repeat = tgt_rows // ext_rows
    # 重复 KV 头：每个 KV 头被 repeat 个 Q 头共享
    expanded = np.repeat(ext_tensor, repeat, axis=0)
    return expanded


def adapt_state_dict_to_model(state_dict: Dict[str, Any],
                               model: Any) -> Dict[str, Any]:
    """架构适配层：将外部 state_dict 适配到目标模型的架构

    执行:
      1. [P1-fix 2026-07-30] 预处理: 拆分QKV + 多层比例映射(25层→6层)
         原多层→单层只取blk.0(丢失76%深层权重),现按比例缩放+多源融合取平均
      2. [P1-fix 2026-07-30] L3统一分散注入: q_proj→W_Q, k_proj→W_K, v_proj→W_V
         (原合并注入in_proj_weight分支已废弃,详见 INJECTION_UNIFICATION_CASE.md)
      3. 语义化参数名映射（基于 attention/ffn/norm 等模式）
      4. 维度适配（SVD 降维/截取/填充）
      5. 输出适配后的 state_dict

    这是 hybrid 模式的核心：让不同架构的预训练模型权重
    能降维注入到当前模型中。
    """
    import torch

    # ── [P1-fix 2026-07-30] 自动检测目标模型层数,传给_preprocess启用多层比例映射 ──
    target_n_layers = 0
    try:
        if hasattr(model, 'layers') and 'core_encoder' in model.layers:
            _ce = model.layers['core_encoder']
            if hasattr(_ce, '__len__'):
                target_n_layers = len(_ce)
            else:
                # 非ModuleList情况: 遍历命名参数, 收集 layers.core_encoder.N 中的 N
                import re as _re
                _seen = set()
                for _pk in dict(model.named_parameters()):
                    _mm = _re.search(r'layers\.core_encoder\.(\d+)\.', _pk)
                    if _mm:
                        _seen.add(int(_mm.group(1)))
                if _seen:
                    target_n_layers = max(_seen) + 1
    except Exception as e:
        _logger.debug("adapt_state_dict_to_model 操作失败: %s", e)
    _logger.info("[P505] 架构适配: 预处理开始(多层比例映射, 源张量=%d, 目标层=%d)",
                 len(state_dict), target_n_layers)
    state_dict = _preprocess_external_state_dict(state_dict, target_n_layers=target_n_layers)
    _logger.info("[P505] 架构适配: 预处理完成(张量=%d), 开始 QKV 合并", len(state_dict))

    # [P1-fix 2026-07-30] L3统一分散注入
    # 目标模型4头transformer使用 W_Q/W_K/W_V/W_I 四个独立投影,
    # 源模型(Qwen)使用分开的 q_proj/k_proj/v_proj,1对1分散映射,无损。
    # W_I不注入,保留给认知意识矩阵。
    state_dict = _merge_qkv_to_in_proj(state_dict, model)
    _logger.info("[P505] 架构适配: QKV合并完成(张量=%d), 开始逐key适配", len(state_dict))

    model_params = dict(model.named_parameters())
    model_keys = set(model_params.keys())
    sd_keys = set(state_dict.keys())

    direct_match = model_keys & sd_keys
    name_map = _build_semantic_key_mapping(sd_keys - direct_match, model_keys - direct_match)
    mod_to_ext = {v: k for k, v in name_map.items()}

    adapted_sd: Dict[str, Any] = {}
    stats = {"direct": 0, "mapped": 0, "adapted": 0, "skipped": 0, "failed": 0}

    _loop_i = 0
    _total_keys = len(model_keys)
    for key in model_keys:
        _loop_i += 1
        if _loop_i % 50 == 0 or _loop_i == _total_keys:
            _logger.info("[P505] 架构适配: 逐key进度 %d/%d (direct=%d)", _loop_i, _total_keys, stats["direct"])
        if key in direct_match:
            ext_tensor = state_dict[key]
            target_shape = tuple(model_params[key].shape)
            if tuple(ext_tensor.shape) == target_shape:
                # [P505-装配收敛] 直配且形状一致：尽量直接复用 torch 张量，跳过 numpy 转换+copy
                # （1.777B 大权重 numpy 双份内存慢）。**但必须保证 torch 类型**——GGUF→state_dict
                # 的某些键（如 layers.core_encoder.N.fha._inner.W_Q/W_K/W_V.bias）是 numpy.ndarray，
                # 若直配直接放入 numpy → load_state_dict 报 "expected torch.Tensor but received
                # numpy.ndarray" → result.success=False → 不写缓存 + _use_standard_language=False
                # + SFT 跳过（restart_sft9 实测）。非 torch 时转 torch（from_numpy），保证注入成功。
                if isinstance(ext_tensor, torch.Tensor):
                    adapted_sd[key] = ext_tensor
                elif hasattr(ext_tensor, "numpy"):
                    adapted_sd[key] = torch.from_numpy(ext_tensor.copy())
                else:
                    adapted_sd[key] = ext_tensor
                stats["direct"] += 1
            else:
                # 形状不一致：转 numpy 后走 GQA/MHA KV 头重复适配
                ext_tensor_np = ext_tensor.numpy() if hasattr(ext_tensor, "numpy") else ext_tensor
                adapted = _adapt_gqa_kv_heads(ext_tensor_np, target_shape)
                if adapted is None:
                    adapted = _adapt_weight_to_shape(ext_tensor_np, target_shape)
                if adapted is not None:
                    adapted_sd[key] = torch.from_numpy(adapted.copy())
                    stats["adapted"] += 1
                else:
                    stats["failed"] += 1
            continue

        ext_key = mod_to_ext.get(key)
        if ext_key is None:
            stats["skipped"] += 1
            continue

        ext_tensor = state_dict[ext_key]
        if hasattr(ext_tensor, "numpy"):
            ext_tensor = ext_tensor.numpy()
        target_shape = tuple(model_params[key].shape)

        if tuple(ext_tensor.shape) == target_shape:
            adapted_sd[key] = torch.from_numpy(ext_tensor.copy())
            stats["mapped"] += 1
        else:
            # [2026-08-31] 优先尝试 GQA → MHA KV头重复适配
            adapted = _adapt_gqa_kv_heads(ext_tensor, target_shape)
            if adapted is None:
                adapted = _adapt_weight_to_shape(ext_tensor, target_shape)
            if adapted is not None:
                adapted_sd[key] = torch.from_numpy(adapted.copy())
                stats["adapted"] += 1
                _logger.info(
                    "维度适配: %s(%s) → %s(%s)",
                    ext_key, ext_tensor.shape, key, target_shape,
                )
            else:
                stats["failed"] += 1
                _logger.debug(
                    "无法适配: %s(%s) → %s(%s)",
                    ext_key, ext_tensor.shape, key, target_shape,
                )

    # [2026-08-31] tie_word_embeddings 后处理：
    # Qwen2.5 等模型使用 tie_word_embeddings=True，GGUF 中没有独立的 output.weight，
    # lm_head 权重与 embedding 权重共享。如果 adapted_sd 中没有 lm_head 但有 embedding，
    # 则将 embedding 权重复制到 lm_head。
    lm_head_key = "layers.lm_head.weight"
    emb_keys = ["layers.embedding.weight", "token_embd.weight", "transformer.wte.weight"]
    if lm_head_key not in adapted_sd:
        for emb_key in emb_keys:
            if emb_key in adapted_sd:
                adapted_sd[lm_head_key] = adapted_sd[emb_key].clone()
                stats["tie_embeddings"] = stats.get("tie_embeddings", 0) + 1
                _logger.info(
                    "tie_word_embeddings: 复制 %s → %s (shape=%s)",
                    emb_key, lm_head_key, adapted_sd[emb_key].shape,
                )
                break

    adapted_sd["_adapt_stats"] = stats
    return adapted_sd

# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Union

import numpy as np


import logging
_logger = logging.getLogger(__name__)
@dataclass
class KVCacheKvCache:
    """简单通用的 KV 缓存（基础数据结构）

    支持 numpy 或 torch 张量，单层缓存。
    适用于简单场景或作为更复杂缓存的基础单元。
    """

    key: Optional[Any] = None
    value: Optional[Any] = None

    def update(self, new_k, new_v):
        if self.key is None:
            self.key = new_k
            self.value = new_v
        else:
            self.key = self._concat(self.key, new_k)
            self.value = self._concat(self.value, new_v)
        return self.key, self.value

    def _concat(self, old_tensor, new_tensor):
        try:
            import torch
            if isinstance(old_tensor, torch.Tensor):
                return torch.cat([old_tensor, new_tensor], dim=-2)
        except ImportError as e:
            _logger.debug("_concat 操作失败: %s", e)
        return np.concatenate([old_tensor, new_tensor], axis=-2)

    def clear(self):
        self.key = None
        self.value = None

    @property
    def seq_len(self) -> int:
        if self.key is None:
            return 0
        try:
            return self.key.shape[-2]
        except Exception:
            return 0


def create_kv_cache(
    num_layers: Optional[int] = None,
    num_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    batch_size: int = 1,
    sliding_window_size: int = -1,
    cross_attention: bool = False,
    device: Optional[Any] = None,
    radix: bool = False,
    quant: Optional[Any] = None,
):
    """统一的 KV Cache 创建入口

    根据参数自动选择合适的实现：
      - 简单参数（仅numpy）→ 返回 KVCache 数据类
      - radix=True → 返回前缀树缓存适配器（RadixKvCacheAdapter）
      - 完整参数（多层/GPU）→ 返回 KVCacheManager / CrossAttnCacheManager

    Args:
        num_layers: 层数（None 则返回单层简单版）
        num_heads: 注意力头数
        head_dim: 每个头的维度
        max_seq_len: 最大序列长度
        batch_size: 批次大小
        sliding_window_size: 滑动窗口大小，-1 表示不使用
        cross_attention: 是否需要交叉注意力缓存
        device: 设备
        radix: 是否使用前缀树缓存（记忆复用）

    Returns:
        KVCache 或 RadixKvCacheAdapter 或 KVCacheManager 或 CrossAttnCacheManager
    """
    if radix:
        from common.L2_0_tools.radix_cache import RadixKvCacheAdapter
        max_cur = max_seq_len if max_seq_len and max_seq_len > 0 else 1024
        return _maybe_quant(RadixKvCacheAdapter(max_kv_currency=max_cur,
                                                max_linear_currency=max_cur),
                            quant)

    if num_layers is None or num_layers <= 1:
        return KVCacheKvCache()

    try:
        from whole_brain.cache import KVCacheManager, CrossAttnCacheManager
        import torch

        _device = device or torch.device("cpu")

        if cross_attention:
            return _maybe_quant(CrossAttnCacheManager(
                num_layers=num_layers,
                num_heads=num_heads or 8,
                head_dim=head_dim or 64,
                max_seq_len=max_seq_len or 2048,
                batch_size=batch_size,
                device=_device,
            ), quant)

        return _maybe_quant(KVCacheManager(
            num_layers=num_layers,
            num_heads=num_heads or 8,
            head_dim=head_dim or 64,
            max_seq_len=max_seq_len or 2048,
            batch_size=batch_size,
            sliding_window_size=sliding_window_size,
            device=_device,
        ), quant)
    except Exception:
        return KVCacheKvCache()


# ─────────────────────────────────────────────────────────────
# [P453] KV cache 量化（对齐 vLLM/Gemini KV 量化方向）
# per-token（沿 head_dim）absmax 动态量化：存储用 INT8 省显存，
# 读取反量化回计算精度。KV 形状 [batch, seq, heads, head_dim]，
# 对每个 (b, s, h) 行按 head_dim 缩放，误差通常 <1%。
# ─────────────────────────────────────────────────────────────

def _maybe_quant(mgr, quant):
    """按配置对 KV cache 管理器启用量化（默认关闭）。

    Args:
        mgr: KVCacheManager / CrossAttnCacheManager / PagedKVCacheManager。
        quant: None/False→关闭；True/正整数→INT8；dict→按 enabled/bits。
    """
    if not quant:
        return mgr
    bits = 8
    if isinstance(quant, dict):
        if not quant.get("enabled"):
            return mgr
        bits = int(quant.get("bits", 8))
    elif isinstance(quant, bool):
        bits = 8
    elif isinstance(quant, int):
        bits = int(quant)
    else:
        return mgr
    if bits > 0 and hasattr(mgr, "enable_quantization"):
        # [L1b] 非对称 KV 量化门控（默认 disabled → 完全走旧 enable_quantization(bits)）。
        # 与 P453 kv_quant 正交；老 manager 不接受 asym_cfg 时 TypeError 回落旧调用。
        asym = load_asymmetric_kv_quant_config()
        try:
            mgr.enable_quantization(bits, asym_cfg=asym)
        except TypeError:
            mgr.enable_quantization(bits)
    return mgr


def quantize_tensor(t, bits: int = 8, asymmetric: bool = False):
    """per-row（沿最后 dim）动态量化。

    Args:
        t: 浮点张量，量化维度为最后 dim（KV cache 即 head_dim）。
        bits: 量化位数，≤8 用 int8/uint8，否则 int16/int32。
        asymmetric: False=per-row absmax 对称（默认，零回归旧行为）；
            True=per-row zero-point 非对称（q=round(t/scale+zp)），返回多带一个 zp。

    Returns:
        asymmetric=False: (quant, scale)
        asymmetric=True:  (quant, scale, zp)
        scale/zp 为 per-row 因子，形状仅最后 dim 为 1。
    """
    import torch
    t = t.detach()
    if not asymmetric:
        qmax = float(2 ** (bits - 1) - 1)
        absmax = t.abs().amax(dim=-1, keepdim=True)
        scale = (absmax / qmax).clamp(min=1e-8)
        quant = (t / scale).round().clamp(-qmax, qmax)
        qdtype = torch.int8 if bits <= 8 else torch.int16
        return quant.to(qdtype), scale.to(t.dtype)
    # 非对称 affine（zero-point）：q=round(t/scale+zp)，反量化=(q-zp)*scale
    qmin = 0.0
    qmax = float(2 ** bits - 1)
    min_val = t.amin(dim=-1, keepdim=True)
    max_val = t.amax(dim=-1, keepdim=True)
    scale = ((max_val - min_val) / (qmax - qmin)).clamp(min=1e-8)
    zp = (qmin - min_val / scale).round()
    quant = (t / scale + zp).round().clamp(qmin, qmax)
    qdtype = torch.uint8 if bits <= 8 else torch.int32
    return quant.to(qdtype), scale.to(t.dtype), zp.to(t.dtype)


def dequantize_tensor(quant, scale, dtype, zp=None):
    """反量化：对称 quant*scale（zp=None 旧行为）；非对称 (quant-zp)*scale。"""
    import torch
    q = quant.to(dtype)
    if zp is not None:
        q = q - zp.to(dtype)
    return q * scale


# ─────────────────────────────────────────────────────────────
# [L1b] WHT（Walsh-Hadamard Transform）正交旋转：量化前把 V 旋转使分布
# 高斯化，低 bit 量化误差更均匀；量化-反量化后再旋转回去。旋转本身无损可逆
# （正交阵 Hᵀ·H=I，H·Hᵀ=I 可断言），与量化误差无关。零参数纯 torch。
# ─────────────────────────────────────────────────────────────
def _hadamard_matrix(n, dtype=None):
    """递归(Sylvester)生成 n×n Hadamard（n=2^k），正交归一化使 H·Hᵀ=I。"""
    import torch
    H = torch.ones((1, 1), dtype=dtype)
    while H.shape[0] < n:
        top = torch.cat([H, H], dim=1)
        bot = torch.cat([H, -H], dim=1)
        H = torch.cat([top, bot], dim=0)
    H = H / (H.shape[0] ** 0.5)  # Sylvester H·Hᵀ=nI → 归一化为 I
    return H


def wht_rotate(t):
    """对最后一维做正交 Hadamard 旋转（高斯化，低 bit 更稳）。

    head_dim 非 2^k 时零填充到下一 2^k。返回 (rotated[..., n], meta)；
    meta 喂给 wht_inverse 无损还原（与量化解耦）。
    """
    import torch
    D = t.shape[-1]
    n = 1 << (max(D, 1) - 1).bit_length()
    H = _hadamard_matrix(n, dtype=t.dtype)
    if n > D:
        t = torch.nn.functional.pad(t, (0, n - D))
    rot = t @ H.transpose(-1, -2)
    return rot, (H, D)


def wht_inverse(rot, meta):
    """wht_rotate 的逆：rot@H → 截断回 D 维。Hᵀ·H=I 故无损。"""
    H, D = meta
    back = rot @ H
    return back[..., :D]


def quantize_kv(k, v, bits: int = 8, k_bits=None, v_bits=None,
                asymmetric: bool = False, wht: bool = False):
    """对 (k, v) 量化，支持 K/V 非对称位宽 + V 的 WHT 高斯化 + zero-point。

    向后兼容：quantize_kv(k, v, 8) 等价旧版（k/v 均 bits 对称，wht 关）。
    思想(turboquant_plus)：K 保精度(k_bits 大)、V 狠压(v_bits 小)；V 先 WHT
    高斯化再低 bit 量化。

    Returns:
        asymmetric=False: (kq, ks, vq, vs, None, None, v_wht)
        asymmetric=True:  (kq, ks, vq, vs, kzp, vzp, v_wht)
        v_wht: None 或 (H, D) 反旋回元组。
    """
    kb = int(k_bits) if k_bits else int(bits)
    vb = int(v_bits) if v_bits else int(bits)
    if wht:
        v, v_wht = wht_rotate(v)
    else:
        v_wht = None
    if asymmetric:
        kq, ks, kzp = quantize_tensor(k, kb, asymmetric=True)
        vq, vs, vzp = quantize_tensor(v, vb, asymmetric=True)
        return kq, ks, vq, vs, kzp, vzp, v_wht
    kq, ks = quantize_tensor(k, kb, asymmetric=False)
    vq, vs = quantize_tensor(v, vb, asymmetric=False)
    return kq, ks, vq, vs, None, None, v_wht


def dequantize_kv(kq, ks, vq, vs, dtype, kzp=None, vzp=None, v_wht=None):
    """反量化 (k, v)（可选 zero-point + V 的 WHT 反旋回）。"""
    k = dequantize_tensor(kq, ks, dtype, zp=kzp)
    v = dequantize_tensor(vq, vs, dtype, zp=vzp)
    if v_wht is not None:
        v = wht_inverse(v, v_wht)
    return k, v


def load_asymmetric_kv_quant_config():
    """[L1b] 读 unified_training.yaml 的 asymmetric_kv_quant 段（默认关闭）。

    与 P453 kv_quant 门控正交：本段默认 enabled=false，只读不影响现有行为。
    失败/缺段一律降级 disabled，绝不因配置缺失影响推理。
    """
    disabled = {"enabled": False, "k_bits": 8, "v_bits": 4,
                "wht_rotate": False, "asymmetric": False}
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        cfg = load_yaml_config("unified_training", required=False) or {}
        sec = cfg.get("asymmetric_kv_quant") or {}
        return {
            "enabled": bool(sec.get("enabled", False)),
            "k_bits": int(sec.get("k_bits", 8)),
            "v_bits": int(sec.get("v_bits", 4)),
            "wht_rotate": bool(sec.get("wht_rotate", False)),
            "asymmetric": bool(sec.get("asymmetric", False)),
        }
    except Exception:  # noqa: BLE001
        return disabled


# ─────────────────────────────────────────────────────────────
# KV 缓存策略统一配置读取（权威单一入口 configs/model/kv_cache_strategy.yaml）
# 收敛 KV 机制状态/调用方/消费方/参数，替代分散硬编码。
# ─────────────────────────────────────────────────────────────
_DEFAULT_STRATEGY = {
    "default": {
        "policy": "full", "window": 2048, "anchor": True,
        "landmark_interval": 128, "max_kv_len": 2048, "quant_bits": 8,
    },
    "mechanisms": [],
}


def load_kv_cache_strategy():
    """加载 KV 缓存统一策略配置（model/kv_cache_strategy）。

    走 config_router（自动扫描 configs/，无需手动注册）。失败/缺字段降级到
    内置默认，绝不因配置缺失影响推理。
    """
    try:
        from common.L3_0_base.config.config_router import load_yaml_config, add_config_route
        # 显式注册短名（幂等），避免依赖自动扫描命名（扫描名 = model_kv_cache_strategy）
        add_config_route("kv_cache_strategy", "configs/model/kv_cache_strategy.yaml")
        cfg = load_yaml_config("kv_cache_strategy", required=False) or {}
        strat = cfg.get("kv_cache_strategy") or _DEFAULT_STRATEGY
        return strat
    except Exception:  # noqa: BLE001
        return _DEFAULT_STRATEGY


def get_kv_mechanism(mechanism_id: str):
    """按 id 查询 KV 机制登记（状态/启用/调用方/消费方）。未找到返回 None。"""
    strat = load_kv_cache_strategy()
    for m in strat.get("mechanisms", []):
        if m.get("id") == mechanism_id:
            return m
    return None


def kv_default(param: str):
    """读取统一策略全局默认参数（如 policy/window/quant_bits）。"""
    strat = load_kv_cache_strategy()
    d = strat.get("default", {})
    return d.get(param, _DEFAULT_STRATEGY["default"].get(param))


# ---------------------------------------------------------------------------
# [P559] 学习式 KV 合并接入点（配置门控，替代硬均值 merge_sequence_kv）
# ---------------------------------------------------------------------------
def plan_merge_pairs(keys, merge_ratio):
    """跨层统一合并索引（保证各层 seq 一致，替代 merge_sequence_kv 独立决策）。"""
    import torch
    S = keys[0].shape[2]
    if S <= 2 or merge_ratio <= 0:
        return []
    cos_acc = None
    for k in keys:
        kf = k.float()
        kn = kf / (kf.norm(dim=-1, keepdim=True) + 1e-6)
        cos = (kn[:, :, :-1] * kn[:, :, 1:]).sum(dim=-1).mean(dim=(0, 1))  # [S-1] 点积
        cos_acc = cos if cos_acc is None else cos_acc + cos
    cos = cos_acc / len(keys)
    max_merge = max(0, int(S * merge_ratio))
    used, pairs = set(), []
    for i in torch.argsort(cos, descending=True).tolist():
        if len(pairs) >= max_merge:
            break
        if i in used or (i + 1) in used or (i - 1) in used:
            continue
        pairs.append(i)
        used.add(i)
        used.add(i + 1)
    return pairs


_KV_MERGE_LEARN_SINGLETON = None


def _kv_merge_learn_singleton():
    """lazy 单例：构造 LearnableKVMergeComponent。

    若 data/weights/kv_merge_learn.pt 存在则加载训练权重（token_dim 由权重推断），
    否则用随机初始化（调用方应仅在学习过权重后才置 enabled，见 kv_cache_strategy）。
    """
    global _KV_MERGE_LEARN_SINGLETON
    if _KV_MERGE_LEARN_SINGLETON is not None:
        return _KV_MERGE_LEARN_SINGLETON
    try:
        import torch
        mech = get_kv_mechanism("kv_merge_learn")
        if not mech:
            return None
        from common.L4_0_engines.inference.kv_merge_learn import LearnableKVMergeComponent
        p = mech.get("params", {})
        token_dim = int(p.get("token_dim", 256))
        weight_path = None
        try:
            from common.L5_0_core.path_canon import path_canon
            weight_path = path_canon.canonicalize("data/weights/kv_merge_learn.pt")
        except Exception:
            weight_path = None
        import os
        if weight_path and os.path.exists(weight_path):
            try:
                sd = torch.load(weight_path, map_location="cpu", weights_only=True)
                if "merge_gate.weight" in sd:
                    token_dim = sd["merge_gate.weight"].shape[1] // 2
            except Exception as e:
                _logger.debug("_kv_merge_learn_singleton 操作失败: %s", e)
        comp = LearnableKVMergeComponent(
            token_dim=token_dim,
            compress_dim=int(p.get("compress_dim", 32)),
            merge_ratio=float(p.get("merge_ratio", 0.5)),
            sim_threshold=float(p.get("sim_threshold", 0.85)),
            recon_weight=float(p.get("recon_weight", 1.0)),
            batch_size=int(p.get("batch_size", 4)),
            seq_len=int(p.get("seq_len", 32)),
        )
        if weight_path and os.path.exists(weight_path):
            try:
                comp.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
            except Exception as e:
                _logger.debug("_kv_merge_learn_singleton 操作失败: %s", e)
        _KV_MERGE_LEARN_SINGLETON = comp
        return comp
    except Exception:  # noqa: BLE001
        return None


def maybe_learned_merge(past_key_values, seq_len, logger=None):
    """学习式 KV 合并接入点（配置门控 + 自适应有效参数）。

    默认 adaptive=true：触发阈值由 KV 内存预算推导，合并比例由序列冗余度推导
    （KVMergeAdaptiveController），非硬编码固定值；adaptive=false 时兼容固定阈值。
    Returns: (merged_or_orig, applied: bool)
    """
    try:
        mech = get_kv_mechanism("kv_merge_learn")
        if not mech or not mech.get("enabled"):
            return past_key_values, False
        p = mech.get("params", {})
        adaptive = p.get("adaptive", True)
        keys = [layer.keys for layer in past_key_values.layers]
        if not keys:
            return past_key_values, False
        # 自适应：系统提供约束（内存预算→触发阈值 / 冗余度→强度上限），
        # 模型提供内容决策（学到的合并强度 merge_ratio）——两者取 min（模型在系统约束内自决定）
        if adaptive:
            from common.L4_0_engines.inference.kv_merge_adaptive import (
                KVMergeAdaptiveController, estimate_redundancy, kv_total_bytes)
            kv_bytes = kv_total_bytes(past_key_values)
            redundancy = estimate_redundancy(keys, float(p.get("sim_threshold", 0.85)))
            ctrl = KVMergeAdaptiveController(
                mem_budget_bytes=int(p.get("mem_budget_bytes", 0)),  # 0=自动探测可用内存×memory_fraction
                seq_cap=int(p.get("seq_cap", 8192)),
                min_ratio=float(p.get("min_ratio", 0.1)),
                max_ratio=float(p.get("max_ratio", 0.6)),
                ratio_k=float(p.get("ratio_k", 1.2)),
                safety_factor=float(p.get("safety_factor", 0.8)),
                sim_threshold=float(p.get("sim_threshold", 0.85)),
                memory_fraction=float(p.get("memory_fraction", 0.5)),
                token_dim=int(p.get("token_dim", 64)),
                compress_dim=int(p.get("compress_dim", 16)),
            )
            eff = ctrl.compute(seq_len, kv_bytes, redundancy)
            if not eff["triggered"]:
                return past_key_values, False
            comp = _kv_merge_learn_singleton()
            if comp is None:
                return past_key_values, False
            sys_max = eff["merge_ratio"]                      # 系统约束（冗余度上限）
            model_ratio = comp.merge_ratio                    # 模型长出来的强度
            merge_ratio = min(model_ratio, sys_max)           # 模型在系统约束内自决定
        else:
            threshold = int(p.get("auto_compress_when_seq_gt", 4096))
            if seq_len <= threshold:
                return past_key_values, False
            merge_ratio = float(p.get("merge_ratio", 0.4))
            comp = _kv_merge_learn_singleton()
            if comp is None:
                return past_key_values, False
        pairs = plan_merge_pairs(keys, merge_ratio)
        if not pairs:
            return past_key_values, False
        for layer in past_key_values.layers:
            nk, nv = comp.merge_kv_learned(layer.keys, layer.values,
                                           head_last=False, force_pairs=pairs)
            layer.keys = nk
            layer.values = nv
        if logger is not None:
            _red = eff.get("redundancy") if adaptive else None
            _kvb = eff.get("kv_bytes") if adaptive else None
            logger.debug("[P559] 学习式KV合并应用: seq=%d kv=%sB red=%s ratio=%.3f pairs=%d",
                         seq_len, _kvb, ("%.2f" % _red) if _red is not None else "n/a",
                         merge_ratio, len(pairs))
        return past_key_values, True
    except Exception as e:  # noqa: BLE001
        if logger is not None:
            logger.debug("[P559] 学习式合并降级: %s", e)
        return past_key_values, False


# ---------------------------------------------------------------------------
# [P559] 第三方 HF 模型通用 KV 合并生成适配层
# 语言区两种用法之一：第三方 LLM（Qwen 等）走 transformers 原生生成，不走
# generate_mixin。此适配层逐 token 生成，复用 kv_cache_strategy 配置门控 +
# 内存预算触发 + 模型学到的合并强度（maybe_learned_merge），让第三方模型
# 一行接入学习式 KV 合并。
# ---------------------------------------------------------------------------
def _kv_sample_topk(logits, temperature=1.0, top_k=50, top_p=0.9, do_sample=False):
    import torch as _t
    logits = logits / max(float(temperature), 1e-6)
    if not do_sample:
        return logits.argmax(dim=-1)
    if top_k > 0:
        k = min(top_k, logits.shape[-1])
        v, _i = _t.topk(logits, k)
        logits[logits < v[:, [-1]]] = -float("inf")
    if top_p < 1.0:
        sorted_l, sorted_i = _t.sort(logits, descending=True)
        cum = _t.cumsum(_t.softmax(sorted_l, dim=-1), dim=-1)
        mask = cum - _t.softmax(sorted_l, dim=-1) > top_p
        sorted_l[mask] = -float("inf")
        logits = _t.scatter(logits, 1, sorted_i, sorted_l)
    return _t.multinomial(_t.softmax(logits, dim=-1), 1)


def generate_with_kv_merge(
    model,
    input_ids,
    attention_mask=None,
    max_new_tokens: int = 128,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9,
    do_sample: bool = False,
    kv_merge: bool = True,
    merge_every_n: int = 8,
    logger=None,
):
    """第三方 HF 模型通用生成：逐 token 生成，KV 每 merge_every_n 步尝试学习式合并。

    合并由 kv_cache_strategy 配置门控（kv_merge_learn.enabled）→ maybe_learned_merge
    内部再按内存预算触发 + 冗余度给上限 + 模型学到的合并强度。返回生成 token 序列。
    用法：ids = generate_with_kv_merge(model, input_ids, max_new_tokens=256)
    """
    import torch as _t
    device = getattr(model, "device", next(model.parameters()).device)
    input_ids = input_ids.to(device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    generated = input_ids.clone()
    past_key_values = None
    past_len = input_ids.shape[1]
    for _ in range(max_new_tokens):
        with _t.no_grad():
            out = model(
                input_ids=input_ids if past_key_values is None else generated[:, -1:],
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                use_cache=True,
            )
        logits = out.logits[:, -1]
        next_id = _kv_sample_topk(logits, temperature, top_k, top_p, do_sample)
        generated = _t.cat([generated, next_id.unsqueeze(-1)], dim=-1)
        past_key_values = out.past_key_values
        past_len += 1
        if kv_merge and past_len % merge_every_n == 0:
            merged, _applied = maybe_learned_merge(past_key_values, past_len, logger)
            if _applied:
                past_key_values = merged
    return generated


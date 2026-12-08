# -*- coding: utf-8 -*-
"""
天道自演化架构 — 自组装模型
SelfAssemblingModel: 按硬件 + 任务动态装配模型架构
"""
import logging
import os
from typing import Optional
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.types.self.evolving.types import HardwareProfile
from common.L3_0_base.base.sensory.codec import SensoryCodecMixin
from common.L3_0_base.base.consciousness.modulated import ConsciousnessModulatedMixin
from common.L3_0_base.base.autoregressive.autoregressive import AutoregressiveGeneratorMixin
from common.L3_0_base.base.sensory.trainer import SensoryTrainerMixin
from common.L4_0_engines.language.tokenizer.tokenizer import get_tokenizer
from common.L1_0_definitions.strict_init import handle_init_error

# [音频桥·合并 2026-11-10] 听觉潜空间维度的唯一契约值。
# 与 configs/model/brain_regions/auditory.yaml params.output_dim: 256
# 及 four_head_model._source_dims["auditory"]=256 对齐；mel/波形两套前端
# 都归一到这个维度，避免"d_model 直加"与"256 门控投影"两套语义并存。
AUDIO_LATENT_DIM = 256
from common.L4_0_engines.modeling.self.assembling.adaptive_loop_transformer_mixin import (
    AdaptiveLoopTransformerMixin,
)
from common.L4_0_engines.modeling.self.assembling.generate_mixin import GenerateMixin
from common.L4_0_engines.modeling.self.assembling.multi_model_weight_manager_mixin import (
    MultiModelWeightManagerMixin,
)
from common.L4_0_engines.modeling.self.assembling.intent_injection_mixin import (
    IntentInjectionMixin,
)
from common.L4_0_engines.modeling.self.assembling.trainable_component_mixin import (
    TrainableComponentMixin,
)

_logger = logging.getLogger("SelfEvolving")


class FourHeadAttentionStandard(nn.Module):
    """[P226] 标准注意力兼容层 — 参数名与 FourHeadAttention 兼容，前向只做标准注意力

    用于加载第三方预训练权重(Qwen/Llama等)时，避免 FourHeadAttention 的
    认知计算(intent/reflection/cognitive/protocol)干扰标准注意力输出。

    参数名兼容(与 FourHeadAttention._inner 一致):
        W_Q.weight/bias, W_K.weight/bias, W_V.weight/bias, out_proj.weight/bias
    支持 GQA: num_kv_heads 可不同于 num_heads
    """

    def __init__(self, d_model, num_heads, num_kv_heads=None, dropout=0.1, bias=True, rope_base=10000.0, qk_norm=False, num_cycles=1, q_dim=None, kv_cache_bits=32, kv_cache_policy='full', kv_cache_window=2048, kv_cache_anchor=True, kv_cache_landmark_interval=128, kv_cache_compress=False):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.num_cycles = max(1, int(num_cycles))
        # [P231] KV 缓存位宽：32=FP32(不量化)/16=FP16/8=INT8/4=4bit打包（对标DeepSeek KV压缩）
        self.kv_cache_bits = int(kv_cache_bits or 32)
        # [P232/233] 稀疏缓存策略：full=全保留 / window=滑动窗口+全局锚点 / dynamic=注意力分数驱动top-k+landmark（真实LSA）
        self.kv_cache_policy = str(kv_cache_policy or 'full')
        self.kv_cache_window = max(2, int(kv_cache_window or 2048))
        self.kv_cache_anchor = bool(kv_cache_anchor)
        # [P233] landmark 锚点间隔：全局位置 i%interval==0 的 token 强制保留（对标 CSA2 压缩稀疏结构）
        self.kv_cache_landmark_interval = max(1, int(kv_cache_landmark_interval or 128))
        # [P233] dynamic 模式状态：注意力分数EMA + 缓存位置→全局位置映射（截断后RoPE全局位置不变，映射仅用于 landmark 判定）
        self._kv_score_ema = None
        self._kv_positions = None
        # [P234] 压缩 landmark（CSA2）：完整段 KV 池化为段首摘要，窗口覆盖约2倍上下文
        # 仅 dynamic + 非打包量化（bits>=16）时生效；打包数据（8/4bit）不可池化，自动跳过
        self.kv_cache_compress = bool(kv_cache_compress)
        # [P235] 本步注意力统计（保留梯度图）——训练侧稀疏先验信号
        self._last_attn_mean = None      # 平均分布 [kv_len]（P233 风格统计）
        self._last_attn_entropy = None   # 每 query 分布熵均值（真集中度：跨 query 算熵再平均）
        # [P228-opt6] q_dim 总Q输出维度：Qwen3=2048（16头×128），标准=d_model（16头×64）
        # head_dim 从 q_dim 推导（不是 d_model//num_heads），保证 Q/K head_dim 一致
        if q_dim is not None and int(q_dim) >= d_model:
            self.q_dim = int(q_dim)
        else:
            self.q_dim = d_model * self.num_cycles
        self.head_dim = self.q_dim // num_heads
        # [P228-opt6] 头分组循环：每循环处理的头数 = num_heads // num_cycles
        # 循环模式(num_cycles=2): 16头//2=8头/循环，每循环Q=8×128=1024，与K/V 8×128=1024匹配
        # 标准模式(num_cycles=1): 16头/循环，Q=16×64=1024
        self.num_heads_per_cycle = max(1, num_heads // self.num_cycles)
        self.dropout = nn.Dropout(dropout)
        self.rope_base = rope_base  # [P226] Qwen2.5 用 1000000
        self.qk_norm = qk_norm  # [P227] Qwen3 QK-Norm

        # [P226] _inner 子模块持有权重，参数名与 FourHeadAttention._inner 完全兼容
        self._inner = nn.Module()
        # [P228-opt6] 循环模式：多组 W_Q_cycle/q_norm_cycle/out_proj_cycle（头分组）
        # K/V/k_norm 保持原生完整维度（不压缩）
        if self.num_cycles > 1:
            for ci in range(self.num_cycles):
                setattr(self._inner, f"W_Q_cycle_{ci}",
                        nn.Linear(d_model, self.num_heads_per_cycle * self.head_dim, bias=bias))
                setattr(self._inner, f"out_proj_cycle_{ci}",
                        nn.Linear(self.num_heads_per_cycle * self.head_dim, d_model, bias=False))  # [P228-opt16] Qwen全系out_proj无bias
                if qk_norm:
                    try:
                        from common.L4_1_models.transformer.components.components import RMSNorm as _RMSNorm
                    except Exception as e:  # noqa: BLE001
                        handle_init_error("assembling_model", e, logger=_logger)
                        _logger.warning("__init__ 执行失败: %s", e)
                        _RMSNorm = nn.LayerNorm
                    # per-head RMSNorm：权重形状 [head_dim]，Qwen3=128
                    setattr(self._inner, f"q_norm_cycle_{ci}", _RMSNorm(self.head_dim))
                else:
                    setattr(self._inner, f"q_norm_cycle_{ci}", nn.Identity())
            # 保留 W_Q/q_norm/out_proj 别名指向第0组（向后兼容）
            self._inner.W_Q = getattr(self._inner, "W_Q_cycle_0")
            self._inner.q_norm = getattr(self._inner, "q_norm_cycle_0")
            self._inner.out_proj = getattr(self._inner, "out_proj_cycle_0")
        else:
            self._inner.W_Q = nn.Linear(d_model, self.num_heads_per_cycle * self.head_dim, bias=bias)
            self._inner.out_proj = nn.Linear(self.num_heads_per_cycle * self.head_dim, d_model, bias=False)  # [P228-opt16] Qwen全系out_proj无bias
            if qk_norm:
                try:
                    from common.L4_1_models.transformer.components.components import RMSNorm as _RMSNorm
                except Exception as e:  # noqa: BLE001
                    handle_init_error("assembling_model", e, logger=_logger)
                    _logger.warning("__init__ 执行失败: %s", e)
                    _RMSNorm = nn.LayerNorm
                self._inner.q_norm = _RMSNorm(self.head_dim)
            else:
                self._inner.q_norm = nn.Identity()
        # K/V 完整维度：num_kv_heads × head_dim（Qwen3: 8×128=1024 完整保留）
        self._inner.W_K = nn.Linear(d_model, self.num_kv_heads * self.head_dim, bias=bias)
        self._inner.W_V = nn.Linear(d_model, self.num_kv_heads * self.head_dim, bias=bias)
        if qk_norm:
            try:
                from common.L4_1_models.transformer.components.components import RMSNorm as _RMSNorm2
            except Exception as e:  # noqa: BLE001
                handle_init_error("assembling_model", e, logger=_logger)
                _logger.warning("__init__ 执行失败: %s", e)
                _RMSNorm2 = nn.LayerNorm
            self._inner.k_norm = _RMSNorm2(self.head_dim)
        else:
            self._inner.k_norm = nn.Identity()

    def _build_rope_cache(self, seq_len, device, dtype):
        """预计算 RoPE 旋转矩阵"""
        if not hasattr(self, '_rope_cos') or self._rope_cos is None or self._rope_cos.shape[0] < seq_len:
            inv_freq = 1.0 / (self.rope_base ** (torch.arange(0, self.head_dim, 2, device=device).float() / self.head_dim))
            t = torch.arange(seq_len, device=device).float()
            freqs = torch.outer(t, inv_freq)
            self._rope_cos = freqs.cos().to(dtype)
            self._rope_sin = freqs.sin().to(dtype)
        return self._rope_cos[:seq_len], self._rope_sin[:seq_len]

    @staticmethod
    def _apply_rope(x, cos, sin, offset=0):
        """应用旋转位置编码: x [B, H, T, D]，offset=全局位置偏移（增量推理用）"""
        x1 = x[..., :x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        _t = x.shape[-2]
        cos_s = cos[offset:offset + _t].unsqueeze(0).unsqueeze(0)  # [1, 1, T, D/2]
        sin_s = sin[offset:offset + _t].unsqueeze(0).unsqueeze(0)
        return torch.cat([x1 * cos_s - x2 * sin_s, x2 * cos_s + x1 * sin_s], dim=-1)

    # [P231] KV 低精度量化（per-token absmax，对标 DeepSeek KV Cache 压缩思路）
    @staticmethod
    def _quantize_kv_tensor(t: torch.Tensor, bits: int):
        """量化单个 K/V 张量 [B, kv, T, D] → (data, scale) 或 data（FP16）
        bits=16: FP16；bits=8: INT8 per-token；bits=4: 4bit 打包（每字节2元素）
        """
        if bits == 16:
            return t.half()
        scale = t.abs().max(dim=-1, keepdim=True).values.clamp_min(1e-12)
        if bits == 8:
            q = (t / scale * 127.0).round().clamp(-127, 127).to(torch.int8)
            return q, scale
        # bits == 4: 值域 [-7,7]，沿 head_dim 打包（要求 head_dim 偶数）
        q = (t / scale * 7.0).round().clamp(-7, 7).to(torch.int16)
        qp = (q + 8).clamp(0, 15)  # 偏移到 [1,15] 无符号域
        qp = qp.reshape(*qp.shape[:-1], qp.shape[-1] // 2, 2)
        packed = (qp[..., 0] | (qp[..., 1] << 4)).to(torch.uint8)
        return packed, scale

    @staticmethod
    def _dequantize_kv_tensor(data, scale, bits: int) -> torch.Tensor:
        """反量化回 float32 [B, kv, T, D]（q 是 round(t/scale*qmax)，须除以 qmax 还原）
        bits=16: 直接 float；bits=8: q/127*scale；bits=4: q/7*scale
        """
        if bits == 16:
            return data.float()
        if bits == 8:
            return data.float() / 127.0 * scale
        # bits == 4: 解包
        lo = (data.to(torch.int16) & 0x0F) - 8
        hi = ((data.to(torch.int16) >> 4) & 0x0F) - 8
        B, kv, T, Dh = data.shape
        q = torch.stack([lo, hi], dim=-1).reshape(B, kv, T, Dh * 2)
        return q.float() / 7.0 * scale

    def forward(self, x, mask=None, return_residual=True, past_kv=None,
                use_cache=False, past_len=0, **kwargs):
        """标准多头注意力前向(支持GQA + RoPE位置编码 + 因果掩码 + [P228]头分组循环 + [P230]KV缓存增量)

        [P228-opt6] 头分组循环：num_cycles>1时，每次循环用不同W_Q_cycle处理一组头，
        K/V/k_norm共享且保持原生完整维度。等价于Q头维度翻倍(16头×128)的表达，
        但以"时间换空间"循环refine。标准模式(num_cycles=1)行为与原生一致。
        [P230] KV缓存：use_cache=True时返回 (output, (k, v))；增量推理时
        past_kv 提供已缓存 K/V，只计算新 token 的 K/V 并拼接，RoPE 用绝对位置。
        """
        B, T, C = x.shape
        # [P230] 绝对位置：增量时新 token 的 RoPE 位置从 past_len 开始
        total_len = past_len + T if use_cache else T
        # K/V 只计算一次（共享），完整维度
        k = self._inner.W_K(x)
        v = self._inner.W_V(x)
        k = k.view(B, T, self.num_kv_heads, self.head_dim)
        if self.qk_norm:
            # [P228-opt12] qk_norm 仅 Qwen3 等支持 qk_norm 的架构应用；Qwen2.5 无 qk_norm 时跳过
            k = self._inner.k_norm(k)
        k = k.transpose(1, 2)
        v = v.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # [P230] RoPE 位置编码（绝对位置偏移；K只需要一次）
        cos, sin = self._build_rope_cache(max(total_len, 1), x.device, x.dtype)
        k = self._apply_rope(k, cos, sin, offset=(past_len if use_cache else 0))

        # [P230] KV 缓存拼接 + [P231] 低精度量化（写路径量化 / 读路径反量化）
        _bits = self.kv_cache_bits
        if use_cache:
            if _bits < 32:
                # 量化写路径（per-token absmax）
                qk = self._quantize_kv_tensor(k, _bits)
                qv = self._quantize_kv_tensor(v, _bits)
                if past_kv is not None:
                    if _bits in (8, 4):
                        pk_d, pv_d, pk_s, pv_s = past_kv
                        kd = torch.cat([pk_d, qk[0]], dim=2); ks = torch.cat([pk_s, qk[1]], dim=2)
                        vd = torch.cat([pv_d, qv[0]], dim=2); vs = torch.cat([pv_s, qv[1]], dim=2)
                        out_kv = (kd, vd, ks, vs)
                    else:
                        pk_d, pv_d = past_kv
                        out_kv = (torch.cat([pk_d, qk], dim=2), torch.cat([pv_d, qv], dim=2))
                else:
                    out_kv = (qk[0], qv[0], qk[1], qv[1]) if _bits in (8, 4) else (qk, qv)
                # 反量化读路径（注意力用全精度 K/V）
                if _bits in (8, 4):
                    k = self._dequantize_kv_tensor(out_kv[0], out_kv[2], _bits)
                    v = self._dequantize_kv_tensor(out_kv[1], out_kv[3], _bits)
                else:
                    k, v = out_kv[0].float(), out_kv[1].float()
            else:
                if past_kv is not None:
                    pk, pv = past_kv
                    k = torch.cat([pk, k], dim=2)
                    v = torch.cat([pv, v], dim=2)
                out_kv = (k, v)
        else:
            out_kv = None

        # [P233] 缓存位置→全局位置映射（dynamic 模式 landmark/锚点判定用；截断后 index_select 同步）
        if use_cache:
            if past_kv is not None:
                _new_pos = torch.arange(total_len - T, total_len, device=x.device, dtype=torch.long)
                self._kv_positions = _new_pos if self._kv_positions is None                     else torch.cat([self._kv_positions, _new_pos])
            else:
                self._kv_positions = torch.arange(total_len, device=x.device, dtype=torch.long)

        # [P232] 稀疏缓存：滑动窗口 + 全局锚点（LSA 思想）
        # 序列超过窗口时只保留：位置0锚点 + 最近 (window-1) 个 token 的 KV
        # 在缓存域截断（out_kv 与读路径 k/v 同步），量化四元组 data/scale 同步切
        # [P232] 仅增量路径截断（past_len>0）：预填充 prompt 全量进缓存，生成时超窗才剪
        if use_cache and past_len > 0 and self.kv_cache_policy == 'window' and k.shape[2] > self.kv_cache_window:
            _win = self.kv_cache_window
            _keep_last = max(1, _win - 1)
            if self.kv_cache_anchor and k.shape[2] > 1:
                def _cut(t):
                    return torch.cat([t[:, :, :1], t[:, :, -_keep_last:]], dim=2)
                out_kv = tuple(_cut(t) for t in out_kv)
                k = _cut(k)
                v = _cut(v)
            else:
                out_kv = tuple(t[:, :, -_win:] for t in out_kv)
                k = k[:, :, -_win:]
                v = v[:, :, -_win:]

        # [P228-opt6] 头分组循环：每次循环处理 num_heads_per_cycle 个头
        n_hpc = self.num_heads_per_cycle
        # [P228-opt8] GQA 配对修正：原生 repeat_interleave 扩到 num_heads 后按头分组切片
        # Qwen3: 16Q:8KV → repeat=2 → [K0,K0,K1,K1,...,K7,K7] 共16
        #   cycle_0 用 [0:8]（Q0-7 → K0,K0,K1,K1,K2,K2,K3,K3）
        #   cycle_1 用 [8:16]（Q8-15 → K4,K4,K5,K5,K6,K6,K7,K7）
        # [P228-opt11] GQA头扩展独立于循环数：num_cycles=1也需扩展（如Qwen2.5 14Q:2KV）
        if self.num_kv_heads != self.num_heads:
            gqa_repeat = self.num_heads // self.num_kv_heads
            k_full = k.repeat_interleave(gqa_repeat, dim=1)
            v_full = v.repeat_interleave(gqa_repeat, dim=1)
        else:
            k_full, v_full = k, v

        # [P233] dynamic 模式：增量步注意力分数累加器（跨 cycle 平均）
        _score_acc = None

        h = x  # 循环状态，初始为输入
        for cycle in range(self.num_cycles):
            if self.num_cycles > 1:
                w_q = getattr(self._inner, f"W_Q_cycle_{cycle}")
                q_norm = getattr(self._inner, f"q_norm_cycle_{cycle}")
                out_proj = getattr(self._inner, f"out_proj_cycle_{cycle}")
            else:
                w_q = self._inner.W_Q
                q_norm = self._inner.q_norm
                out_proj = self._inner.out_proj
            q = w_q(h)
            q = q.view(B, T, n_hpc, self.head_dim)
            if self.qk_norm:
                # [P228-opt12] 同上：仅 qk_norm 架构应用
                q = q_norm(q)
            q = q.transpose(1, 2)
            q = self._apply_rope(q, cos, sin, offset=(past_len if use_cache else 0))

            # GQA: 按头分组切片（保持原生配对语义）
            if self.num_cycles > 1 and self.num_kv_heads != self.num_heads:
                start = cycle * n_hpc
                k_cycle = k_full[:, start:start + n_hpc]
                v_cycle = v_full[:, start:start + n_hpc]
            elif self.num_kv_heads != self.num_heads:
                # num_cycles=1: 用完整扩展后的 k/v（Qwen2.5 14头）
                k_cycle, v_cycle = k_full, v_full
            else:
                k_cycle, v_cycle = k, v

            # 缩放点积注意力 + 因果掩码（[P230] 增量用全量长度取当前行；[P232] 稀疏截断后按实际 KV 长度）
            scale = self.head_dim ** -0.5
            attn = (q @ k_cycle.transpose(-2, -1)) * scale
            _klen_act = k.shape[2]  # [P232] 实际 KV 长度（截断后可能 < total_len）
            if use_cache and T == 1:
                pass  # 增量单 token：缓存全部是历史，全可见（无需掩码）
            elif _klen_act == total_len:
                causal_mask = torch.triu(torch.ones(total_len, total_len, device=x.device, dtype=torch.bool), diagonal=1)
                _row_start = past_len if use_cache else 0
                attn = attn.masked_fill(
                    causal_mask[_row_start:_row_start + T, :].unsqueeze(0).unsqueeze(0), float('-inf'))
            else:
                # 稀疏截断且 T>1（罕见）：局部行号 = 全局行号 - 丢弃数
                _drop = total_len - _klen_act
                causal_mask = torch.triu(torch.ones(_klen_act, _klen_act, device=x.device, dtype=torch.bool), diagonal=1)
                _row_start = max(0, past_len - _drop)
                attn = attn.masked_fill(
                    causal_mask[_row_start:_row_start + T, :].unsqueeze(0).unsqueeze(0), float('-inf'))
            if mask is not None:
                attn = attn.masked_fill(mask == 0, float('-inf'))
            attn = attn.softmax(dim=-1)
            # [P235] 记录本步注意力统计（保留梯度图；训练时熵正则→集中关注先验，推理时仅记录）
            self._last_attn_mean = attn.mean(dim=(0, 1, 2))
            # [P236] 每 query 分布熵均值（-sum p·log p 按 query 算再平均）——真集中度：
            # 平均分布熵会被"各 query 关注不同位置"相互抵消而虚高，熵先验必须用此度量
            self._last_attn_entropy = -(attn * (attn + 1e-9).log()).sum(dim=-1).mean()
            # [P233] 增量步采集注意力分数（对缓存位置的关注度，跨 head 平均）
            if use_cache and T == 1 and self.kv_cache_policy == 'dynamic':
                _s = attn.detach().mean(dim=(0, 1, 2))  # [klen]
                _score_acc = _s if _score_acc is None else _score_acc + _s
            attn = self.dropout(attn)
            out = (attn @ v_cycle).transpose(1, 2).contiguous().view(B, T, n_hpc * self.head_dim)
            h = h + out_proj(out)  # 残差连接，作为下一次循环的输入

        # [P228-opt13] 外部层管理残差时返回纯增量（x为外部norm后输入）
        h_out = h - x if not return_residual else h
        # [P233] dynamic 稀疏缓存：注意力分数驱动的 top-k 保留（真实 LSA）
        # 注意力后截断：本步用全量缓存算准（无损），截断作用于返回给上一层的缓存；
        # 保留集合 = 位置0锚点（全局主题）+ landmark 全局位置（每N token）+ EMA 分数 top-剩余
        if use_cache and past_len > 0 and self.kv_cache_policy == 'dynamic':
            _klen = out_kv[0].shape[2]
            _win = self.kv_cache_window
            if _klen > _win:
                _pos = self._kv_positions
                if _pos is None or _pos.shape[0] != _klen:
                    _pos = torch.arange(total_len - _klen, total_len, device=x.device, dtype=torch.long)
                # EMA 更新（全量长度；截断后 index_select 同步）
                if _score_acc is not None:
                    _s = _score_acc / self.num_cycles
                    if self._kv_score_ema is None:
                        self._kv_score_ema = _s
                    elif self._kv_score_ema.shape[0] == _s.shape[0] - 1:
                        self._kv_score_ema = torch.cat([
                            0.9 * self._kv_score_ema + 0.1 * _s[:-1], _s[-1:]], dim=0)
                    else:
                        self._kv_score_ema = _s
                _keep_idx = []
                _anchor = (_pos == 0).nonzero(as_tuple=False).flatten()
                if _anchor.numel() > 0:
                    _keep_idx.append(int(_anchor[0]))
                _lm = ((_pos % self.kv_cache_landmark_interval) == 0).nonzero(as_tuple=False).flatten()
                for _i in _lm.tolist():
                    if _i not in _keep_idx:
                        _keep_idx.append(_i)
                _score = self._kv_score_ema
                if _score is None or _score.shape[0] != _klen:
                    _score = torch.zeros(_klen, device=x.device)
                _rem = [i for i in range(_klen) if i not in _keep_idx]
                _need = _win - len(_keep_idx)
                if _need > 0 and _rem:
                    _rem_t = torch.tensor(_rem, device=x.device, dtype=torch.long)
                    _top = _rem_t[_score[_rem_t].argsort(descending=True)[:_need]]
                    _keep_idx.extend(_top.tolist())
                _keep_t = torch.tensor(sorted(set(_keep_idx))[:_win], device=x.device, dtype=torch.long)
                # [P234] 压缩 landmark（CSA2）：完整段 KV 池化为段首摘要
                # 完整段（段内全部位置在缓存）→ 段首位置放段内 KV 均值，段内其他位置从保留集合移除
                # 仅非打包量化（bits>=16，fp32/fp16 浮点池化安全）；最新活跃段不压缩（保留细节）
                if self.kv_cache_compress and self.kv_cache_bits >= 16:
                    _seg = self.kv_cache_landmark_interval
                    _pos_list = _pos.tolist()
                    _pos_idx = {p: i for i, p in enumerate(_pos_list)}
                    _latest_seg = _pos_list[-1] // _seg
                    _compress_map = {}
                    for _s in set(p // _seg for p in _pos_list):
                        if _s == _latest_seg:
                            continue
                        _s_pos = [p for p in _pos_list if p // _seg == _s]
                        if len(_s_pos) == _seg:  # 完整段
                            _compress_map[min(_s_pos)] = _s_pos
                    if _compress_map:
                        _pool_src = []
                        _keep_idx = list(_keep_idx)
                        for _first, _s_pos in _compress_map.items():
                            _fi = _pos_idx[_first]
                            _si = [_pos_idx[p] for p in _s_pos if p != _first]
                            if _fi not in _keep_idx:
                                _keep_idx.append(_fi)
                            for _i in _si:
                                if _i in _keep_idx:
                                    _keep_idx.remove(_i)
                            _pool_src.append((_fi, [_fi] + _si))
                        _keep_idx = sorted(set(_keep_idx))[:_win]
                        _keep_t = torch.tensor(_keep_idx, device=x.device, dtype=torch.long)
                        # 池化：仅 V 均值写入段首（V 无位置信息，平均安全）；
                        # K 保持段首原值（K 已带 RoPE，平均会模糊位置——重复文本场景会丧失段间区分度）
                        _okv_list = list(out_kv)
                        for _fi, _si in _pool_src:
                            _si_t = torch.tensor(_si, device=x.device, dtype=torch.long)
                            _fi_t = torch.tensor([_fi], device=x.device, dtype=torch.long)
                            for _ti in range(1, len(_okv_list)):
                                _seg_mean = _okv_list[_ti].index_select(2, _si_t).mean(dim=2, keepdim=True)
                                _okv_list[_ti] = _okv_list[_ti].index_copy(2, _fi_t, _seg_mean)
                        out_kv = tuple(_okv_list)
                out_kv = tuple(t.index_select(2, _keep_t) for t in out_kv)
                if self._kv_score_ema is not None:
                    self._kv_score_ema = self._kv_score_ema.index_select(0, _keep_t)
                self._kv_positions = _pos.index_select(0, _keep_t)
        # [P230] 缓存模式返回 (output, (k, v))
        if use_cache:
            return h_out, out_kv
        return h_out


from common.L4_0_engines.modeling.self.assembling.model_assemble_mixin import SelfAssembleMixin
from common.L4_0_engines.modeling.self.assembling.model_forward_mixin import SelfForwardMixin
from common.L4_0_engines.modeling.self.assembling.model_tail_mixin import SelfTailMixin

class SelfAssemblingModel(SelfAssembleMixin, SelfForwardMixin, SelfTailMixin, nn.Module, GenerateMixin, AdaptiveLoopTransformerMixin,
                          MultiModelWeightManagerMixin,
                          SensoryCodecMixin,
                          ConsciousnessModulatedMixin,
                          AutoregressiveGeneratorMixin,
                          SensoryTrainerMixin,
                          IntentInjectionMixin,
                          TrainableComponentMixin):
    """
    不固定的模型架构 — 根据硬件 + 任务 + 预训练模型动态装配。

    组装规则（优先级从高到低）:
      1. model_spec（预训练模型架构）→ 优先按预训练模型调整维度
      2. 硬件约束 → 作为上限保护，防止超出硬件承受能力
      3. 任务类型 → 影响模块选择

    硬件驱动组装（无 model_spec 时）:
      有GPU → 使用 MultiHeadAttention (8头, 512D)
      无GPU → 使用 LSTM + 轻量 SelfAttention (2头, 128D)
      RAM > 8G  → 加 Mixture of Experts (4 experts)
      RAM < 4G  → 最小编码: Embedding → LSTM → Linear
      有NPU    → 加 OpenVINO 推理加速
      摄像头   → 加 ConvEncoder 视觉前置
      麦克风   → 加 AudioFFT 音频前置

    模型驱动组装（有 model_spec 时）:
      预训练 d_model=1024 + RAM=8G → d_model=512（硬件上限内最大降维）
      预训练 n_heads=16 → n_heads=8（按比例缩放）
      预训练 vocab=248K → vocab=min(248K, 硬件上限)
      预训练 n_layers=24 → core_encoder 扩展为多层
    """

    def __init__(self, hardware: HardwareProfile = None, task: str = "general",
                 seed: int = 42, model_spec: dict = None):
        super().__init__()
        self.hardware = hardware or self._detect_hardware()
        self.task = task
        self.seed = seed
        self.model_spec = model_spec
        # [P274] 无参构造（bootstrap_adapter L679 轻量壳）保护：None → {}，避免 L515 崩溃
        model_spec = model_spec or {}
        # [KV策略] 统一配置默认值（configs/model/kv_cache_strategy.yaml），model_spec 优先覆盖
        try:
            from common.L2_0_tools.kv_cache import load_kv_cache_strategy
            self._kv_strategy_defaults = load_kv_cache_strategy().get("default", {}) or {}
        except Exception as e:  # noqa: BLE001
            _logger.warning("__init__ 执行失败: %s", e)
            self._kv_strategy_defaults = {}
        # [P229] 意图注入链路配置（标准层→四头处理层→认知意识矩阵，默认关闭零回归）
        self._init_intent_injection(model_spec)
        # [P235] 全脑训练接入（TrainableComponent 协议 + 注意力先验权重）
        self._init_trainable_component(model_spec)

        # ── 硬件能力上限（保护性约束）──
        # [2026-07-18 解限] 保留预训练模型完整维度，避免 SVD 降维丢失信息
        # [2026-07-18 再平衡] vocab 100000→50000 避免 embedding 层过大导致 CPU 训练 OOM
        # [2026-07-28 修复] Intel Arc / AMD GPU 应被识别为 GPU
        # [补丁12 P0-2] 上限配置化：替代硬编码，词表上限放开（覆盖 Qwen 151936/248320）

        # 判断是否为有效 GPU（NVIDIA / Intel Arc / AMD 独显）
        has_gpu = (
            self.hardware.gpu_type in ("nvidia", "intel_arc", "amd")
            and self.hardware.gpu_mem_mb > 1024
        )

        # [补丁12 P0-2] 架构上限配置驱动（architecture_limits.yaml；L8 回退安全缺省）
        try:
            from common.L1_0_definitions.config.architecture_limits import get_limits
            _lim = get_limits()
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("__init__ 执行失败: %s", e)
            _lim = {"max_d_model": 1024, "max_vocab_cpu": 200000,
                    "max_vocab_gpu": 300000, "max_layers": 6}
        hw_max_d_model = int(_lim.get("max_d_model", 1024))
        hw_max_vocab = int(_lim.get("max_vocab_gpu", 300000)) if has_gpu \
            else int(_lim.get("max_vocab_cpu", 200000))
        # [P228] 层数上限配置驱动（去掉硬编码24），内存预算兜底
        # 28层Qwen3-0.6B FP32约4GB，31GB RAM+16GB显存可容纳；保守上限64防异常配置
        _cfg_max_layers = int(_lim.get("max_layers", 24))
        _mem_budget_layers = max(1, int((self.hardware.ram_mb or 8000) / 350))  # 每层约350MB预算
        hw_max_layers = max(1, min(_cfg_max_layers, _mem_budget_layers, 64))
        # [P233] KV缓存窗口上限：max_kv_len 配置驱动 + 内存预算兜底（自适应联动）
        # 每 token/层 KV 字节估算：2(K+V) × num_kv_heads × head_dim × 4B(FP32 保守)
        _cfg_max_kv = int(_lim.get("max_kv_len", 2048))
        _spec_kv_heads = max(1, int(model_spec.get("num_kv_heads", 8) or 8))
        _spec_head_dim = max(1, int(model_spec.get("head_dim", 64) or 64))
        _spec_n_layers = max(1, int(model_spec.get("n_layers", 24) or 24))
        _kv_per_token_est = max(1, 2 * _spec_kv_heads * _spec_head_dim * 4)  # 字节/token/层
        # KV 内存预算 = 10% 可用内存；窗口 = 预算 / (每token字节 × 层数)
        _kv_budget_bytes = max(64 * 1024 * 1024, int((self.hardware.ram_mb or 8000) * 0.10 * 1024 * 1024))
        _mem_budget_kv = max(64, int(_kv_budget_bytes / max(1, _kv_per_token_est * _spec_n_layers)))
        hw_max_kv_len = max(1, min(_cfg_max_kv, _mem_budget_kv, 65536))
        self._hw_max_kv_len = hw_max_kv_len

        # ── 硬件驱动基线（无 model_spec 时的原始逻辑）──
        # [P0-fix 2026-07-30] 修复 d_model 降级问题
        # 原因: 8GB RAM 档位 d_model=128, 导致 transformer 语言能力极度不足
        # 修复: 提高各档位 d_model 下限, 与 dimension.yaml four_head 配置对齐
        if has_gpu:
            # Intel Arc / NVIDIA / AMD 独显 → 高档配置
            hw_d_model = 512
            hw_n_heads = 8
            _logger.info(f"GPU 档位识别: {self.hardware.gpu_type} → d_model={hw_d_model}, n_heads={hw_n_heads}")
        elif self.hardware.gpu_type == "intel_integrated" or (self.hardware.gpu_type != "none" and self.hardware.gpu_mem_mb > 0):
            # Intel 集显或其他低端 GPU → 中高档配置
            hw_d_model = 384
            hw_n_heads = 6
        elif self.hardware.ram_mb > 16000:
            hw_d_model = 512   # 16GB+ RAM 无 GPU → 高档 (足够支撑512维)
            hw_n_heads = 8
        elif self.hardware.ram_mb >= 8000:
            hw_d_model = 384   # 8GB+ RAM 无 GPU → 中高档 (原256→384)
            hw_n_heads = 6
        elif self.hardware.ram_mb > 4000:
            hw_d_model = 256   # 4GB+ RAM → 中档 (原128→256, 最低可用门槛)
            hw_n_heads = 4
        else:
            hw_d_model = 128   # 极低资源 → 最低可用 (原64→128)
            hw_n_heads = 2

        # [补丁12 P0-1] 记录硬件基线 d_model，供 assemble_from_fingerprint 硬件自适降维复用
        self._hw_d_model = hw_d_model

        hw_vocab_size = min(500 + self.hardware.ram_mb // 100, 8192)

        # [P1-fix 2026-07-30] 词表对齐: 确保不低于已加载 tokenizer 的实际词表大小
        # 避免出现 tokenizer 有 6487 token 但模型 embedding 只有 4096 的截断问题
        try:
            _tok = get_tokenizer()
            _tok_vocab_size = _tok.vocab_size
            hw_vocab_size = max(hw_vocab_size, _tok_vocab_size)
        except Exception as e:  # noqa: BLE001
            handle_init_error("assembling_model", e, logger=_logger)
            _logger.warning("__init__ 执行失败: %s", e)

        # [2026-07-28 修复] GPU 档位应有更大词表
        if has_gpu:
            hw_vocab_size = max(min(8192, hw_max_vocab), hw_vocab_size)  # GPU: 至少覆盖已加载词表

        # ── 模型驱动组装：如果有 model_spec，优先按预训练模型调整 ──
        if model_spec and isinstance(model_spec, dict):
            spec_d_model = model_spec.get("d_model", 0)
            spec_n_heads = model_spec.get("n_heads", 0)
            spec_vocab = model_spec.get("vocab_size", 0)
            spec_n_layers = model_spec.get("n_layers", 1)
            # [P226] 保存 GQA 和 RoPE 参数为实例属性，避免闭包引用问题
            _spec_n_heads = model_spec.get("n_heads", 0)
            self._spec_num_kv_heads = model_spec.get("num_kv_heads", _spec_n_heads or 8)
            self._spec_rope_freq_base = model_spec.get("rope_freq_base", 10000.0)
            self._spec_ff_dim = model_spec.get("feed_forward_length", (spec_d_model or 512) * 4)
            # [P227] 架构变体参数：tie_embeddings/attention_bias/qk_norm
            self._spec_tie_embeddings = model_spec.get("tie_embeddings", True)
            self._spec_attention_bias = model_spec.get("attention_bias", True)
            self._spec_has_qk_norm = model_spec.get("has_qk_norm", False)
            # [P228] 循环维度：Q头维度翻倍时用循环替代（q_dim/d_model）
            _q_dim = model_spec.get("q_dim", spec_d_model)
            self._spec_q_dim = int(_q_dim) if _q_dim else None
            self._spec_num_cycles = max(1, int(model_spec.get("num_cycles",
                max(1, (_q_dim + spec_d_model - 1) // spec_d_model) if spec_d_model > 0 else 1)))
            # [P231] KV 缓存位宽配置（32=FP32不量化/16/8/4），默认不量化零回归
            self._spec_kv_cache_bits = int(model_spec.get("kv_cache_bits", 32) or 32)
            # [P232] 稀疏缓存策略：full=全保留 / window=滑动窗口+锚点 / dynamic=分数驱动top-k（LSA 思想）
            # 默认值收敛到统一策略配置（configs/model/kv_cache_strategy.yaml），model_spec 优先
            _kv_def = getattr(self, '_kv_strategy_defaults', None) or {}
            self._spec_kv_policy = str(model_spec.get(
                "kv_cache_policy", _kv_def.get("policy", "full")) or "full")
            # [P233] 窗口 = min(spec指定, max_kv_len 配置/内存预算自适应上限)
            _spec_win = max(2, int(model_spec.get(
                "kv_cache_window", _kv_def.get("window", 2048)) or 2048))
            self._spec_kv_window = min(_spec_win, int(getattr(self, '_hw_max_kv_len', _spec_win) or _spec_win))
            self._spec_kv_anchor = bool(model_spec.get(
                "kv_cache_anchor", _kv_def.get("anchor", True)))
            self._spec_kv_landmark = max(1, int(model_spec.get(
                "kv_cache_landmark_interval", _kv_def.get("landmark_interval", 128)) or 128))
            self._spec_kv_compress = bool(model_spec.get("kv_cache_compress", False))

            if spec_d_model > 0:
                if spec_d_model <= hw_max_d_model:
                    self.d_model = spec_d_model
                else:
                    # 降维到硬件上限，但保持 2 的幂次
                    target = hw_max_d_model
                    while target > spec_d_model // 4 and target > hw_d_model:
                        if spec_d_model % target == 0:
                            break
                        target -= 64
                    self.d_model = max(target, hw_d_model)
                    _logger.info(
                        "模型驱动组装: d_model %d → %d (硬件上限 %d)",
                        spec_d_model, self.d_model, hw_max_d_model,
                    )
            else:
                self.d_model = hw_d_model

            if spec_n_heads > 0:
                # 确保能整除 d_model
                candidate = min(spec_n_heads, self.d_model // 16)
                while candidate > 0 and self.d_model % candidate != 0:
                    candidate -= 1
                self.n_heads = max(candidate, 1)
            else:
                self.n_heads = hw_n_heads

            if spec_vocab > 0:
                self.vocab_size = min(spec_vocab, hw_max_vocab)
            else:
                self.vocab_size = hw_vocab_size

            # [2026-07-18] n_layers 平衡点：保留深度但避免内存爆炸
            # 24层完整 Qwen → 11亿参数 + 内存崩溃；6层 → 1.5亿参数 + 稳定运行
            # 后续可通过 layer_compression 或蒸馏逐步增加深度
            # [补丁12 P0-2] hw_max_layers 配置驱动（默认 6，L23 硬约束）
            self.n_layers = max(1, min(spec_n_layers, hw_max_layers))
        else:
            # [P0-fix 2026-07-30] 无 model_spec 时也使用合理默认值
            # 原始: n_layers=1 (单层, 无语言能力)
            # 修复: 根据硬件档位分配层数, 与 dimension.yaml 对齐
            self.d_model = hw_d_model
            self.n_heads = hw_n_heads
            self.vocab_size = hw_vocab_size
            self.n_layers = 6 if self.hardware.ram_mb > 4000 else 3

        # [P226] 无 model_spec 时的默认值
        if not hasattr(self, '_spec_num_kv_heads'):
            self._spec_num_kv_heads = self.n_heads
        if not hasattr(self, '_spec_rope_freq_base'):
            self._spec_rope_freq_base = 10000.0
        if not hasattr(self, '_spec_ff_dim'):
            self._spec_ff_dim = self.d_model * 4
        if not hasattr(self, '_spec_tie_embeddings'):
            self._spec_tie_embeddings = True
        if not hasattr(self, '_spec_attention_bias'):
            self._spec_attention_bias = True
        if not hasattr(self, '_spec_has_qk_norm'):
            self._spec_has_qk_norm = False
        if not hasattr(self, '_spec_num_cycles'):
            self._spec_num_cycles = 1
        if not hasattr(self, '_spec_kv_cache_bits'):
            self._spec_kv_cache_bits = 32
        if not hasattr(self, '_spec_kv_policy'):
            self._spec_kv_policy = 'full'
        if not hasattr(self, '_spec_kv_window'):
            self._spec_kv_window = 2048
        if not hasattr(self, '_spec_kv_anchor'):
            self._spec_kv_anchor = True
        if not hasattr(self, '_spec_kv_landmark'):
            self._spec_kv_landmark = 128
        if not hasattr(self, '_spec_kv_compress'):
            self._spec_kv_compress = False

        # [P226] 根据 model_spec 架构类型选择注意力机制
        # 标准 Transformer 架构(Qwen/Llama/GPT/Mistral)使用标准 MultiheadAttention + RMSNorm
        # 自定义/认知架构使用 FourHeadAttention + LayerNorm
        _standard_archs = ('qwen', 'llama', 'gpt', 'mistral', 'gemma', 'phi', 'deepseek')
        self._use_standard_attention = bool(
            model_spec and isinstance(model_spec, dict) and (
                model_spec.get('attention_type') == 'standard'
                or model_spec.get('arch_family', '').lower() in _standard_archs
                or model_spec.get('source', '').lower().startswith(tuple(_standard_archs))
            )
        )
        if self._use_standard_attention:
            _logger.info("[P226] 检测到标准 Transformer 架构，使用 MultiheadAttention + RMSNorm")
        else:
            _logger.info("[P226] 使用自定义认知架构 FourHeadAttention + LayerNorm")

        self.sensory_dim = self.d_model * 2

        # [P274 统一词表] 全脑语言侧恒用 unified char 2048（P94/补丁5 定案）
        # 禁止 model_spec/fingerprint 的 BPE 大词表（如语言模型树 qwen_bpe 50000）
        # 泄漏进运行时 embedding/lm_head，造成 bridge(2048) 与 SAM(BPE) 词表分叉、
        # 训练成果不可共享、路径 B 输出 BPE 碎片。L8 降级：失败保持 hw/spec 装配值。
        try:
            from common.L1_0_definitions.config.vocab_config import (
                get_vocab_capacity)
            _unified_vocab = get_vocab_capacity()
            if _unified_vocab > 0:
                self.vocab_size = int(_unified_vocab)
        except Exception as e:  # noqa: BLE001
            handle_init_error("assembling_model", e, logger=_logger)
            _logger.warning("__init__ 执行失败: %s", e)

        layers = nn.ModuleDict()
        layers["embedding"] = nn.Embedding(self.vocab_size, self.d_model)

        if self.hardware.camera_available:
            mmproj_path = self._find_mmproj_path()
            if mmproj_path is not None and self.d_model >= 1024:
                try:
                    from common.L4_1_models.vision.qwen_vl_encoder import QwenVLVisualEncoder
                    layers["vision_encoder"] = QwenVLVisualEncoder(
                        image_size=384,
                        patch_size=16,
                        vision_dim=768,
                        n_layers=12,
                        n_heads=12,
                        d_model=self.d_model,
                    )
                    self._vision_encoder_type = "qwen_vl"
                    self._mmproj_path = mmproj_path
                except Exception as e:  # noqa: BLE001
                    handle_init_error("assembling_model", e, logger=_logger)
                    _logger.warning("__init__ 执行失败: %s", e)
                    layers["vision_encoder"] = nn.Sequential(
                        nn.Conv2d(3, 16, 3, stride=2, padding=1),
                        nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)),
                        nn.Flatten(), nn.Linear(16 * 16, self.sensory_dim),
                    )
                    self._vision_encoder_type = "simple"
            else:
                layers["vision_encoder"] = nn.Sequential(
                    nn.Conv2d(3, 16, 3, stride=2, padding=1),
                    nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)),
                    nn.Flatten(), nn.Linear(16 * 16, self.sensory_dim),
                )
                self._vision_encoder_type = "simple"

        if self.hardware.mic_available:
            layers["audio_encoder"] = nn.Sequential(
                nn.Conv1d(1, 32, kernel_size=8, stride=4),
                nn.ReLU(), nn.AdaptiveAvgPool1d(32),
                nn.Flatten(), nn.Linear(1024, self.sensory_dim),
            )
            # [音频桥·合并 2026-11-10] 波形前端只产"波形→感知维"，再归一到
            # 256 维听觉潜空间，与 mel 前端共用同一个注入门控（不再直加 emb）。
            layers["audio_wave_proj"] = nn.Linear(self.sensory_dim, AUDIO_LATENT_DIM)

        # [音频桥·合并 2026-11-10] 唯一表征：声学 → 256 维 auditory latent。
        # 合并前并存两套（本层原输出 d_model 后固定 0.1 直加；P543 §二 为 256→
        # multi_source_proj→可学习门控→workspace），属重复实现（规则 F）。
        # 合并后只保留一条 256 表征：mel→adapter；波形→audio_encoder→wave_proj；
        # latent 以 detach 写入 SharedLatentSpace["auditory_latent"]（补齐旧路
        # 全仓唯一缺失的写入方）。无条件构建：mic=False 时收到声学帧也不静默丢。
        layers["audio_mel_adapter"] = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=(1, 1)),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 8)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 8, AUDIO_LATENT_DIM),
        )
        # 256 → d_model：把 latent 投到语言 embedding 空间（对齐项也在这一层输出上算）
        layers["audio_latent_proj"] = nn.Linear(AUDIO_LATENT_DIM, self.d_model)
        # 门控初值 -2.0（sigmoid≈0.12），沿用 P177/P543 安全闸设计：
        # 启用即生效但初始近零，靠对齐训练把权重学上去，不再用固定 0.1 幅度。
        self.audio_latent_gate = nn.Parameter(torch.tensor(-2.0))

        self.d_k = max(16, self.d_model // self.n_heads)
        try:
            from common.L4_1_models.transformer.four.head.compat import (
                FourHeadAttention,
            )
            _has_four_head = True
        except Exception as e:  # noqa: BLE001
            handle_init_error("assembling_model", e, logger=_logger)
            _logger.warning("__init__ 执行失败: %s", e)
            _has_four_head = False

        # [P226] 标准模式需要 RMSNorm（在层创建前导入）
        try:
            from common.L4_1_models.transformer.components.components import RMSNorm as _RMSNorm
        except Exception as e:  # noqa: BLE001
            handle_init_error("assembling_model", e, logger=_logger)
            _logger.warning("__init__ 执行失败: %s", e)
            _RMSNorm = nn.LayerNorm

        if self.hardware.gpu_type != "none" or self.hardware.ram_mb > 4000:
            # [P226] 保存到局部变量，避免闭包中 self 属性的延迟绑定问题
            _local_num_kv_heads = self._spec_num_kv_heads
            _local_rope_base = self._spec_rope_freq_base
            _local_ff_dim = getattr(self, '_spec_ff_dim', self.d_model * 4)
            _local_attention_bias = getattr(self, '_spec_attention_bias', True)
            _local_has_qk_norm = getattr(self, '_spec_has_qk_norm', False)
            _local_num_cycles = getattr(self, '_spec_num_cycles', 1)
            _local_q_dim = getattr(self, '_spec_q_dim', None)
            # [P228-opt14] Qwen全系FFN无bias（SwiGLU），避免随机bias注入破坏权重语义
            _local_ffn_bias = getattr(self, '_spec_ffn_bias', False)
            def _make_encoder_layer():
                return nn.ModuleDict({
                    "fha": (
                        FourHeadAttentionStandard(
                            d_model=self.d_model, num_heads=self.n_heads,
                            num_kv_heads=_local_num_kv_heads,
                            dropout=0.1,
                            bias=_local_attention_bias,
                            rope_base=_local_rope_base,
                            qk_norm=_local_has_qk_norm,
                            num_cycles=_local_num_cycles,
                            q_dim=_local_q_dim,
                            kv_cache_bits=getattr(self, '_spec_kv_cache_bits', 32),
                            kv_cache_policy=getattr(self, '_spec_kv_policy', 'full'),
                            kv_cache_window=getattr(self, '_spec_kv_window', 2048),
                            kv_cache_anchor=getattr(self, '_spec_kv_anchor', True),
                            kv_cache_landmark_interval=getattr(self, '_spec_kv_landmark', 128),
                            kv_cache_compress=getattr(self, '_spec_kv_compress', False),
                        )
                        if self._use_standard_attention
                        else (
                            FourHeadAttention(d_model=self.d_model, d_k=self.d_k, num_heads=self.n_heads, dropout=0.1, intent_observe_only=True)
                            if _has_four_head
                            else nn.MultiheadAttention(self.d_model, self.n_heads, batch_first=True)
                        )
                    ),
                    "norm1": (_RMSNorm(self.d_model) if self._use_standard_attention else nn.LayerNorm(self.d_model)),
                    "ff1": nn.Linear(self.d_model, _local_ff_dim, bias=_local_ffn_bias),
                    "gate_proj": nn.Linear(self.d_model, _local_ff_dim, bias=_local_ffn_bias),
                    "act": nn.SiLU(),  # [P228-opt9] Qwen全系列(SwiGLU)用SiLU
                    "ff2": nn.Linear(_local_ff_dim, self.d_model, bias=_local_ffn_bias),
                    "norm2": (_RMSNorm(self.d_model) if self._use_standard_attention else nn.LayerNorm(self.d_model)),
                    "dropout": nn.Dropout(0.1),
                })

            if self.n_layers > 1:
                layers["core_encoder"] = nn.ModuleList([
                    _make_encoder_layer() for _ in range(self.n_layers)
                ])
            else:
                layers["core_encoder"] = _make_encoder_layer()

            layers["core_stack_depth"] = nn.ModuleDict({
                "gate": nn.Linear(self.d_model, self.d_model),
                "act": nn.GELU(),
            })
        else:
            layers["lstm"] = nn.LSTM(self.d_model, self.d_model, batch_first=True)
            if self.n_heads > 1:
                layers["self_attn"] = nn.MultiheadAttention(
                    self.d_model, self.n_heads, batch_first=True
                )

        if self.hardware.ram_mb > 8000:
            # [P1-fix 2026-07-30] 使用新版稀疏MoE替换旧版内嵌moe_gate
            # 旧版: 所有专家全计算 + softmax均值 (无稀疏激活)
            # 新版: router + top_k + 负载均衡 (能者上庸者下)
            from common.L4_1_models.transformer.mix.of.experts import MixtureOfExperts
            n_experts = min(4, max(2, self.hardware.ram_mb // 4000))
            top_k = min(2, n_experts)
            layers["moe"] = MixtureOfExperts(
                input_dim=self.d_model,
                hidden_dim=self.d_model * 4,
                output_dim=self.d_model,
                num_experts=n_experts,
                top_k=top_k,
                noise_std=0.1,
                aux_loss_weight=0.01,
            )
            _logger.info(
                "MoE 集成: %d 专家, top_k=%d (稀疏激活)",
                n_experts, top_k,
            )

        # [2026-08-31] output_norm（RMSNorm，Qwen2.5最终层归一化）
        from common.L4_1_models.transformer.components.components import RMSNorm
        layers["output_norm"] = RMSNorm(self.d_model)

        layers["lm_head"] = nn.Linear(self.d_model, self.vocab_size)
        # [P227] tie_embeddings: lm_head与embedding共享权重（Qwen2.5标准）
        if getattr(self, '_spec_tie_embeddings', True):
            layers["lm_head"].weight = layers["embedding"].weight

        # 认知→语言投影：将认知状态(256D)映射到语言模型的嵌入空间(d_model)
        layers["cognitive_to_language"] = nn.Linear(256, self.d_model)

        # [P0-fix 2026-07-29] hidden→cognitive 可训练投影层
        # 用途: 训练时 deep_transformer/全脑组件输出的 hidden 维度(可能是 d_model=1024)
        #       与 cognitive_to_language 输入维度(256)不匹配,
        #       原方案粗暴截断丢失信息, 此处改为可训练 Linear 投影
        # 该层会随训练逐步学会把"全脑语义特征"投影到"语言中枢认知空间"
        # 输入维度惰性推断: 首次 forward 时根据实际 hidden dim 注册
        # 此处先注册一个 placeholder, 在 _ensure_hidden_proj() 中按需重建
        layers["hidden_to_cognitive"] = nn.Linear(256, 256)  # 默认 identity 兼容
        self._hidden_proj_in_dim = 256  # 实际输入维度,首次使用时更新

        # 感知编解码器 — SensoryCodecMixin / SensoryTrainerMixin 需要
        layers["sensory_encoder"] = nn.Sequential(
            nn.Linear(self.sensory_dim, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        layers["sensory_decoder"] = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.sensory_dim),
        )
        self.recon_criterion = nn.MSELoss()

        self.layers = layers

        # 属性代理 — Mixin 通过 self.sensory_encoder 访问
        self.sensory_encoder = layers["sensory_encoder"]
        self.sensory_decoder = layers["sensory_decoder"]

        try:
            from common.L4_1_models.snn.processor import SNNProcessor
            self.snn = SNNProcessor(time_steps=10)
            _logger.info("SNNProcessor 已接入 (vision/temporal/generic)")
        except Exception as e:  # noqa: BLE001
            handle_init_error("assembling_model", e, logger=_logger)
            _logger.warning("SNNProcessor 不可用: %s", e)
            self.snn = None

        self.architecture_spec = {
            "d_model": self.d_model, "n_heads": self.n_heads,
            "vocab_size": self.vocab_size, "sensory_dim": self.sensory_dim,
            "n_layers": self.n_layers,
            "hardware": {
                "cpu_cores": self.hardware.cpu_cores, "ram_mb": self.hardware.ram_mb,
                "gpu": self.hardware.gpu_type, "npu": self.hardware.npu_available,
                "camera": self.hardware.camera_available, "mic": self.hardware.mic_available,
            },
            "layers": list(layers.keys()),
            "total_params": sum(p.numel() for p in self.parameters()),
            "assembly_mode": "model_driven" if model_spec else "hardware_driven",
            "model_spec": model_spec,
            "vision_encoder_type": getattr(self, '_vision_encoder_type', 'simple'),
        }

        # [P182] 循环Transformer初始化 + RoPE频率张量
        self._init_loop_transformer(num_loops=4, adaptive_loops=True, max_loops=8)
        head_dim = max(16, self.d_model // self.n_heads)
        self.freq_cis = self._build_freq_cis(self.max_seq_len if hasattr(self, 'max_seq_len') else 512, head_dim)

        # [P183] 多模型权重管理器初始化
        self._init_weight_manager()

    # ------------------------------------------------------------------ #
    #  Phase 3: 架构驱动装配 — 从指纹自动配置模型超参
    # ------------------------------------------------------------------ #

    # [P168] 架构装配组已提取到 model_assemble_mixin.py

    @staticmethod
    def _kv_cache_len(past_key_values):
        """[P230] 从缓存推导已处理 token 数（取首个非空层的 K 序列长度）"""
        if past_key_values is None:
            return 0
        for _kv in past_key_values:
            if _kv is not None and _kv[0] is not None:
                return _kv[0].shape[2]
        return 0

    @staticmethod
    def _kv_cache_len(past_key_values):
        """[P230] 从缓存推导已处理 token 数（取首个非空层的 K 序列长度）"""
        if past_key_values is None:
            return 0
        for _kv in past_key_values:
            if _kv is not None and _kv[0] is not None:
                return _kv[0].shape[2]
        return 0

    # [P168] forward 组已提取到 model_forward_mixin.py

    # [P168] 尾部方法组已提取到 model_tail_mixin.py





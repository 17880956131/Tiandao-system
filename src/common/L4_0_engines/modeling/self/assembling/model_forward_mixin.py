# -*- coding: utf-8 -*-
"""
SelfAssemblingModel 前向 Mixin — P168 代码长度治理提取

从 model.py 提取：forward / lm_forward / encode_sensory / decode_sensory / _ensure_hidden_proj
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("SelfAssemblingModel")


class SelfForwardMixin:
    """自装配模型前向 Mixin：forward + lm_forward + 感官编码"""

    def forward(self, x, sensory_context=None, audio_context=None,
                consciousness_state=None, return_hidden=False,
                past_key_values=None, use_cache=False, return_aux=False):
        emb = self.layers["embedding"](x)
        new_past_key_values = None  # KV cache 输出（增量推理）

        if "vision_encoder" in self.layers and sensory_context is not None:
            if isinstance(sensory_context, np.ndarray):
                sensory_context = torch.from_numpy(sensory_context).float()
            vis_type = getattr(self, '_vision_encoder_type', 'simple')
            if vis_type == "qwen_vl":
                if sensory_context.dim() == 2:
                    sensory_context = sensory_context.unsqueeze(0).unsqueeze(0)
                    sensory_context = sensory_context.expand(-1, 3, -1, -1)
                elif sensory_context.dim() == 3:
                    sensory_context = sensory_context.unsqueeze(0)
                if sensory_context.shape[1] != 3:
                    sensory_context = sensory_context.permute(0, 3, 1, 2) if sensory_context.shape[-1] == 3 else sensory_context
                sensory_context = torch.nn.functional.interpolate(
                    sensory_context, size=(384, 384), mode='bilinear', align_corners=False
                )
                vis_tokens = self.layers["vision_encoder"](sensory_context)
                vis_emb = vis_tokens.mean(dim=1)
                emb = emb + 0.1 * vis_emb.unsqueeze(1)
            else:
                # 区分原始图像 vs 特征向量
                # 特征向量: 1D [D] 或 2D [B, D]，D通常是64/128/256
                # 原始图像: 3D [H, W, C] 或 4D [B, H, W, C]
                sc_dim = sensory_context.dim()
                if sc_dim <= 2:
                    # 特征向量 → 直接投影到 d_model，跳过 Conv2d
                    if not hasattr(self, '_vis_feat_proj'):
                        _in_dim = sensory_context.shape[-1] if sensory_context.shape[-1] > 0 else self.d_model
                        self._vis_feat_proj = nn.Linear(_in_dim, self.d_model).to(emb.device)
                    vis_emb = self._vis_feat_proj(sensory_context)  # [B, d_model]
                    emb = emb + 0.1 * vis_emb.unsqueeze(1)
                elif sc_dim == 3:
                    # 原始图像 [H, W, C] → 通过 Conv2d
                    if sensory_context.shape[-1] != 3:
                        sensory_context = sensory_context.permute(2, 0, 1)
                    vis = self.layers["vision_encoder"](sensory_context.unsqueeze(0))
                    emb = emb + 0.1 * vis.unsqueeze(1)

        snn_features = None
        if self.snn is not None:
            # [2026-07-31 P0-fix] SNN(脉冲神经网络)基于numpy实现,无法参与梯度回传
            # 用 torch.no_grad() 明确隔离,避免:
            #   1. detach().cpu().numpy() 隐式断开梯度(虽然只影响SNN偏置,不影响主梯度流)
            #   2. except Exception: pass 静默吞异常(违反硬约束)
            # SNN输出作为detached常数偏置注入主路径,主梯度流(emb→core_encoder→hidden→lm_head)全程tensor
            with torch.no_grad():
                if sensory_context is not None:
                    try:
                        sensory_np = sensory_context if isinstance(sensory_context, np.ndarray) else sensory_context.detach().cpu().numpy()
                        vision_spikes = self.snn.process_vision_data(sensory_np)
                        snn_features = vision_spikes.mean(axis=0).flatten()[:self.d_model]
                    except Exception as _snn_err:
                        logger.debug("SNN视觉处理失败(不影响主梯度流): %s", _snn_err)
                if audio_context is not None:
                    try:
                        audio_np = audio_context if isinstance(audio_context, np.ndarray) else audio_context.detach().cpu().numpy()
                        audio_spikes = self.snn.process_temporal_data(audio_np)
                        snn_audio = audio_spikes.mean(axis=0).flatten()[:self.d_model // 2]
                        if snn_features is not None:
                            snn_features = np.concatenate([snn_features, snn_audio])
                        else:
                            snn_features = snn_audio
                    except Exception as _snn_err:
                        logger.debug("SNN音频处理失败(不影响主梯度流): %s", _snn_err)

        # [音频桥·合并 2026-11-10] 音频入图只保留一条通路。
        #
        # 合并前并存两套：①本 mixin 里 mel→d_model→`emb + 0.1*audio_emb` 直加；
        # ②P543 §二 auditory_latent(256)→multi_source_proj→sigmoid 门控→workspace。
        # 同一份声学输入、两种维度语义、两种权重机制、两个注入点 = 重复实现。
        #
        # 合并后：
        #   表征：mel → audio_mel_adapter → latent 256
        #         波形 → audio_encoder → audio_wave_proj → latent 256
        #   门控：emb += sigmoid(audio_latent_gate) * audio_latent_proj(latent)
        #         初值 -2.0（≈0.12），沿用 P177/P543 安全闸，不再硬编码 0.1。
        #   喂料：latent 以 detach 写入 SharedLatentSpace["auditory_latent"]，
        #         使 assembler → multi_source_inputs["auditory"] 有真实来源
        #         （此前该 key 全仓无写入方，旧路因此永远取不到料）。
        _audio_emb_for_align = None
        _auditory_latent = None
        if audio_context is not None:
            try:
                _aud = audio_context
                if isinstance(_aud, np.ndarray):
                    _aud = torch.from_numpy(_aud).float()
                _aud = _aud.to(emb.device)
                _is_mel = (_aud.dim() >= 3 and int(_aud.shape[-2] if _aud.dim() == 4
                                                   else _aud.shape[1]) > 1
                           and "audio_mel_adapter" in self.layers)
                if _is_mel:
                    if _aud.dim() == 3:  # [B, n_mels, T] → [B, 1, n_mels, T]
                        _aud = _aud.unsqueeze(1)
                    _auditory_latent = self.layers["audio_mel_adapter"](_aud)  # [B, 256]
                elif "audio_encoder" in self.layers:
                    # 波形 → [batch, channels, length]（Conv1d 期望）
                    if _aud.dim() == 1:
                        _aud = _aud.unsqueeze(0).unsqueeze(0)
                    elif _aud.dim() == 2:
                        _aud = _aud.unsqueeze(1)
                    _auditory_latent = self.layers["audio_wave_proj"](
                        self.layers["audio_encoder"](_aud))  # [B, 256]
                if _auditory_latent is not None:
                    if _auditory_latent.dim() == 1:
                        _auditory_latent = _auditory_latent.unsqueeze(0)
                    if _auditory_latent.shape[0] != emb.shape[0]:
                        # batch 不一致（单条采集 vs 语言批次）→ 取首条广播
                        _auditory_latent = _auditory_latent[:1].expand(emb.shape[0], -1)
                    _audio_emb_for_align = self.layers["audio_latent_proj"](
                        _auditory_latent)  # [B, d_model]
                    emb = emb + torch.sigmoid(self.audio_latent_gate) * \
                        _audio_emb_for_align.unsqueeze(1)
                    try:
                        from common.L3_0_base.base.trainer.brain_region_base import (
                            SharedLatentSpace,
                        )
                        # detach 是刻意的：总线是进程级静态容器，存 live 图会
                        # 跨步累积计算图；语言图内部用上面那条 live 通路拿梯度。
                        SharedLatentSpace.set_latent(
                            "auditory_latent", _auditory_latent.detach())
                    except Exception as _bus_err:  # noqa: BLE001
                        logger.debug("auditory_latent 写入总线失败: %s", _bus_err)
            except Exception as _aud_err:
                # [2026-07-31 P0-fix] 不再静默吞异常,记录日志以便诊断
                logger.debug("音频编码器处理失败(不影响主梯度流): %s", _aud_err)

        if "core_encoder" in self.layers:
            hidden = emb
            new_past_key_values = [] if (use_cache or past_key_values is not None) else None
            # [P182] 使用循环Transformer前向传播（支持StandardTransformerBlock和旧ModuleDict）
            mask = torch.triu(torch.full((hidden.shape[1], hidden.shape[1]), float("-inf"), device=hidden.device), diagonal=1)
            # [P230] KV缓存增量推理：standard层(FourHeadAttentionStandard)支持时只算新token
            # [P232] 全局位置追踪：稀疏截断后缓存长度≠全局长度，RoPE 偏移必须用全局位置
            if use_cache or past_key_values is not None:
                if past_key_values is None:
                    _past_len = 0
                    self._kv_global_len = hidden.shape[1]  # 新会话：预填充长度
                else:
                    # [P418] 跨调用/跨轮：一律用缓存实际长度兜底（防 _kv_global_len 残留污染）
                    _past_len = self._kv_cache_len(past_key_values)
                    self._kv_global_len = _past_len + hidden.shape[1]
                hidden, new_past_key_values = self._forward_loop(
                    hidden, self.freq_cis, mask,
                    past_key_values=past_key_values,
                    use_cache=True, past_len=_past_len,
                )
            else:
                self._kv_global_len = 0
                hidden = self._forward_loop(hidden, self.freq_cis, mask)
            # [P228-opt15] core_stack_depth gate为随机初始化参数，standard模式(加载第三方权重)必须禁用
            if "core_stack_depth" in self.layers and not self._use_standard_attention:
                gate = torch.sigmoid(self.layers["core_stack_depth"]["gate"](hidden))
                hidden = hidden * gate
        elif "core_encoder" in self.layers and isinstance(
            self.layers["core_encoder"], (dict, nn.ModuleDict)
        ):
            enc = self.layers["core_encoder"]
            fha = enc["fha"]
            if hasattr(fha, "W_Q"):
                cs = None
                if consciousness_state is not None:
                    cs = consciousness_state
                attn_res = fha(emb, consciousness_state=cs)
                attn_out = attn_res.output if hasattr(attn_res, "output") else attn_res
            elif hasattr(fha, "_inner") or "FourHeadAttention" in type(fha).__name__:
                attn_out = fha(emb)
                if isinstance(attn_out, tuple):
                    attn_out = attn_out[0]
            else:
                attn_out = fha(emb, emb, emb)
                if isinstance(attn_out, tuple):
                    attn_out = attn_out[0]
            hidden = emb + enc["dropout"](attn_out)
            hidden = enc["norm1"](hidden)
            # [2026-08-31] SwiGLU FFN: output = down_proj(silu(gate_proj(x)) * up_proj(x))
            if "gate_proj" in enc:
                gate = torch.nn.functional.silu(enc["gate_proj"](hidden))
                up = enc["ff1"](hidden)
                ffn = enc["ff2"](enc["dropout"](gate * up))
            else:
                ffn = enc["ff2"](enc["dropout"](enc["act"](enc["ff1"](hidden))))
            hidden = hidden + enc["dropout"](ffn)
            hidden = enc["norm2"](hidden)
            if "core_stack_depth" in self.layers:
                gate = torch.sigmoid(self.layers["core_stack_depth"]["gate"](hidden))
                hidden = hidden * gate
        elif "core_encoder" in self.layers:
            hidden = self.layers["core_encoder"](emb)
        else:
            hidden, _ = self.layers["lstm"](emb)
            if "self_attn" in self.layers:
                attn_out, _ = self.layers["self_attn"](hidden, hidden, hidden)
                hidden = hidden + 0.1 * attn_out

        if snn_features is not None and len(snn_features) > 0:
            snn_tensor = torch.from_numpy(snn_features[:self.d_model]).float().unsqueeze(0).unsqueeze(0)
            snn_tensor = snn_tensor.to(hidden.device)
            if snn_tensor.shape[-1] < self.d_model:
                snn_tensor = F.pad(snn_tensor, (0, self.d_model - snn_tensor.shape[-1]))
            hidden = hidden + 0.05 * snn_tensor.expand_as(hidden)

        if "moe" in self.layers:
            # [P1-fix 2026-07-30] 新版稀疏MoE: router内部选择top_k专家
            # 旧版: gate=softmax(moe_gate(hidden.mean)) → 全部专家计算 → 加权求和
            # 新版: moe(hidden) → 内部router选择 → 只计算top_k专家
            moe_out = self.layers["moe"](hidden)
            hidden = hidden + 0.2 * moe_out

        # [2026-08-31] output_norm（RMSNorm，Qwen2.5最终层归一化）
        if "output_norm" in self.layers:
            hidden = self.layers["output_norm"](hidden)
        # [P229] 意图注入：标准层→四头处理层→认知意识矩阵（配置开关控制）
        if getattr(self, "_intent_injection_enabled", False):
            hidden = self._apply_intent_injection(hidden)
        logits = self.layers["lm_head"](hidden)
        # KV cache 返回（增量推理）
        has_pkv = use_cache or past_key_values is not None
        pkv_out = new_past_key_values if (has_pkv and new_past_key_values is not None) else None
        _aux = {"audio_emb": _audio_emb_for_align,
                "auditory_latent": _auditory_latent}
        if return_hidden:
            if has_pkv and pkv_out is not None:
                return (logits, hidden, pkv_out, _aux) if return_aux else (logits, hidden, pkv_out)
            return (logits, hidden, _aux) if return_aux else (logits, hidden)
        if has_pkv and pkv_out is not None:
            return (logits, pkv_out, _aux) if return_aux else (logits, pkv_out)
        return (logits, _aux) if return_aux else logits

    def lm_forward(self, x, consciousness_state=None, sensory_context=None,
                   audio_context=None, return_hidden=False,
                   past_key_values=None, use_cache=False, return_aux=False):
        """语言模型前向，透传 KV cache

        [P418] RadixCache 前缀复用的真实入口在 generate_mixin.generate：
          - 跨轮前先 longest_prefix_match 取历史 KV 作为 past_key_values
          - 生成结束后 insert_kv 存回（下一轮前缀复用）
        lm_forward 只负责把调用方传入的 past_key_values 透传给 forward，
        自身不再查询/写入 RadixCache（避免与 generate_mixin 重复的"假调用"）。
        """
        return self.forward(x, sensory_context=sensory_context,
                           audio_context=audio_context,
                           consciousness_state=consciousness_state,
                           return_hidden=return_hidden,
                           past_key_values=past_key_values,
                           use_cache=use_cache,
                           return_aux=return_aux)

    def encode_sensory(self, sensory: torch.Tensor) -> torch.Tensor:
        """感知特征 → 语言潜空间（覆盖 SensoryCodecMixin 默认实现）

        支持任意维度的sensory输入，通过lazy投影层适配到 sensory_dim。
        返回 d_model 维的语言潜空间表征。
        """
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)
        # 自适应输入投影：处理不同维度的sensory
        if sensory.shape[-1] != self.sensory_dim:
            if not hasattr(self, '_sensory_input_proj') or \
               self._sensory_input_proj.in_features != sensory.shape[-1]:
                self._sensory_input_proj = nn.Linear(
                    sensory.shape[-1], self.sensory_dim
                ).to(sensory.device)
            sensory = self._sensory_input_proj(sensory)
        latent = self.sensory_encoder(sensory)
        return latent

    def decode_sensory(self, latent: torch.Tensor) -> torch.Tensor:
        """语言潜空间 → 感知特征（覆盖 SensoryCodecMixin 默认实现）"""
        return self.sensory_decoder(latent)

    @torch.no_grad()
    def _ensure_hidden_proj(self, actual_in_dim: int) -> bool:
        """惰性重建 hidden_to_cognitive 投影层以匹配实际输入维度

        若 actual_in_dim 与当前层不一致, 重建为 Linear(actual_in_dim, 256).
        保留原权重(若维度相同)避免破坏已训练参数.
        返回 True 表示层已就绪可用.
        """
        try:
            _cur = self.layers["hidden_to_cognitive"]
            if _cur.in_features == actual_in_dim:
                return True
            # 维度不匹配, 重建
            import logging as _lg
            _lg.getLogger(__name__).info(
                "[SelfAssemblingModel] hidden_to_cognitive 重建: %d→256 (原 %d→256)",
                actual_in_dim, _cur.in_features,
            )
            self.layers["hidden_to_cognitive"] = nn.Linear(actual_in_dim, 256)
            self._hidden_proj_in_dim = actual_in_dim
            return True
        except Exception as e:
            logger.warning("_ensure_hidden_proj 执行失败: %s", e)
            return False


# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""FourHeadAttention 兼容层——委托到 ModularAttention

此模块提供与旧 API 兼容的包装类，内部委托到 ModularAttention。
外部文件应逐步迁移到 from .modular_attention import ModularAttention, AttentionVariant。

[2026-07-30 L3统一原则] 参考 INJECTION_UNIFICATION_CASE.md:
- 4头transformer = Q+K+V+I(意图), I头对接认知意识矩阵
- 已移除 fallback 降级到 nn.MultiheadAttention 的路径
- ModularAttention 加载失败直接报错,不再静默降级
- 原因: 降级会导致参数从分散(W_Q/W_K/W_V)变成合并(in_proj_weight),
  破坏L2迭代叠加的参数名一致性,且无法对接认知意识矩阵的I头
"""

import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import logging
_logger = logging.getLogger(__name__)

# [P0-fix 2026-07-29] 延迟导入,避免循环导入
# 原问题: 模块级导入 modular_attention → 触发 transformer/__init__.py →
#         __init__.py 导入 four.head.compat → 又回到本模块 → 循环
# 修复: 在 __init__ 方法内延迟导入
ModularAttention = None
AttentionVariant = None


def _lazy_import_modular_attention():
    """延迟导入 ModularAttention,避免循环导入

    [2026-07-30] 不再吞掉异常,加载失败时显式抛出
    """
    global ModularAttention, AttentionVariant
    if ModularAttention is not None:
        return ModularAttention, AttentionVariant
    try:
        from common.L4_1_models.transformer.variants.modular_attention import (
            ModularAttention as _MA, AttentionVariant as _AV
        )
        ModularAttention = _MA
        AttentionVariant = _AV
    except ImportError as e:
        # [2026-07-30] 不再静默降级,显式报错
        # 4头transformer是用户核心设计,降级会破坏认知意识矩阵对接
        raise RuntimeError(
            f"ModularAttention 加载失败,无法降级到 nn.MultiheadAttention。"
            f"4头transformer是核心架构,必须可用。错误: {e}"
        ) from e
    return ModularAttention, AttentionVariant


class FourHeadAttention(nn.Module):
    """兼容包装——委托到 ModularAttention(variant=FOUR_HEAD)

    用户核心设计: 4头transformer = Q+K+V+I(意图), I头对接认知意识矩阵

    [2026-07-30] 已移除 fallback 降级路径,ModularAttention不可用时直接报错
    """

    def __init__(self, d_model=512, d_k=64, num_heads=8, dropout=0.1,
                 intent_observe_only=False, **kwargs):
        super().__init__()
        warnings.warn(
            "FourHeadAttention is deprecated. "
            "Use ModularAttention(variant=FOUR_HEAD)",
            DeprecationWarning,
            stacklevel=2,
        )
        # 延迟导入(失败会抛RuntimeError,不再降级)
        _MA, _AV = _lazy_import_modular_attention()

        self._inner = _MA(
            d_model=d_model,
            d_k=d_k,
            num_heads=num_heads,
            dropout=dropout,
            variant=_AV.FOUR_HEAD,
            use_flash=False,
            intent_observe_only=intent_observe_only,
        )

    def forward(self, x, mask=None, working_memory_slot=None,
                past_key_values=None, use_cache=False, **kwargs):
        """四头注意力前向传播

        Args:
            x: 输入张量
            mask: 注意力掩码
            working_memory_slot: WorkingMemorySlot 对象（MEM1第二阶段接入，可选）
            past_key_values: 过往 KV 缓存（增量推理时传入），格式为 (K_cache, V_cache)
                - K_cache/V_cache: [B, num_heads, seq_len_cache, d_k]
                - 传入时 x 应为新增 token（seq_len=1 或少量）
            use_cache: 是否返回 KV 缓存（首次前向时设为 True）
            **kwargs: 透传给 ModularAttention（consciousness_state/reflection_bias 等）

        Returns:
            默认: (output, info)
            use_cache=True 或 past_key_values!=None: (output, info, new_past_key_values)
        """
        # KV cache 增量前向（仅推理模式）
        if past_key_values is not None and not self.training:
            orig_dim = x.dim()
            if orig_dim == 1:
                x = x.unsqueeze(0).unsqueeze(0)
            elif orig_dim == 2:
                x = x.unsqueeze(1)
            result, info, new_pkv = self._incremental_forward(
                x, mask, past_key_values, **kwargs)
            if orig_dim == 1:
                result = result.squeeze(0).squeeze(0)
            elif orig_dim == 2:
                result = result.squeeze(1)
            return result, info, new_pkv
        # 自动适配输入维度: 2D -> 3D (增加 seq_len 维度)
        orig_dim = x.dim()
        if orig_dim == 1:
            x = x.unsqueeze(0).unsqueeze(0)  # [D] -> [1, 1, D]
        elif orig_dim == 2:
            x = x.unsqueeze(1)  # [B, D] -> [B, 1, D]

        # ── MEM1第二阶段：工作记忆 slot → I头意图条件注入 ──
        # 使用 ModularAttention 官方外部任务条件通道 intent_condition（第176行参数）
        # 当 intent_from_condition=True 时，cond_proj 将条件向量投影到 I 头意图空间
        # （modular_attention.py 第309-325行），这是官方支持的外部意图注入通道
        if working_memory_slot is not None and 'intent_condition' not in kwargs:
            try:
                import torch as _torch
                d_model = getattr(self._inner, 'd_model', x.size(-1))
                B = x.size(0) if x.dim() >= 2 else 1
                # 编码：goal 哈希 + importance + critical 标记 → 意图条件向量 [B, d_model]
                goal_hash = 0.0
                goal_text = getattr(working_memory_slot, 'goal', '') or ''
                for ch in goal_text[:32]:
                    goal_hash = (goal_hash * 31 + ord(ch)) % 1000
                goal_norm = goal_hash / 1000.0
                importance = getattr(working_memory_slot, 'importance', 0.5)
                critical = 1.0 if getattr(working_memory_slot, 'critical', False) else 0.0
                confirmation = min(getattr(working_memory_slot, 'confirmation_count', 0) / 10.0, 1.0)
                # 构造意图条件向量（前4维为结构化特征，其余为goal哈希分布）
                intent_cond = _torch.zeros(B, d_model, device=x.device, dtype=x.dtype)
                intent_cond[:, 0] = goal_norm
                intent_cond[:, 1] = importance
                intent_cond[:, 2] = critical
                intent_cond[:, 3] = confirmation
                intent_cond[:, 4:32] = goal_hash % 1.0  # goal 哈希分布填充
                kwargs['intent_condition'] = intent_cond
                # 确保 intent_from_condition 标志开启（否则 intent_condition 被忽略）
                # 注意：cond_proj 只在 __init__ 时 intent_from_condition=True 才创建，
                # 动态设置时需要手动初始化 cond_proj/protocol_proj/cond_weight 层
                if not getattr(self._inner, 'intent_from_condition', False):
                    self._inner.intent_from_condition = True
                    # 动态初始化 cond_proj 相关层（T-02 缺陷修复）
                    if not hasattr(self._inner, 'cond_proj'):
                        import torch.nn as nn
                        d_model = getattr(self._inner, 'd_model', x.size(-1))
                        inner_dim = getattr(self._inner, '_inner_dim',
                                            self._inner.num_heads * self._inner.d_k)
                        self._inner.cond_proj = nn.Linear(d_model, inner_dim)
                        nn.init.xavier_uniform_(self._inner.cond_proj.weight, gain=0.1)
                        if self._inner.cond_proj.bias is not None:
                            nn.init.zeros_(self._inner.cond_proj.bias)
                    if not hasattr(self._inner, 'protocol_proj'):
                        import torch.nn as nn
                        d_model = getattr(self._inner, 'd_model', x.size(-1))
                        inner_dim = getattr(self._inner, '_inner_dim',
                                            self._inner.num_heads * self._inner.d_k)
                        self._inner.protocol_proj = nn.Linear(inner_dim, d_model)
                        nn.init.xavier_uniform_(self._inner.protocol_proj.weight, gain=0.1)
                        if self._inner.protocol_proj.bias is not None:
                            nn.init.zeros_(self._inner.protocol_proj.bias)
                    if not hasattr(self._inner, 'cond_weight'):
                        import torch as _torch
                        self._inner.cond_weight = nn.Parameter(_torch.tensor(0.5))
            except Exception as _e:
                # L8优雅降级：编码失败不影响正常推理
                import warnings as _w
                _w.warn(f"工作记忆slot注入I头失败(降级跳过): {str(_e)[:80]}", RuntimeWarning)

        # [P47-V2] 透传 kwargs（consciousness_state/reflection_bias/intent_bias 等），
        # 否则认知意识状态/反思偏置/工作记忆意图被静默丢弃
        out = self._inner(x, mask, **kwargs)
        if isinstance(out, tuple):
            result, info = out[0], out[1]
        else:
            result = out.output if hasattr(out, 'output') else out
            info = {}

        # 恢复原始维度
        if orig_dim == 1:
            result = result.squeeze(0).squeeze(0)  # [1, 1, D] -> [D]
        elif orig_dim == 2:
            result = result.squeeze(1)  # [B, 1, D] -> [B, D]

        # [P47-V2] 统一返回 (output, info) 元组，与 EnhancedFourHeadAttention 契约一致
        if use_cache and not self.training:
            # [P223] 提取 K/V/I 作为缓存（I 头参与增量意图调制，不能丢弃）
            try:
                B, S, _ = x.size()
                _, K_cache, V_cache, I_cache = self._inner._split_four_head(x, B, S)
                new_pkv = (K_cache.detach(), V_cache.detach(), I_cache.detach())
                return result, info, new_pkv
            except Exception as e:
                _logger.warning("forward 执行失败: %s", e)
        return result, info


    def _incremental_forward(self, x, mask, past_key_values, **kwargs):
        """KV cache 增量前向（推理加速）

        [P223 修复] 对齐 ModularAttention.forward 的完整意图调制：
        原简化实现只做 Q·K 内容注意力，丢失 I 头意图/反射/认知加权
        （增量 vs 全量相对差异达 70%——长上下文推理时意图注入失效）。
        修复后复用与全量一致的非概率模式调制（content + intent_weight·I·I
        + intent_bias + reflection + cognitive），仅 Q 为新增 token。

        Args:
            x: 新增 token 输入 [B, S_new, d_model]
            mask: 注意力掩码
            past_key_values: (K_cache, V_cache) 或 (K_cache, V_cache, I_cache)
            **kwargs: 透传参数（consciousness_state, intent_condition, reflection_bias 等）

        Returns:
            (output, info, new_past_key_values)
        """
        import torch.nn.functional as F
        B, S_new, D = x.size()

        # 兼容旧两元素缓存（缺 I_cache 时用 I_new 近似）
        if len(past_key_values) == 2:
            K_cache, V_cache = past_key_values
            I_cache = None
        else:
            K_cache, V_cache, I_cache = past_key_values

        # 只计算新增 token 的 Q/K/V/I
        Q_new, K_new, V_new, I_new = self._inner._split_four_head(x, B, S_new)

        # K/V 与缓存拼接；I 头拼接（缓存 I 时意图调制与全量一致）
        K = torch.cat([K_cache, K_new], dim=2)  # [B, H, S_cache+S_new, d_k]
        V = torch.cat([V_cache, V_new], dim=2)
        Q = Q_new  # [B, H, S_new, d_k]
        I = torch.cat([I_cache, I_new], dim=2) if I_cache is not None else I_new

        # ── 与 ModularAttention._compute_scores 非概率模式一致（对齐意图/反射/认知） ──
        scale = self._inner.d_k ** 0.5
        content_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale  # [B,H,S_new,S_total]
        # 新增 token 与全序列意图相似度（全量路径的 I_new 行）
        intent_scores = torch.matmul(I_new, I.transpose(-2, -1)) / scale

        # 与 _compute_scores L526-554 对齐（FOUR_HEAD 非概率模式）
        if getattr(self._inner, "intent_observe_only", False):
            scores = content_scores
        else:
            # [P223] intent_bias 用全序列 I 计算（与全量路径一致），取新 token 行
            if I_cache is not None and I.size(2) > I_new.size(2):
                bias_full = self._inner._compute_intent_bias(I)  # [B,H,S_total,S_total]
                intent_bias = bias_full[:, :, -S_new:, :]
            else:
                intent_bias = self._inner._compute_intent_bias(I_new)
            content_scores = content_scores + self._inner.cognitive_weight * torch.mean(
                content_scores, dim=-1, keepdim=True) * 0.01
            scores = content_scores + self._inner.intent_weight * intent_scores + intent_bias

            reflection_bias = kwargs.get("reflection_bias")
            if reflection_bias is not None:
                scores = scores + self._inner.reflection_weight * reflection_bias
            else:
                avg_intent = intent_scores.mean(dim=-1, keepdim=True)
                scores = scores + self._inner.reflection_weight * avg_intent * 0.01

            consciousness_state = kwargs.get("consciousness_state")
            if consciousness_state is not None:
                dyn_w = self._inner._compute_dynamic_weight(consciousness_state)
                scores = scores + dyn_w * intent_scores

        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(1).unsqueeze(2)
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)  # [B, H, S_new, d_k]

        # reshape + out_proj + norm（与 ModularAttention.forward 一致）
        inner_dim = self._inner.num_heads * self._inner.d_k
        output = attn_output.transpose(1, 2).contiguous().view(B, S_new, inner_dim)
        output = self._inner.out_proj(output)
        output = self._inner.norm(output + x)

        new_pkv = (K.detach(), V.detach(), I.detach())
        info = {
            "variant": "four_head_incremental",
            "cache_seq_len": K.size(2),
            "incremental": True,
        }
        return output, info, new_pkv

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督训练步骤：生成序列输入，训练注意力机制。"""
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        seq_len = 8
        d_model = self._inner.d_model

        x = torch.randn(B, seq_len, d_model, device=device) * 0.5

        if sensory.shape[-1] >= d_model:
            x = x + sensory[:, :d_model].unsqueeze(1).expand(B, seq_len, d_model) * 0.1
        elif sensory.shape[-1] > 0:
            pad_len = d_model - min(sensory.shape[-1], d_model)
            sensory_padded = F.pad(sensory[:, :min(sensory.shape[-1], d_model)], (0, pad_len))
            x = x + sensory_padded.unsqueeze(1).expand(B, seq_len, d_model) * 0.1

        out = self._inner(x)
        output = out[0] if isinstance(out, tuple) else (out.output if hasattr(out, 'output') else out)

        target = x.detach()
        recon_loss = F.mse_loss(output, target) * 0.01

        total_loss = recon_loss
        total_loss.backward()

        metrics = {
            "recon_loss": float(recon_loss.item()),
            "out_norm": float(torch.norm(output).item()),
            "pipeline": "four_head_attention",
        }
        return metrics


class EnhancedFourHeadAttention(nn.Module):
    """兼容包装——委托到 ModularAttention(variant=ENHANCED)"""

    # [P293] 修复: 原签名缺 intent_observe_only 参数, 构造体却引用该名字,
    # 导致 EnhancedFourHeadAttention 一构造即 NameError(name not defined)。
    # 与同族 FourHeadAttention.__init__ 对齐补回该参数(透传给 ModularAttention)。
    def __init__(self, d_model=512, d_k=64, num_heads=8, dropout=0.1,
                 intent_config=None, intent_observe_only=False, **kwargs):
        super().__init__()
        warnings.warn(
            "EnhancedFourHeadAttention is deprecated. "
            "Use ModularAttention(variant=ENHANCED)",
            DeprecationWarning,
            stacklevel=2,
        )
        # [2026-07-30] 延迟导入,与 FourHeadAttention 保持一致
        _MA, _AV = _lazy_import_modular_attention()
        self._inner = _MA(
            d_model=d_model,
            d_k=d_k,
            num_heads=num_heads,
            dropout=dropout,
            variant=_AV.ENHANCED,
            use_flash=False,
            intent_observe_only=intent_observe_only,
        )

    def forward(self, x, mask=None, reflection_bias=None, working_memory_slot=None, **kwargs):
        """增强版四头注意力前向传播

        Args:
            x: 输入张量
            mask: 注意力掩码
            reflection_bias: 反思偏置
            working_memory_slot: WorkingMemorySlot 对象（MEM1第二阶段接入，可选）
            **kwargs: 透传给 ModularAttention
        """
        # ── MEM1第二阶段：工作记忆 slot → I头意图条件注入（官方intent_condition通道）──
        if working_memory_slot is not None and 'intent_condition' not in kwargs:
            try:
                import torch as _torch
                d_model = getattr(self._inner, 'd_model', x.size(-1))
                B = x.size(0) if x.dim() >= 2 else 1
                goal_hash = 0.0
                goal_text = getattr(working_memory_slot, 'goal', '') or ''
                for ch in goal_text[:32]:
                    goal_hash = (goal_hash * 31 + ord(ch)) % 1000
                importance = getattr(working_memory_slot, 'importance', 0.5)
                critical = 1.0 if getattr(working_memory_slot, 'critical', False) else 0.0
                confirmation = min(getattr(working_memory_slot, 'confirmation_count', 0) / 10.0, 1.0)
                intent_cond = _torch.zeros(B, d_model, device=x.device, dtype=x.dtype)
                intent_cond[:, 0] = goal_hash / 1000.0
                intent_cond[:, 1] = importance
                intent_cond[:, 2] = critical
                intent_cond[:, 3] = confirmation
                intent_cond[:, 4:32] = goal_hash % 1.0
                kwargs['intent_condition'] = intent_cond
                if not getattr(self._inner, 'intent_from_condition', False):
                    self._inner.intent_from_condition = True
                    # 动态初始化 cond_proj 相关层（T-02 缺陷修复）
                    if not hasattr(self._inner, 'cond_proj'):
                        import torch.nn as nn
                        d_model = getattr(self._inner, 'd_model', x.size(-1))
                        inner_dim = getattr(self._inner, '_inner_dim',
                                            self._inner.num_heads * self._inner.d_k)
                        self._inner.cond_proj = nn.Linear(d_model, inner_dim)
                        nn.init.xavier_uniform_(self._inner.cond_proj.weight, gain=0.1)
                        if self._inner.cond_proj.bias is not None:
                            nn.init.zeros_(self._inner.cond_proj.bias)
                    if not hasattr(self._inner, 'protocol_proj'):
                        import torch.nn as nn
                        d_model = getattr(self._inner, 'd_model', x.size(-1))
                        inner_dim = getattr(self._inner, '_inner_dim',
                                            self._inner.num_heads * self._inner.d_k)
                        self._inner.protocol_proj = nn.Linear(inner_dim, d_model)
                        nn.init.xavier_uniform_(self._inner.protocol_proj.weight, gain=0.1)
                        if self._inner.protocol_proj.bias is not None:
                            nn.init.zeros_(self._inner.protocol_proj.bias)
                    if not hasattr(self._inner, 'cond_weight'):
                        import torch as _torch
                        self._inner.cond_weight = nn.Parameter(_torch.tensor(0.5))
            except Exception as _e:
                import warnings as _w
                _w.warn(f"工作记忆slot注入I头失败(降级跳过): {str(_e)[:80]}", RuntimeWarning)

        # [2026-08-28 D2同源修复] 透传**kwargs，不再静默丢弃consciousness_state等参数
        out = self._inner(x, mask, reflection_bias=reflection_bias, **kwargs)
        if isinstance(out, tuple):
            return out
        return (out.output, {}) if hasattr(out, 'output') else (out, {})




# -*- coding: utf-8 -*-
"""
consciousness_attention.py
认知状态动态调节：意识矩阵融入注意力

核心思想：
- 能量高（专注）→ 增强意图权重，更依赖意图一致性
- 能量低（发散）→ 降低意图权重，更依赖内容相关性
- 注意力高 → 聚焦重点，减弱周围干扰
- 注意力低 → 关注分散，增强全局信息
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass


from common.L3_0_base import BaseModule, ConsciousnessField, ConsciousnessFieldState
from common.L1_0_definitions.types.modeling.transformer.consciousness_gate_types import ConsciousnessState


class ConsciousnessGateL424(nn.Module):
    """
    认知门控
    
    根据认知状态动态调节注意力机制的权重
    """
    
    def __init__(self, d_model: int = 512):
        super().__init__()
        
        self.d_model = d_model
        
        # 认知状态编码器
        self.consciousness_encoder = nn.Sequential(
            nn.Linear(3, d_model // 4),  # energy, entropy, attention
            nn.GELU(),
            nn.Linear(d_model // 4, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model)
        )
        
        # 意图权重预测
        self.intent_weight_predictor = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid()  # 输出 0-1
        )
        
        # 内容相关性权重预测
        self.content_weight_predictor = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid()
        )
        
        # 注意力范围预测
        self.attention_range_predictor = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid()  # 0 = 窄范围, 1 = 宽范围
        )
        
        print(f"🧠 认知门控初始化完成 (d_model={d_model})")
    
    def forward(self, consciousness_state: ConsciousnessState) -> Dict[str, torch.Tensor]:
        """
        根据认知状态预测注意力权重
        
        返回:
            包含意图权重、内容权重、注意力范围的字典
        """
        # 编码认知状态
        state_vector = torch.tensor([
            [consciousness_state.energy, 
             consciousness_state.entropy, 
             consciousness_state.attention]
        ])
        
        encoded = self.consciousness_encoder(state_vector)  # [1, d_model]
        
        # 预测权重
        intent_weight = self.intent_weight_predictor(encoded)  # [1, 1]
        content_weight = self.content_weight_predictor(encoded)
        attention_range = self.attention_range_predictor(encoded)
        
        # 动态调整：根据能量和注意力综合决定权重
        focus_level = consciousness_state.energy * consciousness_state.attention
        
        # 专注时增强意图，发散时增强内容
        intent_weight = intent_weight * (0.5 + 0.5 * focus_level)
        content_weight = content_weight * (1.5 - 0.5 * focus_level)
        
        # 归一化
        total = intent_weight + content_weight
        intent_weight = intent_weight / (total + 1e-8)
        content_weight = content_weight / (total + 1e-8)
        
        return {
            'intent_weight': intent_weight.squeeze(),  # 标量
            'content_weight': content_weight.squeeze(),
            'attention_range': attention_range.squeeze(),
            'focus_level': torch.tensor(focus_level)
        }


# [2026-07-31 P0-fix] 历史别名
# 类名从 ConsciousnessGate 演化为 ConsciousnessGateL424, 添加别名保持向后兼容
ConsciousnessGate = ConsciousnessGateL424


class ConsciousnessAwareAttention(nn.Module):
    """
    认知感知注意力
    
    将认知状态融入注意力计算
    """
    
    def __init__(self, d_model: int = 512, d_k: int = 64, num_heads: int = 8):
        super().__init__()
        
        self.d_model = d_model
        self.d_k = d_k
        self.num_heads = num_heads
        
        # 标准 QKV
        self.W_Q = nn.Linear(d_model, d_k * num_heads)
        self.W_K = nn.Linear(d_model, d_k * num_heads)
        self.W_V = nn.Linear(d_model, d_k * num_heads)
        
        # I 头（意图）
        self.W_I = nn.Linear(d_model, d_k * num_heads)
        
        # 认知门控
        self.consciousness_gate = ConsciousnessGateL424(d_model)
        
        # 输出投影
        self.out_proj = nn.Linear(d_k * num_heads, d_model)
        
        # 可学习的基础权重
        self.base_intent_weight = nn.Parameter(torch.tensor(0.1))
        self.base_content_weight = nn.Parameter(torch.tensor(1.0))
        
        self.dropout = nn.Dropout(0.1)
        
        print(f"🧠 认知感知注意力初始化完成 (d_model={d_model}, heads={num_heads})")
    
    def forward(
        self,
        x: torch.Tensor,
        consciousness_state: Optional[ConsciousnessState] = None,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        前向传播
        
        参数:
            x: [batch, seq_len, d_model] 输入序列
            consciousness_state: 认知状态
            mask: 注意力掩码
        
        返回:
            (输出, 元信息)
        """
        batch_size, seq_len, _ = x.size()
        
        # 计算 QKV
        Q = self.W_Q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # 计算意图向量
        I = self.W_I(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # 计算内容相关性分数
        content_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        
        # 计算意图一致性分数
        intent_scores = torch.matmul(I, I.transpose(-2, -1)) / (self.d_k ** 0.5)
        
        # 如果有认知状态，应用认知门控
        gate_info = {}
        if consciousness_state is not None:
            gate_weights = self.consciousness_gate(consciousness_state)
            
            intent_weight = gate_weights['intent_weight']
            content_weight = gate_weights['content_weight']
            focus_level = gate_weights['focus_level']
            
            gate_info = {
                'intent_weight': intent_weight,
                'content_weight': content_weight,
                'focus_level': focus_level,
                'energy': consciousness_state.energy,
                'attention': consciousness_state.attention
            }
        else:
            # 默认权重
            intent_weight = torch.sigmoid(self.base_intent_weight)
            content_weight = torch.sigmoid(self.base_content_weight)
        
        # 融合分数
        final_scores = content_weight * content_scores + intent_weight * intent_scores
        
        # 应用掩码
        if mask is not None:
            final_scores = final_scores.masked_fill(mask == 0, -1e9)
        
        # Softmax 和加权
        attn_weights = torch.softmax(final_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        context = torch.matmul(attn_weights, V)
        
        # 输出投影
        output = context.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        output = self.out_proj(output)
        
        return output, {
            'attention_weights': attn_weights,
            'intent_scores': intent_scores,
            'content_scores': content_scores,
            'gate_info': gate_info
        }


class CognitiveAttentionIntegration(BaseModule):
    """
    认知-注意力整合系统
    
    将认知状态、反思偏置、四头注意力整合在一起
    """
    
    def __init__(self, d_model: int = 512, d_k: int = 64, num_heads: int = 8):
        self.attention = ConsciousnessAwareAttention(d_model, d_k, num_heads)
        self.consciousness_state = ConsciousnessState()
        
        # 反思偏置
        self.reflection_bias: Optional[torch.Tensor] = None
        self.reflection_strength = 0.1
        
        print("🧠 认知-注意力整合系统初始化完成")
    
    def set_consciousness(self, energy: float, entropy: float, attention: float):
        """设置认知状态"""
        self.consciousness_state.energy = energy
        self.consciousness_state.entropy = entropy
        self.consciousness_state.attention = attention
    
    def set_reflection_bias(self, bias: torch.Tensor, strength: float = 0.1):
        """设置反思偏置"""
        self.reflection_bias = bias
        self.reflection_strength = strength
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        """前向传播"""
        # 认知感知注意力
        output, info = self.attention(
            x,
            consciousness_state=self.consciousness_state,
            mask=mask
        )
        
        # 应用反思偏置
        if self.reflection_bias is not None:
            # 确保维度匹配
            bias = self.reflection_bias
            if bias.size(1) != self.attention.num_heads:
                bias = bias.mean(dim=1, keepdim=True)
            
            # 在注意力权重上应用偏置
            info['attention_weights'] = info['attention_weights'] + self.reflection_strength * bias
            info['has_reflection_bias'] = True
        else:
            info['has_reflection_bias'] = False
        
        return output, info
    
    def update_consciousness(self, energy_delta: float = 0.0, attention_delta: float = 0.0):
        """更新认知状态"""
        self.consciousness_state.energy = np.clip(
            self.consciousness_state.energy + energy_delta, 0.0, 1.0
        )
        self.consciousness_state.attention = np.clip(
            self.consciousness_state.attention + attention_delta, 0.0, 1.0
        )
    
    def get_consciousness_state(self) -> Dict[str, float]:
        """获取当前认知状态"""
        return {
            'energy': self.consciousness_state.energy,
            'entropy': self.consciousness_state.entropy,
            'attention': self.consciousness_state.attention,
            'focus_level': self.consciousness_state.energy * self.consciousness_state.attention
        }


# ==================== 深度融合版：意识场 + Transformer ====================

class FieldConsciousnessAttention(nn.Module):
    r"""
    意识场深度融合注意力 — 从"闸门"升级为"引力场"

    核心机制（区别于旧版 ConsciousnessGate 的标量加权）：
      旧版: 意识 → 标量权重 → 缩放注意力分数（浅度调制）
      新版: 意识场 ψ → 与每个 token 做内积 → 注意力偏置（深度弯曲）

    数学表达:
      attention_bias_i = <ψ | v_i>   （意识场向量与 token 价值向量的内积）
      scores = QK^T/√d + β * bias     （意识场直接弯曲注意力分布）

    双向闭环:
      前向: 意识场 → 弯曲注意力分布
      反向: 注意力输出 → 更新意识场（吸引子动力学）
    """

    def __init__(
        self,
        d_model: int = 512,
        d_k: int = 64,
        num_heads: int = 8,
        n_attractors: int = 4,
        field_strength: float = 0.3,
    ):
        super().__init__()

        self.d_model = d_model
        self.d_k = d_k
        self.num_heads = num_heads
        self.field_strength = field_strength

        # 标准 QKV 投影
        self.W_Q = nn.Linear(d_model, d_k * num_heads)
        self.W_K = nn.Linear(d_model, d_k * num_heads)
        self.W_V = nn.Linear(d_model, d_k * num_heads)

        # 输出投影
        self.out_proj = nn.Linear(d_k * num_heads, d_model)

        self.dropout = nn.Dropout(0.1)

        # 意识场（来自 foundation 的 L3 基类）
        self.consciousness_field = ConsciousnessField(
            d_model=d_model,
            n_attractors=n_attractors,
            beta=field_strength,
        )

        print(
            f"🧠 意识场深度融合注意力初始化完成 "
            f"(d_model={d_model}, heads={num_heads}, attractors={n_attractors})"
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        update_field: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        r"""
        前向传播

        参数:
            x: [batch, seq_len, d_model] 输入序列
            mask: 注意力掩码
            update_field: 是否用输出更新意识场（训练时开，推理时可选）

        返回:
            (输出, 元信息)
        """
        batch_size, seq_len, _ = x.size()

        # 标准 QKV 计算
        Q = (
            self.W_Q(x)
            .view(batch_size, seq_len, self.num_heads, self.d_k)
            .transpose(1, 2)
        )  # [B, H, S, d_k]
        K = (
            self.W_K(x)
            .view(batch_size, seq_len, self.num_heads, self.d_k)
            .transpose(1, 2)
        )
        V = (
            self.W_V(x)
            .view(batch_size, seq_len, self.num_heads, self.d_k)
            .transpose(1, 2)
        )

        # 内容注意力分数
        content_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        # [B, H, S, S]

        # ── 意识场偏置（深度融合核心）──
        # 用 value 向量计算意识场偏置（意识场 "感知" token 的价值）
        value_embeddings = V.mean(dim=1)  # 多头平均 [B, S, d_k]
        # 投影到 d_model 空间（意识场在 d_model 空间运作）
        # 简化：用 V 的最后一维做映射（实际项目里可以加一个投影层）
        if value_embeddings.shape[-1] != self.d_model:
            # 简单的维度适配：重复/截断
            if value_embeddings.shape[-1] < self.d_model:
                factor = self.d_model // value_embeddings.shape[-1] + 1
                value_embeddings = value_embeddings.repeat(1, 1, factor)[:, :, : self.d_model]
            else:
                value_embeddings = value_embeddings[:, :, : self.d_model]

        # 意识场 → 注意力偏置
        field_bias = self.consciousness_field.compute_attention_bias(value_embeddings)
        # [B, 1, S]

        # 广播到所有注意力头
        field_bias = field_bias.unsqueeze(1)  # [B, 1, 1, S]
        # 偏置加到 scores 上（意识场 "弯曲" 注意力地形）
        final_scores = content_scores + field_bias

        # 应用掩码
        if mask is not None:
            final_scores = final_scores.masked_fill(mask == 0, -1e9)

        # Softmax
        attn_weights = torch.softmax(final_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 加权求和得到上下文
        context = torch.matmul(attn_weights, V)  # [B, H, S, d_k]

        # 输出投影
        output = (
            context.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        )
        output = self.out_proj(output)

        # ── 更新意识场（反向反馈：注意力结果塑造意识）──
        if update_field:
            output_tokens = output.detach()  # 不反传梯度到意识场（可选）
            self.consciousness_field.update(output_tokens, attn_weights.detach())

        # 收集元信息
        field_state = self.consciousness_field.state
        info = {
            "attention_weights": attn_weights,
            "content_scores": content_scores,
            "field_bias": field_bias.squeeze(1).squeeze(1),  # [B, S]
            "consciousness": {
                "stability": field_state.stability,
                "entropy": field_state.entropy,
                "coherence": field_state.coherence,
                "energy": field_state.energy,
                "attractor_id": field_state.attractor_id,
            },
            "mode": "field_deep_fusion",
        }

        return output, info

    def set_field_strength(self, strength: float) -> None:
        """设置意识场强度（β 参数）"""
        self.consciousness_field.beta = max(0.0, strength)
        print(f"🧠 意识场强度设为 {strength:.3f}")

    def reset_field(self) -> None:
        """重置意识场状态"""
        self.consciousness_field.reset()
        print("🧠 意识场已重置")


# ==================== 使用示例 ====================
if __name__ == "__main__":
    print("="*70)
    print("🧠 认知状态动态调节演示")
    print("="*70)
    
    # 创建认知-注意力整合系统
    system = CognitiveAttentionIntegration(d_model=128, d_k=16, num_heads=8)
    
    # 测试不同认知状态
    test_states = [
        {'energy': 0.9, 'entropy': 0.2, 'attention': 0.9, 'desc': '高专注'},
        {'energy': 0.3, 'entropy': 0.7, 'attention': 0.3, 'desc': '低专注'},
        {'energy': 0.5, 'entropy': 0.5, 'attention': 0.5, 'desc': '中等专注'},
    ]
    
    print("\n🧪 认知状态测试:")
    
    x = torch.randn(1, 20, 128)  # [batch, seq, dim]
    
    for state in test_states:
        system.set_consciousness(state['energy'], state['entropy'], state['attention'])
        
        output, info = system.forward(x)
        
        cog_state = system.get_consciousness_state()
        
        print(f"\n{state['desc']}:")
        print(f"  能量: {cog_state['energy']:.2f}, 熵: {cog_state['entropy']:.2f}, 注意力: {cog_state['attention']:.2f}")
        print(f"  专注度: {cog_state['focus_level']:.2f}")
        
        if info['gate_info']:
            gate = info['gate_info']
            print(f"  意图权重: {gate.get('intent_weight', 0):.3f}")
            print(f"  内容权重: {gate.get('content_weight', 0):.3f}")
    
    # 测试反思偏置
    print("\n🔄 测试反思偏置:")
    reflection_bias = torch.randn(1, 8, 20, 20) * 0.1
    system.set_reflection_bias(reflection_bias, strength=0.2)
    
    output, info = system.forward(x)
    print(f"  应用反思偏置: {info.get('has_reflection_bias', False)}")
    print(f"  输出形状: {output.shape}")
    
    # 测试状态更新
    print("\n📈 测试状态更新:")
    initial_state = system.get_consciousness_state()
    print(f"  初始专注度: {initial_state['focus_level']:.2f}")
    
    system.update_consciousness(energy_delta=0.1, attention_delta=0.1)
    updated_state = system.get_consciousness_state()
    print(f"  更新后专注度: {updated_state['focus_level']:.2f}")
    
    print("\n✅ 认知状态动态调节演示完成")
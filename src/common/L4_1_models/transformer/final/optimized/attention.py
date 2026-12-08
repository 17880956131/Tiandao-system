# -*- coding: utf-8 -*-
"""
final_optimized_attention.py
最终优化版四头注意力：全面优化I头、权重平衡、认知调节、训练流程
支持从维度管理器获取配置
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple
from common.L4_1_models.base.dimension_manager import get_dimension_manager
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.modeling.transformer.weight.balancing.strategy import (
    WeightBalancingStrategy,
)

from ._types import IntentLossType, IntentTrainingConfig, WeightBalancingConfig
import logging
_logger = logging.getLogger(__name__)


def build_from_dimension_config(intent_config: Optional[IntentTrainingConfig] = None, 
                                weight_config: Optional[WeightBalancingConfig] = None):
    """
    从维度配置管理器构建四头注意力模型
    
    Args:
        intent_config: 意图训练配置，可选
        weight_config: 权重平衡配置，可选
    
    Returns:
        FinalOptimizedFourHeadAttention: 配置好的四头注意力模型
    """
    
    dm = get_dimension_manager()
    try:
        tf_config = dm.get_transformer_config("four_head")
    except Exception as e:
        _logger.warning("build_from_dimension_config 执行失败: %s", e)
        tf_config = dm.get_transformer_config("standard")
    
    return FinalOptimizedFourHeadAttention(
        d_model=tf_config.get('d_model', 512),
        d_k=tf_config.get('d_k', 64),
        num_heads=tf_config.get('num_heads', 8),
        intent_config=intent_config,
        weight_config=weight_config
    )


class FinalOptimizedFourHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        d_k: int = 64,
        num_heads: int = 8,
        intent_config: Optional[IntentTrainingConfig] = None,
        weight_config: Optional[WeightBalancingConfig] = None
    ):
        super().__init__()
        
        self.d_model = d_model
        self.d_k = d_k
        self.num_heads = num_heads
        
        self.W_QKV = nn.Linear(d_model, d_k * num_heads * 3)
        self.W_I = nn.Linear(d_model, d_k * num_heads)
        
        nn.init.xavier_uniform_(self.W_I.weight, gain=intent_config.intent_init_scale if intent_config else 0.01)
        
        self.out_proj = nn.Linear(d_k * num_heads, d_model)
        self.norm = nn.LayerNorm(d_model)
        
        self.intent_config = intent_config or IntentTrainingConfig()
        self.weight_config = weight_config or WeightBalancingConfig()
        
        self.intent_weight_net = nn.Sequential(
            nn.Linear(d_k * num_heads + 1, d_k),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_k, 1),
            nn.Sigmoid()
        )
        
        self.reflection_processor = nn.Sequential(
            nn.Linear(d_k * num_heads, d_k),
            nn.GELU(),
            nn.Linear(d_k, 1)
        )
        
        print("🚀 最终优化版四头注意力初始化完成")
        print(f"   - 对比损失权重: {self.intent_config.lambda_intent}")
        print(f"   - 权重策略: {self.weight_config.strategy}")
        print(f"   - 启用熵影响: {self.intent_config.use_entropy}")
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        reflection_bias: Optional[torch.Tensor] = None,
        consciousness_state: Optional[torch.Tensor] = None,
        return_loss: bool = False,
        task_type: Optional[str] = None
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        batch_size, seq_len, _ = x.size()
        
        qkv = self.W_QKV(x).view(batch_size, seq_len, self.num_heads, self.d_k * 3)
        Q = qkv[..., :self.d_k].transpose(1, 2)
        K = qkv[..., self.d_k:self.d_k*2].transpose(1, 2)
        V = qkv[..., self.d_k*2:].transpose(1, 2)
        
        I = self.W_I(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        I = I + Q * 0.1
        
        content_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        intent_scores = torch.matmul(I, I.transpose(-2, -1)) / (self.d_k ** 0.5)
        
        intent_weight, content_weight = self._compute_weights(
            I, consciousness_state, task_type
        )
        
        intent_weight = intent_weight.view(-1, 1, 1, 1)
        content_weight = content_weight.view(-1, 1, 1, 1)
        
        final_scores = content_weight * content_scores + intent_weight * intent_scores
        
        if reflection_bias is not None:
            processed_bias = self._process_reflection_bias(reflection_bias, I)
            final_scores = final_scores + processed_bias
        
        if mask is not None:
            final_scores = final_scores.masked_fill(mask == 0, -1e9)
        
        attn_weights = torch.softmax(final_scores, dim=-1)
        context = torch.matmul(attn_weights, V)
        
        output = context.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        output = self.out_proj(output)
        output = self.norm(output + x)
        
        result = {
            'attention_weights': attn_weights,
            'intent_scores': intent_scores,
            'intent_weight': intent_weight.mean().item(),
            'content_weight': content_weight.mean().item(),
            'task_type': task_type
        }
        
        if return_loss and self.training:
            intent_loss = self._compute_intent_loss(I)
            result['intent_loss'] = intent_loss
        
        return output, result
    
    def _compute_weights(
        self,
        I: torch.Tensor,
        consciousness_state: Optional[torch.Tensor],
        task_type: Optional[str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_heads, seq_len, d_k = I.size()

        strategy = self.weight_config.strategy

        if strategy == WeightBalancingStrategy.FIXED:
            intent_w = torch.full(
                (batch_size,),
                self.weight_config.base_intent_weight,
                device=I.device,
                dtype=I.dtype
            )

        elif strategy == WeightBalancingStrategy.DYNAMIC:
            mean_over_seq = I.mean(dim=2)
            flat = mean_over_seq.view(batch_size, num_heads * d_k)

            if consciousness_state is not None and self.intent_config.use_entropy:
                entropy = consciousness_state[..., 1:2]
                entropy_expanded = entropy.expand(batch_size, 1)
                flat = torch.cat([flat, entropy_expanded], dim=-1)
            else:
                # 如果没有意识状态或不使用熵，需要填充0以匹配网络输入维度
                padding = torch.zeros(batch_size, 1, device=I.device, dtype=I.dtype)
                flat = torch.cat([flat, padding], dim=-1)

            intent_w = self.intent_weight_net(flat).squeeze(-1)

        elif strategy == WeightBalancingStrategy.TASK_AWARE:
            base_w = self.weight_config.base_intent_weight
            if task_type:
                base_w += self.weight_config.task_type_boost.get(task_type, 0.0)
            intent_w = torch.full((batch_size,), base_w, device=I.device, dtype=I.dtype)

        else:  # HYBRID
            base_w = self.weight_config.base_intent_weight
            base_tensor = torch.full((batch_size,), base_w, device=I.device, dtype=I.dtype)

            mean_over_seq = I.mean(dim=2)
            flat = mean_over_seq.view(batch_size, num_heads * d_k)

            if consciousness_state is not None and self.intent_config.use_entropy:
                entropy = consciousness_state[..., 1:2]
                entropy_expanded = entropy.expand(batch_size, 1)
                flat = torch.cat([flat, entropy_expanded], dim=-1)
            else:
                # 如果没有意识状态或不使用熵，需要填充0以匹配网络输入维度
                padding = torch.zeros(batch_size, 1, device=I.device, dtype=I.dtype)
                flat = torch.cat([flat, padding], dim=-1)

            dynamic_adjust = self.intent_weight_net(flat).squeeze(-1) * 0.2

            intent_w = base_tensor + dynamic_adjust

        intent_w = torch.clamp(
            intent_w,
            self.weight_config.min_intent_weight,
            self.weight_config.max_intent_weight
        )
        content_w = 1.0 - intent_w

        if consciousness_state is not None and self.intent_config.use_entropy:
            energy = consciousness_state[..., 0]
            attention = consciousness_state[..., 2]
            entropy = consciousness_state[..., 1]

            focus_level = (energy + attention) / 2
            certainty = 1.0 - entropy

            adjustment_factor = (focus_level + certainty) / 2

            intent_w = intent_w * (0.5 + 0.5 * adjustment_factor)
            content_w = 1.0 - intent_w

        return intent_w, content_w
    
    def _process_reflection_bias(self, bias: torch.Tensor, I: torch.Tensor) -> torch.Tensor:
        bias_proj = self.reflection_processor(I.transpose(1, 2).contiguous().view(-1, self.d_k * self.num_heads))
        bias_scaled = bias * bias_proj.view(1, self.num_heads, 1, 1)
        return bias_scaled
    
    def _compute_intent_loss(self, I: torch.Tensor) -> torch.Tensor:
        batch_size, num_heads, seq_len, d_k = I.size()

        if self.intent_config.loss_type == IntentLossType.CONTRASTIVE:
            intent_flat = I.reshape(batch_size * num_heads, seq_len, d_k)
            # 归一化特征以提高训练稳定性
            intent_flat = F.normalize(intent_flat, dim=-1)
            sim = torch.matmul(intent_flat, intent_flat.transpose(-2, -1)) / self.intent_config.temperature

            # 更稳定的对比损失计算
            positive_mask = torch.eye(seq_len, dtype=torch.bool, device=I.device)
            positive = sim.masked_select(positive_mask).mean()
            
            negative_mask = ~positive_mask
            negative = sim.masked_select(negative_mask).mean()

            # 使用 hinge loss 风格的稳定计算
            loss = torch.clamp(negative - positive + self.intent_config.margin, min=0.0)
        else:
            loss = torch.tensor(0.0)

        return loss * self.intent_config.lambda_intent


class ImprovedReflectionEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。ImprovedReflectionEngine(final)是改进反思引擎，error_patterns检测规则驱动。项目中另有2个同名类(complete训练系统+archive归档版本)，建议以此版为权威实现。)"""
    def __init__(self):
        self.causal_graph = None
        self.error_patterns = {}
        self.reflection_history = []
        self._init_error_patterns()
    
    def _init_error_patterns(self):
        self.error_patterns = {
            'value_mismatch': {
                'detect': lambda out, exp: abs(out - exp) > 0.5 if isinstance(out, (int, float)) and isinstance(exp, (int, float)) else False,
                'suggestion': '调整计算逻辑，检查数值精度',
                'bias_strength': 1.5
            },
            'logical_error': {
                'detect': lambda out, exp: out != exp,
                'suggestion': '重新审视推理链，修正逻辑步骤',
                'bias_strength': 1.2
            },
            'missing_info': {
                'detect': lambda out, exp: out is None,
                'suggestion': '检查数据流，补充必要的输入信息',
                'bias_strength': 2.0
            }
        }
    
    def build_causal_graph(self, execution_trace):
        self.causal_graph = {'nodes': [], 'edges': []}
        
        for i, step in enumerate(execution_trace):
            self.causal_graph['nodes'].append({
                'id': i, 'type': step.get('type', 'unknown'),
                'input': step.get('input_hash'), 'output': step.get('output_hash')
            })
            
            if i > 0:
                self.causal_graph['edges'].append({
                    'from': i-1, 'to': i, 'weight': step.get('confidence', 1.0)
                })
    
    def analyze_error(self, output, expected):
        error_type = self._detect_error_type(output, expected)
        error_location = self._locate_error()
        bias = self._generate_bias(error_location, error_type)
        
        result = {
            'error_detected': error_type is not None,
            'error_type': error_type, 'error_location': error_location,
            'suggestion': self.error_patterns.get(error_type, {}).get('suggestion', '未知'),
            'reflection_bias': bias, 'confidence': 0.8
        }
        self.reflection_history.append(result)
        return result
    
    def _detect_error_type(self, output, expected):
        for pattern_name, pattern in self.error_patterns.items():
            try:
                if pattern['detect'](output, expected):
                    return pattern_name
            except Exception as e:
                _logger.debug("_detect_error_type 执行失败: %s", e)
                continue
        return None
    
    def _locate_error(self):
        if self.causal_graph is None:
            return 0
        min_confidence = float('inf')
        error_location = 0
        for edge in self.causal_graph['edges']:
            if edge['weight'] < min_confidence:
                min_confidence = edge['weight']
                error_location = edge['to']
        return error_location
    
    def _generate_bias(self, error_location, error_type):
        strength = self.error_patterns.get(error_type, {}).get('bias_strength', 1.0)
        bias = torch.zeros(1, 8, 50, 50)
        if error_location < 50:
            for i in range(max(0, error_location-2), min(50, error_location+3)):
                bias[0, :, error_location, i] += strength
                bias[0, :, i, error_location] += strength
        return bias


if __name__ == "__main__":
    print("="*70)
    print("🚀 最终优化版四头注意力")
    print("="*70)
    
    intent_config = IntentTrainingConfig(
        lambda_intent=0.5, temperature=0.05, use_entropy=True
    )
    
    weight_config = WeightBalancingConfig(
        strategy=WeightBalancingStrategy.HYBRID,
        base_intent_weight=0.3, base_content_weight=0.7,
        task_type_boost={'causal': 0.2, 'classification': -0.1}
    )
    
    model = FinalOptimizedFourHeadAttention(
        d_model=128, d_k=16, num_heads=8,
        intent_config=intent_config, weight_config=weight_config
    )
    
    reflection_engine = ImprovedReflectionEngine()
    
    print("\n🧪 测试最终优化版:")
    
    x = torch.randn(2, 20, 128)
    consciousness_states = [
        torch.tensor([[0.9, 0.1, 0.9]]),
        torch.tensor([[0.3, 0.7, 0.3]]),
        torch.tensor([[0.5, 0.5, 0.5]]),
    ]
    
    for i, cs in enumerate(consciousness_states):
        model.train()
        output, info = model(x, consciousness_state=cs, return_loss=True, task_type='causal')
        
        print(f"\n认知状态 {i+1}:")
        print(f"   能量: {cs[0,0]:.2f}, 熵: {cs[0,1]:.2f}, 注意力: {cs[0,2]:.2f}")
        print(f"   意图权重: {info['intent_weight'].item():.4f}")
        print(f"   内容权重: {info['content_weight'].item():.4f}")
        if 'intent_loss' in info:
            print(f"   对比损失: {info['intent_loss']:.4f}")
    
    print("\n✅ 最终优化版四头注意力测试完成！")
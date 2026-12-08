# -*- coding: utf-8 -*-
"""
sparse_attention.py
长序列优化：滑动窗口四头注意力

核心思想：
- 标准注意力：O(n²) 复杂度，n=序列长度
- 滑动窗口注意力：O(n×w) 复杂度，w=窗口大小
- 只计算窗口内的注意力，减少计算量

优化策略：
1. 局部滑动窗口：每个位置只关注窗口内的其他位置
2. 全局 token：特殊 token 可以关注所有位置
3. 稀疏模式：跳连模式，每隔 d 个位置建立连接
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from typing import Dict, Any, Optional, Tuple

from common.L4_1_models.transformer.four.head.compat import FourHeadAttention
from common.L3_0_base import BaseModule
from common.L3_0_base.base.sparse.attention import BaseSparseAttention


class SlidingWindowFourHeadAttention(nn.Module):
    """
    滑动窗口四头注意力
    
    将标准 O(n²) 复杂度降低到 O(n×window_size)
    """
    
    def __init__(
        self,
        d_model: int = 512,
        d_k: int = 64,
        num_heads: int = 8,
        window_size: int = 64,
        use_global_token: bool = True,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.d_model = d_model
        self.d_k = d_k
        self.num_heads = num_heads
        self.window_size = window_size
        self.use_global_token = use_global_token
        
        # QKV 投影
        self.W_Q = nn.Linear(d_model, d_k * num_heads)
        self.W_K = nn.Linear(d_model, d_k * num_heads)
        self.W_V = nn.Linear(d_model, d_k * num_heads)
        
        # I 头（意图）
        self.W_I = nn.Linear(d_model, d_k * num_heads)
        
        # 输出投影
        self.out_proj = nn.Linear(d_k * num_heads, d_model)
        
        # 可学习权重
        self.intent_weight = nn.Parameter(torch.tensor(0.7))
        self.global_weight = nn.Parameter(torch.tensor(0.35))
        
        self.dropout = nn.Dropout(dropout)

        self._use_sdpa = hasattr(F, 'scaled_dot_product_attention')
        self._sdpa_scale = d_k ** 0.5
        
        # 注册因果掩码
        self.register_buffer('causal_mask', self._create_causal_mask(4096))
        
        print(f"🪟 滑动窗口四头注意力初始化完成 (window_size={window_size})")
    
    def _create_causal_mask(self, max_len: int) -> torch.Tensor:
        """创建因果掩码（委托基类）"""
        return BaseSparseAttention.make_causal_mask(max_len, backend="torch")
    
    def _create_sliding_window_mask(self, seq_len: int) -> torch.Tensor:
        """创建滑动窗口掩码（委托基类）"""
        return BaseSparseAttention.make_sliding_window_mask(
            seq_len, self.window_size, backend="torch"
        )
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        reflection_bias: Optional[torch.Tensor] = None,
        consciousness_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        前向传播
        
        参数:
            x: [batch, seq_len, d_model] 输入序列
            mask: [batch, seq_len, seq_len] 注意力掩码
            reflection_bias: [batch, heads, seq_len, seq_len] 反思偏置
            consciousness_state: [batch, 3] 认知状态
        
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
        
        # 计算基础注意力分数
        raw_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        
        # 计算意图一致性分数
        intent_scores = torch.matmul(I, I.transpose(-2, -1)) / (self.d_k ** 0.5)
        
        # 创建滑动窗口掩码
        window_mask = self._create_sliding_window_mask(seq_len)
        window_mask = window_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq, seq]
        window_mask = window_mask.to(x.device)
        
        # 应用掩码
        raw_scores = raw_scores.masked_fill(window_mask == 0, -1e9)
        
        # 应用因果掩码
        if seq_len <= self.causal_mask.size(0):
            causal = self.causal_mask[:seq_len, :seq_len].unsqueeze(0).unsqueeze(0)
            raw_scores = raw_scores.masked_fill(causal.to(x.device) == 0, -1e9)
        
        # 应用额外掩码
        if mask is not None:
            raw_scores = raw_scores.masked_fill(mask == 0, -1e9)
        
        qkv_scores = raw_scores.clone()

        # 意图权重
        intent_weight = torch.sigmoid(self.intent_weight)
        scores = raw_scores + intent_weight * intent_scores
        
        # 反思偏置
        if reflection_bias is not None:
            scores = scores + reflection_bias
        
        # 认知状态调节
        if consciousness_state is not None:
            energy = consciousness_state[..., 0]
            attention = consciousness_state[..., 2]
            focus = (energy + attention) / 2
            dynamic_weight = torch.sigmoid(focus - 0.5)
            scores = scores + dynamic_weight.unsqueeze(-1) * intent_scores
        
        # 注意力计算: SDPA加速 或 手动 softmax×V
        if self._use_sdpa and not self.training:
            attn_weights = torch.softmax(scores, dim=-1)
            context = F.scaled_dot_product_attention(
                Q, K, V,
                attn_mask=None if window_mask is None else window_mask.squeeze(0),
                dropout_p=0.0,
                scale=self._sdpa_scale,
            )
        else:
            attn_weights = torch.softmax(scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            context = torch.matmul(attn_weights, V)
        
        # 输出投影
        output = context.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        output = self.out_proj(output)
        
        return output, {
            'attention_weights': attn_weights,
            'qkv_scores': qkv_scores,
            'intent_scores': intent_scores,
            'window_mask': window_mask
        }

    def forward_both(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        consciousness_state: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        batch_size, seq_len, _ = x.size()

        Q = self.W_Q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        I = self.W_I(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        raw_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)

        window_mask = self._create_sliding_window_mask(seq_len)
        window_mask = window_mask.unsqueeze(0).unsqueeze(0).to(x.device)
        raw_scores = raw_scores.masked_fill(window_mask == 0, -1e9)

        if seq_len <= self.causal_mask.size(0):
            causal = self.causal_mask[:seq_len, :seq_len].unsqueeze(0).unsqueeze(0)
            raw_scores = raw_scores.masked_fill(causal.to(x.device) == 0, -1e9)
        if mask is not None:
            raw_scores = raw_scores.masked_fill(mask == 0, -1e9)

        qkv_only_scores = raw_scores.clone()

        qkv_attn = torch.softmax(qkv_only_scores, dim=-1)
        qkv_ctx = torch.matmul(qkv_attn, V)
        qkv_out = qkv_ctx.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        qkv_out = self.out_proj(qkv_out)

        intent_scores = torch.matmul(I, I.transpose(-2, -1)) / (self.d_k ** 0.5)
        intent_weight_val = torch.sigmoid(self.intent_weight)
        fused_scores = raw_scores + intent_weight_val * intent_scores

        if consciousness_state is not None:
            energy = consciousness_state[..., 0]
            attention = consciousness_state[..., 2]
            focus = (energy + attention) / 2
            dynamic_weight = torch.sigmoid(focus - 0.5)
            fused_scores = fused_scores + dynamic_weight.unsqueeze(-1) * intent_scores

        fused_attn = torch.softmax(fused_scores, dim=-1)
        fused_ctx = torch.matmul(fused_attn, V)
        fused_out = fused_ctx.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        fused_out = self.out_proj(fused_out)

        return {
            'qkv_output': qkv_out,
            'fused_output': fused_out,
            'qkv_attention': qkv_attn,
            'fused_attention': fused_attn,
            'qkv_scores': qkv_only_scores,
            'intent_scores': intent_scores,
            'intent_weight': intent_weight_val,
            'V': V,
        }


class SparseAttentionPatterns(BaseModule):
    """
    稀疏注意力模式
    
    多种稀疏模式组合
    """
    
    @staticmethod
    def dilated_pattern(seq_len: int, dilation: int = 2) -> torch.Tensor:
        """扩张模式：隔 d 个位置建立连接"""
        mask = torch.zeros(seq_len, seq_len)
        
        for i in range(seq_len):
            for j in range(seq_len):
                if (i - j) % dilation == 0:
                    mask[i, j] = 1.0
        
        return mask
    
    @staticmethod
    def strided_pattern(seq_len: int, stride: int = 3) -> torch.Tensor:
        """跳连模式：每隔 stride 个位置建立连接"""
        mask = torch.zeros(seq_len, seq_len)
        
        for i in range(seq_len):
            for j in range(0, seq_len, stride):
                if abs(i - j) <= stride:
                    mask[i, j] = 1.0
        
        return mask
    
    @staticmethod
    def random_sparse_pattern(seq_len: int, density: float = 0.1) -> torch.Tensor:
        """随机稀疏模式：随机保留 density 比例的连接"""
        mask = (torch.rand(seq_len, seq_len) < density).float()
        mask = mask.fill_diagonal_(0)  # 排除自注意力
        return mask


class HybridSparseAttention(nn.Module):
    """
    混合稀疏注意力
    
    组合滑动窗口 + 全局 token + 稀疏模式
    """
    
    def __init__(
        self,
        d_model: int = 512,
        d_k: int = 64,
        num_heads: int = 8,
        window_size: int = 64,
        use_global: bool = True,
        use_dilated: bool = False,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.d_model = d_model
        self.d_k = d_k
        self.num_heads = num_heads
        self.window_size = window_size
        self.use_global = use_global
        self.use_dilated = use_dilated
        
        # QKV 投影
        self.W_Q = nn.Linear(d_model, d_k * num_heads)
        self.W_K = nn.Linear(d_model, d_k * num_heads)
        self.W_V = nn.Linear(d_model, d_k * num_heads)
        
        # I 头
        self.W_I = nn.Linear(d_model, d_k * num_heads)
        
        # 输出投影
        self.out_proj = nn.Linear(d_k * num_heads, d_model)
        
        # 全局 token（可选）
        if use_global:
            self.global_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        self.dropout = nn.Dropout(dropout)
        
        print("🔗 混合稀疏注意力初始化完成")
        print(f"   - 滑动窗口: {window_size}")
        print(f"   - 全局 token: {use_global}")
        print(f"   - 扩张模式: {use_dilated}")
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """前向传播"""
        batch_size, seq_len, _ = x.size()
        
        # 添加全局 token
        if self.use_global:
            global_tok = self.global_token.expand(batch_size, -1, -1)
            x = torch.cat([global_tok, x], dim=1)
            seq_len += 1
        
        # QKV
        Q = self.W_Q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # I 向量
        I = self.W_I(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # 注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        intent_scores = torch.matmul(I, I.transpose(-2, -1)) / (self.d_k ** 0.5)
        
        # 创建组合掩码
        combined_mask = self._create_combined_mask(seq_len, batch_size)
        
        # 应用掩码
        scores = scores.masked_fill(combined_mask == 0, -1e9)
        
        # 意图权重
        scores = scores + 0.1 * intent_scores
        
        # Softmax
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        context = torch.matmul(attn_weights, V)
        output = context.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        output = self.out_proj(output)
        
        # 移除全局 token
        if self.use_global:
            output = output[:, 1:, :]
        
        return output, {'attention_weights': attn_weights}
    
    def _create_combined_mask(self, seq_len: int, batch_size: int) -> torch.Tensor:
        """创建组合掩码"""
        mask = torch.zeros(batch_size, 1, seq_len, seq_len)
        
        # 滑动窗口掩码
        for b in range(batch_size):
            for i in range(seq_len):
                start = max(0, i - self.window_size // 2)
                end = min(seq_len, i + self.window_size // 2 + 1)
                mask[b, 0, i, start:end] = 1.0
        
        # 全局 token 可以关注所有
        if self.use_global and seq_len > 1:
            mask[:, 0, 0, :] = 1.0  # 全局 token 关注所有
            mask[:, 0, :, 0] = 1.0  # 所有关注全局 token
        
        return mask.to(next(self.parameters()).device)


# ==================== 性能基准测试 ====================
def benchmark_attention():
    """基准测试：比较标准注意力 vs 滑动窗口注意力"""
    print("="*70)
    print("📊 长序列注意力性能基准测试")
    print("="*70)
    
    # 测试配置
    seq_lengths = [64, 128, 256, 512, 1024]
    d_model = 512
    d_k = 64
    num_heads = 8
    window_size = 64
    
    # 创建模型
    standard_attention = FourHeadAttention(d_model, d_k, num_heads)
    sliding_attention = SlidingWindowFourHeadAttention(d_model, d_k, num_heads, window_size)
    
    results = []
    
    print("\n🧪 基准测试:")
    print(f"{'序列长度':<12} {'标准注意力':<15} {'滑动窗口':<15} {'加速比':<10}")
    print("-"*70)
    
    for seq_len in seq_lengths:
        x = torch.randn(1, seq_len, d_model)
        
        # 标准注意力
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.time()
        with torch.no_grad():
            _ = standard_attention(x)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        standard_time = time.time() - start
        
        # 滑动窗口注意力
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.time()
        with torch.no_grad():
            _ = sliding_attention(x)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        sliding_time = time.time() - start
        
        # 计算加速比
        speedup = standard_time / (sliding_time + 1e-8)
        
        results.append({
            'seq_len': seq_len,
            'standard': standard_time,
            'sliding': sliding_time,
            'speedup': speedup
        })
        
        print(f"{seq_len:<12} {standard_time*1000:>10.2f}ms  {sliding_time*1000:>10.2f}ms  {speedup:>8.2f}x")
    
    print("\n📈 分析:")
    for r in results:
        if r['seq_len'] >= 256:
            theoretical_speedup = r['seq_len'] / window_size
            print(f"  序列长度 {r['seq_len']}: 理论加速 ~{theoretical_speedup:.1f}x, 实际加速 {r['speedup']:.2f}x")
    
    return results


# ==================== 使用示例 ====================
if __name__ == "__main__":
    print("="*70)
    print("🪟 滑动窗口四头注意力演示")
    print("="*70)
    
    # 创建模型
    sliding_attention = SlidingWindowFourHeadAttention(
        d_model=128,
        d_k=16,
        num_heads=8,
        window_size=32
    )
    
    # 测试不同序列长度
    test_lengths = [32, 64, 128, 256]
    
    print("\n🧪 序列长度测试:")
    
    for seq_len in test_lengths:
        x = torch.randn(1, seq_len, 128)
        
        start = time.time()
        output, info = sliding_attention(x)
        elapsed = time.time() - start
        
        print(f"\n序列长度 {seq_len}:")
        print(f"  输出形状: {output.shape}")
        print(f"  推理时间: {elapsed*1000:.2f}ms")
        print(f"  注意力权重形状: {info['attention_weights'].shape}")
    
    # 运行基准测试
    print("\n" + "="*70)
    benchmark_attention()
    
    print("\n✅ 滑动窗口四头注意力演示完成")
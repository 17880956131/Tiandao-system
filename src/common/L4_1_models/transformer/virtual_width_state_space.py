# -*- coding: utf-8 -*-
"""
虚拟宽度状态空间（Virtual Width State Space）

[P170] 参考字节跳动VWN（Virtual Width Networks）思想实现

核心思想：
- 将"状态容量"从"计算容量"中分离出来
- 模型拥有比计算宽度大得多的状态空间
- 每一层只访问状态空间的一小部分进行计算
- 处理完后把结果写回去
- 状态空间越大，模型能携带的信息越多，但计算量基本不变

与P169循环Transformer的关系：
- 循环Transformer：用时间换深度（同一组层反复使用）
- VWN：用状态空间换容量（计算宽度不变，状态空间扩大）
- 两者结合：有效容量 = 有效深度 × 有效状态宽度

使用方式：
    from common.L4_1_models.transformer.virtual_width_state_space import VirtualWidthStateSpace
    
    state_space = VirtualWidthStateSpace(
        d_model=256,
        num_slots=8,
        slot_dim=256,
        num_access_slots=2,
    )
    
    # 前向传播
    output = state_space(x, transformer_layer)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, Tuple, List
import math


class VirtualWidthStateSpace(nn.Module):
    """虚拟宽度状态空间
    
    将状态容量从计算容量中分离，支持大状态空间、小计算宽度的模式。
    每个slot是一个独立的状态向量，每次计算只访问部分slots。
    """
    
    def __init__(
        self,
        d_model: int,
        num_slots: int = 8,
        slot_dim: Optional[int] = None,
        num_access_slots: int = 2,
        use_router: bool = True,
        use_slot_gate: bool = True,
        dropout: float = 0.1,
    ):
        """初始化虚拟宽度状态空间
        
        Args:
            d_model: 模型计算宽度
            num_slots: 状态slot数量（虚拟宽度倍数）
            slot_dim: 每个slot的维度，默认等于d_model
            num_access_slots: 每次计算访问的slot数量
            use_router: 是否使用学习式路由（否则固定轮询）
            use_slot_gate: 是否使用slot间门控
            dropout: dropout率
        """
        super().__init__()
        
        self.d_model = d_model
        self.num_slots = num_slots
        self.slot_dim = slot_dim or d_model
        self.num_access_slots = min(num_access_slots, num_slots)
        self.use_router = use_router
        self.use_slot_gate = use_slot_gate
        
        # 状态slots（可学习参数）
        self.state_slots = nn.Parameter(
            torch.randn(num_slots, self.slot_dim) * 0.02
        )
        
        # Slot路由网络（根据输入决定访问哪些slots）
        if use_router:
            self.slot_router = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, num_slots),
            )
        else:
            self.slot_router = None
        
        # Slot投影（d_model <-> slot_dim）
        if self.slot_dim != d_model:
            self.input_proj = nn.Linear(d_model, self.slot_dim)
            self.output_proj = nn.Linear(self.slot_dim, d_model)
        else:
            self.input_proj = nn.Identity()
            self.output_proj = nn.Identity()
        
        # Slot间门控机制
        if use_slot_gate:
            self.slot_gate = nn.Sequential(
                nn.Linear(self.slot_dim * 2, self.slot_dim),
                nn.Sigmoid()
            )
        else:
            self.slot_gate = None
        
        # 输出归一化
        self.output_norm = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Slot活跃度统计（运行时统计，非参数）
        self.register_buffer('slot_access_count', torch.zeros(num_slots))
        self.register_buffer('slot_write_count', torch.zeros(num_slots))
        
        # 当前轮询索引（用于非学习式路由）
        self._current_rotation_idx = 0
    
    def reset_stats(self):
        """重置slot活跃度统计"""
        self.slot_access_count.zero_()
        self.slot_write_count.zero_()
    
    def get_slot_access_stats(self) -> Dict[str, Any]:
        """获取slot活跃度统计"""
        total_access = self.slot_access_count.sum().item()
        total_write = self.slot_write_count.sum().item()
        
        access_dist = (self.slot_access_count / max(total_access, 1)).tolist()
        write_dist = (self.slot_write_count / max(total_write, 1)).tolist()
        
        # 计算活跃度熵（衡量slot使用是否均衡）
        access_entropy = 0.0
        for p in access_dist:
            if p > 0:
                access_entropy -= p * math.log2(p)
        max_entropy = math.log2(self.num_slots)
        normalized_entropy = access_entropy / max_entropy if max_entropy > 0 else 0
        
        return {
            'num_slots': self.num_slots,
            'total_access': total_access,
            'total_write': total_write,
            'access_distribution': access_dist,
            'write_distribution': write_dist,
            'access_entropy': access_entropy,
            'normalized_entropy': normalized_entropy,
            'active_slots': sum(1 for c in self.slot_access_count if c > 0),
        }
    
    def _route_slots(self, x: torch.Tensor) -> torch.Tensor:
        """路由：决定访问哪些slots
        
        Args:
            x: 输入张量 (batch, seq_len, d_model)
            
        Returns:
            slot_indices: 要访问的slot索引 (num_access_slots,)
        """
        batch_size = x.shape[0]
        
        if self.use_router and self.slot_router is not None:
            # 学习式路由：根据输入内容决定访问哪些slots
            pooled = x.mean(dim=1)  # (batch, d_model)
            slot_scores = self.slot_router(pooled)  # (batch, num_slots)
            # 取top-k slots
            _, slot_indices = torch.topk(slot_scores, self.num_access_slots, dim=-1)
            # 对batch取平均（简化：用第一个样本的路由）
            slot_indices = slot_indices[0]  # (num_access_slots,)
        else:
            # 固定轮询路由
            start_idx = self._current_rotation_idx
            slot_indices = torch.arange(
                start_idx, start_idx + self.num_access_slots
            ) % self.num_slots
            self._current_rotation_idx = (
                self._current_rotation_idx + self.num_access_slots
            ) % self.num_slots
        
        return slot_indices
    
    def forward(
        self,
        x: torch.Tensor,
        transformer_layer: nn.Module,
        *args,
        **kwargs
    ) -> torch.Tensor:
        """前向传播：访问部分slots，进行计算，写回结果
        
        Args:
            x: 输入张量 (batch, seq_len, d_model)
            transformer_layer: Transformer层（用于计算）
            *args, **kwargs: 传递给transformer_layer的其他参数
            
        Returns:
            output: 输出张量 (batch, seq_len, d_model)
        """
        batch_size, seq_len, _ = x.shape
        
        # 1. 路由：决定访问哪些slots
        slot_indices = self._route_slots(x)
        
        # 更新访问统计
        for idx in slot_indices:
            self.slot_access_count[idx] += 1
        
        # 2. 读取选中的slots
        selected_slots = self.state_slots[slot_indices]  # (num_access_slots, slot_dim)
        
        # 3. 将输入投影到slot维度
        x_proj = self.input_proj(x)  # (batch, seq_len, slot_dim)
        
        # 4. 融合输入和slot状态
        # 将slot信息注入到输入中
        slot_agg = selected_slots.mean(dim=0, keepdim=True).unsqueeze(0)  # (1, 1, slot_dim)
        x_with_slots = x_proj + slot_agg  # 广播相加
        
        # 5. 通过Transformer层计算
        if hasattr(transformer_layer, 'forward'):
            output = transformer_layer(x_with_slots, *args, **kwargs)
            # 处理输出（可能是tuple）
            if isinstance(output, tuple):
                hidden = output[0]
                extra_outputs = output[1:]
            else:
                hidden = output
                extra_outputs = None
        else:
            hidden = x_with_slots
            extra_outputs = None
        
        # 6. Slot间门控：控制写回强度
        if self.slot_gate is not None:
            # 计算每个slot的写入门控
            for i, slot_idx in enumerate(slot_indices):
                slot_state = self.state_slots[slot_idx].unsqueeze(0)  # (1, slot_dim)
                hidden_mean = hidden.mean(dim=(0, 1), keepdim=True)  # (1, 1, slot_dim)
                gate_input = torch.cat([slot_state, hidden_mean.squeeze(0)], dim=-1)
                gate = self.slot_gate(gate_input)  # (1, slot_dim)
                
                # 门控写回
                new_slot_state = slot_state * (1 - gate) + hidden_mean.squeeze(0) * gate
                # 使用in-place操作更新state_slots（注意：这会影响计算图）
                with torch.no_grad():
                    self.state_slots[slot_idx] = new_slot_state.squeeze(0)
                self.slot_write_count[slot_idx] += 1
        else:
            # 直接写回（平均）
            hidden_mean = hidden.mean(dim=(0, 1))  # (slot_dim,)
            with torch.no_grad():
                for slot_idx in slot_indices:
                    self.state_slots[slot_idx] = (
                        self.state_slots[slot_idx] * 0.9 + hidden_mean * 0.1
                    )
                    self.slot_write_count[slot_idx] += 1
        
        # 7. 投影回d_model维度
        output_proj = self.output_proj(hidden)  # (batch, seq_len, d_model)
        
        # 8. 残差连接 + 归一化
        output = self.output_norm(x + self.dropout(output_proj))
        
        if extra_outputs is not None:
            return (output,) + extra_outputs
        return output
    
    def get_effective_width(self) -> int:
        """获取有效宽度（计算宽度 × 虚拟宽度倍数）"""
        return self.d_model * self.num_slots
    
    def get_config(self) -> Dict[str, Any]:
        """获取配置"""
        return {
            'd_model': self.d_model,
            'num_slots': self.num_slots,
            'slot_dim': self.slot_dim,
            'num_access_slots': self.num_access_slots,
            'use_router': self.use_router,
            'use_slot_gate': self.use_slot_gate,
            'effective_width': self.get_effective_width(),
            'virtual_width_factor': self.num_slots,
        }


class VirtualWidthTransformerLayer(nn.Module):
    """集成虚拟宽度状态空间的Transformer层
    
    将VWN状态空间与Transformer层结合，每一层只访问部分状态slots。
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: Optional[int] = None,
        dropout: float = 0.1,
        num_slots: int = 8,
        slot_dim: Optional[int] = None,
        num_access_slots: int = 2,
        use_virtual_width: bool = True,
    ):
        """初始化虚拟宽度Transformer层
        
        Args:
            d_model: 模型维度
            n_heads: 注意力头数
            d_ff: 前馈网络维度
            dropout: dropout率
            num_slots: 状态slot数量
            slot_dim: slot维度
            num_access_slots: 每次访问的slot数量
            use_virtual_width: 是否启用虚拟宽度
        """
        super().__init__()
        
        self.d_model = d_model
        self.use_virtual_width = use_virtual_width
        
        # 标准Transformer组件
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff or d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff or d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # 虚拟宽度状态空间
        if use_virtual_width:
            self.state_space = VirtualWidthStateSpace(
                d_model=d_model,
                num_slots=num_slots,
                slot_dim=slot_dim,
                num_access_slots=num_access_slots,
                dropout=dropout,
            )
        else:
            self.state_space = None
    
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """前向传播
        
        Args:
            x: 输入张量 (batch, seq_len, d_model)
            
        Returns:
            output: 输出张量
        """
        # 自注意力
        residual = x
        x = self.norm1(x)
        attn_out, _ = self.self_attn(x, x, x)
        x = residual + attn_out
        
        # 前馈网络
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x
        
        # 虚拟宽度状态空间交互
        if self.state_space is not None:
            # 使用一个简单的"恒等变换层"作为transformer_layer传入
            # 实际计算已经在上面完成，这里只做状态空间的读写
            x = self.state_space(x, nn.Identity())
        
        return x
    
    def get_state_space_stats(self) -> Optional[Dict[str, Any]]:
        """获取状态空间统计"""
        if self.state_space is not None:
            return self.state_space.get_slot_access_stats()
        return None


def create_virtual_width_transformer(
    d_model: int,
    n_layers: int,
    n_heads: int,
    num_slots: int = 8,
    num_access_slots: int = 2,
    **kwargs
) -> nn.ModuleList:
    """创建虚拟宽度Transformer层列表
    
    Args:
        d_model: 模型维度
        n_layers: 层数
        n_heads: 注意力头数
        num_slots: 每个层的slot数量
        num_access_slots: 每次访问的slot数量
        **kwargs: 其他参数
        
    Returns:
        ModuleList of VirtualWidthTransformerLayer
    """
    layers = nn.ModuleList([
        VirtualWidthTransformerLayer(
            d_model=d_model,
            n_heads=n_heads,
            num_slots=num_slots,
            num_access_slots=num_access_slots,
            **kwargs
        )
        for _ in range(n_layers)
    ])
    return layers

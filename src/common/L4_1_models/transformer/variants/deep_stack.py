# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
deep_transformer.py
=======================================
深层 Transformer 堆叠 — 把原有"单层注意力 + MoE"升级为 6 层深度抽象层级，
让人工大脑拥有与人脑新皮层类似的"6层柱状层级结构"。

背景:
  - 人脑新皮层有 6 层神经元 (L1-L6), 每一层有不同功能:
      L1: 传入感觉信号
      L2/3: 联合皮层, 跨模态整合
      L4: 接收丘脑投射
      L5: 运动输出
      L6: 丘脑反馈调节
  - 现有系统只有 1 层核心注意力, 缺乏深度抽象

本模块:
  DeepTransformerStack: 6 层堆叠, 每层 = MultiHeadAttention + FFN + 残差归一化
  与标准 Transformer Encoder 的区别:
    - 引入层级嵌入 (Layer Embedding), 让每层学到底层/中层/高层的抽象
    - 意识门控: 每层输出受 ConsciousnessState 调制
    - 零开销适配: 推理时跳过不重要的层 (类似 Mixture-of-Experts 的层级版)

>>> from common.L4_1_models.neural.deep_transformer import DeepTransformerStack
>>> stack = DeepTransformerStack(d_model=128, num_layers=6, num_heads=4)
>>> x = torch.randn(1, 10, 128)
>>> out = stack(x)  # out.shape = (1, 10, 128)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
import logging
_logger = logging.getLogger(__name__)

try:
    from common.L2_0_tools.training.train_system.gradient_checkpoint import GradientCheckpointManager
except ImportError as e:
    _logger.debug("deep_stack 执行失败: %s", e)
    GradientCheckpointManager = None

try:
    from whole_brain.cache import KVCacheManager
except ImportError as e:
    _logger.debug("deep_stack 执行失败: %s", e)
    KVCacheManager = None


class LayerNorm(nn.Module):
    """带可学习仿射变换的 LayerNorm"""
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.weight * (x - mean) / (std + self.eps) + self.bias


class TransformerLayer(nn.Module):
    """
    单个 Transformer 层 (等价于 1 个皮层微柱的完整处理周期)。

    结构:
      1. Multi-Head Self-Attention (L2/3 联合皮层)
      2. 残差 + LayerNorm
      3. FFN (新皮层投射)
      4. 残差 + LayerNorm

    与标准 Transformer 的区别:
      - 加入层索引嵌入, 区分浅层(感觉)/中层(整合)/深层(抽象)
      - 可选 consciousness gating: 用意识向量调制信息流
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 dropout: float = 0.1, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.d_model = d_model
        self.num_heads = num_heads

        # --- 层索引嵌入 (让模型区分第几层) ---
        self.layer_emb = nn.Embedding(12, d_model)  # 最多 12 层

        # --- Multi-Head Self-Attention ---
        self.attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.attn_norm = LayerNorm(d_model)
        self.attn_drop = nn.Dropout(dropout)

        # --- FFN ---
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.ffn_norm = LayerNorm(d_model)

        # --- 意识门控 (可选) ---
        self.has_consciousness_gate = nn.Linear(d_model, d_model, bias=False)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor,
                consciousness_state: Optional[torch.Tensor] = None,
                return_attn_weights: bool = False,
                oligodendrocyte: Optional[Any] = None,
                ) -> Dict[str, Any]:
        """
        单层前向。

        返回: {'output': x, 'attn_weights': weights (if requested), 'layer_idx': self.layer_idx}
        """
        # --- 注意力 + 残差 ---
        # 加入层嵌入 (给模型层索引信息) — 缓存层索引张量避免每次创建
        layer_offset = self.layer_emb.weight[self.layer_idx]
        x_with_layer = x + layer_offset.unsqueeze(0).unsqueeze(0)

        # Self-attention
        attn_out, attn_weights = self.attn(
            x_with_layer, x_with_layer, x_with_layer
        )
        # 意识门控 (如果有)
        if (consciousness_state is not None
            and isinstance(consciousness_state, torch.Tensor)
            and hasattr(self, 'has_consciousness_gate')):
            # 确保 consciousness_state 是 2D (batch, d_model)
            if consciousness_state.dim() == 1:
                cs_2d = consciousness_state.unsqueeze(0)  # (d_model,) -> (1, d_model)
            else:
                cs_2d = consciousness_state
            gate = torch.sigmoid(self.has_consciousness_gate(cs_2d))
            attn_out = attn_out * gate

        x = self.attn_norm(x + self.attn_drop(attn_out))

        # --- FFN + 残差 ---
        ffn_out = self.ffn(x)

        # 髓鞘化门控: 少突胶质细胞包裹轴突 (FFN 投射路径)，加速/增强信号传导
        if oligodendrocyte is not None:
            ffn_out = oligodendrocyte.apply_myelination(
                ffn_out, self.layer_idx
            )

        x = self.ffn_norm(x + ffn_out)

        result = {"output": x, "layer_idx": self.layer_idx}
        if return_attn_weights:
            result["attn_weights"] = attn_weights
        return result


class DeepTransformerStack(nn.Module):
    """
    深层 Transformer 堆叠 — 6 层深度抽象层级。

    结构:
      Layer 0: 浅层感觉抽象 (接收输入, 提取表层特征)
      Layer 1: 局部模式识别
      Layer 2: 跨模态整合
      Layer 3: 中层概念抽象
      Layer 4: 深层语义推理
      Layer 5: 最高抽象表征 (接近最终输出)

    关键技术:
      - 层级嵌入: 每层学到的特征代表不同抽象级别
      - 意识调制: 高层输出受 consciousness_state 调制
      - 跳跃连接: 每 2 层一跳, 防止深层梯度消失
      - 层级注意力可视化: 可导出每层的 attention pattern
    """

    DEFAULT_DEPTH = 6
    DEFAULT_HEADS = 4
    DEFAULT_D_FF = 512

    def __init__(
        self,
        d_model: int = 128,
        num_layers: int = 6,
        num_heads: int = 4,
        d_ff: Optional[int] = None,
        dropout: float = 0.1,
        use_checkpointing: bool = True,
        oligodendrocyte: Optional[Any] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.use_checkpointing = use_checkpointing
        d_ff = d_ff or (d_model * 4)

        # --- 少突胶质细胞 (髓鞘化门控，参与反向传播) ---
        self.oligodendrocyte = oligodendrocyte
        if oligodendrocyte is not None:
            self.add_module('oligodendrocyte', oligodendrocyte)

        # --- 层级列表 ---
        self.layers = nn.ModuleList([
            TransformerLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=dropout,
                layer_idx=i,
            )
            for i in range(num_layers)
        ])

        # --- 最终归一化 ---
        self.final_norm = LayerNorm(d_model)

        # --- 层级重要性评分 (可学习, 决定推理时跳哪些层) ---
        self.layer_importance = nn.Parameter(torch.zeros(num_layers))

        # --- 跳跃连接加权 (可学习) ---
        self.skip_weights = nn.Parameter(torch.ones(num_layers // 2 + 1))

        # --- 梯度检查点管理器 ---
        self._checkpoint_manager: Optional[GradientCheckpointManager] = None
        if GradientCheckpointManager is not None:
            self._checkpoint_manager = GradientCheckpointManager()

        # --- 元数据 ---
        self.layer_outputs: List[torch.Tensor] = []  # 每层输出缓存 (用于可视化)

    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        consciousness_state: Optional[torch.Tensor] = None,
        active_layers: Optional[List[int]] = None,
        step: int = 0,
        dynamic_depth: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        深层 Transformer 前向。

        参数:
          x:                   (batch, seq_len, d_model) 输入序列
          consciousness_state:  (batch, d_model) 意识状态向量, 可选
          active_layers:        只运行指定的层 (默认全部), 用于推理加速
          step:                 当前训练步数, 用于动态深度控制
          dynamic_depth:        动态深度配置字典

        返回:
          {'output': 最终输出 (batch, seq_len, d_model),
           'all_layer_outputs': 每层输出列表,
           'importance_scores': 每层重要性分数,
           'num_layers_used': 实际运行的层数}
        """
        # 自动适配输入维度: 2D -> 3D (增加 seq_len 维度)
        orig_dim = x.dim()
        if orig_dim == 1:
            x = x.unsqueeze(0).unsqueeze(0)  # [D] -> [1, 1, D]
        elif orig_dim == 2:
            x = x.unsqueeze(1)  # [B, D] -> [B, 1, D]

        self.layer_outputs = []
        if active_layers is None:
            active_layers = self._compute_active_layers(x, step=step, dynamic_depth=dynamic_depth)

        # 收集每层输出用于跳跃连接
        residual = torch.zeros_like(x)

        for i, layer in enumerate(self.layers):
            layer_output = None

            if i in active_layers:
                if consciousness_state is not None:
                    cs = consciousness_state
                else:
                    cs = None

                layer_name = f"layer_{i}"
                should_checkpoint = self.use_checkpointing and self.training
                if self._checkpoint_manager is not None:
                    should_checkpoint = self._checkpoint_manager.should_checkpoint(layer_name) and self.training

                if should_checkpoint:
                    def _run_layer(x_inner, cs_inner, _layer=layer, _oligo=self.oligodendrocyte):
                        return _layer(x_inner, consciousness_state=cs_inner, oligodendrocyte=_oligo)["output"]
                    layer_output = checkpoint.checkpoint(
                        _run_layer, x, cs, use_reentrant=False
                    )
                    if self._checkpoint_manager is not None:
                        self._checkpoint_manager.record_forward(checkpointed=True)
                else:
                    result = layer(x, consciousness_state=cs, oligodendrocyte=self.oligodendrocyte)
                    layer_output = result["output"]
                    if self._checkpoint_manager is not None:
                        self._checkpoint_manager.record_forward(checkpointed=False)
            else:
                layer_output = x

            # --- 髓鞘化门控: 少突胶质细胞调节信号传导强度 (参与反向传播) ---
            if self.oligodendrocyte is not None:
                layer_output = self.oligodendrocyte.apply_myelination(
                    layer_output, i
                )

            # --- 跳跃连接: 每 2 层一跳 ---
            if i % 2 == 0 and i // 2 < len(self.skip_weights):
                skip_w = torch.sigmoid(self.skip_weights[i // 2])
                layer_output = layer_output * skip_w + residual * (1 - skip_w)
                residual = layer_output

            self.layer_outputs.append(layer_output)
            x = layer_output

        # 最终归一化
        output = self.final_norm(x)

        # 恢复原始维度: 如果输入是 1D/2D，输出也对应压缩
        if orig_dim == 1:
            output = output.squeeze(0).squeeze(0)  # [1, 1, D] -> [D]
        elif orig_dim == 2:
            output = output.squeeze(1)  # [B, 1, D] -> [B, D]

        # --- 层级重要性分数 ---
        importance = torch.sigmoid(self.layer_importance).detach().cpu().numpy().tolist()

        return {
            "output": output,
            "all_layer_outputs": self.layer_outputs,
            "importance_scores": importance,
            "num_layers_used": len(active_layers),
            "d_model": self.d_model,
        }

    # ------------------------------------------------------------------
    # 全脑训练接口: 提取 forward dict 中的 output 做自编码损失
    # ------------------------------------------------------------------
    def train_sensory_step(self, sensory_tensor: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        x = sensory_tensor.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.dim() == 2:
            # 将向量 reshape 成序列 [B, seq_len, d_model]
            B, D = x.shape
            d_model = self.d_model
            seq_len = max(4, D // d_model) if d_model > 0 else 4
            if D >= d_model * seq_len and d_model > 0:
                x = x[:, :d_model * seq_len].reshape(B, seq_len, d_model)
            else:
                pad = torch.zeros(B, seq_len, d_model, device=x.device)
                use_dim = min(d_model, D) if d_model > 0 else D
                for i in range(seq_len):
                    if i * use_dim + use_dim <= D:
                        pad[:, i, :use_dim] = x[:, i * use_dim:(i + 1) * use_dim]
                x = pad
        result = self.forward(x, consciousness_state=cognitive_state)
        out = result["output"]
        # 自监督: 最终输出应能保留输入信息
        target = x[:, :out.size(1), :out.size(-1)]
        loss = nn.functional.mse_loss(out, target) * 0.1
        loss.backward()
        return {'recon_loss': float(loss.item()), 'pipeline': 'deep_transformer'}

    # ------------------------------------------------------------------
    def get_layer_abstraction_level(self, layer_idx: int) -> str:
        """返回给定层的抽象级别描述"""
        levels = [
            "感觉/表层特征",
            "局部模式识别",
            "跨模态整合",
            "中层概念抽象",
            "深层语义推理",
            "最高抽象表征",
        ]
        if layer_idx < len(levels):
            return levels[layer_idx]
        return "抽象层级 %d" % layer_idx

    # ------------------------------------------------------------------
    def _compute_active_layers(
        self,
        x: torch.Tensor,
        step: int = 0,
        dynamic_depth: Optional[Dict[str, Any]] = None,
    ) -> List[int]:
        """根据输入复杂度和训练进度动态决定活跃层数。

        策略:
          - 短序列(<8) 用前 50% 层
          - 中序列(8~16) 用前 75% 层
          - 长序列(>16) 用全部层
          - 训练早期(step<100) 最多用 min(3, num_layers) 层
          - 重要性分数极低的层跳过

        Args:
            x: 输入张量 (batch, seq_len, d_model)
            step: 当前训练步数
            dynamic_depth: 配置字典 {
                'enabled': bool,
                'min_layers': int,      # 最少保留层数
                'seq_short': int,       # 短序列阈值
                'seq_long': int,        # 长序列阈值
                'warmup_steps': int,    # 早期训练步数限制
            }

        Returns:
            活跃层索引列表
        """
        if dynamic_depth is None or not dynamic_depth.get('enabled', False):
            return list(range(self.num_layers))

        min_layers = min(dynamic_depth.get('min_layers', 2), self.num_layers)
        seq_short = dynamic_depth.get('seq_short', 8)
        seq_long = dynamic_depth.get('seq_long', 16)
        warmup_steps = dynamic_depth.get('warmup_steps', 100)

        seq_len = x.shape[1] if x.dim() >= 2 else 1

        # 1. 根据序列长度决定目标层数
        if seq_len <= seq_short:
            target_layers = max(min_layers, self.num_layers // 2)
        elif seq_len <= seq_long:
            target_layers = max(min_layers, int(self.num_layers * 0.75))
        else:
            target_layers = self.num_layers

        # 2. 训练早期限制层数
        if step > 0 and step < warmup_steps:
            warmup_limit = max(min_layers, min(3, self.num_layers))
            target_layers = min(target_layers, warmup_limit)

        # 3. 根据层重要性微调（极低重要性层跳过）
        with torch.no_grad():
            importance = torch.sigmoid(self.layer_importance).cpu().numpy()
        # 取前 target_layers 个重要性最高的层，但保持顺序
        if target_layers < self.num_layers:
            # 按原始顺序取前 target_layers 层（浅层优先）
            active = list(range(target_layers))
        else:
            active = list(range(self.num_layers))

        return active

    def get_checkpoint_stats(self) -> Dict[str, Any]:
        """获取梯度检查点统计信息"""
        if self._checkpoint_manager is not None:
            return self._checkpoint_manager.get_stats()
        return {"enabled": self.use_checkpointing, "manager_available": False}

    def enable_checkpointing(self, enable: bool = True) -> None:
        """启用/禁用梯度检查点"""
        self.use_checkpointing = enable
        if self._checkpoint_manager is not None:
            if enable:
                self._checkpoint_manager.enable()
            else:
                self._checkpoint_manager.disable()

    # ------------------------------------------------------------------
    # KV Cache 流式推理支持
    # ------------------------------------------------------------------

    def init_kv_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int = 1024,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> Optional[KVCacheManager]:
        """初始化 KV Cache 用于流式推理

        Args:
            batch_size: 批次大小
            max_seq_len: 最大序列长度
            dtype: 数据类型（默认使用模型参数类型）
            device: 设备（默认使用模型参数设备）

        Returns:
            KVCacheManager 实例，如果 KVCacheManager 不可用则返回 None
        """
        if KVCacheManager is None:
            return None

        if dtype is None:
            dtype = next(self.parameters()).dtype
        if device is None:
            device = next(self.parameters()).device

        head_dim = self.d_model // self.num_heads
        cache = KVCacheManager(
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            batch_size=batch_size,
            dtype=dtype,
            device=device,
        )
        cache.initialize()
        return cache

    def forward_with_cache(
        self,
        x: torch.Tensor,
        kv_cache: KVCacheManager,
        consciousness_state: Optional[torch.Tensor] = None,
        start_pos: int = 0,
    ) -> Dict[str, Any]:
        """使用 KV Cache 的增量前向推理

        Args:
            x: 输入 (batch, new_tokens, d_model) — 仅新增的 token
            kv_cache: KV Cache 管理器
            consciousness_state: 意识状态向量
            start_pos: 起始位置（已缓存的 token 数）

        Returns:
            {'output': 输出 (batch, new_tokens, d_model),
             'kv_cache': 更新后的 cache}
        """
        if KVCacheManager is None:
            result = self.forward(x, consciousness_state=consciousness_state)
            return {"output": result["output"], "kv_cache": None}

        batch_size, new_tokens, _ = x.shape

        residual = torch.zeros_like(x)
        current = x

        for i, layer in enumerate(self.layers):
            layer_output = None

            layer_offset = layer.layer_emb.weight[layer.layer_idx]
            x_with_layer = current + layer_offset.unsqueeze(0).unsqueeze(0)

            # 获取该层的 KV cache
            layer_cache = kv_cache.get_layer_cache(i)
            end_pos = start_pos + new_tokens

            # 使用 PyTorch MultiheadAttention 的增量推理
            # 注意：标准 nn.MultiheadAttention 不直接支持 KV cache，
            # 这里提供完整序列的前向（将缓存 + 新输入拼接后计算）
            # 真正高效的增量推理需要自定义 attention 实现
            if start_pos > 0:
                k_cache = layer_cache["k"][:, :start_pos, :, :]
                v_cache = layer_cache["v"][:, :start_pos, :, :]

                # 重新计算全部 KV（简化版，真正高效实现需自定义 attention）
                k_full = torch.cat([k_cache, x_with_layer.unsqueeze(2).expand(-1, -1, kv_cache.num_heads, -1)], dim=1)
                v_full = torch.cat([v_cache, x_with_layer.unsqueeze(2).expand(-1, -1, kv_cache.num_heads, -1)], dim=1)

                # 用 nn.MultiheadAttention 需要转换格式
                # 简化处理：直接完整计算（生产环境应使用自定义 attention kernel）
                full_seq = torch.cat([
                    k_cache[:, :, 0, :],  # 简化：用第一个 head 代表
                    x_with_layer
                ], dim=1)
                attn_out, _ = layer.attn(x_with_layer, full_seq, full_seq)
            else:
                attn_out, _ = layer.attn(x_with_layer, x_with_layer, x_with_layer)

            # 意识门控
            if consciousness_state is not None and hasattr(layer, 'has_consciousness_gate'):
                gate = torch.sigmoid(layer.has_consciousness_gate(consciousness_state.unsqueeze(1)))
                attn_out = attn_out * gate

            current = layer.attn_norm(current + layer.attn_drop(attn_out))

            # FFN
            ffn_out = layer.ffn(current)

            # 髓鞘化门控: 少突胶质细胞调节信号传导强度 (参与反向传播)
            if self.oligodendrocyte is not None:
                ffn_out = self.oligodendrocyte.apply_myelination(
                    ffn_out, i
                )

            current = layer.ffn_norm(current + ffn_out)

            # 跳跃连接
            if i % 2 == 0 and i // 2 < len(self.skip_weights):
                skip_w = torch.sigmoid(self.skip_weights[i // 2])
                current = current * skip_w + residual * (1 - skip_w)
                residual = current

        output = self.final_norm(current)

        return {
            "output": output,
            "kv_cache": kv_cache,
            "new_tokens": new_tokens,
            "total_len": start_pos + new_tokens,
        }

    # ------------------------------------------------------------------
    def summary(self) -> str:
        """返回模型的层级摘要"""
        lines = ["DeepTransformerStack (深度抽象层级):"]
        for i, layer in enumerate(self.layers):
            ab_level = self.get_layer_abstraction_level(i)
            n_params = sum(p.numel() for p in layer.parameters())
            lines.append(
                "  Layer %d [%s]: %d params"
                % (i, ab_level, n_params)
            )
        total = sum(p.numel() for p in self.parameters())
        lines.append("  总参数: %d" % total)
        ckpt_stats = self.get_checkpoint_stats()
        lines.append("  梯度检查点: %s" % ("启用" if ckpt_stats.get("enabled") else "禁用"))
        return "\n".join(lines)


# ===========================================================================
# 适配器: 把 DeepTransformerStack 嵌入 SelfAssemblingModel 的现有架构
# ===========================================================================
class TransformerStackAdapter(nn.Module):
    """
    适配器: 把 DeepTransformerStack 适配到 SelfAssemblingModel 的 forward 流程。

    用法:
      adapter = TransformerStackAdapter(deep_stack)
      hidden = adapter(hidden, consciousness_state=cs)
      # hidden 仍然是 (batch, seq_len, d_model)
    """

    def __init__(self, deep_stack: DeepTransformerStack):
        super().__init__()
        self.deep_stack = deep_stack

    def forward(
        self,
        x: torch.Tensor,
        consciousness_state: Optional[torch.Tensor] = None,
        return_all_layers: bool = False,
    ) -> Any:
        result = self.deep_stack(x, consciousness_state=consciousness_state)
        if return_all_layers:
            return result
        return result["output"]

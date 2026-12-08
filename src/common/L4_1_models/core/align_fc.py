# -*- coding: utf-8 -*-
"""
AlignFC - 特征对齐全连接层（核心训练栈组件）

将不同模态的感知特征对齐到统一的隐藏维度，
为下游的多模态融合和核心模型推理准备标准化输入。

设计目标:
  - 轻量: 单 hidden + GELU + 输出层（~3-5万参数）
  - 自适应: 支持任意输入维度，自动适配到目标维度
  - 可训练: 提供完整的 state_dict / load_state_dict 接口
  - 零依赖: 不硬编码其他模块引用

配置驱动:
  - 在 _system_mount.yaml 中通过 init_method: get_align_fc 注册
  - 在 unified_training_orchestrator.py 中以 lr=5e-4 注册为独立训练组
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, Optional

from ._types import AlignFCConfig

_logger = logging.getLogger("common.L5_0_core.align_fc")


class AlignFC(nn.Module):
    """
    特征对齐全连接层 - 多模态感知特征的维度标准化器。

    典型使用场景:
    vision_features [B, 512] → AlignFC → [B, 256]
    audio_features  [B, 384] → AlignFC → [B, 256]
    touch_features  [B, 128] → AlignFC → [B, 256]

    所有模态输出维度一致，便于后续融合和核心模型处理。
    """

    _ACTIVATIONS = {
        "gelu": F.gelu,
        "relu": F.relu,
        "tanh": torch.tanh,
        "silu": F.silu,
    }

    def __init__(self, config: Optional[AlignFCConfig] = None, **kwargs):
        super().__init__()
        cfg = config or AlignFCConfig(**kwargs)
        self.input_dim = cfg.input_dim
        self.hidden_dim = cfg.hidden_dim
        self.output_dim = cfg.output_dim
        self.dropout_p = cfg.dropout
        self._use_ln = cfg.use_layer_norm
        self._use_residual = cfg.use_residual
        self._activation_name = cfg.activation
        self._activation = self._ACTIVATIONS.get(
            cfg.activation, F.gelu
        )

        # 主投影路径
        self.fc1 = nn.Linear(cfg.input_dim, cfg.hidden_dim, bias=True)
        self.fc2 = nn.Linear(cfg.hidden_dim, cfg.output_dim, bias=True)

        # 可选组件
        if cfg.use_layer_norm:
            self.layer_norm = nn.LayerNorm(cfg.output_dim)
        else:
            self.layer_norm = None

        self.dropout = nn.Dropout(p=cfg.dropout)

        # 维度不匹配时的跳接投影
        if cfg.use_residual and cfg.input_dim != cfg.output_dim:
            self._shortcut_proj = nn.Linear(
                cfg.input_dim, cfg.output_dim, bias=False
            )
        elif cfg.use_residual:
            self._shortcut_proj = None  # 恒等跳接
        else:
            self._shortcut_proj = None  # 无残差

        # 初始化
        self._init_weights()
        _logger.info(
            "AlignFC initialized: in=%d, hid=%d, out=%d, activation=%s",
            cfg.input_dim, cfg.hidden_dim, cfg.output_dim, cfg.activation,
        )

    # ============================================================
    # 初始化
    # ============================================================
    def _init_weights(self):
        for m in (self.fc1, self.fc2):
            nn.init.xavier_uniform_(m.weight, gain=0.5)
            nn.init.zeros_(m.bias)
        if self._shortcut_proj is not None:
            nn.init.xavier_uniform_(self._shortcut_proj.weight, gain=0.1)

    # ============================================================
    # 前向传播
    # ============================================================
    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        对齐前向传播。

        Args:
            x: 输入张量 [B, input_dim] 或 [B, seq_len, input_dim]
            attention_mask: 可选注意力掩码 [B, seq_len]，1=有效, 0=填充

        Returns:
            对齐后的张量 [B, output_dim] 或 [B, seq_len, output_dim]
        """
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float32)

        # 处理 numpy / list 输入
        original_shape = x.shape
        x_flat = x.float()

        # 线性投影 + 激活 + dropout
        h = self.fc1(x_flat)
        h = self._activation(h)
        h = self.dropout(h)
        out = self.fc2(h)

        # 残差连接
        if self._use_residual:
            if self._shortcut_proj is not None:
                shortcut = self._shortcut_proj(x_flat)
            else:
                shortcut = x_flat  # 维度匹配时直接使用
            out = out + 0.3 * shortcut  # 0.3 残差权重，稳定训练

        # LayerNorm
        if self.layer_norm is not None:
            out = self.layer_norm(out)

        # 应用注意力掩码（如果提供）
        if attention_mask is not None:
            mask = attention_mask.float().unsqueeze(-1)
            out = out * mask

        # 恢复原始形状（如果输入是 3D）
        if len(original_shape) == 3 and out.dim() == 2:
            out = out.view(original_shape[0], original_shape[1], -1)

        return out

    # ============================================================
    # 便捷接口: 对齐 + 归一化 + 融合权重计算
    # ============================================================
    def align_and_normalize(
        self, x: torch.Tensor, p: float = 2.0
    ) -> torch.Tensor:
        """对齐后进行 L2 归一化。"""
        aligned = self.forward(x)
        norm = torch.norm(aligned, p=p, dim=-1, keepdim=True).clamp(min=1e-6)
        return aligned / norm

    def compute_alignment_score(
        self, source: torch.Tensor, target: torch.Tensor
    ) -> float:
        """计算源特征与目标的对齐度分数（余弦相似度均值）。"""
        a_src = self.align_and_normalize(source)
        a_tgt = self.align_and_normalize(target)
        sim = F.cosine_similarity(a_src, a_tgt, dim=-1)
        return float(sim.mean().item())

    # ============================================================
    # 状态接口
    # ============================================================
    def get_config(self) -> Dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
            "dropout": self.dropout_p,
            "use_layer_norm": self._use_ln,
            "use_residual": self._use_residual,
            "activation": self._activation_name,
        }

    def get_trainable_params(self) -> int:
        """返回可训练参数数量。"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extra_repr(self) -> str:
        return (
            f"in={self.input_dim}, hid={self.hidden_dim}, "
            f"out={self.output_dim}, act={self._activation_name}, "
            f"ln={self._use_ln}, residual={self._use_residual}"
        )


# ============================================================
# 配置驱动的工厂函数（_system_mount.yaml 的 init_method 调用入口）
# ============================================================
_ALIGN_FC_INSTANCE: Optional[AlignFC] = None


def get_align_fc(config: Optional[Dict[str, Any]] = None, **kwargs) -> AlignFC:
    """
    获取 AlignFC 单例 - 供系统初始化和动态注入使用。

    优先级: 显式 config > kwargs > 默认配置

    典型调用:
      # 1. 系统初始化 (来自 _system_mount.yaml)
      get_align_fc()
      # 2. 自定义维度
      get_align_fc({"input_dim": 512, "output_dim": 256})
    """
    global _ALIGN_FC_INSTANCE

    if _ALIGN_FC_INSTANCE is None:
        merged = {}
        if config:
            merged.update(config)
        merged.update({k: v for k, v in kwargs.items() if v is not None})

        cfg_kwargs = {}
        for key in ("input_dim", "hidden_dim", "output_dim",
                    "dropout", "use_layer_norm", "use_residual",
                    "activation"):
            if key in merged:
                cfg_kwargs[key] = merged[key]

        cfg = AlignFCConfig(**cfg_kwargs)
        _ALIGN_FC_INSTANCE = AlignFC(cfg)
        _logger.info("AlignFC singleton created: params=%d",
                     _ALIGN_FC_INSTANCE.get_trainable_params())

    return _ALIGN_FC_INSTANCE


def reset_align_fc() -> None:
    """重置单例 - 用于测试和重新初始化场景。"""
    global _ALIGN_FC_INSTANCE
    _ALIGN_FC_INSTANCE = None


__all__ = ["AlignFC", "AlignFCConfig", "get_align_fc", "reset_align_fc"]

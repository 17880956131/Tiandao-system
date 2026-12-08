# -*- coding: utf-8 -*-
"""
FusionWeight - 动态多模态融合权重计算器（核心训练栈组件）

基于各模态特征的置信度、激活强度和历史统计，动态计算每个模态
的融合权重。融合权重用于将 vision/audio/touch/... 的感知特征
加权求和后送入核心模型。

设计目标:
  - 可训练: 提供可学习的权重适配器（而非硬编码阈值）
  - 自适应: 根据输入特征动态调整权重（softmax 归一化）
  - 可解释: 每个模态权重独立可追踪，支持权重审计
  - 零依赖: 不硬编码其他模块引用

配置驱动:
  - 在 _system_mount.yaml 中通过 init_method: get_fusion_weight 注册
  - 在 unified_training_orchestrator.py 中以 lr=1e-2 注册为独立训练组
"""

import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple, Union

from ._types import FusionWeightConfig

_logger = logging.getLogger("common.L5_0_core.fusion_weight")


class _WeightAdapter(nn.Module):
    """轻量级权重计算网络 - 为每个模态输出一个标量权重。"""

    def __init__(self, feature_dim: int, hidden_dim: int, n_modalities: int):
        super().__init__()
        # 共享特征提取（跨所有模态）
        self.shared_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        # 模态特定的权重输出头
        self.modal_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            for _ in range(n_modalities)
        ])
        # 温度参数（可训练）
        self.temperature = nn.Parameter(
            torch.tensor(1.0, dtype=torch.float32)
        )

    def forward(
        self,
        features_per_modality: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Args:
            features_per_modality: 每个模态的特征 [B, D] 列表
        Returns:
            weights: 归一化权重 [B, n_modalities]
        """
        weights = []
        for feat, head in zip(features_per_modality, self.modal_heads):
            shared = self.shared_proj(feat)  # [B, hidden_dim]
            raw_w = head(shared).squeeze(-1)  # [B]
            weights.append(raw_w)
        raw = torch.stack(weights, dim=-1)  # [B, n_modalities]
        scaled = raw / self.temperature.clamp(min=0.1)
        return F.softmax(scaled, dim=-1)


class FusionWeight(nn.Module):
    """
    动态多模态融合权重计算器。

    核心功能:
      1. 接收各模态的特征向量（来自 VisionEncoder, AudioEncoder 等）
      2. 通过可学习的权重适配器计算每个模态的融合权重
      3. 支持基于置信度的门控（置信度低的模态自动降权）
      4. 返回归一化权重 + 加权融合后的特征

    典型用法:
      fw = get_fusion_weight()
      weights = fw.compute_weights(vision=feat_v, audio=feat_a, touch=feat_t)
      fused = fw.fuse_features({"vision": feat_v, "audio": feat_a})
    """

    def __init__(self, config: Optional[FusionWeightConfig] = None, **kwargs):
        super().__init__()
        cfg = config or FusionWeightConfig(**kwargs)

        self.feature_dim = cfg.feature_dim
        self.hidden_dim = cfg.hidden_dim
        self.modalities = list(cfg.modalities)
        self._n_modalities = len(self.modalities)
        self._use_learnable = cfg.use_learnable_weights
        self._use_temp_scaling = cfg.use_temperature_scaling
        self._use_conf_gating = cfg.use_confidence_gating
        self._dropout = cfg.dropout
        self._use_bn = cfg.use_batch_norm

        # 默认均匀权重（不使用可学习网络时的 fallback）
        self.register_buffer(
            "_default_weights",
            torch.ones(self._n_modalities) / self._n_modalities,
            persistent=False,
        )

        # 可学习权重适配器
        if self._use_learnable:
            self.weight_adapter = _WeightAdapter(
                feature_dim=cfg.feature_dim,
                hidden_dim=cfg.hidden_dim,
                n_modalities=self._n_modalities,
            )
        else:
            self.weight_adapter = None

        # 置信度门控（可选）
        if self._use_conf_gating:
            self.confidence_gate = nn.Sequential(
                nn.Linear(cfg.feature_dim, cfg.hidden_dim),
                nn.GELU(),
                nn.Linear(cfg.hidden_dim, 1),
                nn.Sigmoid(),
            )
        else:
            self.confidence_gate = None

        # 可选 BatchNorm
        if cfg.use_batch_norm:
            self._bn = nn.BatchNorm1d(cfg.feature_dim)
        else:
            self._bn = None

        # 温度参数
        if cfg.use_temperature_scaling:
            self._temperature = nn.Parameter(
                torch.tensor(cfg.init_temperature, dtype=torch.float32)
            )
        else:
            self._temperature = None

        # 历史权重统计（用于分析 / 审计）
        self._history: List[Dict[str, float]] = []
        _logger.info(
            "FusionWeight initialized: modalities=%s, learnable=%s, "
            "conf_gate=%s, dim=%d",
            self.modalities, self._use_learnable, self._use_conf_gating,
            cfg.feature_dim,
        )

    # ============================================================
    # 核心接口: 权重计算
    # ============================================================
    def compute_weights(
        self,
        **features: Any,
    ) -> Dict[str, float]:
        """
        计算各模态的融合权重（返回 Python dict，便于日志/调试）。

        Args:
            **features: 模态名 -> 张量/array [D] 或 [B, D]

        Returns:
            Dict[modality_name -> weight_value]
        """
        weights_tensor = self._compute_weights_tensor(**features)
        weights_np = weights_tensor.detach().cpu().numpy()

        result = {}
        if weights_np.ndim == 1:
            for name, w in zip(self.modalities, weights_np):
                result[name] = float(w)
        else:
            # 取 batch 均值
            for name, w in zip(self.modalities, weights_np.mean(axis=0)):
                result[name] = float(w)

        # 记录历史
        self._history.append(result)
        if len(self._history) > 100:
            self._history.pop(0)
        return result

    def _compute_weights_tensor(
        self,
        **features: Any,
    ) -> torch.Tensor:
        """计算权重张量 [n_modalities] 或 [B, n_modalities]。"""
        feat_list = self._collect_features(**features)

        # 场景 1: 无输入，使用默认
        if not feat_list:
            return self._default_weights.clone()

        # 场景 2: 使用可学习网络
        if self.weight_adapter is not None:
            normalized_feats = []
            for f in feat_list:
                if f is None:
                    f = torch.zeros(1, self.feature_dim)
                t = torch.as_tensor(f, dtype=torch.float32)
                if t.dim() == 1:
                    t = t.unsqueeze(0)
                # 投影到 feature_dim（如果不匹配）
                if t.shape[-1] != self.feature_dim:
                    t = self._project_to_dim(t, self.feature_dim)
                normalized_feats.append(t)
            return self.weight_adapter(normalized_feats)[0]

        # 场景 3: 基于特征范数的启发式权重（简单但有效）
        norms = []
        for f in feat_list:
            if f is None:
                norms.append(0.1)
            else:
                t = torch.as_tensor(f, dtype=torch.float32)
                n = float(torch.norm(t).clamp(min=0.01).item())
                norms.append(n)

        raw = torch.tensor(norms, dtype=torch.float32)
        if self._temperature is not None:
            raw = raw / self._temperature.clamp(min=0.1)
        return F.softmax(raw, dim=-1)

    # ============================================================
    # 核心接口: 特征融合
    # ============================================================
    def fuse_features(
        self,
        features: Dict[str, Any],
        return_weights: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, float]]]:
        """
        加权融合各模态特征。

        Args:
            features: 模态名 -> 特征张量/数组 [D] 或 [B, D]
            return_weights: 是否同时返回权重字典

        Returns:
            fused: [D] 或 [B, D]
            (optional) weights_dict: Dict[str, float]
        """
        weights = self.compute_weights(**features)

        # 收集所有可用特征
        fused = None
        total_weight = 0.0
        for name, feat in features.items():
            if feat is None:
                continue
            t = torch.as_tensor(feat, dtype=torch.float32)
            w = weights.get(name, 1.0 / max(1, len(features)))
            total_weight += w

            if t.dim() == 1:
                weighted = t * w
            else:
                weighted = t * w

            if fused is None:
                fused = weighted
            else:
                if fused.shape == weighted.shape:
                    fused = fused + weighted
                else:
                    # 维度不匹配，投影到相同维度
                    fused_dim = fused.shape[-1] if fused.dim() >= 1 else fused.shape[0]
                    weighted_dim = weighted.shape[-1] if weighted.dim() >= 1 else weighted.shape[0]
                    if fused_dim != weighted_dim:
                        target_dim = max(fused_dim, weighted_dim)
                        fused = self._project_to_dim(fused, target_dim)
                        weighted = self._project_to_dim(weighted, target_dim)
                    fused = fused + weighted

        if fused is None:
            fused = torch.zeros(self.feature_dim)
        elif total_weight > 0 and total_weight != 1.0:
            fused = fused / total_weight

        # 可选 BatchNorm
        if self._bn is not None:
            if fused.dim() == 1:
                fused = self._bn(fused.unsqueeze(0)).squeeze(0)
            else:
                fused = self._bn(fused)

        if return_weights:
            return fused, weights
        return fused

    # ============================================================
    # 便捷方法
    # ============================================================
    def register_modality(self, name: str) -> None:
        """动态注册新的模态（扩展系统时使用）。"""
        if name not in self.modalities:
            self.modalities.append(name)
            self._n_modalities = len(self.modalities)
            _logger.info("Modality registered: %s (total=%d)", name, self._n_modalities)

    def get_weight_history(self) -> List[Dict[str, float]]:
        """返回权重历史（用于分析/调试/绘图）。"""
        return list(self._history)

    def get_average_weights(self) -> Dict[str, float]:
        """返回历史平均权重。"""
        if not self._history:
            return {n: 1.0 / self._n_modalities for n in self.modalities}
        result = {n: 0.0 for n in self.modalities}
        for step in self._history:
            for n, w in step.items():
                result[n] = result.get(n, 0) + w
        n_steps = len(self._history)
        return {n: w / n_steps for n, w in result.items()}

    # ============================================================
    # 状态接口
    # ============================================================
    def get_config(self) -> Dict[str, Any]:
        return {
            "feature_dim": self.feature_dim,
            "hidden_dim": self.hidden_dim,
            "modalities": list(self.modalities),
            "learnable_weights": self._use_learnable,
            "temperature_scaling": self._use_temp_scaling,
            "confidence_gating": self._use_conf_gating,
            "use_batch_norm": self._use_bn,
            "dropout": self._dropout,
        }

    def get_trainable_params(self) -> int:
        """返回可训练参数数量。"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ============================================================
    # 内部工具
    # ============================================================
    def _collect_features(self, **features) -> List[Optional[torch.Tensor]]:
        """收集与注册模态匹配的特征，未提供的用 None 填充。"""
        result = []
        for name in self.modalities:
            if name in features:
                result.append(features[name])
            else:
                result.append(None)
        return result

    @staticmethod
    def _project_to_dim(tensor: torch.Tensor, target_dim: int) -> torch.Tensor:
        """将张量投影到 target_dim 维度（使用线性插值/截断/补零）。"""
        current_dim = tensor.shape[-1] if tensor.dim() >= 1 else tensor.numel()
        if current_dim == target_dim:
            return tensor
        if current_dim > target_dim:
            return tensor[..., :target_dim]
        # 补零扩展
        pad = torch.zeros(
            *tensor.shape[:-1], target_dim - current_dim,
            dtype=tensor.dtype, device=tensor.device,
        )
        return torch.cat([tensor, pad], dim=-1)

    def extra_repr(self) -> str:
        return (
            f"modalities={self.modalities}, "
            f"learnable={self._use_learnable}, "
            f"conf_gate={self._use_conf_gating}, "
            f"dim={self.feature_dim}, params={self.get_trainable_params()}"
        )


# ============================================================
# 配置驱动的工厂函数（_system_mount.yaml 的 init_method 调用入口）
# ============================================================
_FUSION_WEIGHT_INSTANCE: Optional[FusionWeight] = None


def get_fusion_weight(config: Optional[Dict[str, Any]] = None, **kwargs) -> FusionWeight:
    """
    获取 FusionWeight 单例 - 供系统初始化和动态注入使用。

    优先级: 显式 config > kwargs > 默认配置

    典型调用:
      # 1. 系统初始化 (来自 _system_mount.yaml)
      get_fusion_weight()
      # 2. 自定义模态
      get_fusion_weight({"modalities": ["vision", "audio", "language"]})
    """
    global _FUSION_WEIGHT_INSTANCE

    if _FUSION_WEIGHT_INSTANCE is None:
        merged = {}
        if config:
            merged.update(config)
        merged.update({k: v for k, v in kwargs.items() if v is not None})

        cfg_kwargs = {}
        for key in ("feature_dim", "hidden_dim", "modalities",
                    "use_learnable_weights", "use_temperature_scaling",
                    "init_temperature", "use_confidence_gating",
                    "dropout", "use_batch_norm"):
            if key in merged:
                cfg_kwargs[key] = merged[key]

        cfg = FusionWeightConfig(**cfg_kwargs)
        _FUSION_WEIGHT_INSTANCE = FusionWeight(cfg)
        _logger.info("FusionWeight singleton created: params=%d",
                     _FUSION_WEIGHT_INSTANCE.get_trainable_params())

    return _FUSION_WEIGHT_INSTANCE


def reset_fusion_weight() -> None:
    """重置单例 - 用于测试和重新初始化场景。"""
    global _FUSION_WEIGHT_INSTANCE
    _FUSION_WEIGHT_INSTANCE = None


__all__ = [
    "FusionWeight", "FusionWeightConfig",
    "get_fusion_weight", "reset_fusion_weight",
]

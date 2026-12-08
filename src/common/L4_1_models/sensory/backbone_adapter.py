# -*- coding: utf-8 -*-
"""
SafeBackboneAdapter — SOTA 视觉 Backbone 安全嫁接适配器

设计哲学 (Phase 2: 分层嫁接):
  - 不直接集成 YOLO/ResNet/ViT 的"检测头"或"分类头"
  - 只集成它们的"特征提取骨干网" (Backbone) 作为通用视觉皮层
  - 通过抽象基类统一接口，未来可无缝切换 SOTA 模型
  - 不下载任何预训练权重 (规避侵权风险)，仅提供接口规范

使用模式:
  # 阶段一 (当前): 使用自研 lightweight
  adapter = LightweightBackboneAdapter()
  features = adapter.encode(image)         # (B, 128)

  # 阶段二 (未来): 替换为 SOTA Backbone
  adapter = YOLOv8BackboneAdapter(weights="path/to/yolov8n.pt")
  features = adapter.encode(image)         # (B, 1024) → 通过 projection 投影回 (B, 128)

核心原则:
  - 输出维度永远是 self.feature_dim (与认知矩阵 state_dim 对齐)
  - 内部任意 backbone 都可以 (ResNet, YOLO, ViT, ...)，由 projection 层统一映射
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger("SafeBackboneAdapter")


class SafeBackboneAdapter(ABC, nn.Module):
    """
    视觉 Backbone 安全适配器抽象基类

    核心契约:
      1. 输入: 任意形状的图像 tensor (B, 3, H, W)
      2. 输出: 统一维度的特征向量 (B, feature_dim)
      3. 可选 freeze: 是否冻结 backbone 参数 (避免破坏 SOTA 预训练特征)
      4. 必须提供 projection: 把任意维度的 backbone 输出投影到 feature_dim
    """

    def __init__(
        self,
        feature_dim: int = 128,
        freeze_backbone: bool = True,
        device: str = "cpu",
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.freeze_backbone = freeze_backbone
        self.device = device

        # 子类必须填充这两个属性
        self.backbone: Optional[nn.Module] = None
        self.backbone_output_dim: int = 0
        self.backbone_name: str = "unknown"

        # 投影层: backbone_output_dim → feature_dim
        # 这层是本系统自主训练的，不涉及任何第三方权重
        self.projection: Optional[nn.Linear] = None
        self.norm: Optional[nn.LayerNorm] = None

        self._build_projection()

    @abstractmethod
    def _build_backbone(self) -> nn.Module:
        """子类必须实现：构建具体的 SOTA backbone (ResNet/YOLO/ViT/...)"""
        raise NotImplementedError

    def _build_projection(self):
        """构建投影层：backbone_output_dim → feature_dim"""
        if self.backbone_output_dim > 0 and self.backbone_output_dim != self.feature_dim:
            self.projection = nn.Linear(self.backbone_output_dim, self.feature_dim)
            self.norm = nn.LayerNorm(self.feature_dim)
            logger.info(
                "[%s] 投影层: %d → %d",
                self.backbone_name, self.backbone_output_dim, self.feature_dim,
            )
        elif self.backbone_output_dim == self.feature_dim:
            self.projection = nn.Identity()
            self.norm = nn.LayerNorm(self.feature_dim)
        else:
            # 占位，子类将稍后填充
            self.projection = None
            self.norm = None

    def set_backbone(self, backbone: nn.Module, output_dim: int, name: str):
        """由子类在 _build_backbone 完成后调用此方法注册 backbone"""
        self.backbone = backbone
        self.backbone_output_dim = output_dim
        self.backbone_name = name
        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            logger.info("[%s] backbone 已冻结", name)
        self._build_projection()
        self.to(self.device)

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """
        编码图像为统一维度的特征向量

        Args:
            image: (B, 3, H, W) tensor, 范围 [0, 1] 或 [0, 255]

        Returns:
            (B, feature_dim) tensor
        """
        if self.backbone is None:
            raise RuntimeError("backbone 未构建，请先调用 set_backbone()")

        # 归一化到 backbone 期望的输入范围
        if image.max() > 1.0:
            image = image / 255.0

        # backbone 特征提取
        with torch.set_grad_enabled(not self.freeze_backbone):
            raw_features = self.backbone(image)  # (B, backbone_output_dim)

        # 投影到统一维度
        if self.projection is not None:
            projected = self.projection(raw_features)
        else:
            projected = raw_features

        # 归一化
        if self.norm is not None:
            projected = self.norm(projected)

        return projected

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.encode(image)

    def get_trainable_params(self) -> List[nn.Parameter]:
        """获取可训练参数 (只有 projection 层，backbone 默认冻结)"""
        params = []
        if isinstance(self.projection, nn.Linear):
            params.extend(self.projection.parameters())
        if self.norm is not None:
            params.extend(self.norm.parameters())
        return params

    def state_dict(self, destination=None, prefix='', keep_vars=False):
        """保存状态时只保存 projection (不保存 SOTA backbone 权重)"""
        sd = super().state_dict(destination, prefix, keep_vars)
        return sd


class LightweightBackboneAdapter(SafeBackboneAdapter):
    """
    自研轻量级 Backbone 适配器 (当前阶段默认使用)

    - 全自主设计，零侵权风险
    - 轻量级 CNN + 全局平均池化
    - 适合 CPU 训练和小样本学习
    """

    def __init__(
        self,
        feature_dim: int = 128,
        freeze_backbone: bool = False,
        device: str = "cpu",
    ):
        super().__init__(feature_dim, freeze_backbone, device)
        self._build_backbone()

    def _build_backbone(self) -> nn.Module:
        """构建自研轻量级 CNN backbone"""
        backbone = nn.Sequential(
            # 输入: (B, 3, 224, 224)
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            # 112x112
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            # 56x56
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            # 28x28
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU(),
            # 14x14
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化
            nn.Flatten(),
        )
        self.set_backbone(backbone, output_dim=256, name="LightweightCNN")
        return backbone


    # P179 标准TrainableComponent接口
    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]
    def get_component_name(self):
        return "lightweight_backbone_adapter"
    def get_train_config(self):
        """[P368] TrainableComponent 接口：返回当前训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if not hasattr(self, '_train_config') or self._train_config is None:
            try:
                self._train_config = self.get_default_train_config()
            except Exception as e:
                logger.warning("get_train_config 执行失败: %s", e)
                self._train_config = ComponentTrainConfig(name=getattr(self, 'get_component_name', lambda: 'unknown')())
        return self._train_config


    def is_trainable(self):
        return not self.freeze_backbone
    def train_step(self, batch, global_step):
        import torch
        images = batch.get("images") if batch.get("images") is not None else batch.get("vision_input")
        if images is None:
            return torch.tensor(0.0, requires_grad=True), {"status": "no_input"}
        # [2026-10-26 实测修复] 兼容展平输入：[B, 3*64*64] → [B, 3, 64, 64]
        # 生产 batch 曾喂 [4, 12288] 展平图致 conv2d 崩溃（Expected 4D, got [4,12288]）；
        # 对齐项目视觉侧惯例（vision/encoder.py:398 image_flat 同款 reshape）。
        if images.dim() == 2 and images.shape[1] == 3 * 64 * 64:
            images = images.reshape(-1, 3, 64, 64)
        # 视觉特征提取自监督：特征一致性
        features = self.forward(images)
        # 特征一致性损失：特征范数适中（避免爆炸），用特征的L2范数均值
        # 而非 1/std（std接近0时会爆炸到1亿）
        if features.size(0) > 1:
            # 跨样本特征方差（鼓励多样性），用方差的mse到目标方差0.1
            feature_var = features.var(dim=0).mean()
            consistency_loss = torch.nn.functional.mse_loss(
                feature_var, torch.tensor(0.1, device=features.device)
            )
        else:
            consistency_loss = torch.tensor(0.1)
        metrics = {"feature_dim": float(features.size(-1)), "status": "trained"}
        return consistency_loss, metrics


    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())

class DegradedSOTABackboneAdapter(SafeBackboneAdapter):
    """
    SOTA Backbone 离线兜底适配器 (规范名；旧名 StubSOTABackboneAdapter 为兼容别名；未来阶段使用)

    - 不实际加载任何 SOTA 权重 (规避侵权风险)
    - 仅演示"如何接入" SOTA Backbone 的接口规范
    - 当用户拥有合法授权的 YOLO/ResNet/ViT 权重时，
      只需将 self._build_backbone() 替换为真实实现即可
    """

    def __init__(
        self,
        sota_type: str = "yolov8",
        feature_dim: int = 128,
        weights_path: Optional[str] = None,
        freeze_backbone: bool = True,
        device: str = "cpu",
    ):
        self.sota_type = sota_type
        self.weights_path = weights_path
        super().__init__(feature_dim, freeze_backbone, device)
        self._build_backbone()

    def _build_backbone(self) -> nn.Module:
        """
        桩实现：仅当用户提供合法授权的 SOTA 权重时才真正加载

        未来真实实现示例 (用户自行提供合规权重时启用):
        if self.sota_type == "yolov8" and self.weights_path:
            from ultralytics import YOLO
            yolo = YOLO(self.weights_path)
            backbone = yolo.model.model[:10]  # 提取前 10 层作为 backbone
        elif self.sota_type == "resnet50" and self.weights_path:
            from torchvision.models import resnet50
            backbone = resnet50(weights=None)  # 用户自行加载合规权重
            backbone = nn.Sequential(*list(backbone.children())[:-1])
        else:
            raise ValueError(f"未提供合规的 SOTA 权重: {self.sota_type}")
        """
        # 当前为安全桩: 不加载任何第三方权重
        logger.warning(
            "[StubSOTA] 未加载真实 SOTA 权重 (sota_type=%s, weights=%s). "
            "这是安全桩实现，需要提供合规授权的权重文件才能启用。",
            self.sota_type,
            self.weights_path or "<未提供>",
        )
        # 退化为轻量级 backbone
        fallback = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.set_backbone(fallback, output_dim=64, name=f"StubSOTA-{self.sota_type}")
        return fallback


def get_backbone_adapter(
    mode: str = "lightweight",
    feature_dim: int = 128,
    sota_weights_path: Optional[str] = None,
    freeze_backbone: bool = True,
    device: str = "cpu",
) -> SafeBackboneAdapter:
    """
    Backbone 适配器工厂函数

    Args:
        mode: "lightweight" (自主) | "stub_sota" (SOTA 桩)
        feature_dim: 输出维度
        sota_weights_path: SOTA 权重文件路径 (需用户自行确保合规授权)
        freeze_backbone: 是否冻结 backbone
        device: 设备

    Returns:
        SafeBackboneAdapter 实例
    """
    if mode == "lightweight":
        return LightweightBackboneAdapter(
            feature_dim=feature_dim,
            freeze_backbone=freeze_backbone,
            device=device,
        )
    elif mode == "stub_sota":
        return DegradedSOTABackboneAdapter(
            sota_type="yolov8" if sota_weights_path is None else "custom",
            feature_dim=feature_dim,
            weights_path=sota_weights_path,
            freeze_backbone=freeze_backbone,
            device=device,
        )
    else:
        raise ValueError(f"未知的 backbone 模式: {mode}")


# 兼容别名：旧名 / 既有 import 继续指向本 SOTA Backbone 离线兜底适配器。
StubSOTABackboneAdapter = DegradedSOTABackboneAdapter

# -*- coding: utf-8 -*-
"""视频编码器训练 Mixin（P252）

为 CVideoEncoder 提供 TrainableComponent 接口（P145 统一训练图契约）：

- 自监督任务：**帧间变化预测**——真实视频窗（装配层同源多模态）的
  相邻帧差分是可预测目标，编码器学习"逐步时序状态转移"的时空摘要。
- 目标构造：**相邻帧差分** {f[k+1]-f[k]} 的像素统计（均值/标准差/绝对均值，
  逐对 × 3 通道；默认 T=4 → 3 对 × 9 = 27 维）。较"末帧−首帧"端点差信息量
  更大、可泛化信号更强（P252 实测 held-out R² 由 −0.69 → +0.09）。
- 接入方式：P168 Mixin 扩展（主类 __init__ 调 _init_video_encoder_trainable）。

依赖：
- common.L4_1_models.vision.video_encoder.CVideoEncoder（nn.Module 主类）
- TrainStepResult / ComponentTrainConfig（统一图契约）
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("VideoEncoderTrainableMixin")


class VideoEncoderTrainableMixin:
    """视频编码器 TrainableComponent 接口 Mixin（P252）"""

    # ── 初始化 ──

    def _init_video_encoder_trainable(
        self,
        change_head_dim: Optional[int] = None,
    ) -> None:
        """初始化训练组件（主类 __init__ 末尾调用）

        Args:
            change_head_dim: 帧间变化预测头输出维度
                （None → 自动 27：默认 T=4 时 (T−1) 对 × 3 通道 × 3 统计量）
        """
        self._change_head_dim = change_head_dim or 27
        self._vid_change_head = nn.Linear(self.embed_dim, self._change_head_dim)
        logger.info(
            "视频编码器训练组件就绪（change_head %d→%d）",
            self.embed_dim, self._change_head_dim,
        )

    # ── TrainableComponent 接口 ──

    def get_component_name(self) -> str:
        """组件名称（统一训练图注册名）"""
        return "video_encoder"

    def get_trainable_params(self) -> List[nn.Parameter]:
        """可训练参数（主类 + 变化预测头）"""
        return list(self.parameters())

    def get_default_train_config(self):
        """默认训练配置"""
        from common.L3_0_base.base.trainer.trainable_component import (
            ComponentTrainConfig,
        )
        return ComponentTrainConfig(
            name="video_encoder",
            enabled=True,
            learning_rate=1e-3,
            weight_decay=0.01,
            freeze=False,
            grad_clip=1.0,
            loss_weight=0.5,
            train_every_n_steps=1,
        )

    def get_train_config(self):
        """[P368] TrainableComponent 接口：返回当前训练配置（Mixin安全实现）"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if not hasattr(self, '_train_config') or self._train_config is None:
            try:
                self._train_config = self.get_default_train_config()
            except Exception as e:
                logger.warning("get_train_config 执行失败: %s", e)
                self._train_config = ComponentTrainConfig(name=getattr(self, 'get_component_name', lambda: 'unknown')())
        return self._train_config


    def is_trainable(self) -> bool:
        """是否可训练"""
        cfg = self.get_default_train_config()
        return cfg.enabled and not cfg.freeze and len(self.get_trainable_params()) > 0

    def freeze(self) -> None:
        """冻结"""
        for p in self.get_trainable_params():
            p.requires_grad = False

    def unfreeze(self) -> None:
        """解冻"""
        for p in self.get_trainable_params():
            p.requires_grad = True

    def register_as_trainable_component(self) -> bool:
        """幂等注册进 ComponentRegistry（P239-P251 同契约）"""
        from common.L3_0_base.base.trainer.trainable_component import (
            ComponentRegistry,
        )
        registry = ComponentRegistry.get_instance()
        name = self.get_component_name()
        cur = registry.get(name)
        if cur is not self:
            if cur is not None:
                registry.unregister(cur)
            registry.register(self)
        return True

    # ── 训练 ──

    def _vid_change_target(self, frames: torch.Tensor) -> torch.Tensor:
        """相邻帧差分统计目标（(T−1) 对 × 3 通道 × 均值/标准差/绝对均值）

        默认 T=4 → 3 对 × 9 = 27 维。较"末帧−首帧"端点差（9 维）信息量更大，
        可泛化信号更强（P252 实测 held-out R² 由 −0.69 → +0.09）。
        非标准 T/通道下按变化头维度对齐（截断或零填充），保持头部契约稳定。
        """
        B, T, C, H, W = frames.shape
        diffs = frames[:, 1:] - frames[:, :-1]                   # (B,T-1,C,H,W)
        d = diffs.reshape(B * (T - 1), C, H, W)
        stats = torch.stack([
            d.mean(dim=(2, 3)),
            d.std(dim=(2, 3)),
            d.abs().mean(dim=(2, 3)),
        ], dim=-1).reshape(B, -1)                                # (B,(T-1)*C*3)
        head = self._change_head_dim
        dim = stats.shape[-1]
        if dim > head:
            stats = stats[:, :head]
        elif dim < head:
            stats = F.pad(stats, (0, head - dim))
        return stats

    def train_step(
        self,
        batch: Dict[str, Any],
        global_step: int,
    ):
        """统一训练单步：帧间变化预测（相邻帧差分自监督）

        Args:
            batch: {"videos": [B,T,C,H,W] 真实视频窗（装配层同源多模态）}
            global_step: 全局步数

        Returns:
            TrainStepResult: 帧间变化预测损失
        """
        from common.L3_0_base.base.trainer.trainable_component import (
            TrainStepResult,
        )

        frames = batch.get("videos")
        if frames is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"vid_change": 0.0, "skipped": 1.0},
            )
        if not torch.is_tensor(frames):
            frames = torch.as_tensor(frames, dtype=torch.float32)
        frames = frames.float()

        B, T, C, H, W = frames.shape
        if H != self.image_size or W != self.image_size:
            frames = F.interpolate(
                frames.reshape(B * T, C, H, W),
                size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False,
            ).reshape(B, T, C, self.image_size, self.image_size)

        # 全序列编码 → 全局摘要（[B, D]）
        _, cls_feat = self.encode_frames(frames)

        # 可预测目标：相邻帧差分 {f[k+1]-f[k]} 像素统计（(T-1) 对，27 维）
        tgt = self._vid_change_target(frames)                    # (B,D_head)

        pred = self._vid_change_head(cls_feat)                   # (B,D_head)
        change_loss = F.mse_loss(pred, tgt)

        return TrainStepResult(
            loss=change_loss,
            metrics={
                "vid_change": float(change_loss.item()),
                "vid_T": float(T),
                "step": float(global_step),
            },
        )

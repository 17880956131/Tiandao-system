# -*- coding: utf-8 -*-
"""可微画笔渲染器 — [P428] 结合点 3（可微画笔，Hi-DiT 结合专项）

传统 PaintingClosedLoop（loop.py）为 numpy 编排器，面向硬件执行（天工），非可微。
本模块提供 torch 可微版画笔渲染：笔触参数可学习、梯度可回传，接入统一训练图。

  可学习参数（每笔）: 位置 [x1,y1,x2,y2]、风格 [粗细, 压力]、颜色 [r,g,b]
  渲染（向量化高斯软笔刷）: 线段采样 K 点 → 高斯 alpha 场 → 白底逐笔加权混合
  训练目标: 渲染画布 vs 目标图像 MSE → 梯度优化笔触布局/颜色/粗细/压力

设计约束（P371/P373/P363）:
  - 不修改 numpy 版 PaintingClosedLoop（保留硬件执行路径，本模块为训练侧可微路径）
  - 标准 TrainableComponent 五项接口，配置驱动接入统一训练图
  - 无目标图像时安全降级（零 loss，不破坏统一图）
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base import BaseModule
from common.L3_0_base.base.trainer.trainable_component import (
    BaseTrainableComponent,
    TrainStepResult,
)


class DifferentiableBrushRenderer(BaseTrainableComponent, BaseModule):
    """可微画笔渲染器 — 笔触参数经梯度优化逼近目标图像（P428 结合点 3）

    batch 键名（标准）：
      - images / target_image: 目标图像（可选，缺省时零 loss 降级）
      - target_mask: 区域权重（可选，未提供时全图 MSE）

    train_step:
      render(params) → canvas (1,3,H,W) → MSE vs target → 梯度回传笔触参数
    """

    def __init__(
        self,
        canvas_size: tuple = (64, 64),
        n_strokes: int = 32,
        sample_points: int = 16,
        **kwargs,
    ):
        BaseTrainableComponent.__init__(self)
        BaseModule.__init__(self, name="DifferentiableBrushRenderer", **kwargs)

        self.canvas_size = canvas_size
        self.n_strokes = n_strokes
        self.sample_points = sample_points

        # 可学习笔触参数（raw 空间，经 sigmoid/softplus 映射到有效范围）
        self.pos_params = nn.Parameter(torch.randn(n_strokes, 4) * 0.3)  # x1,y1,x2,y2
        self.style_params = nn.Parameter(torch.randn(n_strokes, 2))      # 粗细, 压力
        self.color_params = nn.Parameter(torch.rand(n_strokes, 3))       # r,g,b

    # ---- P373 标准接口 ----
    def get_component_name(self) -> str:
        return "differentiable_brush_renderer"

    def is_trainable(self) -> bool:
        return True

    def get_train_config(self):
        """[P373] TrainableComponent 协议：训练配置（max_grad_norm 由引擎梯度裁剪使用）"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(),
            enabled=True,
            learning_rate=1e-3,
            weight_decay=1e-5,
            freeze=False,
            max_grad_norm=1.0,
        )

    def get_trainable_params(self):
        return list(self.parameters())

    # ---- 可微渲染 ----
    def _render(self) -> torch.Tensor:
        """渲染当前笔触参数 → (1,3,H,W) 画布（训练分辨率）"""
        return self._render_size(self.canvas_size[0], self.canvas_size[1])

    def render_at(self, H: int, W: int) -> torch.Tensor:
        """高清重采样渲染：用当前笔触参数在 H×W 画布上重渲染 → (1,3,H,W)。

        [P453 优化] 训练保持低分辨率（快速构图），生成/服务端用高清画布重采样：
        笔触坐标按画布比例放大、高斯核像素宽度不变 → 相对更细、更清晰，全程可微。
        """
        return self._render_size(H, W)

    def _render_size(self, H: int, W: int) -> torch.Tensor:
        """向量化高斯软笔刷渲染 → (1, 3, H, W) 画布（全程可微，任意分辨率）"""
        pos, style, color = self.pos_params, self.style_params, self.color_params

        # 映射到有效范围（坐标随画布缩放）
        x1 = torch.sigmoid(pos[:, 0]) * (W - 1)
        y1 = torch.sigmoid(pos[:, 1]) * (H - 1)
        x2 = torch.sigmoid(pos[:, 2]) * (W - 1)
        y2 = torch.sigmoid(pos[:, 3]) * (H - 1)
        sigma = F.softplus(style[:, 0]) * 1.5 + 0.5
        pressure = torch.sigmoid(style[:, 1])
        col = torch.sigmoid(color)  # (n, 3)

        # 像素网格
        gy = torch.arange(H, device=pos.device, dtype=torch.float32).view(1, H, 1)
        gx = torch.arange(W, device=pos.device, dtype=torch.float32).view(1, 1, W)

        # 线段采样点（可微线性插值），逐采样点构高斯 alpha 场
        ts = torch.linspace(0.0, 1.0, self.sample_points, device=pos.device)
        alpha_stack = []
        for k in range(self.sample_points):
            sx = x1 + (x2 - x1) * ts[k]  # (n,)
            sy = y1 + (y2 - y1) * ts[k]
            dx2 = (gx - sx.view(-1, 1, 1)) ** 2  # (n,1,W)
            dy2 = (gy - sy.view(-1, 1, 1)) ** 2  # (n,H,1)
            d2 = dx2 + dy2  # (n,H,W)
            alpha_stack.append(
                pressure.view(-1, 1, 1) * torch.exp(
                    -d2 / (2 * sigma.view(-1, 1, 1) ** 2 + 1e-6)))
        alpha = torch.stack(alpha_stack, dim=1)  # (n,K,H,W)
        alpha_pen = alpha.max(dim=1).values.clamp(0.0, 0.8)  # (n,H,W)

        # 白底逐笔叠加
        canvas = torch.ones(1, H, W, 3, device=pos.device) * 0.95
        for i in range(self.n_strokes):
            a = alpha_pen[i].unsqueeze(-1)  # (H,W,1)
            c = col[i].view(1, 1, 3)
            canvas = canvas * (1 - a) + c * a
        return canvas.permute(0, 3, 1, 2)  # (1,3,H,W)

    def forward(self) -> torch.Tensor:
        """渲染当前笔触参数 → (1,3,H,W) 画布"""
        return self._render()

    # ---- 统一训练 ----
    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        target = batch.get("target_image")
        if target is None:
            target = batch.get("images")
        if target is None:
            # 安全降级：零 loss（有 grad_fn，不破坏统一图）
            loss = self.pos_params.sum() * 0.0
            return TrainStepResult(loss=loss, metrics={"brush_loss": 0.0})

        if not torch.is_tensor(target):
            target = torch.as_tensor(target, dtype=torch.float32)
        target = target.float()

        # [P145 形状守卫] images/target_image 键契约为 (B,C,H,W) 或 (C,H,W)。
        # 上游历史上反复把 visual_features (B,D) 等 2D 特征向量塞进 images 键
        # （P715 已修过一次；本轮 traceback: input spatial dimensions of []）。
        # 此处不再把非图像张量喂给 F.interpolate——那会把特征向量当像素插值，
        # 产出垃圾梯度污染笔触参数；正确做法是安全降级（零 loss 不破坏统一图）。
        if target.dim() < 3 or target.dim() > 4:
            loss = self.pos_params.sum() * 0.0
            return TrainStepResult(
                loss=loss,
                metrics={"brush_loss": 0.0,
                         "degraded": f"non_image_target_dim={target.dim()}"}
            )

        if target.dim() == 3:
            target = target.unsqueeze(0)  # (C,H,W) → (1,C,H,W)

        # 通道维必须是 1（灰度）或 3（RGB）；其余视为特征向量冒充图像，降级
        if target.shape[-3] not in (1, 3):
            loss = self.pos_params.sum() * 0.0
            return TrainStepResult(
                loss=loss,
                metrics={"brush_loss": 0.0,
                         "degraded": f"bad_channel_dim={target.shape[-3]}"}
            )

        canvas = self._render()
        H, W = self.canvas_size
        if target.shape[-2:] != (H, W):
            target = F.interpolate(target, size=(H, W), mode="bilinear",
                                   align_corners=False)
        # 通道对齐到 3：灰度图复制通道；>3 通道（罕见）截断到前 3
        if target.shape[-3] == 1:
            target = target.repeat(1, 3, 1, 1)
        elif target.shape[-3] > 3:
            target = target[:, :3]

        loss = F.mse_loss(canvas, target[: canvas.shape[0]])
        return TrainStepResult(
            loss=loss,
            metrics={"brush_loss": float(loss.item())},
        )


__all__ = ["DifferentiableBrushRenderer"]

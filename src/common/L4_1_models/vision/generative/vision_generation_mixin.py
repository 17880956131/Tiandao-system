# -*- coding: utf-8 -*-
"""视觉生成Mixin — FlowMatching状态→像素生成统一管线 v1.0

整合项目现有组件：
  - FlowMatchingPredictor: 256维状态序列预测（已验证，1ms/帧）
  - GenerativeVisionEncoder: 64维潜空间编解码（自监督重建）
  - OptionalPixelDecoder: 256维→像素（NumPy随机初始化，待训练）

本Mixin解决的问题：
  1. 维度对齐：FlowMatching 256维 → 视觉潜空间 64维（可配置投影层）
  2. 可训练解码器：替代NumPy随机初始化的OptionalPixelDecoder
  3. 统一管线：状态预测→潜空间投影→像素解码→自监督训练闭环
  4. 视频生成：多帧状态序列→连续像素帧

设计原则（P145/P168）：
  - Mixin扩展模式，不创建独立模块
  - 配置驱动，无硬编码
  - 权重与源代码分离，运行时合并
  - 单文件≤500行

用法：
  class WorldModelWithVision(FlowMatchingPredictor, VisionGenerationMixin):
      pass

  model = WorldModelWithVision(state_dim=256, vision_latent_dim=64)
  frames = model.imagine_sequence(prompt_state, num_frames=16)  # 想象视频
  loss = model.train_vision_reconstruction(image_batch)          # 自监督训练
"""

from __future__ import annotations

import logging
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("VisionGenerationMixin")


class VisionGenerationMixin:
    """视觉生成Mixin — 为状态预测器添加像素生成能力

    扩展点：通过多继承接入FlowMatchingPredictor或世界模型主类
    核心能力：
      1. state_to_vision_latent(): 256维状态→64维视觉潜空间投影
      2. latent_to_pixels(): 潜空间→RGB图像（可训练卷积解码器）
      3. imagine_sequence(): 状态序列→连续视频帧
      4. train_vision_reconstruction(): 自监督重建训练
    """

    def _init_vision_generation(
        self,
        vision_latent_dim: int = 64,
        image_size: int = 64,
        vision_channels: int = 3,
        state_dim: int = 256,
        brush_renderer: nn.Module = None,  # [P448] 可微画笔渲染器（None 时惰性创建）
        use_brush_render: bool = True,  # [P448] 潜空间生成→可微渲染对接开关（False=零回归）
    ):
        """初始化视觉生成组件（由主类__init__调用）

        Args:
            vision_latent_dim: 视觉潜空间维度（默认64，与GenerativeVisionEncoder对齐）
            image_size: 输出图像尺寸（默认64×64）
            vision_channels: 图像通道数（默认3=RGB）
            state_dim: 状态空间维度（默认256，与FlowMatching对齐）
            brush_renderer: [P448] 可微画笔渲染器（None 时惰性创建 DifferentiableBrushRenderer）
            use_brush_render: [P448] 潜空间生成→可微渲染对接开关
        """
        self._vision_latent_dim = vision_latent_dim
        self._vision_image_size = image_size
        self._vision_channels = vision_channels
        self._vision_state_dim = state_dim

        # 1. 状态→视觉潜空间投影层（解决256→64维度对齐）
        self.state_to_vision_proj = nn.Sequential(
            nn.Linear(state_dim, vision_latent_dim * 2),
            nn.LayerNorm(vision_latent_dim * 2),
            nn.SiLU(inplace=True),
            nn.Linear(vision_latent_dim * 2, vision_latent_dim),
            nn.Tanh(),  # 归一化到[-1,1]，稳定潜空间
        )

        # 2. 可训练卷积解码器（替代OptionalPixelDecoder的NumPy随机初始化）
        ch = 16
        spatial_after = image_size // 16  # 4
        self.vision_decoder_fc = nn.Sequential(
            nn.Linear(vision_latent_dim, ch * 8 * spatial_after * spatial_after),
            nn.LayerNorm(ch * 8 * spatial_after * spatial_after),
            nn.SiLU(inplace=True),
        )
        self.vision_decoder_conv = nn.Sequential(
            # [128, 4, 4] → [64, 8, 8]
            nn.ConvTranspose2d(ch * 8, ch * 4, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch * 4),
            nn.SiLU(inplace=True),
            # [64, 8, 8] → [32, 16, 16]
            nn.ConvTranspose2d(ch * 4, ch * 2, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch * 2),
            nn.SiLU(inplace=True),
            # [32, 16, 16] → [16, 32, 32]
            nn.ConvTranspose2d(ch * 2, ch, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(inplace=True),
            # [16, 32, 32] → [3, 64, 64]
            nn.ConvTranspose2d(ch, vision_channels, 4, stride=2, padding=1, bias=True),
            nn.Sigmoid(),  # 输出[0,1]归一化图像
        )
        self._vision_decoder_ch = ch
        self._vision_decoder_spatial = spatial_after

        # 3. 时间平滑层（视频帧间连续性）
        self.temporal_smoother = nn.Conv1d(
            vision_latent_dim, vision_latent_dim,
            kernel_size=3, padding=1, bias=False,
        )

        # 4. 训练统计
        self._vision_train_steps = 0
        self._vision_last_loss = 0.0

        # [P448] 可微画笔渲染器：潜空间生成 → 可微渲染对接（渲染环节逼近生成图）
        self.use_brush_render = use_brush_render
        self.brush_renderer = brush_renderer
        if use_brush_render and brush_renderer is None:
            try:
                from common.L4_1_models.cognitive.painting.diff_brush import (
                    DifferentiableBrushRenderer,
                )
                self.brush_renderer = DifferentiableBrushRenderer(
                    canvas_size=(image_size, image_size))
            except Exception as e:  # noqa: BLE001 — L8 降级：无可微画笔则跳过渲染对接
                logger.debug("_init_vision_generation 执行失败: %s", e)
                self.brush_renderer = None

        logger.info(
            "视觉生成Mixin初始化: state=%d→latent=%d→image=%dx%dx%d",
            state_dim, vision_latent_dim, image_size, image_size, vision_channels,
        )

    # [P448] 可微画笔渲染损失：渲染(画笔)→生成(潜空间解码图) 同图对接
    def brush_render_loss(self, vision_latent: torch.Tensor) -> Optional[torch.Tensor]:
        """可微画笔渲染画布 vs 潜空间生成图像 的像素 MSE

        建立 P172 视觉生成管线（state→latent→pixels）与可微画笔渲染的真对接：
          brush_renderer.render()（高斯软笔刷，全程可微）→ 画布
          目标 = latent_to_pixels(vision_latent)（潜空间生成图）
          MSE → 梯度同时回传：画笔笔触参数 + 视觉生成解码器参数
        画笔渲染器未启用/不存在时返回 None（安全降级，不改变既有行为）。
        """
        if not getattr(self, "use_brush_render", False):
            return None
        br = getattr(self, "brush_renderer", None)
        if br is None:
            return None
        canvas = br()  # (1,3,H,W) 可微画笔渲染画布（单画布）
        gen = self.latent_to_pixels(vision_latent)  # (B,3,H,W) 潜空间生成图
        gen0 = gen[:1]  # 取第一张，与单画布对齐
        if (gen0.shape[-2], gen0.shape[-1]) != (canvas.shape[-2], canvas.shape[-1]):
            gen0 = F.interpolate(gen0, size=(canvas.shape[-2], canvas.shape[-1]),
                                 mode="bilinear", align_corners=False)
        return F.mse_loss(canvas, gen0)

    def state_to_vision_latent(
        self, state: torch.Tensor
    ) -> torch.Tensor:
        """状态→视觉潜空间投影

        Args:
            state: [B, state_dim] 或 [state_dim] FlowMatching状态

        Returns:
            vision_latent: [B, vision_latent_dim] 视觉潜空间向量
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)
        return self.state_to_vision_proj(state)

    def latent_to_pixels(
        self, vision_latent: torch.Tensor
    ) -> torch.Tensor:
        """视觉潜空间→RGB像素图像

        Args:
            vision_latent: [B, vision_latent_dim] 视觉潜空间向量

        Returns:
            image: [B, C, H, W] RGB图像，值域[0,1]
        """
        if vision_latent.dim() == 1:
            vision_latent = vision_latent.unsqueeze(0)
        h = self.vision_decoder_fc(vision_latent)
        h = h.view(
            -1,
            self._vision_decoder_ch * 8,
            self._vision_decoder_spatial,
            self._vision_decoder_spatial,
        )
        return self.vision_decoder_conv(h)

    def imagine_frame(
        self, state: torch.Tensor
    ) -> torch.Tensor:
        """从单个状态想象一帧图像

        Args:
            state: [state_dim] FlowMatching状态

        Returns:
            image: [C, H, W] RGB图像
        """
        with torch.no_grad():
            z = self.state_to_vision_latent(state)
            img = self.latent_to_pixels(z)
        return img.squeeze(0)

    def imagine_sequence(
        self,
        initial_state: torch.Tensor,
        num_frames: int = 16,
        condition: Optional[torch.Tensor] = None,
        smooth: bool = True,
    ) -> List[torch.Tensor]:
        """想象连续视频帧（状态序列→像素序列）

        流程：
          1. FlowMatching预测状态序列
          2. 状态→视觉潜空间投影
          3. 时间平滑（可选）
          4. 潜空间→像素解码

        Args:
            initial_state: [state_dim] 初始状态
            num_frames: 生成帧数
            condition: [condition_dim] 条件向量（可选）
            smooth: 是否启用时间平滑

        Returns:
            frames: List[torch.Tensor]，每帧[C, H, W]
        """
        # 1. 预测状态序列（使用FlowMatching的predict_next_state）
        states = []
        current = initial_state.clone()
        for _ in range(num_frames):
            states.append(current.clone())
            if hasattr(self, "predict_next_state"):
                current = self.predict_next_state(current, condition)
            else:
                # 回退：简单状态演化（加少量噪声模拟变化）
                current = current + torch.randn_like(current) * 0.01

        # 2. 批量投影到视觉潜空间
        state_batch = torch.stack(states)  # [T, state_dim]
        latents = self.state_to_vision_latent(state_batch)  # [T, latent_dim]

        # 3. 时间平滑
        if smooth and num_frames >= 3:
            latents_t = latents.transpose(0, 1).unsqueeze(0)  # [1, latent, T]
            latents_smooth = self.temporal_smoother(latents_t)
            latents = latents_smooth.squeeze(0).transpose(0, 1)

        # 4. 批量解码为像素
        with torch.no_grad():
            images = self.latent_to_pixels(latents)  # [T, C, H, W]

        return [images[i] for i in range(num_frames)]
    def get_vision_trainable_params(self) -> List[nn.Parameter]:
        """获取视觉生成组件的可训练参数（用于WholeBrainTrainingEngine）

        符合TrainableComponent接口规范
        """
        return (
            list(self.state_to_vision_proj.parameters())
            + list(self.vision_decoder_fc.parameters())
            + list(self.vision_decoder_conv.parameters())
            + list(self.temporal_smoother.parameters())
            + (list(self.brush_renderer.parameters())
               if getattr(self, "brush_renderer", None) is not None else [])
        )

    def get_vision_component_name(self) -> str:
        """组件名称（用于训练引擎注册）"""
        return "vision_generation_mixin"

    def vision_status(self) -> Dict[str, Any]:
        """视觉生成组件状态报告"""
        param_count = sum(
            p.numel() for p in self.get_vision_trainable_params()
        )
        return {
            "state_dim": self._vision_state_dim,
            "vision_latent_dim": self._vision_latent_dim,
            "image_size": f"{self._vision_image_size}x{self._vision_image_size}",
            "channels": self._vision_channels,
            "trainable_params": param_count,
            "train_steps": self._vision_train_steps,
            "last_loss": self._vision_last_loss,
            "pipeline": "FlowMatching(state)→Projection→ConvDecoder→Pixels",
        }

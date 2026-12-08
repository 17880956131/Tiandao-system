# -*- coding: utf-8 -*-
"""视觉生成主模型 — 组合所有Mixin，统一训练接口 v1.0

层次分工（P146每个概念功能只有一个实现）：
  - L3基础层：FlowMatchingPredictor(NumPy 256维状态)、GenerativeVisionEncoder(64维向量)
  - L4生成层：本主模型组合4个Mixin，统一使用空间VAE[16,8,8]作为标准编解码器
  - L4引擎层：实现TrainableComponent接口，接入WholeBrainTrainingEngine

去重对齐：
  - 统一VAE：VideoGenerationMixin的空间VAE作为标准，VisionGenerationMixin复用
  - 统一流匹配：VideoGenerationMixin的PyTorch流匹配作为生成层标准
    （L3的FlowMatchingPredictor用于世界模型状态预测，不重复）
  - 统一训练：本主类实现TrainableComponent，所有Mixin的训练通过本类统一调度
  - 统一注册：本主类注册到module_registry
"""

from __future__ import annotations

import logging
from typing import Dict, Any, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L4_1_models.vision.generative.vision_generation_mixin import VisionGenerationMixin
from common.L4_1_models.vision.generative.vision_trainable_mixin import VisionTrainableMixin
from common.L4_1_models.vision.generative.video_generation_mixin import VideoGenerationMixin
from common.L4_1_models.vision.generative.video_advanced_mixin import VideoAdvancedMixin
from common.L4_1_models.vision.generative.vision_localization_mixin import VisionLocalizationMixin
from common.L4_1_models.vision.generative.vision_understanding_mixin import VisionUnderstandingMixin

logger = logging.getLogger("VisionGenerativeModel")


class VisionGenerativeModel(
    VisionGenerationMixin,
    VisionTrainableMixin,
    VideoGenerationMixin,
    VideoAdvancedMixin,
    VisionLocalizationMixin,
    VisionUnderstandingMixin,
):
    """视觉生成主模型 — 组合4个Mixin，统一训练接口

    职责分工：
      - VisionGenerationMixin: 基础图像生成（状态→像素）
      - VisionTrainableMixin: TrainableComponent接口+摄像头数据
      - VideoGenerationMixin: 视频生成（空间VAE+3D时序+流匹配）
      - VideoAdvancedMixin: 高级特性（蒸馏+超分+Cache+音视频+端到端）
    """

    def __init__(
        self,
        # 视觉生成
        state_dim: int = 256,
        vision_latent_dim: int = 64,
        image_size: int = 64,
        image_channels: int = 3,
        # 视频生成
        latent_channels: int = 16,
        latent_spatial_size: int = 8,
        temporal_kernel_size: int = 3,
        flow_steps: int = 10,
        # 高级特性
        distill_steps: int = 4,
        target_resolution: int = 128,
        cache_enabled: bool = True,
        audio_latent_dim: int = 128,
        # 训练
        use_pretrained_encoder: bool = False,
        # [P430 A2] 预测-校验双循环（黑客帝国吸收）：共享感知校验锚
        backbone: nn.Module = None,          # SharedVisionBackbone（None=关闭，零回归）
        use_backbone_check: bool = False,    # 校验损失开关
        backbone_check_weight: float = 0.1,  # 校验损失权重
    ):
        """初始化视觉生成主模型

        Args:
            state_dim: FlowMatching状态维度
            vision_latent_dim: 视觉潜空间维度
            image_size: 图像尺寸
            image_channels: 图像通道数
            latent_channels: 视频VAE潜空间通道数
            latent_spatial_size: 视频VAE潜空间尺寸
            temporal_kernel_size: 时序卷积核大小
            flow_steps: 流匹配步数
            distill_steps: 蒸馏步数
            target_resolution: 目标分辨率
            cache_enabled: 是否启用缓存
            audio_latent_dim: 音频潜空间维度
            use_pretrained_encoder: 是否使用预训练编码器
            backbone: [P430 A2] 共享感知校验锚（SharedVisionBackbone，多消费者共享模式同 P428 P5）
            use_backbone_check: [P430 A2] 启用生成-校验特征距离损失（默认关=零回归）
            backbone_check_weight: [P430 A2] 校验损失权重
        """
        # [P430 A2] 共享感知校验锚存储（多消费者共享模式同 P428 P5）
        self._check_backbone = backbone
        self._use_backbone_check = bool(use_backbone_check)
        self._backbone_check_weight = float(backbone_check_weight)

        # 1. 初始化视觉生成Mixin（基础图像生成）
        VisionGenerationMixin._init_vision_generation(
            self, state_dim=state_dim,
            vision_latent_dim=vision_latent_dim,
            image_size=image_size, vision_channels=image_channels,
        )

        # 2. 初始化视觉训练Mixin（TrainableComponent接口）
        VisionTrainableMixin._init_vision_trainable(
            self, use_pretrained_encoder=use_pretrained_encoder,
            encoder_latent_dim=vision_latent_dim,
            encoder_image_size=image_size,
        )

        # 3. 初始化视频生成Mixin（空间VAE+3D时序+流匹配）
        VideoGenerationMixin._init_video_generation(
            self, latent_spatial_size=latent_spatial_size,
            latent_channels=latent_channels,
            image_size=image_size, image_channels=image_channels,
            temporal_kernel_size=temporal_kernel_size,
            flow_steps=flow_steps,
        )

        # 4. 初始化视频高级Mixin（蒸馏+超分+Cache+音视频）
        VideoAdvancedMixin._init_video_advanced(
            self, distill_steps=distill_steps,
            teacher_steps=flow_steps,
            target_resolution=target_resolution,
            cache_enabled=cache_enabled,
            audio_latent_dim=audio_latent_dim,
            latent_channels=latent_channels,
            latent_spatial_size=latent_spatial_size,
        )

        # 5. 初始化视觉定位Mixin（P302：深度预测头，从零训练）
        VisionLocalizationMixin._init_localization_head(
            self,
            encoder_channels=vision_latent_dim,
            image_size=image_size,
            localization_enabled=True,
        )

        # 6. 初始化视觉理解Mixin（P302：语义概念头，从零训练）
        VisionUnderstandingMixin._init_understanding_head(
            self,
            encoder_channels=vision_latent_dim,
            concept_dim=state_dim,
            understanding_enabled=True,
        )

        # 7. 统一解码器对齐：VisionGenerationMixin复用VideoGenerationMixin的VAE解码器
        #    VisionGenerationMixin的vision_decoder_fc/conv保留作为备用，
        #    但标准生成路径使用VideoGenerationMixin的VAE
        self._use_unified_vae = True
        logger.info("视觉生成主模型初始化完成，统一VAE已对齐，P302定位+理解头已启用")

    # ═══════════════════════════════════════════════════════════
    # TrainableComponent 接口实现（统一训练入口）
    # ═══════════════════════════════════════════════════════════

    def get_component_name(self) -> str:
        """组件名称"""
        return "vision_generative_model"

    def get_trainable_params(self) -> List[nn.Parameter]:
        """获取所有可训练参数（统一收集4个Mixin的参数）"""
        params = []
        # VisionGenerationMixin参数
        params += list(self.vision_decoder_fc.parameters())
        params += list(self.vision_decoder_conv.parameters())
        # VisionTrainableMixin参数（编码器）
        if self._vision_encoder is not None:
            params += list(self._vision_encoder.parameters())
        # VideoGenerationMixin参数
        params += list(self.vae_encoder.parameters())
        params += list(self.vae_decoder.parameters())
        params += list(self.temporal_conv.parameters())
        params += list(self.flow_time_embed.parameters())
        params += list(self.flow_predictor.parameters())
        # VideoAdvancedMixin参数
        params += list(self.student_flow_predictor.parameters())
        params += list(self.student_time_embed.parameters())
        if self.super_resolution is not None:
            params += list(self.super_resolution.parameters())
        params += list(self.audio_encoder.parameters())
        params += list(self.audio_decoder.parameters())
        params += list(self.av_fusion.parameters())
        # P302: 视觉定位头参数
        if getattr(self, "_localization_enabled", False):
            params += self.get_localization_params()
        # P302: 视觉理解头参数
        if getattr(self, "_understanding_enabled", False):
            params += self.get_understanding_params()
        return params

    def get_default_train_config(self):
        """获取默认训练配置（[P429] 返回 ComponentTrainConfig——引擎梯度裁剪消费 max_grad_norm）"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=getattr(self, "get_component_name", lambda: "unknown")(),
            enabled=True,
            freeze=False,
            learning_rate=1e-3,
            weight_decay=0.01,
            max_grad_norm=1.0,
        )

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


    def is_trainable(self) -> bool:
        """是否可训练"""
        return len(self.get_trainable_params()) > 0

    def register_as_trainable_component(self) -> bool:
        """[P250] 幂等注册进 ComponentRegistry（P239-P249 同契约）"""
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

    def freeze(self):
        """冻结所有参数"""
        for p in self.get_trainable_params():
            p.requires_grad = False

    def unfreeze(self):
        """解冻所有参数"""
        for p in self.get_trainable_params():
            p.requires_grad = True

    def train_step(
        self,
        batch: Dict[str, Any],
        global_step: int,
        config: Optional[Any] = None,
    ) -> Dict[str, float]:
        """统一训练单步（调度4个Mixin的训练）

        训练优先级：
          1. 视频端到端训练（如果有视频数据）
          2. 视觉编码-解码训练（如果有图像数据）
          3. 基础图像生成训练

        Args:
            batch: {"images": [B,T,C,H,W]或[B,C,H,W], "audio": [B,1,L]（可选）}
            global_step: 全局步数
            config: 训练配置

        Returns:
            metrics: 各项损失
        """
        images = batch.get("images")
        if images is None:
            # [P251] 伪视频 5D (B,T,C,H,W) → 端到端训练
            vids = batch.get("videos")
            if vids is not None:
                if not torch.is_tensor(vids):
                    vids = torch.as_tensor(vids, dtype=torch.float32)
                images = vids.float()
        if images is None:
            # [P250] 兼容统一训练图 batch 契约（P249 装配层 image_flat 平铺）
            img_flat = batch.get("image_flat")
            if img_flat is not None:
                if not torch.is_tensor(img_flat):
                    img_flat = torch.as_tensor(img_flat, dtype=torch.float32)
                img_flat = img_flat.float()
                _need = 3 * 64 * 64
                if img_flat.shape[-1] >= _need:
                    images = img_flat[:, :_need].reshape(
                        img_flat.shape[0], 3, 64, 64)
        if images is None:
            # [P715] P0-2 标准返回：此前 dict float 无 grad_fn → 引擎 total_loss=float →
            # L511 backward 'float' object has no attribute 'backward'（二轮 boot 实证；
            # 且 [P705] 曾把 visual_features 特征塞 images 致 invalid_input 走此路径）。
            from common.L1_0_definitions.trainer_types import TrainStepResult
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"vision_loss": 0.0, "skipped": 1.0},
                auxiliary_losses={},
            )

        # 判断是视频还是图像
        if images.dim() == 5:
            # 视频数据：使用端到端训练
            return self.train_end_to_end_step(batch, global_step)
        elif images.dim() == 4:
            # 图像数据：使用视觉编码-解码训练
            return self._train_image_step(images, global_step)
        else:
            # [P715] P0-2 标准返回（同上；此前 dict float 致引擎 backward 崩）
            from common.L1_0_definitions.trainer_types import TrainStepResult
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"vision_loss": 0.0, "invalid_input": 1.0},
                auxiliary_losses={},
            )

    def _train_image_step(
        self, images: torch.Tensor, global_step: int,
    ) -> "TrainStepResult":
        """图像训练单步（VAE重建 + 视觉编码器）

        [P207] 修复：返回 TrainStepResult 保留 tensor loss 计算图，
        而非 dict of floats（.item() 后丢失梯度），让训练引擎能正常 backward。
        """
        from common.L3_0_base.base.trainer.trainable_component import TrainStepResult

        # [P207] 修复：将 images resize 到 VAE 期望的尺寸，避免 recon 与 images 尺寸不匹配
        _vae_img_size = getattr(self, "_video_image_size", None) or \
                        getattr(self, "_vision_image_size", None) or 64
        if images.shape[-1] != _vae_img_size:
            images = F.interpolate(
                images,
                size=(_vae_img_size, _vae_img_size),
                mode="bilinear",
                align_corners=False,
            )

        # VAE重建
        latents = self.vae_encode(images)
        recon = self.vae_decode(latents)
        # 若 recon 与 images 尺寸仍不一致，对齐到较小者
        if recon.shape[-2:] != images.shape[-2:]:
            _h = min(recon.shape[-2], images.shape[-2])
            _w = min(recon.shape[-1], images.shape[-1])
            if recon.shape[-2] != _h or recon.shape[-1] != _w:
                recon = F.interpolate(recon, size=(_h, _w), mode="bilinear", align_corners=False)
            if images.shape[-2] != _h or images.shape[-1] != _w:
                images = F.interpolate(images, size=(_h, _w), mode="bilinear", align_corners=False)
        vae_loss = F.mse_loss(recon, images)

        # 视觉编码器训练（如果启用）
        if self._vision_encoder is not None:
            encoder_latent = self._vision_encoder(images)
            encoder_loss = torch.mean(encoder_latent ** 2) * 0.01
        else:
            encoder_loss = torch.tensor(0.0, requires_grad=False)

        # [P430 A2] 预测-校验双循环：共享感知校验锚（黑客帝国吸收）
        # 生成（recon）与输入（images）经同一骨干编码 → 特征距离 → 差异反馈训练生成器；
        # backbone 为共享多消费者模式（同 P428 P5），参数由其自身组件步统一更新。
        backbone_check_loss = torch.tensor(0.0, device=images.device)
        if getattr(self, "_use_backbone_check", False) and getattr(self, "_check_backbone", None) is not None:
            try:
                feat_in = self._check_backbone.encode_image(images)
                feat_recon = self._check_backbone.encode_image(recon)
                backbone_check_loss = (
                    torch.mean((feat_in - feat_recon) ** 2) * self._backbone_check_weight
                )
            except Exception as e:
                logger.warning("[P430 A2] 校验锚损失计算失败: %s", e)

        # [P302] 视觉定位头损失（自监督：多视图光度一致性）
        depth_loss = torch.tensor(0.0, device=images.device)
        understanding_loss = torch.tensor(0.0, device=images.device)
        if getattr(self, "_localization_enabled", False):
            try:
                # 使用VAE latent作为定位头输入（通道投影到64）
                loc_input = latents
                if loc_input.shape[1] != 64:
                    if not hasattr(self, "_loc_proj"):
                        self._loc_proj = torch.nn.Conv2d(
                            loc_input.shape[1], 64, 1
                        ).to(loc_input.device)
                    loc_input = self._loc_proj(loc_input)
                depth, confidence = self.predict_depth(loc_input)
                # 自监督：用图像左右翻转作为伪多视图
                img_flip = torch.flip(images, dims=[-1])
                depth_dict = self.compute_depth_loss(
                    depth, confidence, images, img_flip
                )
                depth_loss = depth_dict.get("total_loss", depth_loss)
            except Exception as e:
                logger.warning("[P302] 定位损失计算失败: %s", e)

        # [P302] 视觉理解头损失（对比学习）
        if getattr(self, "_understanding_enabled", False):
            try:
                und_input = latents
                if und_input.shape[1] != 64:
                    if not hasattr(self, "_und_proj"):
                        self._und_proj = torch.nn.Conv2d(
                            und_input.shape[1], 64, 1
                        ).to(und_input.device)
                    und_input = self._und_proj(und_input)
                concept, scene_logits = self.predict_concept(und_input)
                # 对比学习：用图像增强作为正样本
                img_aug = images + torch.randn_like(images) * 0.05
                latents_aug = self.vae_encode(img_aug)
                if latents_aug.shape[1] != 64:
                    latents_aug = self._und_proj(latents_aug)
                und_dict = self.compute_understanding_loss(
                    concept, scene_logits, und_input,
                    augmented_features=latents_aug,
                )
                understanding_loss = und_dict.get("total_loss", understanding_loss)
            except Exception as e:
                logger.warning("[P302] 理解损失计算失败: %s", e)

        total_loss = vae_loss + encoder_loss + 0.1 * depth_loss + 0.1 * understanding_loss
        total_loss = total_loss + backbone_check_loss

        return TrainStepResult(
            loss=total_loss,
            metrics={
                "image_vae_loss": float(vae_loss.item()),
                "image_encoder_loss": float(encoder_loss.item()),
                "image_depth_loss": float(depth_loss.item()) if torch.is_tensor(depth_loss) else 0.0,
                "image_understanding_loss": float(understanding_loss.item()) if torch.is_tensor(understanding_loss) else 0.0,
                "image_backbone_check_loss": float(backbone_check_loss.item()) if torch.is_tensor(backbone_check_loss) else 0.0,
                "image_total": float(total_loss.item()),
                "step": global_step,
            },
            auxiliary_losses={
                "image_vae": vae_loss,
                "image_encoder": encoder_loss,
                "image_depth": depth_loss,
                "image_understanding": understanding_loss,
                "image_backbone_check": backbone_check_loss,
            },
        )

    # ═══════════════════════════════════════════════════════════
    # 统一生成接口
    # ═══════════════════════════════════════════════════════════

    def generate(
        self,
        initial_state: Optional[torch.Tensor] = None,
        initial_image: Optional[torch.Tensor] = None,
        num_frames: int = 16,
        mode: str = "video",
        use_distilled: bool = True,
        high_resolution: bool = False,
    ) -> List[torch.Tensor]:
        """统一生成接口

        Args:
            initial_state: 初始状态（256维，用于图像生成）
            initial_image: 初始图像（用于视频生成）
            num_frames: 生成帧数
            mode: "image"或"video"
            use_distilled: 是否使用蒸馏加速
            high_resolution: 是否输出高分辨率

        Returns:
            frames: 生成的帧列表
        """
        if mode == "image":
            if initial_state is None:
                initial_state = torch.randn(256) * 0.1
            frame = self.imagine_frame(initial_state)
            if high_resolution:
                frame = self.upscale_frame(frame)
            return [frame]
        else:  # video
            if high_resolution:
                return self.generate_high_res_video(
                    initial_image=initial_image,
                    num_frames=num_frames,
                    use_distilled=use_distilled,
                )
            else:
                return self.generate_video(
                    initial_image=initial_image,
                    num_frames=num_frames,
                    use_temporal_smooth=True,
                )

    # ═══════════════════════════════════════════════════════════
    # 状态报告
    # ═══════════════════════════════════════════════════════════

    def save_generated_output(self, frames=None) -> None:
        """消费 generated_video_frames，将视频帧保存到磁盘（L5 消费方修复）。

        由 call_specs.yaml inference 阶段 generate 之后调用（priority 78），
        确保视频生成产物有真实去向，不悬空在 state 里。
        """
        if frames is None:
            return
        try:
            import os
            from datetime import datetime
            from PIL import Image

            base_dir = os.path.join("logs", "generated_video")
            os.makedirs(base_dir, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir = os.path.join(base_dir, f"video_{ts}")
            os.makedirs(out_dir, exist_ok=True)
            saved = 0
            for i, frame in enumerate(frames):
                if isinstance(frame, torch.Tensor):
                    img = frame.detach().cpu().numpy()
                    if img.ndim == 4:
                        img = img[0]
                    if img.ndim == 3 and img.shape[0] in (1, 3):
                        img = np.transpose(img, (1, 2, 0))
                    if img.ndim == 3 and img.shape[-1] not in (1, 3):
                        img = img[..., 0:1]
                    img = np.clip(img * 255, 0, 255).astype(np.uint8)
                    if img.shape[-1] == 1:
                        img = img.squeeze(-1)
                    path = os.path.join(out_dir, f"frame_{i:04d}.png")
                    Image.fromarray(img).save(path)
                    saved += 1
            logger.info("[视频输出] 已保存 %d 帧到 %s", saved, out_dir)
        except Exception as e:
            logger.warning("[视频输出] 保存失败: %s", e)

    def status(self) -> Dict[str, Any]:
        """完整状态报告"""
        total_params = sum(p.numel() for p in self.get_trainable_params())
        return {
            "component": self.get_component_name(),
            "total_trainable_params": total_params,
            "unified_vae": self._use_unified_vae,
            "vision_generation": {
                "state_dim": 256,
                "image_size": 64,
            },
            "video_generation": self.video_status(),
            "advanced": self.advanced_status(),
            "trainable": self.is_trainable(),
            "interface": "TrainableComponent (WholeBrainTrainingEngine)",
        }

    def get_state(self, batch_size: int = 2) -> "torch.Tensor":
        """[P177] 返回脑区状态嵌入（用于认知意识矩阵多源输入/全局工作空间）"""
        import torch
        if not hasattr(self, "_state_embedding") or self._state_embedding is None:
            device = next(self.parameters()).device if any(True for _ in self.parameters()) else "cpu"
            self._state_embedding = torch.nn.Parameter(
                torch.randn(1, 256, device=device) * 0.02
            )
        return self._state_embedding.expand(batch_size, -1)


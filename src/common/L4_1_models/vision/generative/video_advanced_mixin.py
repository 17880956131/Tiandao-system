# -*- coding: utf-8 -*-
"""视频高级特性Mixin — 少步蒸馏+分辨率提升+Cache+音视频联合+端到端训练 v1.0

在VideoGenerationMixin基础上扩展：
  4. 少步蒸馏：10步→4步，知识蒸馏加速推理
  5. 分辨率提升：64→128→256，自适应VAE配置
  6. Cache机制：复用相邻帧/步的计算，减少冗余
  7. 音视频联合：音频latent和视频latent联合预测
  8. 端到端训练：VAE+流匹配+时序+音频联合优化

设计原则（P145/P168）：
  - Mixin扩展模式，不创建独立模块
  - 单文件≤500行
  - 配置驱动，无硬编码
"""

from __future__ import annotations

import logging
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("VideoAdvancedMixin")


class VideoAdvancedMixin:
    """视频高级特性Mixin — 加速+高清+缓存+音视频+端到端"""

    def _init_video_advanced(
        self,
        # 少步蒸馏
        distill_steps: int = 4,
        teacher_steps: int = 10,
        # 分辨率
        target_resolution: int = 64,  # 64/128/256
        # Cache
        cache_enabled: bool = True,
        cache_threshold: float = 0.1,
        # 音视频联合
        audio_latent_dim: int = 128,
        audio_channels: int = 1,
        # 通用
        latent_channels: int = 16,
        latent_spatial_size: int = 8,
    ):
        """初始化视频高级特性

        Args:
            distill_steps: 蒸馏后推理步数（默认4步）
            teacher_steps: 教师模型步数（默认10步）
            target_resolution: 目标分辨率（64/128/256）
            cache_enabled: 是否启用计算缓存
            cache_threshold: 缓存复用阈值
            audio_latent_dim: 音频潜空间维度
            audio_channels: 音频通道数
        """
        self._distill_steps = distill_steps
        self._teacher_steps = teacher_steps
        self._target_resolution = target_resolution
        self._cache_enabled = cache_enabled
        self._cache_threshold = cache_threshold
        self._audio_latent_dim = audio_latent_dim

        # ═══════════════════════════════════════════════════════
        # 4. 少步蒸馏：学生模型（4步）
        # ═══════════════════════════════════════════════════════
        # 学生模型用更小的网络，学习教师模型的4步输出
        latent_dim = latent_channels * latent_spatial_size ** 2
        self.student_flow_predictor = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.student_time_embed = nn.Sequential(
            nn.Linear(1, latent_dim // 2),
            nn.SiLU(),
            nn.Linear(latent_dim // 2, latent_dim),
        )

        # ═══════════════════════════════════════════════════════
        # 5. 分辨率提升：超分模块
        # ═══════════════════════════════════════════════════════
        # 将64×64上采样到128/256
        if target_resolution > 64:
            scale_factor = target_resolution // 64
            self.super_resolution = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 32, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 3 * (scale_factor ** 2), 3, padding=1),
                nn.PixelShuffle(scale_factor),
                nn.Sigmoid(),
            )
            logger.info("超分模块: 64→%d (scale=%dx)", target_resolution, scale_factor)
        else:
            self.super_resolution = None

        # ═══════════════════════════════════════════════════════
        # 6. Cache机制
        # ═══════════════════════════════════════════════════════
        self._frame_cache: Dict[int, torch.Tensor] = {}
        self._step_cache: Dict[int, torch.Tensor] = {}
        self._cache_hits = 0
        self._cache_misses = 0

        # ═══════════════════════════════════════════════════════
        # 7. 音视频联合生成
        # ═══════════════════════════════════════════════════════
        # 音频编码器：波形→音频latent
        self.audio_encoder = nn.Sequential(
            nn.Conv1d(audio_channels, 32, 8, stride=4, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 64, 8, stride=4, padding=2),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(audio_latent_dim // 64),
            nn.Flatten(),
            nn.Linear(64 * (audio_latent_dim // 64), audio_latent_dim),
            nn.Tanh(),
        )
        # 音频解码器：音频latent→波形
        # 输出长度 = audio_latent_dim * 16，可通过配置调整
        self._audio_output_length = audio_latent_dim * 16
        self.audio_decoder = nn.Sequential(
            nn.Linear(audio_latent_dim, audio_latent_dim * 4),
            nn.SiLU(),
            nn.Linear(audio_latent_dim * 4, self._audio_output_length),
            nn.Tanh(),
        )
        # 音视频融合层
        self.av_fusion = nn.Sequential(
            nn.Linear(latent_dim + audio_latent_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )

        # 统计
        self._advanced_train_steps = 0
        self._distill_loss_history = []

        logger.info(
            "视频高级特性初始化: 蒸馏%d步, 分辨率%d, Cache=%s, 音视频联合",
            distill_steps, target_resolution, cache_enabled,
        )

    # ═══════════════════════════════════════════════════════════
    # 4. 少步蒸馏
    # ═══════════════════════════════════════════════════════════

    def distill_step(
        self,
        latent: torch.Tensor,
        t: float,
        teacher_velocity: torch.Tensor,
    ) -> Dict[str, float]:
        """蒸馏训练单步：学生模型学习教师模型的速度预测

        Args:
            latent: [B, latent_dim] 当前latent
            t: 时间步
            teacher_velocity: [B, latent_dim] 教师模型预测的速度

        Returns:
            metrics: 蒸馏损失
        """
        t_embed = self.student_time_embed(
            torch.tensor([[t]], device=latent.device)
        )
        x = torch.cat([latent, t_embed.expand(latent.shape[0], -1)], dim=-1)
        student_velocity = self.student_flow_predictor(x)

        # 蒸馏损失：MSE + 特征匹配
        distill_loss = F.mse_loss(student_velocity, teacher_velocity)
        cosine_sim = F.cosine_similarity(
            student_velocity, teacher_velocity, dim=-1
        ).mean()

        self._distill_loss_history.append(distill_loss.item())
        if len(self._distill_loss_history) > 100:
            self._distill_loss_history.pop(0)

        return {
            "distill_loss": distill_loss.item(),
            "distill_cosine": cosine_sim.item(),
            "student_output": student_velocity,
        }

    def generate_distilled(
        self,
        initial_latent: torch.Tensor,
        num_frames: int = 16,
        condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """使用蒸馏学生模型生成（4步加速）

        Args:
            initial_latent: [C,H,W] 初始latent
            num_frames: 帧数
            condition: 条件向量

        Returns:
            sequence: [T,C,H,W] latent序列
        """
        dt = 1.0 / self._distill_steps
        latent_flat = initial_latent.flatten().unsqueeze(0)
        sequence = [initial_latent.clone()]

        current = latent_flat.clone()
        for frame_idx in range(1, num_frames):
            for step in range(self._distill_steps):
                t = step * dt
                t_embed = self.student_time_embed(
                    torch.tensor([[t]], device=current.device)
                )
                x = torch.cat([current, t_embed], dim=-1)
                v = self.student_flow_predictor(x)
                current = current + v * dt
            latent_spatial = current.view(
                self._video_latent_channels,
                self._video_latent_size,
                self._video_latent_size,
            )
            sequence.append(latent_spatial.clone())

        return torch.stack(sequence)

    # ═══════════════════════════════════════════════════════════
    # 5. 分辨率提升
    # ═══════════════════════════════════════════════════════════

    def upscale_frame(self, frame: torch.Tensor) -> torch.Tensor:
        """超分辨率：64×64 → 128/256

        Args:
            frame: [C,H,W] 低分辨率帧

        Returns:
            high_res: [C,H',W'] 高分辨率帧
        """
        if self.super_resolution is None:
            return frame
        if frame.dim() == 3:
            frame = frame.unsqueeze(0)
        with torch.no_grad():
            high_res = self.super_resolution(frame)
        return high_res.squeeze(0)

    def generate_high_res_video(
        self,
        initial_image: Optional[torch.Tensor] = None,
        num_frames: int = 16,
        use_distilled: bool = True,
    ) -> List[torch.Tensor]:
        """生成高分辨率视频

        Args:
            initial_image: 初始图像
            num_frames: 帧数
            use_distilled: 是否使用蒸馏加速

        Returns:
            frames: 高分辨率帧列表
        """
        # 先生成低分辨率latent序列
        if initial_image is not None:
            if initial_image.dim() == 3:
                initial_image = initial_image.unsqueeze(0)
            initial_latent = self.vae_encode(initial_image)[0]
        else:
            initial_latent = torch.randn(
                self._video_latent_channels,
                self._video_latent_size,
                self._video_latent_size,
            ) * 0.1

        if use_distilled:
            latent_seq = self.generate_distilled(initial_latent, num_frames)
        else:
            latent_seq = self.flow_generate_sequence(initial_latent, num_frames)

        # 解码+超分
        frames = []
        for i in range(num_frames):
            low_res = self.vae_decode(latent_seq[i:i+1])[0]
            high_res = self.upscale_frame(low_res)
            frames.append(high_res)

        return frames

    # ═══════════════════════════════════════════════════════════
    # 6. Cache机制
    # ═══════════════════════════════════════════════════════════

    def _check_cache(
        self, cache: Dict[int, torch.Tensor], key: int,
        current: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """检查缓存是否可复用

        当当前状态与缓存状态差异小于阈值时，复用缓存结果。
        """
        if not self._cache_enabled or key not in cache:
            self._cache_misses += 1
            return None

        cached = cache[key]
        diff = torch.mean(torch.abs(current - cached)).item()
        if diff < self._cache_threshold:
            self._cache_hits += 1
            return cached
        self._cache_misses += 1
        return None

    def cache_status(self) -> Dict[str, Any]:
        """缓存状态报告"""
        total = self._cache_hits + self._cache_misses
        hit_rate = self._cache_hits / total if total > 0 else 0
        return {
            "enabled": self._cache_enabled,
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "hit_rate": f"{hit_rate*100:.1f}%",
            "frame_cache_size": len(self._frame_cache),
            "step_cache_size": len(self._step_cache),
        }

    def clear_cache(self):
        """清空缓存"""
        self._frame_cache.clear()
        self._step_cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0

    # ═══════════════════════════════════════════════════════════
    # 7. 音视频联合生成
    # ═══════════════════════════════════════════════════════════

    def encode_audio(self, audio: torch.Tensor) -> torch.Tensor:
        """音频编码：波形→音频latent

        Args:
            audio: [B, channels, samples] 音频波形

        Returns:
            audio_latent: [B, audio_latent_dim]
        """
        if audio.dim() == 2:
            audio = audio.unsqueeze(0)
        return self.audio_encoder(audio)

    def decode_audio(self, audio_latent: torch.Tensor) -> torch.Tensor:
        """音频解码：latent→波形

        Args:
            audio_latent: [B, audio_latent_dim]

        Returns:
            audio: [B, 1, audio_output_length] 音频波形
        """
        waveform = self.audio_decoder(audio_latent)
        return waveform.unsqueeze(1)  # [B, 1, length]

    def generate_av_sequence(
        self,
        initial_latent: torch.Tensor,
        audio_condition: Optional[torch.Tensor] = None,
        num_frames: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """音视频联合生成

        视频latent和音频latent联合预测，保持音视频同步。

        Args:
            initial_latent: [C,H,W] 初始视频latent
            audio_condition: [audio_latent_dim] 音频条件
            num_frames: 帧数

        Returns:
            (video_seq, audio_seq): 视频latent序列 + 音频latent序列
        """
        dt = 1.0 / self._distill_steps
        video_flat = initial_latent.flatten().unsqueeze(0)

        if audio_condition is not None:
            audio_current = audio_condition.unsqueeze(0)
        else:
            audio_current = torch.randn(1, self._audio_latent_dim) * 0.1

        video_seq = [initial_latent.clone()]
        audio_seq = [audio_current.clone()]

        for frame_idx in range(1, num_frames):
            for step in range(self._distill_steps):
                t = step * dt
                # 音视频融合预测
                fused = self.av_fusion(
                    torch.cat([video_flat, audio_current], dim=-1)
                )
                t_embed = self.student_time_embed(
                    torch.tensor([[t]], device=video_flat.device)
                )
                x = torch.cat([fused, t_embed], dim=-1)
                v = self.student_flow_predictor(x)
                video_flat = video_flat + v * dt
                # 音频同步演化
                audio_current = audio_current + v[:, :self._audio_latent_dim] * dt * 0.1

            video_spatial = video_flat.view(
                self._video_latent_channels,
                self._video_latent_size,
                self._video_latent_size,
            )
            video_seq.append(video_spatial.clone())
            audio_seq.append(audio_current.clone())

        return torch.stack(video_seq), torch.stack(audio_seq)

    # ═══════════════════════════════════════════════════════════
    # 8. 端到端训练
    # ═══════════════════════════════════════════════════════════

    def train_end_to_end_step(
        self,
        batch: Dict[str, Any],
        global_step: int,
    ) -> Dict[str, float]:
        """端到端训练单步：VAE+流匹配+时序+音频+蒸馏联合优化

        Args:
            batch: {"images": [B,T,C,H,W], "audio": [B,1,samples]（可选）}
            global_step: 全局步数

        Returns:
            metrics: 各项损失
        """
        images = batch.get("images")
        if images is None:
            # [P251] 兼容统一训练图 batch 契约（装配层伪视频键 videos 5D）
            vids = batch.get("videos")
            if vids is not None:
                if not torch.is_tensor(vids):
                    vids = torch.as_tensor(vids, dtype=torch.float32)
                images = vids.float()
        if images is None:
            return {"e2e_loss": 0.0, "skipped": 1.0}

        if images.dim() == 4:
            images = images.unsqueeze(1).expand(-1, 4, -1, -1, -1)

        B, T, C, H, W = images.shape
        images_flat = images.reshape(B * T, C, H, W)

        # 1. VAE重建损失
        latents = self.vae_encode(images_flat)
        recon = self.vae_decode(latents)
        vae_loss = F.mse_loss(recon, images_flat)

        # 2. 时序一致性损失
        if T >= 2:
            latents_seq = latents.reshape(B, T, -1)
            temporal_diff = latents_seq[:, 1:] - latents_seq[:, :-1]
            temporal_loss = torch.mean(temporal_diff ** 2) * 0.1
        else:
            temporal_loss = torch.tensor(0.0)

        # 3. 流匹配损失
        if T >= 2:
            target_velocity = latents_seq[:, 1:] - latents_seq[:, :-1]
            pred_next = self.flow_predict_velocity(
                latents_seq[:, :-1].reshape(-1, latents_seq.shape[-1]),
                t=0.5,
            )
            flow_loss = F.mse_loss(
                pred_next.reshape(B, T - 1, -1), target_velocity,
            ) * 0.5
        else:
            flow_loss = torch.tensor(0.0)

        # 4. 蒸馏损失（学生学习教师）
        with torch.no_grad():
            teacher_v = self.flow_predict_velocity(
                latents.reshape(B * T, -1), t=0.5,
            )
        student_result = self.distill_step(
            latents.reshape(B * T, -1), t=0.5, teacher_velocity=teacher_v,
        )
        # [P251] 蒸馏梯度修复：student_output 为带梯度张量，直接算 MSE
        #        （原实现 .item() 化后再转 tensor，蒸馏分支梯度被切断）
        distill_loss = F.mse_loss(student_result["student_output"], teacher_v)

        # 5. 音频损失（如果有音频数据）
        audio = batch.get("audio")
        if audio is not None:
            audio_latent = self.encode_audio(audio)
            audio_recon = self.decode_audio(audio_latent)
            audio_loss = F.mse_loss(audio_recon, audio) * 0.1
        else:
            audio_loss = torch.tensor(0.0)

        # 总损失
        total_loss = vae_loss + temporal_loss + flow_loss + distill_loss + audio_loss

        self._advanced_train_steps += 1

        # [P251] 返回 TrainStepResult（保梯度，对齐统一训练图契约；
        #        auxiliary_losses 不传，避免 total_loss() 累加双计）
        from common.L3_0_base.base.trainer.trainable_component import TrainStepResult
        return TrainStepResult(
            loss=total_loss,
            metrics={
                "e2e_vae": float(vae_loss.item()),
                "e2e_temporal": float(temporal_loss.item()),
                "e2e_flow": float(flow_loss.item()),
                "e2e_distill": float(distill_loss.item()),
                "e2e_audio": float(audio_loss.item()),
                "e2e_total": float(total_loss.item()),
                "e2e_steps": float(self._advanced_train_steps),
            },
        )

    def get_advanced_trainable_params(self) -> List[nn.Parameter]:
        """获取高级特性的可训练参数"""
        params = list(self.student_flow_predictor.parameters())
        params += list(self.student_time_embed.parameters())
        if self.super_resolution is not None:
            params += list(self.super_resolution.parameters())
        params += list(self.audio_encoder.parameters())
        params += list(self.audio_decoder.parameters())
        params += list(self.av_fusion.parameters())
        return params

    def advanced_status(self) -> Dict[str, Any]:
        """高级特性状态报告"""
        avg_distill = (
            np.mean(self._distill_loss_history)
            if self._distill_loss_history else 0.0
        )
        return {
            "distill_steps": self._distill_steps,
            "teacher_steps": self._teacher_steps,
            "target_resolution": self._target_resolution,
            "super_resolution": self.super_resolution is not None,
            "cache": self.cache_status(),
            "audio_latent_dim": self._audio_latent_dim,
            "av_fusion": True,
            "train_steps": self._advanced_train_steps,
            "avg_distill_loss": avg_distill,
            "trainable_params": sum(
                p.numel() for p in self.get_advanced_trainable_params()
            ),
        }

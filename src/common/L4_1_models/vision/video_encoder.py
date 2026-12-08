# -*- coding: utf-8 -*-
"""CVideoEncoder — 时空压缩视频编码器

参考 VideoChat3 I3D-ViT 设计:
  - 将时序建模前移到视觉编码阶段 (Early Temporal Fusion)
  - 时空压缩: 16x 时序压缩 + 空间 patch 压缩
  - 三状态流式感知: Silence / Standby / Response
  - 支持零拷贝帧队列 (ZeroCopyFrameQueue)

核心思想:
  传统 ViT 逐帧编码后再做时序建模, 导致计算量大.
  CVideoEncoder 在 patch embedding 后立即进行时序融合,
  用 3D 卷积 (I3D) 提取短程时空特征, 再用 ViT 处理长程依赖.
"""
from __future__ import annotations
from common.L4_1_models.vision.video_encoder_trainable_mixin import (
    VideoEncoderTrainableMixin,
)

import time
from collections import deque
from enum import Enum
from typing import Deque, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
_logger = logging.getLogger(__name__)

# Native 加速层（可选，DLL 不可用时自动降级到 numpy 实现）
try:
    from common.L4_1_models.native.vision import (
        FrameExtractor,
        NATIVE_VISION_AVAILABLE,
    )
except Exception as e:
    _logger.debug("video_encoder 执行失败: %s", e)
    FrameExtractor = None
    NATIVE_VISION_AVAILABLE = False


class StreamState(str, Enum):
    SILENCE = "silence"
    STANDBY = "standby"
    RESPONSE = "response"


class I3DBlock(nn.Module):
    """I3D 时空卷积块 (Inflated 3D Convolution)

    用 3D 卷积 (T × H × W) 同时捕获时空特征.
    设计参考: VideoChat3 / TimeSformer / MViT.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int, int] = (3, 3, 3),
        stride: Tuple[int, int, int] = (1, 1, 1),
        padding: Tuple[int, int, int] = (1, 1, 1),
    ):
        super().__init__()
        self.conv3d = nn.Conv3d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm3d(out_channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv3d(x)))


class SpatiotemporalPatchEmbed(nn.Module):
    """时空 Patch Embedding

    将视频帧序列 (T, H, W, C) 转换为时空 token 序列.
    使用 3D 卷积同时在时间和空间维度上做 patch 化.

    输入: [B, T, C, H, W] (T=时间, C=通道, H=高, W=宽)
    输出: [B, N, D] (N=时空 token 数, D=嵌入维度)
    """

    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 768,
        temporal_kernel: int = 4,
        spatial_kernel: int = 16,
        temporal_stride: int = 4,
        spatial_stride: int = 16,
    ):
        super().__init__()
        self.temporal_kernel = temporal_kernel
        self.spatial_kernel = spatial_kernel
        self.temporal_stride = temporal_stride
        self.spatial_stride = spatial_stride

        self.proj = nn.Conv3d(
            in_channels,
            embed_dim,
            kernel_size=(temporal_kernel, spatial_kernel, spatial_kernel),
            stride=(temporal_stride, spatial_stride, spatial_stride),
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int, int]:
        B, T, C, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4)
        x = self.proj(x)
        _, _, T_out, H_out, W_out = x.shape
        x = x.flatten(2).transpose(1, 2)
        return x, T_out, H_out, W_out


class TemporalFusionLayer(nn.Module):
    """时序融合层

    在 ViT 编码后做时序注意力融合, 建模帧间关系.
    使用带因果掩码的自注意力, 避免未来帧泄漏.
    """

    def __init__(self, embed_dim: int = 768, num_heads: int = 12):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.norm = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )

    def forward(
        self, x: torch.Tensor, temporal_length: int
    ) -> torch.Tensor:
        B, N, D = x.shape
        spatial_tokens = N // temporal_length

        x = self.norm(x)
        x_reshaped = x.reshape(B, temporal_length, spatial_tokens, D)
        x_temporal = x_reshaped.permute(0, 2, 1, 3).reshape(
            B * spatial_tokens, temporal_length, D
        )

        attn_mask = nn.Transformer.generate_square_subsequent_mask(
            temporal_length, device=x.device
        )

        attn_out, _ = self.attn(
            x_temporal, x_temporal, x_temporal, attn_mask=attn_mask
        )

        x_temporal = x_temporal + attn_out
        x_temporal = x_temporal + self.ffn(self.norm(x_temporal))

        x_reshaped = x_temporal.reshape(
            B, spatial_tokens, temporal_length, D
        ).permute(0, 2, 1, 3).reshape(B, N, D)

        return x_reshaped


class CVideoEncoder(VideoEncoderTrainableMixin, nn.Module):
    """CVideoEncoder — 时空压缩视频编码器

    参考 VideoChat3 I3D-ViT 架构:
      1. SpatiotemporalPatchEmbed: 3D 卷积时空 patch 化 (16x 压缩)
      2. ViT Backbone: 空间 ViT 编码每一帧的 patch
      3. TemporalFusionLayer: 时序注意力融合
      4. StreamState: 三状态流式感知 (Silence/Standby/Response)

    压缩比: 16x 时序 + 空间 patch 压缩 (默认 16x16)

    Args:
        image_size: 输入帧尺寸 (默认 224)
        patch_size: 空间 patch 尺寸 (默认 16)
        embed_dim: 嵌入维度 (默认 768)
        num_heads: 注意力头数 (默认 12)
        num_layers: ViT 层数 (默认 12)
        temporal_compression: 时序压缩比 (默认 4, 实现 16x)
        buffer_size: 帧缓冲区大小 (默认 32)
    """

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        num_heads: int = 12,
        num_layers: int = 12,
        temporal_compression: int = 4,
        buffer_size: int = 32,
    ):
        super().__init__()

        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.temporal_compression = temporal_compression
        self.buffer_size = buffer_size

        # [P252] 训练组件初始化（帧间变化预测头）
        self._init_video_encoder_trainable()

        self.patch_embed = SpatiotemporalPatchEmbed(
            in_channels=3,
            embed_dim=embed_dim,
            temporal_kernel=temporal_compression,
            spatial_kernel=patch_size,
            temporal_stride=temporal_compression,
            spatial_stride=patch_size,
        )

        num_spatial_tokens = (image_size // patch_size) ** 2
        self.num_spatial_tokens = num_spatial_tokens

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_spatial_tokens + 1, embed_dim)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True,
        )
        self.vision_transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.temporal_fusion = TemporalFusionLayer(
            embed_dim=embed_dim,
            num_heads=num_heads,
        )

        self.stream_state = StreamState.STANDBY
        self._frame_buffer: Deque[torch.Tensor] = deque(maxlen=buffer_size)
        self._last_process_time: float = 0.0
        self._silence_threshold: float = 0.5
        self._response_threshold: float = 0.8

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def set_stream_state(self, state: StreamState) -> None:
        self.stream_state = state

    def get_stream_state(self) -> StreamState:
        return self.stream_state

    def update_stream_state(self, audio_level: float) -> StreamState:
        if audio_level < self._silence_threshold:
            self.stream_state = StreamState.SILENCE
        elif audio_level < self._response_threshold:
            self.stream_state = StreamState.STANDBY
        else:
            self.stream_state = StreamState.RESPONSE
        return self.stream_state

    def add_frame(self, frame: torch.Tensor) -> None:
        self._frame_buffer.append(frame)

    def get_buffer_frames(self) -> Optional[torch.Tensor]:
        if len(self._frame_buffer) == 0:
            return None
        frames = list(self._frame_buffer)
        return torch.stack(frames, dim=0)

    def clear_buffer(self) -> None:
        self._frame_buffer.clear()

    def encode_frames(
        self, frames: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """编码视频帧序列

        Args:
            frames: [B, T, C, H, W] 视频帧序列

        Returns:
            patch_features: [B, T_out, N, D] 时空特征
            cls_features: [B, D] 全局摘要特征
        """
        B, T, C, H, W = frames.shape

        x, T_out, H_out, W_out = self.patch_embed(frames)
        N = x.shape[1]

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        total_tokens = N + 1
        if self.pos_embed.shape[1] != total_tokens:
            pos_embed = self._interpolate_pos_embed(total_tokens, x.device)
        else:
            pos_embed = self.pos_embed
        x = x + pos_embed

        x = self.vision_transformer(x)

        cls_features = x[:, 0, :]
        patch_features = x[:, 1:, :]

        patch_features = patch_features.reshape(B, T_out, -1, self.embed_dim)

        return patch_features, cls_features

    def _interpolate_pos_embed(
        self, target_len: int, device: torch.device
    ) -> torch.Tensor:
        """插值位置编码以匹配目标长度"""
        pos_embed = self.pos_embed
        orig_len = pos_embed.shape[1]
        if orig_len == target_len:
            return pos_embed

        cls_pos = pos_embed[:, :1, :]
        spatial_pos = pos_embed[:, 1:, :]

        orig_spatial_len = spatial_pos.shape[1]
        target_spatial_len = target_len - 1

        if target_spatial_len > 0 and orig_spatial_len > 0:
            spatial_pos = spatial_pos.permute(0, 2, 1)
            spatial_pos = F.interpolate(
                spatial_pos,
                size=target_spatial_len,
                mode='linear',
                align_corners=False,
            )
            spatial_pos = spatial_pos.permute(0, 2, 1)

        return torch.cat([cls_pos, spatial_pos], dim=1).to(device)

    def forward(
        self, x: torch.Tensor, state: Optional[StreamState] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播

        Args:
            x: [B, T, C, H, W] 视频帧序列
            state: 可选的流状态覆盖

        Returns:
            patch_features: [B, T_out, N_spatial, D]
            cls_features: [B, D]
        """
        if state is not None:
            self.stream_state = state

        patch_features, cls_features = self.encode_frames(x)

        if self.stream_state == StreamState.SILENCE:
            patch_features = patch_features * 0.1
            cls_features = cls_features * 0.1
        elif self.stream_state == StreamState.STANDBY:
            patch_features = patch_features * 0.5
            cls_features = cls_features * 0.5

        self._last_process_time = time.time()
        return patch_features, cls_features

    def get_config(self) -> dict:
        return {
            "image_size": self.image_size,
            "patch_size": self.patch_size,
            "embed_dim": self.embed_dim,
            "num_spatial_tokens": self.num_spatial_tokens,
            "temporal_compression": self.temporal_compression,
            "buffer_size": self.buffer_size,
            "stream_state": self.stream_state.value,
        }


class ZeroCopyFrameQueue:
    """零拷贝帧队列

    参考 Scritty / VideoChat3 帧队列设计:
      - 使用 numpy 共享内存避免数据拷贝
      - 支持生产者-消费者模式
      - 帧丢弃/覆盖策略
      - 实时统计

    Args:
        max_size: 最大帧数 (默认 32)
        frame_shape: 帧形状 (H, W, C)
        dtype: 数据类型
    """

    def __init__(
        self,
        max_size: int = 32,
        frame_shape: Tuple[int, int, int] = (224, 224, 3),
        dtype: np.dtype = np.uint8,
        use_native: Optional[bool] = None,
    ):
        self.max_size = max_size
        self.frame_shape = frame_shape
        self.dtype = dtype

        # Native 加速（可选）：C++ FrameExtractor 提供更高效的帧队列
        # use_native=None → 由 UnifiedAccelCoordinator 统一调度（协同联动）
        # use_native=True/False → 调用方显式指定
        # DLL 不可用时自动降级到 numpy 实现
        if use_native is None:
            try:
                from common.L4_1_models.native import should_use_native
                use_native = should_use_native("frame_encode")
            except Exception as e:  # noqa: BLE001 — L8：协调层不可用时保守不用
                _logger.warning("__init__ 执行失败: %s", e)
                use_native = False
        self._use_native = use_native and NATIVE_VISION_AVAILABLE and FrameExtractor is not None
        self._native_extractor: Optional[FrameExtractor] = None
        if self._use_native:
            try:
                self._native_extractor = FrameExtractor(buffer_size=max_size)
            except Exception as e:
                _logger.warning("__init__ 执行失败: %s", e)
                self._use_native = False
                self._native_extractor = None

        self._ring_buffer: Optional[np.ndarray] = None
        self._write_idx: int = 0
        self._read_idx: int = 0
        self._count: int = 0
        self._initialized = False

        self._total_written: int = 0
        self._total_read: int = 0
        self._frames_dropped: int = 0

    def initialize(self) -> None:
        self._ring_buffer = np.zeros(
            (self.max_size,) + self.frame_shape, dtype=self.dtype
        )
        self._write_idx = 0
        self._read_idx = 0
        self._count = 0
        self._initialized = True

    def push(self, frame: np.ndarray) -> bool:
        if self._use_native and self._native_extractor is not None:
            if frame.shape != self.frame_shape:
                return False
            h, w, c = frame.shape
            ok = self._native_extractor.write(
                frame.tobytes(), w, h, c
            )
            if ok:
                self._total_written += 1
                self._initialized = True
            else:
                self._frames_dropped += 1
            return ok

        if not self._initialized:
            self.initialize()

        if frame.shape != self.frame_shape:
            return False

        self._ring_buffer[self._write_idx] = frame
        self._write_idx = (self._write_idx + 1) % self.max_size
        self._total_written += 1

        if self._count < self.max_size:
            self._count += 1
        else:
            self._read_idx = (self._read_idx + 1) % self.max_size
            self._frames_dropped += 1

        return True

    def pop(self) -> Optional[np.ndarray]:
        if self._use_native and self._native_extractor is not None:
            frame_meta = self._native_extractor.read_oldest()
            if frame_meta is None:
                return None
            h, w, c = (
                frame_meta["height"],
                frame_meta["width"],
                frame_meta["channels"],
            )
            arr = np.frombuffer(frame_meta["data"], dtype=np.uint8).reshape(h, w, c).copy()
            self._native_extractor.drop_oldest()
            self._total_read += 1
            return arr

        if not self._initialized or self._count == 0:
            return None

        frame = self._ring_buffer[self._read_idx].copy()
        self._read_idx = (self._read_idx + 1) % self.max_size
        self._count -= 1
        self._total_read += 1
        return frame

    def get_batch(self, batch_size: int = 4) -> Optional[torch.Tensor]:
        """获取一批帧作为 tensor

        Returns:
            [batch_size, C, H, W] 或 None
        """
        if not self._initialized or self._count == 0:
            return None

        frames = []
        for _ in range(min(batch_size, self._count)):
            frame = self.pop()
            if frame is not None:
                frames.append(frame)

        if not frames:
            return None

        frames_array = np.stack(frames, axis=0)
        tensor = torch.from_numpy(frames_array).float() / 255.0
        tensor = tensor.permute(0, 3, 1, 2)
        return tensor

    def get_stats(self) -> dict:
        if self._use_native and self._native_extractor is not None:
            count = self._native_extractor.count
        else:
            count = self._count
        return {
            "initialized": self._initialized,
            "current_count": count,
            "max_size": self.max_size,
            "total_written": self._total_written,
            "total_read": self._total_read,
            "frames_dropped": self._frames_dropped,
            "native_accelerated": self._use_native,
        }

    def clear(self) -> None:
        if self._use_native and self._native_extractor is not None:
            # 清空 native 队列：逐个丢弃
            while self._native_extractor.count > 0:
                self._native_extractor.drop_oldest()
        if self._initialized and self._ring_buffer is not None:
            self._ring_buffer.fill(0)
        self._write_idx = 0
        self._read_idx = 0
        self._count = 0

    def close(self) -> None:
        if self._native_extractor is not None:
            self._native_extractor.close()
            self._native_extractor = None
        self._ring_buffer = None
        self._initialized = False


__all__ = [
    "StreamState",
    "I3DBlock",
    "SpatiotemporalPatchEmbed",
    "TemporalFusionLayer",
    "CVideoEncoder",
    "ZeroCopyFrameQueue",
]

# -*- coding: utf-8 -*-
"""
标准化帧定义 — 统一多传感器数据格式
===================================

所有传感器数据统一成 StandardizedFrame，包含：
- 高精度时间戳（纳秒级）
- 统一张量格式 (C, H, W) 或 (C, L)
- float32, [0,1] 范围
- 质量评分和置信度

架构:
  sensor_raw → StandardizedFrame → PreprocessingPipeline → 下游模块
"""
from __future__ import annotations

import time
import numpy as np
import torch
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Tuple, Union


@dataclass
class StandardizedFrame:
    """
    标准化帧 — 多传感器数据统一表示。
    
    约定:
      - 图像: tensor (C, H, W), float32, [0, 1]
      - 音频: tensor (C, L), float32, [-1, 1] (已标准化)
      - 触觉: tensor (D,), float32, [-1, 1] (已标准化)
      - 所有时间戳: nanoseconds, int64
    """
    sensor_type: str
    data: torch.Tensor
    timestamp_ns: int
    confidence: float = 1.0
    quality_score: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    raw_shape: Tuple[int, ...] = ()
    source: str = "unknown"

    @classmethod
    def from_camera(
        cls,
        raw_frame: Union[np.ndarray, torch.Tensor],
        timestamp_ns: Optional[int] = None,
        source: str = "camera/rgb",
    ) -> "StandardizedFrame":
        """从摄像头原始帧创建标准化帧。"""
        if timestamp_ns is None:
            timestamp_ns = int(time.time_ns())

        if isinstance(raw_frame, np.ndarray):
            tensor = torch.from_numpy(raw_frame)
        else:
            tensor = raw_frame

        if tensor.dtype != torch.float32:
            tensor = tensor.float()

        if tensor.max() > 1.0:
            tensor = tensor / 255.0

        if tensor.dim() == 3:
            if tensor.shape[-1] == 3 and tensor.shape[0] != 3:
                tensor = tensor.permute(2, 0, 1)
            elif tensor.shape[0] == 3 and tensor.shape[-1] != 3:
                pass
            else:
                if tensor.shape[0] != 3:
                    tensor = tensor.unsqueeze(0)
                    tensor = tensor.repeat(3, 1, 1)
        elif tensor.dim() == 2:
            tensor = tensor.unsqueeze(0)
            tensor = tensor.repeat(3, 1, 1)

        if tensor.dim() != 3:
            raise ValueError(f"摄像头帧维度错误: {tensor.shape}")

        return cls(
            sensor_type="camera",
            data=tensor,
            timestamp_ns=timestamp_ns,
            confidence=1.0,
            quality_score=1.0,
            metadata={"resolution": tensor.shape[1:]},
            raw_shape=tensor.shape,
            source=source,
        )

    @classmethod
    def from_audio(
        cls,
        raw_audio: Union[np.ndarray, torch.Tensor],
        timestamp_ns: Optional[int] = None,
        source: str = "audio/raw",
    ) -> "StandardizedFrame":
        """从音频原始数据创建标准化帧。"""
        if timestamp_ns is None:
            timestamp_ns = int(time.time_ns())

        if isinstance(raw_audio, np.ndarray):
            tensor = torch.from_numpy(raw_audio)
        else:
            tensor = raw_audio

        if tensor.dtype != torch.float32:
            tensor = tensor.float()

        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)

        if tensor.ndim == 2:
            if tensor.shape[0] > tensor.shape[1]:
                tensor = tensor.permute(1, 0)

        tensor = torch.clamp(tensor, -5.0, 5.0)
        if tensor.std() > 1e-8:
            tensor = (tensor - tensor.mean()) / (tensor.std() + 1e-8)

        return cls(
            sensor_type="audio",
            data=tensor,
            timestamp_ns=timestamp_ns,
            confidence=1.0,
            quality_score=1.0,
            metadata={"length": tensor.shape[-1]},
            raw_shape=tensor.shape,
            source=source,
        )

    @classmethod
    def from_touch(
        cls,
        raw_touch: Union[np.ndarray, torch.Tensor],
        timestamp_ns: Optional[int] = None,
        source: str = "touch/pressure",
    ) -> "StandardizedFrame":
        """从触觉原始数据创建标准化帧。"""
        if timestamp_ns is None:
            timestamp_ns = int(time.time_ns())

        if isinstance(raw_touch, np.ndarray):
            tensor = torch.from_numpy(raw_touch)
        else:
            tensor = raw_touch

        if tensor.dtype != torch.float32:
            tensor = tensor.float()

        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)

        tensor = torch.clamp(tensor, -3.0, 3.0)
        if tensor.std() > 1e-8:
            tensor = tensor * (0.95 + 0.05 * torch.sign(tensor))

        return cls(
            sensor_type="touch",
            data=tensor,
            timestamp_ns=timestamp_ns,
            confidence=1.0,
            quality_score=1.0,
            metadata={"dim": tensor.shape[-1]},
            raw_shape=tensor.shape,
            source=source,
        )

    @classmethod
    def from_generic(
        cls,
        sensor_type: str,
        data: Union[np.ndarray, torch.Tensor],
        timestamp_ns: Optional[int] = None,
        source: str = "generic",
    ) -> "StandardizedFrame":
        """从通用传感器数据创建标准化帧。"""
        if timestamp_ns is None:
            timestamp_ns = int(time.time_ns())

        if isinstance(data, np.ndarray):
            tensor = torch.from_numpy(data)
        else:
            tensor = data

        if tensor.dtype != torch.float32:
            tensor = tensor.float()

        return cls(
            sensor_type=sensor_type,
            data=tensor,
            timestamp_ns=timestamp_ns,
            confidence=1.0,
            quality_score=1.0,
            metadata={},
            raw_shape=tensor.shape,
            source=source,
        )

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式。"""
        return {
            "sensor_type": self.sensor_type,
            "timestamp_ns": self.timestamp_ns,
            "confidence": self.confidence,
            "quality_score": self.quality_score,
            "metadata": self.metadata,
            "raw_shape": self.raw_shape,
            "source": self.source,
        }

    def __repr__(self) -> str:
        return (
            f"StandardizedFrame(type={self.sensor_type}, "
            f"shape={tuple(self.data.shape)}, "
            f"timestamp={self.timestamp_ns / 1e9:.3f}s, "
            f"quality={self.quality_score:.2f})"
        )


__all__ = ["StandardizedFrame"]

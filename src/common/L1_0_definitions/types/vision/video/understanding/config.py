# -*- coding: utf-8 -*-
"""
视频理解管道 — 配置与枚举

语义边界：纯数据类型定义，无运行时依赖
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


from common.L1_0_definitions.types.cognitive.arch.types import ProcessingMode


@dataclass
class VideoUnderstandingConfig:
    """视频理解管道配置"""

    frame_skip: int = 2
    target_fps: int = 30
    resize_width: int = 224
    resize_height: int = 224

    cnn_model: str = "mobilenet_v2"
    feature_dim: int = 1280

    use_optical_flow: bool = True
    flow_algorithm: str = "farneback"
    flow_history_size: int = 16

    use_depth: bool = False          # [P509] 深度通道（与光流对称统一）：单目深度→标量 进同一时序建模
    depth_estimator: str = ""        # 深度估计器模块路径（空=灰度反比降级，零依赖）
    depth_history_size: int = 16

    use_detection_semantics: bool = False  # [P579] 检测语义通道（与光流/深度同构）：YOLO 检测→88维向量 进同一时序建模
    detection_dim: int = 88                # [P579] DetectionSemanticEncoder 固定输出维度（P579 冻结决策）

    sequence_length: int = 16
    temporal_model: str = "lstm"

    consciousness_dim: int = 256
    max_concepts: int = 1000

    batch_size: int = 4
    num_workers: int = 2
    prefetch_frames: int = 8

# -*- coding: utf-8 -*-
"""视觉编码层 — 图像/视频编码器

CVideoEncoder 参考 VideoChat3 I3D-ViT:
  - SpatiotemporalPatchEmbed: 3D 卷积时空 patch 化 (16x 压缩)
  - ViT Backbone: 空间 ViT 编码
  - TemporalFusionLayer: 时序注意力融合
  - StreamState: 三状态流式感知 (Silence/Standby/Response)
  - ZeroCopyFrameQueue: 零拷贝帧队列
"""

from common.L4_1_models.vision.qwen_vl_encoder import (
    QwenVLVisualEncoder,
    VisionTransformerBlock,
)
from common.L4_1_models.vision.video_encoder import (
    StreamState,
    I3DBlock,
    SpatiotemporalPatchEmbed,
    TemporalFusionLayer,
    CVideoEncoder,
    ZeroCopyFrameQueue,
)

__all__ = [
    "QwenVLVisualEncoder",
    "VisionTransformerBlock",
    "StreamState",
    "I3DBlock",
    "SpatiotemporalPatchEmbed",
    "TemporalFusionLayer",
    "CVideoEncoder",
    "ZeroCopyFrameQueue",
]

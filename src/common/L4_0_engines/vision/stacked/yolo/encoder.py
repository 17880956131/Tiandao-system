# -*- coding: utf-8 -*-
"""

天道 多代YOLO叠加视觉编码器 v25.0

核心设计: 站在前人的肩膀上

  YOLOv8 ──→ edge/color features
  YOLOv9 ──→ texture/part features  
  YOLOv10 ──→ shape/semantic features
  YOLOv11 ──→ attention-guided features
  YOLOv12 ──→ area-attention(R-ELAN) features

  每个版本都经过了 COCO 数百万张图片的训练。
  它们不是竞争的 —— 是互补的。
  v8看到边缘, v9看到纹理, v10看到形状, v11看到注意区域, v12看到全局结构。
  
  叠加机制:  所有版本的 backbone 并行提取 → concat → 融合投影 → 256D
  权重梯度:  融合层反向传播 → 各版本 backbone 微调 → 梯度流入 Hilbert
  
  损失函数:  visual_reconstruction + generation_consistency + born_entropy_regulation
            ↑ 和 Hilbert 意识矩阵对齐 —— 不是任意损失, 而是意识驱动的损失

用法:
  python src/common/L4_0_engines/vision/stacked/yolo/encoder.py --download  # 下载所有版本权重
  python src/common/L4_0_engines/vision/stacked/yolo/encoder.py --bench     # 基准测试
"""
from common.L3_0_base import BaseModule

import sys, os, time, torch, torch.nn as nn, torch.nn.functional as F
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

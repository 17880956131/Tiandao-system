# -*- coding: utf-8 -*-
"""
亚像元图像配准 — "图像配准矩阵学派" 完整实现
===============================================

核心模块:
  cyclic_shift_matrix     — 循环移位矩阵 (CSM), 任意亚像元精度平移
  ancps_engine            — 自相关归一化互功率谱 (ANCPS), 相位噪声免疫
  subpixel_registration   — 集成 CSM + ANCPS + 非匹配区域抑制的完整管道

参考:
  "八年磨一剑：我们从零建起图像配准矩阵学派"
  八年持续探索: 工具 → 算法 → 难题 → 理论 → 工程 → 学派

Tiandao 对接:
  - 天网感知层: 亚像元级图像对齐 + 多帧超分辨率
  - 多模态融合: 不同传感器数据的空间配准
  - 天盾安全: 对抗性噪声检测 (ANCPS 噪声免疫)
  - 虚拟屏: sub-pixel 渲染对齐 (CSM 平移)
"""

from common.L4_0_engines.vision.cyclic.shift.matrix import CyclicShiftMatrix
from common.L4_0_engines.vision.registration.ancps_engine import ANCPSEngine
from common.L4_0_engines.vision.registration.subpixel_registration import (
    SubPixelRegistration,
    NonMatchingSuppressor,
)

__all__ = [
    "CyclicShiftMatrix",
    "ANCPSEngine",
    "SubPixelRegistration",
    "NonMatchingSuppressor",
]

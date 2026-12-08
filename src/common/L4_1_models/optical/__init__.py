# -*- coding: utf-8 -*-
"""
光学计算模块 — 光-电混合计算插件系统
=====================================

Tiandao 系统在传统纯电子计算之外，预留的"光学计算插件"接口。

模块:
  optical_interface  — IOpticalAccelerator 抽象基类 + OpticalPhase
  d2nn_simulator     — 衍射深度神经网络模拟器 (角谱传播+相位调制)
  optical_frontend   — D2NN 光学前端加速器 (接入感知层)

设计理念:
  任何光学加速器（D2NN、光子计算、光互连）实现 IOpticalAccelerator 接口
  即可无缝接入 Tiandao 系统的感知/世界模型/硬件安全模块。

参考论文:
  - Lin et al., "All-Optical Machine Learning Using Diffractive Deep
    Neural Networks", Science 361, 1004-1008 (2018)
  - Mengu et al., "Analysis of Diffractive Optical Neural Networks
    and Their Integration with Electronic Systems", LSA (2020)
"""

from common.L4_1_models.optical.interface import (
    IOpticalAccelerator,
    OpticalPhase,
    OpticalMode,
)
from common.L4_1_models.optical.simulation.d2nn_simulator import D2NNSimulator
from common.L4_1_models.optical.frontend.frontend import D2NNOpticalFrontend

__all__ = [
    "IOpticalAccelerator",
    "OpticalPhase",
    "OpticalMode",
    "D2NNSimulator",
    "D2NNOpticalFrontend",
]

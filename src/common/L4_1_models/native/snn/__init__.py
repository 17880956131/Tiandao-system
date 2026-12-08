"""Native SNN 加速 — LIF 神经元 (ctypes 桥接)

封装 lif_neuron.dll 提供的 CUDA LIF 神经元实现。

⚠️  依赖 CUDA 环境：
- lif_neuron.cu 是 CUDA 源码，需 nvcc 编译为 lif_neuron.dll
- 当前环境若无 nvcc / CUDA，此模块不可用，NATIVE_SNN_AVAILABLE=False
- 系统启动时 HardwareCapability._probe_native 会自动检测，有则启用、无则降级

优雅降级：DLL 不可用时 NATIVE_SNN_AVAILABLE=False，调用方应使用 Python SNN 实现。
"""
from __future__ import annotations

import logging

from .. import load_native_dll, DLL_EXT

logger = logging.getLogger("TiandaoNative.SNN")

_dll = load_native_dll(f"lif_neuron{DLL_EXT}")

# 是否可用（DLL 加载成功）
NATIVE_SNN_AVAILABLE: bool = _dll is not None

if not NATIVE_SNN_AVAILABLE:
    logger.info(
        "Native SNN (lif_neuron) 不可用：lif_neuron%s 未编译或 CUDA 环境缺失。"
        "需安装 CUDA Toolkit + nvcc 后运行 build_native.ps1 编译。"
        "当前使用 Python SNN 实现。",
        DLL_EXT,
    )

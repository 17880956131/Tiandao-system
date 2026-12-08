"""
Native Acceleration Layer — 原生加速层

提供 C/C++ 加速实现，用于性能敏感的计算任务。
参考 Colibri/Scritty 架构设计：C/C++ 核心计算 + Python 业务逻辑。

子模块：
- vision/: 视觉帧编码加速 (frame_encoder.dll)
- snn/: SNN (LIF神经元) 计算加速 (lif_neuron.dll, 需 CUDA + nvcc)
- memory/: 向量检索加速 (vector_search.dll)

能力检测：
- 统一由 common.L3_0_base.hardware.capabilities.scan_hardware() 探测
- 字段 native_cpp_compiler_available / native_cuda_compiler_available
-      native_vision_dll_available / native_memory_dll_available / native_snn_dll_available
- 无 CUDA 时 snn 模块自动不可用，使用 Python SNN 实现

使用方式（带优雅降级）:
    from common.L4_1_models.native.vision import FrameExtractor, NATIVE_VISION_AVAILABLE
    if NATIVE_VISION_AVAILABLE:
        extractor = FrameExtractor(buffer_size=100)
        ...
    else:
        # 降级到 Python 实现
        ...

构建:
    .\\build_native.ps1
"""
from __future__ import annotations

import os
import ctypes
import logging
from pathlib import Path

logger = logging.getLogger("TiandaoNative")

# native 目录绝对路径
NATIVE_DIR = Path(__file__).resolve().parent

# DLL 扩展名（按平台）
if os.name == "nt":
    DLL_EXT = ".dll"
elif os.name == "posix":
    DLL_EXT = ".so"
else:
    DLL_EXT = ".dylib"


def load_native_dll(dll_name: str) -> ctypes.CDLL | None:
    """加载 native 共享库，失败时返回 None（优雅降级）

    Args:
        dll_name: 库文件名（含扩展名，如 "frame_encoder.dll"）

    Returns:
        ctypes.CDLL 实例，或 None（加载失败时）
    """
    dll_path = NATIVE_DIR / dll_name
    if not dll_path.exists():
        logger.debug(
            "Native DLL 不存在: %s（将使用 Python 回退实现）", dll_name
        )
        return None
    try:
        return ctypes.CDLL(str(dll_path))
    except OSError as e:
        logger.warning(
            "Native DLL 加载失败: %s, 错误: %s（将使用 Python 回退实现）",
            dll_name, e,
        )
        return None


def should_use_native(task_type: str) -> bool:
    """查询统一加速协调层，决定该任务类型是否路由到 native 后端。

    与 UnifiedAccelCoordinator 协同联动：native 不再由调用方手动开关，
    而是由统一加速层按 task_type / 硬件可用性 / 负载动态决策。

    Args:
        task_type: 任务类型（vector_search / frame_encode / lif_step 等）

    Returns:
        True=协调层路由到 native 后端；False=走 Python/torch 实现。
        协调层不可用时回退 True（只要 DLL 可用就用 native，保持原行为）。
    """
    try:
        from common.L4_0_engines.hardware.unified import UnifiedAccelCoordinator
        uc = UnifiedAccelCoordinator.get_instance()
        decision = uc.resolve(task_type)
        return decision.get("backend") == "native"
    except Exception as e:  # noqa: BLE001 — L8：协调层不可用时保守回退
        logger.debug("协调层查询失败，回退默认 native 决策: %s", e)
        return True

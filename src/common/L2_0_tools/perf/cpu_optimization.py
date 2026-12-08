# -*- coding: utf-8 -*-
"""
CPU 性能优化模块 — PyTorch CPU 推理/训练加速
============================================

在 CPU 模式下最大化 PyTorch 性能：
- MKL-DNN / oneDNN 加速
- OpenMP 线程优化
- 内存分配器优化
- 矩阵乘法精度调优

用法：
    from common.L2_0_tools.perf.cpu_optimization import optimize_for_cpu
    optimize_for_cpu()  # 在模型初始化前调用

注意：
    必须在导入 torch 后、模型实例化前调用，效果最佳。
"""

from __future__ import annotations

import os
import logging
from typing import Optional, Dict, Any

_logger = logging.getLogger("CPUOptimization")


def optimize_for_cpu(
    num_threads: Optional[int] = None,
    enable_mkldnn: bool = True,
    matmul_precision: str = "high",
) -> Dict[str, Any]:
    """应用 CPU 性能优化设置。

    在模型初始化前调用，一次性设置所有 CPU 优化。

    Args:
        num_threads: intra-op 并行线程数，None 则自动检测物理核心数
        enable_mkldnn: 是否启用 MKL-DNN / oneDNN 加速
        matmul_precision: 矩阵乘法精度 ('highest' | 'high' | 'medium')

    Returns:
        应用的设置字典
    """
    try:
        import torch
    except ImportError:
        _logger.warning("PyTorch 未安装，跳过 CPU 优化")
        return {"applied": False, "reason": "torch not available"}

    settings = {"applied": True}

    # 1. 线程数优化
    if num_threads is None:
        num_threads = _detect_optimal_threads()
    torch.set_num_threads(num_threads)
    try:
        torch.set_num_interop_threads(max(1, num_threads // 4))
        settings["interop_threads"] = max(1, num_threads // 4)
    except RuntimeError:
        # 并行工作已启动后无法修改 interop 线程数，跳过
        settings["interop_threads"] = "unchanged (parallel work started)"
    settings["num_threads"] = num_threads

    # 2. MKL-DNN / oneDNN 加速
    if enable_mkldnn and hasattr(torch.backends, "mkldnn"):
        try:
            torch.backends.mkldnn.enabled = True
            settings["mkldnn_enabled"] = True
        except Exception as e:
            _logger.debug("MKL-DNN 启用失败: %s", e)
            settings["mkldnn_enabled"] = False
    else:
        settings["mkldnn_enabled"] = False

    # 3. 矩阵乘法精度调优
    try:
        torch.set_float32_matmul_precision(matmul_precision)
        settings["matmul_precision"] = matmul_precision
    except Exception as e:
        _logger.debug("矩阵乘法精度设置失败: %s", e)

    # 4. 环境变量设置（影响 MKL/OpenMP）
    _set_env_vars(num_threads)
    settings["env_vars_set"] = True

    _logger.info(
        "CPU 优化已应用: threads=%d, mkldnn=%s, precision=%s",
        num_threads, settings.get("mkldnn_enabled"), matmul_precision,
    )

    return settings


def _detect_optimal_threads() -> int:
    """检测最优线程数（使用物理核心数，而非超线程数）。"""
    try:
        import psutil
        physical_cores = psutil.cpu_count(logical=False)
        if physical_cores and physical_cores > 0:
            # 留 1-2 个核心给系统和其他进程
            return max(1, physical_cores - 1)
    except ImportError as e:
        _logger.debug("_detect_optimal_threads 操作失败: %s", e)

    try:
        import os
        cpu_count = os.cpu_count()
        if cpu_count:
            # 保守估计：逻辑核心数的一半 ≈ 物理核心数
            return max(1, cpu_count // 2)
    except Exception as e:
        _logger.debug("_detect_optimal_threads 操作失败: %s", e)

    return 4  # 默认值


def _set_env_vars(num_threads: int):
    """设置 MKL/OpenMP 相关环境变量。"""
    env_settings = {
        "OMP_NUM_THREADS": str(num_threads),
        "MKL_NUM_THREADS": str(num_threads),
        "OMP_DYNAMIC": "FALSE",
        "MKL_DYNAMIC": "FALSE",
        "KMP_BLOCKTIME": "0",
        "OMP_WAIT_POLICY": "ACTIVE",
    }
    for key, value in env_settings.items():
        os.environ[key] = value


def get_current_cpu_settings() -> Dict[str, Any]:
    """获取当前 PyTorch CPU 配置信息。"""
    try:
        import torch
    except ImportError:
        return {"available": False}

    info = {
        "available": True,
        "num_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "mkldnn_available": (hasattr(torch.backends, "mkldnn") and torch.backends.mkldnn.is_available()
                             if hasattr(torch.backends, "mkldnn") else False,),
    }

    if hasattr(torch.backends, "mkldnn"):
        info["mkldnn_enabled"] = torch.backends.mkldnn.enabled

    # 环境变量
    for var in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "KMP_AFFINITY"]:
        if var in os.environ:
            info[f"env_{var}"] = os.environ[var]

    return info


def benchmark_cpu_perf() -> Dict[str, float]:
    """快速 CPU 性能基准（矩阵乘法测试）。

    Returns:
        包含 GFLOPS 的字典
    """
    try:
        import torch
        import time
    except ImportError:
        return {"available": False}

    size = 512
    a = torch.randn(size, size)
    b = torch.randn(size, size)

    # 预热
    for _ in range(3):
        _ = torch.mm(a, b)

    # 正式测试
    start = time.perf_counter()
    iterations = 20
    for _ in range(iterations):
        c = torch.mm(a, b)
    elapsed = time.perf_counter() - start

    # GFLOPS = 2 * N^3 / time
    gflops = (2.0 * size * size * size * iterations) / (elapsed * 1e9)

    return {
        "available": True,
        "matrix_size": size,
        "iterations": iterations,
        "total_time_s": round(elapsed, 4),
        "gflops": round(gflops, 2),
    }


__all__ = [
    "optimize_for_cpu",
    "get_current_cpu_settings",
    "benchmark_cpu_perf",
]

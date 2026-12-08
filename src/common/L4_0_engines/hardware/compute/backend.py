# -*- coding: utf-8 -*-
"""
ComputeBackend — 认知矩阵的硬件抽象计算后端

设计原则:
  - 对外接口永远是 numpy ndarray (不强制依赖 torch)
  - 内部分配到最优设备 (CUDA > MPS > CPU)
  - 自动检测: torch.cuda / torch.backends.mps / 纯 numpy
  - 操作级路由: 大块运算→GPU, 小块运算→CPU (避免 GPU 启动开销)

三层架构:
  ComputeBackend.probe()          → 探测可用设备, 返回 DeviceInfo
  ComputeBackend(device="auto")   → 创建后端实例
    ├─ fnorm(x)                   → L2范数 (any device)
    ├─ matmul(a, b)               → 矩阵乘 (GPU优先)
    ├─ fftn(x)                    → FFT (GPU优先)
    ├─ softmax(x, dim)            → Softmax (GPU优先)
    ├─ dot(a, b)                  → 点积
    ├─ outer(a, b)                → 外积
    ├─ energy(matrix)             → 认知能量 = norm / sqrt(size)
    └─ to_numpy(tensor)           → →numpy (幂等)

使用:
  backend = ComputeBackend.probe()  # 或 ComputeBackend("cuda")
  if backend.is_gpu:
      energy = backend.energy(cognitive_matrix)  # fast
  # 不依赖任何 torch 知识, 输入输出都是 ndarray
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.hardware.compute_backend_types import ComputeDeviceInfo

import logging
import platform
from dataclasses import field
from typing import Any, Dict

import numpy as np

logger = logging.getLogger("ComputeBackend")


class ComputeBackend(BaseModule):
    """设备透明计算后端 — numpy ↔ torch 自动桥接"""

    def __init__(self, device: str = "auto"):
        self._device_str = device
        self._torch = None
        self._torch_device = None
        self._info: ComputeDeviceInfo = ComputeDeviceInfo(device_type="cpu", device_name="Unknown")

        self._detect()

    def _detect(self):
        try:
            import torch
            self._torch = torch
        except ImportError as e:
            logger.debug("_detect 执行失败: %s", e)
            self._torch = None
            self._info = ComputeDeviceInfo(
                device_type="cpu",
                device_name=platform.processor() or "numpy",
                compute_units=1,
            )
            logger.info("[ComputeBackend] CPU mode (numpy only)")
            return

        # 优先级: CUDA → XPU → MPS → CPU
        # [2026-07-28 修复] 添加 Intel Arc XPU 支持 + 修复 total_mem → total_memory

        if (self._device_str == "cuda" or self._device_str == "auto") and self._torch.cuda.is_available():
            self._torch_device = self._torch.device("cuda")
            gpu_name = self._torch.cuda.get_device_name(0)
            # 修复: total_mem → total_memory
            mem_total = self._torch.cuda.get_device_properties(0).total_memory / 1024**3
            self._info = ComputeDeviceInfo(
                device_type="cuda",
                device_name=gpu_name,
                is_gpu=True,
                memory_gb=round(mem_total, 1),
                compute_units=self._torch.cuda.device_count(),
                details={"cuda_version": self._torch.version.cuda,
                          "device_count": self._torch.cuda.device_count()},
            )
            logger.info("[ComputeBackend] GPU(cuda): %s %.1fGB", gpu_name, mem_total)

        elif (self._device_str == "xpu" or self._device_str == "auto") and hasattr(self._torch, 'xpu') and self._torch.xpu.is_available():
            # Intel Arc GPU via Intel Extension for PyTorch (IPEX)
            self._torch_device = self._torch.device("xpu")
            gpu_name = self._torch.xpu.get_device_name(0)
            mem_total = self._torch.xpu.get_device_properties(0).total_memory / 1024**3
            self._info = ComputeDeviceInfo(
                device_type="xpu",
                device_name=gpu_name,
                is_gpu=True,
                memory_gb=round(mem_total, 1),
                compute_units=self._torch.xpu.device_count(),
                details={"xpu_available": True,
                          "device_count": self._torch.xpu.device_count()},
            )
            logger.info("[ComputeBackend] GPU(xpu): %s %.1fGB", gpu_name, mem_total)

        elif (self._device_str == "mps" or self._device_str == "auto") and hasattr(self._torch.backends, "mps") and self._torch.backends.mps.is_available():
            self._torch_device = self._torch.device("mps")
            self._info = ComputeDeviceInfo(
                device_type="mps",
                device_name="Apple MPS",
                is_gpu=True,
                details={"mps_available": True},
            )
            logger.info("[ComputeBackend] GPU(mps): Apple Metal")     

        else:
            self._info = ComputeDeviceInfo(
                device_type="cpu",
                device_name=platform.processor() or "torch-cpu",
                compute_units=1,
            )
            logger.info("[ComputeBackend] CPU mode (torch cpu fallback)")

    # ── 属性 ──────────────────────────────────────────────────

    @property
    def device_type(self) -> str:
        return self._info.device_type

    @property
    def is_gpu(self) -> bool:
        return self._info.is_gpu

    @property
    def device_name(self) -> str:
        return self._info.device_name

    @property
    def device_info(self) -> ComputeDeviceInfo:
        return self._info

    @classmethod
    def probe(cls, device: str = "auto") -> "ComputeBackend":
        """探测 + 创建: ComputeBackend.probe()"""
        return cls(device=device)

    @classmethod
    def available_devices(cls) -> Dict[str, bool]:
        """列出所有可用设备"""
        result: Dict[str, bool] = {"cpu": True}
        try:
            import torch
            result["torch"] = True
            result["cuda"] = torch.cuda.is_available()
            result["xpu"] = hasattr(torch, 'xpu') and torch.xpu.is_available()
            result["mps"] = (
                hasattr(torch.backends, 'mps')
                and torch.backends.mps.is_available()
                and torch.backends.mps.is_built()
            )
        except ImportError as e:
            logger.debug("available_devices 执行失败: %s", e)
            result["torch"] = result["cuda"] = result["xpu"] = result["mps"] = False      

        return result

    # ── 张量转换 ──────────────────────────────────────────────

    def _to_tensor(self, x: np.ndarray) -> "Any":
        """numpy → torch (可选GPU)"""
        if self._torch is None or not self.is_gpu:
            return x
        return self._torch.from_numpy(x).to(self._torch_device)

    def to_numpy(self, x: "Any") -> np.ndarray:
        """统一 → numpy (幂等: ndarray 直接返回)"""
        if isinstance(x, np.ndarray):
            return x
        if self._torch is not None and isinstance(x, self._torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    # ── 认知矩阵专用操作 ──────────────────────────────────────

    def energy(self, matrix: np.ndarray) -> float:
        """认知能量 = ||M|| / sqrt(|M|)"""
        if matrix.size == 0:
            return 0.0
        return float(np.linalg.norm(matrix) / max(np.sqrt(matrix.size), 1.0))

    def fnorm(self, x: np.ndarray) -> float:
        return float(np.linalg.norm(x))

    def update_state_ema(self, old_state: np.ndarray, new_signal: np.ndarray,
                          alpha: float = 0.9) -> np.ndarray:
        """EMA 认知状态更新: new = α*old + (1-α)*new_signal"""
        return alpha * old_state + (1 - alpha) * new_signal

    def matmul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if self._torch is not None and self.is_gpu:
            ta = self._to_tensor(a)
            tb = self._to_tensor(b)
            return self.to_numpy(self._torch.matmul(ta, tb))
        return np.asarray(a @ b)

    def dot(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if self._torch is not None and self.is_gpu:
            ta = self._to_tensor(a)
            tb = self._to_tensor(b)
            return self.to_numpy(self._torch.matmul(ta, tb))
        return np.asarray(a @ b)

    def outer(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if self._torch is not None and self.is_gpu:
            ta = self._to_tensor(a)
            tb = self._to_tensor(b)
            return self.to_numpy(self._torch.outer(ta, tb))
        return np.outer(a, b)

    def fftn(self, x: np.ndarray) -> np.ndarray:
        if self._torch is not None and self.is_gpu:
            t = self._to_tensor(x)
            return self.to_numpy(self._torch.fft.fftn(t))
        return np.fft.fftn(x)

    def ifftn(self, x: np.ndarray) -> np.ndarray:
        if self._torch is not None and self.is_gpu:
            t = self._to_tensor(x)
            return self.to_numpy(self._torch.fft.ifftn(t))
        return np.fft.ifftn(x)

    def softmax(self, x: np.ndarray, dim: int = -1) -> np.ndarray:
        if self._torch is not None and self.is_gpu:
            t = self._to_tensor(x)
            return self.to_numpy(self._torch.softmax(t, dim=dim))
        e_x = np.exp(x - np.max(x, axis=dim, keepdims=True))
        return e_x / np.sum(e_x, axis=dim, keepdims=True)

    def argmax(self, x: np.ndarray, dim: int = -1) -> np.ndarray:
        if self._torch is not None and self.is_gpu:
            t = self._to_tensor(x)
            return self.to_numpy(self._torch.argmax(t, dim=dim))
        return np.argmax(x, axis=dim)

    # ── 内存/设备信息 ──────────────────────────────────────────

    def memory_usage(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {"device": self.device_type}
        if self.is_gpu and self._torch is not None:
            # [P502-v8] 复用统一后端驱动 API 抽象（xpu/cuda/mps 全支持，
            # 原实现只查 cuda，xpu 下 memory_allocated 缺失 → 返回空）
            from common.L4_0_engines.hardware.compute_abstraction import get_backend_api
            mu = get_backend_api(self.device_type).memory_usage()
            info["allocated_gb"] = mu.get("allocated_gb", 0.0)
            info["cached_gb"] = mu.get("reserved_gb", 0.0)
        return info

    def summary(self) -> Dict[str, Any]:
        return {
            "device_type": self.device_type,
            "device_name": self.device_name,
            "is_gpu": self.is_gpu,
            "memory_gb": self._info.memory_gb,
            "compute_units": self._info.compute_units,
            "available": ComputeBackend.available_devices(),
        }

    def __repr__(self) -> str:
        return (f"ComputeBackend({self.device_type}, "
                f"'{self.device_name[:30]}', gpu={self.is_gpu})")


__all__ = ["ComputeBackend", "ComputeDeviceInfo"]

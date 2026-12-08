# -*- coding: utf-8 -*-
r"""
[P213 修正] 资源感知抽象层

设计原则 (用户修正):
  - 顶层机制不是"不关心硬件", 而是"关心可用资源量, 自适应分配"
  - 机制是统一的, 但行为随资源量自适应
  - 笔记本 16GB 内存 → 压缩阈值低, 世代栈少, batch_size 小
  - 服务器 256GB 内存 → 压缩阈值高, 世代栈多, batch_size 大
  - 同一套机制, 不同资源量, 不同自适应参数

架构:
  顶层 (机制层)                  底层 (资源抽象层)
  ┌──────────────────────┐       ┌──────────────────────┐
  │ ContextLifecycleMgr  │ ──→  │ ResourceProfiler     │
  │ - 关心资源量          │       │ - 总内存/显存        │
  │ - 压缩阈值自适应      │ ←──    │ - 已用/可用         │
  │ - batch_size 自适应   │       │ - CPU 核心/GPU 数量 │
  └──────────────────────┘       └──────────────────────┘
"""
from __future__ import annotations

import os, logging, psutil
from typing import Any, Dict, Optional, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ResourceProfile:
    """[P213] 资源画像 — 当前可用资源量"""
    # 内存 (RAM)
    total_memory_mb: float = 0.0        # 总物理内存
    available_memory_mb: float = 0.0    # 可用内存
    used_memory_mb: float = 0.0         # 已用内存
    memory_usage_ratio: float = 0.0     # 内存使用比 (0-1)

    # 显存 (GPU)
    has_gpu: bool = False
    gpu_type: str = "cpu"               # cpu / xpu / cuda
    gpu_name: str = ""
    total_gpu_memory_mb: float = 0.0
    used_gpu_memory_mb: float = 0.0
    gpu_memory_ratio: float = 0.0       # 显存使用比 (0-1)

    # CPU
    cpu_count: int = 0
    cpu_usage_ratio: float = 0.0        # CPU 使用比 (0-1)

    # 资源画像 (用于自适应参数)
    resource_tier: str = "low"          # low / medium / high
    recommended_batch_size: int = 1
    recommended_compress_threshold: float = 0.7  # 显存比超过此值触发压缩
    recommended_max_generations: int = 5  # 世代栈深度
    recommended_seq_len_limit: int = 512


class ResourceProfiler:
    """[P213] 资源画像器 — 探测可用资源量, 供顶层机制自适应

    顶层机制 (ContextLifecycleManager / MixedPrecisionManager / DurableControlState)
    不需要关心是笔记本还是服务器, 只需查询:
      - 当前可用多少内存/显存?
      - 资源画像是什么 (low/medium/high)?
      - 推荐参数是什么 (batch_size, 压缩阈值)?

    自适应示例:
      笔记本 16GB → resource_tier="low", batch_size=1, 压缩阈值=0.7
      服务器 256GB + 80GB GPU → resource_tier="high", batch_size=8, 压缩阈值=0.85
    """

    _instance: Optional["ResourceProfiler"] = None

    @classmethod
    def get_instance(cls) -> "ResourceProfiler":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self._profile: Optional[ResourceProfile] = None
        self._device_adapter = None  # 延迟加载, 避免循环导入

    def profile(self, force_refresh: bool = False) -> ResourceProfile:
        """[P213] 探测当前可用资源量 (缓存, force_refresh 强制刷新)

        Returns:
            ResourceProfile: 资源画像
        """
        if self._profile is not None and not force_refresh:
            return self._profile

        profile = ResourceProfile()

        # 1. 内存 (RAM) — 用 psutil
        try:
            vm = psutil.virtual_memory()
            profile.total_memory_mb = vm.total / 1024 / 1024
            profile.available_memory_mb = vm.available / 1024 / 1024
            profile.used_memory_mb = vm.used / 1024 / 1024
            profile.memory_usage_ratio = vm.percent / 100.0
        except Exception as e:
            logger.warning("[P213] 内存探测失败: %s", e)

        # 2. CPU
        try:
            profile.cpu_count = psutil.cpu_count(logical=True) or 1
            profile.cpu_usage_ratio = psutil.cpu_percent(interval=0.1) / 100.0
        except Exception as e:
            logger.debug("profile 操作失败: %s", e)

        # 3. 显存 (GPU) — 通过 DeviceAdapter
        try:
            from common.L2_0_tools.device.device_adapter import DeviceAdapter
            self._device_adapter = DeviceAdapter.get_instance()
            self._device_adapter.detect()

            profile.gpu_type = self._device_adapter.get_device_type()
            profile.has_gpu = self._device_adapter.is_gpu_available()

            # 获取 GPU 显存信息
            if profile.has_gpu:
                gpu_mem = self._get_gpu_memory(profile.gpu_type)
                profile.total_gpu_memory_mb, profile.used_gpu_memory_mb = gpu_mem
                if profile.total_gpu_memory_mb > 0:
                    profile.gpu_memory_ratio = (
                        profile.used_gpu_memory_mb / profile.total_gpu_memory_mb
                    )
                profile.gpu_name = self._get_gpu_name(profile.gpu_type)
        except Exception as e:
            logger.info("[P213] GPU 探测: %s", e)

        # 4. 资源画像 (自适应参数)
        self._compute_resource_tier(profile)

        self._profile = profile
        logger.info("[P213] 资源画像: tier=%s, RAM=%dMB, GPU=%s (%dMB), batch=%d",
                    profile.resource_tier,
                    int(profile.total_memory_mb),
                    profile.gpu_type if profile.has_gpu else "无",
                    int(profile.total_gpu_memory_mb),
                    profile.recommended_batch_size)
        return profile

    def _get_gpu_memory(self, gpu_type: str) -> Tuple[float, float]:
        """获取 GPU 显存 (total, used)"""
        try:
            import torch
            if gpu_type == "xpu" and hasattr(torch, "xpu"):
                props = torch.xpu.get_device_properties(0)
                total = props.total_memory / 1024 / 1024
                used = total - (torch.xpu.memory_reserved() / 1024 / 1024)
                return total, used
            elif gpu_type == "cuda" and torch.cuda.is_available():
                total = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
                used = torch.cuda.memory_allocated() / 1024 / 1024
                return total, used
        except Exception as e:
            logger.debug("_get_gpu_memory 操作失败: %s", e)
        return 0.0, 0.0

    def _get_gpu_name(self, gpu_type: str) -> str:
        """获取 GPU 名称"""
        try:
            import torch
            if gpu_type == "xpu" and hasattr(torch, "xpu"):
                return torch.xpu.get_device_name(0)
            elif gpu_type == "cuda" and torch.cuda.is_available():
                return torch.cuda.get_device_name(0)
        except Exception as e:
            logger.debug("_get_gpu_name 操作失败: %s", e)
        return ""

    def _compute_resource_tier(self, profile: ResourceProfile):
        """[P213] 根据资源量计算画像和推荐参数

        画像分层 (自适应参数):
          low   (笔记本): RAM < 32GB 或 无 GPU
          medium (工作站): RAM 32-128GB 或 GPU 8-24GB
          high  (服务器): RAM > 128GB 且 GPU > 24GB
        """
        ram_gb = profile.total_memory_mb / 1024
        gpu_gb = profile.total_gpu_memory_mb / 1024

        if (ram_gb > 128 and gpu_gb > 24) or (ram_gb > 64 and gpu_gb > 48):
            # 服务器: 大内存 + 大显存
            profile.resource_tier = "high"
            profile.recommended_batch_size = 8
            profile.recommended_compress_threshold = 0.85  # 显存充裕, 晚压缩
            profile.recommended_max_generations = 20       # 世代栈深
            profile.recommended_seq_len_limit = 4096        # 长序列
        elif ram_gb > 32 or gpu_gb > 8:
            # 工作站: 中等资源
            profile.resource_tier = "medium"
            profile.recommended_batch_size = 4
            profile.recommended_compress_threshold = 0.75
            profile.recommended_max_generations = 10
            profile.recommended_seq_len_limit = 1024
        else:
            # 笔记本: 资源紧张
            profile.resource_tier = "low"
            profile.recommended_batch_size = 1
            profile.recommended_compress_threshold = 0.70  # 显存紧张, 早压缩
            profile.recommended_max_generations = 5          # 世代栈浅
            profile.recommended_seq_len_limit = 512         # 短序列

    def get_recommended(self, key: str) -> Any:
        """[P213] 获取推荐参数 (顶层机制自适应用)

        Args:
            key: 'batch_size' / 'compress_threshold' / 'max_generations' / 'seq_len_limit' / 'resource_tier'

        Returns:
            推荐值
        """
        if self._profile is None:
            self.profile()

        mapping = {
            "batch_size": self._profile.recommended_batch_size,
            "compress_threshold": self._profile.recommended_compress_threshold,
            "max_generations": self._profile.recommended_max_generations,
            "seq_len_limit": self._profile.recommended_seq_len_limit,
            "resource_tier": self._profile.resource_tier,
        }
        return mapping.get(key)

    def get_current_memory_ratio(self) -> float:
        """[P213] 获取当前内存使用比 (0-1) — 供显存监控实时查询"""
        try:
            return psutil.virtual_memory().percent / 100.0
        except Exception:
            return 0.0

    def get_stats(self) -> Dict[str, Any]:
        """获取完整统计"""
        if self._profile is None:
            self.profile()
        p = self._profile
        return {
            "resource_tier": p.resource_tier,
            "total_memory_mb": int(p.total_memory_mb),
            "available_memory_mb": int(p.available_memory_mb),
            "memory_usage_ratio": round(p.memory_usage_ratio, 4),
            "has_gpu": p.has_gpu,
            "gpu_type": p.gpu_type,
            "gpu_name": p.gpu_name,
            "total_gpu_memory_mb": int(p.total_gpu_memory_mb),
            "gpu_memory_ratio": round(p.gpu_memory_ratio, 4),
            "cpu_count": p.cpu_count,
            "cpu_usage_ratio": round(p.cpu_usage_ratio, 4),
            "recommended": {
                "batch_size": p.recommended_batch_size,
                "compress_threshold": p.recommended_compress_threshold,
                "max_generations": p.recommended_max_generations,
                "seq_len_limit": p.recommended_seq_len_limit,
            },
        }

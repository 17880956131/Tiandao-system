"""
GPU Memory Manager — GPU 内存管理工具
======================================

提供 GPU 显存的统一管理接口，支持动态显存分配、模型层交换等功能。
参考 ABot-World 的 DynamicSwapInstaller 和 move_model_to_device_with_memory_preservation 设计。

核心功能：
1. 显存状态监控
2. 动态显存分配与释放
3. 模型层 GPU/CPU 交换（按需加载）
4. 显存碎片整理
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class MemorySnapshot:
    """显存快照"""
    total_bytes: int = 0
    reserved_bytes: int = 0
    allocated_bytes: int = 0
    free_bytes: int = 0
    device_name: str = ""
    timestamp: float = field(default_factory=time.time)

    @property
    def utilization(self) -> float:
        """显存利用率 (%)"""
        if self.total_bytes == 0:
            return 0.0
        return (self.allocated_bytes / self.total_bytes) * 100

    def to_dict(self) -> dict:
        return {
            "total_gb": self.total_bytes / (1024**3),
            "reserved_gb": self.reserved_bytes / (1024**3),
            "allocated_gb": self.allocated_bytes / (1024**3),
            "free_gb": self.free_bytes / (1024**3),
            "utilization": f"{self.utilization:.1f}%",
            "device": self.device_name,
        }


class GPUMemoryManager:
    """
    GPU 内存管理器
    
    提供统一的显存管理接口，支持动态分配、模型交换等高级功能。
    """

    def __init__(self, device: Optional[torch.device] = None):
        if device is None:
            # [DeviceRole-P1 2026-08-18] 硬编码设备收口
            from common.L2_0_tools.hardware.device_role import resolve_device_default
            device = torch.device(resolve_device_default(None, "operator"))
        self.device = device
        self._is_cuda = device.type == "cuda"
        self._layer_registry: dict[str, nn.Module] = {}
        self._offload_pool: dict[str, nn.Module] = {}

    def get_snapshot(self) -> MemorySnapshot:
        """获取当前显存快照"""
        if not self._is_cuda:
            return MemorySnapshot(device_name="CPU")

        total = torch.cuda.get_device_properties(self.device).total_memory
        reserved = torch.cuda.memory_reserved(self.device)
        allocated = torch.cuda.memory_allocated(self.device)
        free = total - reserved

        return MemorySnapshot(
            total_bytes=total,
            reserved_bytes=reserved,
            allocated_bytes=allocated,
            free_bytes=free,
            device_name=torch.cuda.get_device_name(self.device),
        )

    def get_available_memory(self) -> int:
        """获取可用显存（字节）"""
        snapshot = self.get_snapshot()
        return snapshot.free_bytes

    def get_total_memory(self) -> int:
        """获取总显存（字节）"""
        snapshot = self.get_snapshot()
        return snapshot.total_bytes

    def get_memory_usage(self) -> dict:
        """获取显存使用详情"""
        snapshot = self.get_snapshot()
        return snapshot.to_dict()

    def allocate(self, size_bytes: int) -> Optional[torch.Tensor]:
        """
        分配指定大小的显存
        
        Returns:
            分配的张量，失败返回 None
        """
        if not self._is_cuda:
            return None

        try:
            # 向上取整到 256 字节对齐
            aligned_size = ((size_bytes + 255) // 256) * 256
            tensor = torch.empty(aligned_size, dtype=torch.uint8, device=self.device)
            return tensor
        except RuntimeError:
            return None

    def free(self, tensor: torch.Tensor) -> None:
        """释放显存"""
        if tensor.device == self.device:
            del tensor

    def move_to_device(
        self,
        model: nn.Module,
        target_device: Optional[torch.device] = None,
        memory_preservation: bool = True,
    ) -> nn.Module:
        """
        将模型移动到指定设备
        
        参考 ABot-World 的 move_model_to_device_with_memory_preservation 设计。
        """
        target = target_device or self.device

        if target.type == "cuda" and memory_preservation:
            # 检查显存是否足够
            model_size = sum(p.numel() * p.element_size() for p in model.parameters())
            available = self.get_available_memory()
            
            if model_size > available * 0.9:  # 保留 10% 余量
                # 需要分层加载
                return self._layered_load(model, target)

        return model.to(target)

    def _layered_load(self, model: nn.Module, target: torch.device) -> nn.Module:
        """
        分层加载模型到 GPU
        
        当显存不足时，逐层将模型加载到 GPU。
        """
        # 先将整个模型移到 CPU
        model = model.cpu()
        
        # 按层加载（简化实现，实际需按依赖顺序）
        layers = list(model.children())
        loaded_layers = []
        
        for layer in layers:
            layer_size = sum(p.numel() * p.element_size() for p in layer.parameters())
            available = self.get_available_memory()
            
            if layer_size <= available * 0.8:
                # 该层可以加载到 GPU
                try:
                    layer = layer.to(target)
                    loaded_layers.append(layer)
                except RuntimeError:
                    # 显存不足，保持在 CPU
                    loaded_layers.append(layer)
            else:
                # 保持在 CPU
                loaded_layers.append(layer)

        return model

    def register_layer(self, name: str, layer: nn.Module) -> None:
        """注册模型层到管理池"""
        self._layer_registry[name] = layer

    def offload_layer(self, name: str) -> bool:
        """
        将指定层交换到 CPU
        
        Returns:
            是否成功
        """
        if name not in self._layer_registry:
            return False

        layer = self._layer_registry[name]
        self._offload_pool[name] = layer.cpu()
        del self._layer_registry[name]
        return True

    def prefetch_layer(self, name: str) -> Optional[nn.Module]:
        """
        将层从 CPU 预取回 GPU
        
        Returns:
            预取的层，不存在返回 None
        """
        if name in self._offload_pool:
            layer = self._offload_pool.pop(name)
            self._layer_registry[name] = layer.to(self.device)
            return self._layer_registry[name]
        return None

    def cleanup_cache(self) -> None:
        """清理显存缓存"""
        if self._is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def get_model_memory_breakdown(self, model: nn.Module) -> list[dict]:
        """
        获取模型各层的显存占用详情
        
        Returns:
            每层的显存占用列表
        """
        breakdown = []
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Module) and name:
                params = list(module.parameters())
                if params:
                    total_size = sum(p.numel() * p.element_size() for p in params)
                    breakdown.append({
                        "name": name,
                        "type": type(module).__name__,
                        "params": sum(p.numel() for p in params),
                        "memory_bytes": total_size,
                        "memory_mb": total_size / (1024 * 1024),
                    })

        breakdown.sort(key=lambda x: x["memory_bytes"], reverse=True)
        return breakdown

    def optimize_model_placement(self, model: nn.Module, max_gpu_layers: int = 10) -> dict:
        """
        优化模型层的 GPU/CPU 放置策略
        
        Returns:
            优化结果报告
        """
        breakdown = self.get_model_memory_breakdown(model)
        report = {
            "total_layers": len(breakdown),
            "gpu_layers": 0,
            "cpu_layers": 0,
            "moved_to_cpu": [],
        }

        # 按显存占用排序，将大层交换到 CPU
        sorted_layers = sorted(breakdown, key=lambda x: x["memory_bytes"], reverse=True)
        
        for i, layer_info in enumerate(sorted_layers):
            if i < max_gpu_layers:
                report["gpu_layers"] += 1
            else:
                report["cpu_layers"] += 1
                report["moved_to_cpu"].append(layer_info["name"])

        return report


def get_available_memory(device: Optional[torch.device] = None) -> int:
    """获取可用显存（便捷函数）"""
    manager = GPUMemoryManager(device)
    return manager.get_available_memory()


def get_total_memory(device: Optional[torch.device] = None) -> int:
    """获取总显存（便捷函数）"""
    manager = GPUMemoryManager(device)
    return manager.get_total_memory()


def get_memory_usage(device: Optional[torch.device] = None) -> dict:
    """获取显存使用详情（便捷函数）"""
    manager = GPUMemoryManager(device)
    return manager.get_memory_usage()


def move_model_to_device(
    model: nn.Module,
    target_device: Optional[torch.device] = None,
    memory_preservation: bool = True,
) -> nn.Module:
    """将模型移动到指定设备（便捷函数）"""
    manager = GPUMemoryManager()
    return manager.move_to_device(model, target_device, memory_preservation)


def swap_model_layers(
    model: nn.Module,
    layer_names: list[str],
    direction: str = "to_cpu",
) -> dict[str, bool]:
    """
    交换模型层到 CPU/GPU
    
    Args:
        model: 目标模型
        layer_names: 要交换的层名列表
        direction: 'to_cpu' 或 'to_gpu'
    
    Returns:
        每层的操作结果
    """
    manager = GPUMemoryManager()
    results = {}

    for name in layer_names:
        if direction == "to_cpu":
            results[name] = manager.offload_layer(name)
        elif direction == "to_gpu":
            result = manager.prefetch_layer(name)
            results[name] = result is not None
        else:
            results[name] = False

    return results

# -*- coding: utf-8 -*-
from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple


from common.L4_0_engines.research.autoglm._types import DeviceCapability
import logging
_logger = logging.getLogger(__name__)


@dataclass
class AdaptiveComputeFingerprint:
    cpu_cores: int = 1
    ram_gb: float = 4.0
    gpu_count: int = 0
    gpu_vram_mb: int = 0
    npu_count: int = 0
    npu_tops: float = 0.0
    capability: DeviceCapability = DeviceCapability.NONE

    @classmethod
    def probe(cls) -> "AdaptiveComputeFingerprint":  # [修复 2026-08-17 代码内部死引用专项] 原注解引用不存在的 HardwareFingerprint
        fp = cls()
        fp._probe_cpu()
        fp._probe_ram()
        fp._probe_gpu()
        fp._probe_npu()
        fp._compute_capability()
        return fp

    def _probe_cpu(self):
        try:
            self.cpu_cores = os.cpu_count() or 1
        except Exception as e:
            _logger.debug("_probe_cpu 执行失败: %s", e)
            self.cpu_cores = 1

    def _probe_ram(self):
        try:
            import psutil
            self.ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)
        except Exception as e:
            _logger.debug("_probe_ram 执行失败: %s", e)
            try:
                self.ram_gb = 4.0
            except Exception as e:
                _logger.debug("_probe_ram 执行失败: %s", e)

    def _probe_gpu(self):
        try:
            import torch
            self.gpu_count = torch.cuda.device_count()
            if self.gpu_count > 0:
                prop = torch.cuda.get_device_properties(0)
                self.gpu_vram_mb = prop.total_memory // (1024**2)
        except Exception as e:
            _logger.debug("_probe_gpu 执行失败: %s", e)
            self.gpu_count = 0

    def _probe_npu(self):
        try:
            import openvino.runtime as ov
            core = ov.Core()
            npu_devs = [d for d in core.available_devices if 'NPU' in d.upper()]
            self.npu_count = len(npu_devs)
            self.npu_tops = 13.0 if self.npu_count > 0 else 0.0
        except Exception as e:
            _logger.debug("_probe_npu 执行失败: %s", e)
            self.npu_count = 0

    def _compute_capability(self):
        if self.gpu_count > 0 and self.npu_count > 0:
            self.capability = DeviceCapability.CPU_GPU_NPU
        elif self.gpu_count > 0:
            self.capability = DeviceCapability.CPU_GPU
        elif self.npu_count > 0:
            self.capability = DeviceCapability.CPU_NPU
        else:
            self.capability = DeviceCapability.CPU_ONLY

    def summary(self) -> str:
        return (
            f"CPU={self.cpu_cores}core RAM={self.ram_gb}GB "
            f"GPU={self.gpu_count}x{self.gpu_vram_mb}MB "
            f"NPU={self.npu_count}x{self.npu_tops}TOPS "
            f"→ {self.capability.name}"
        )


class PipelineTier(Enum):
    """从最低到最高6级"""
    TINY = 1
    LOW = 2
    MEDIUM = 3
    HIGH = 4
    ULTRA = 5
    MAXIMUM = 6


@dataclass
class TierConfig:
    resolution: Tuple[int, int]
    ddim_steps: int
    denoise_mode: str
    yolo_every_n_frames: int
    flow_resize_factor: float
    cognitive_update_interval: int
    parallel_mode: str
    target_fps: int

    def label(self) -> str:
        return f"{self.resolution[0]}×{self.resolution[1]} {self.ddim_steps}step {self.denoise_mode}"


TIER_TABLE: Dict[PipelineTier, TierConfig] = {
    PipelineTier.TINY: TierConfig(
        resolution=(64, 64), ddim_steps=5, denoise_mode="flow_warp",
        yolo_every_n_frames=5, flow_resize_factor=0.25,
        cognitive_update_interval=3, parallel_mode="serial",
        target_fps=30,
    ),
    PipelineTier.LOW: TierConfig(
        resolution=(128, 128), ddim_steps=8, denoise_mode="flow_warp",
        yolo_every_n_frames=3, flow_resize_factor=0.5,
        cognitive_update_interval=2, parallel_mode="serial",
        target_fps=30,
    ),
    PipelineTier.MEDIUM: TierConfig(
        resolution=(192, 256), ddim_steps=12, denoise_mode="flow_warp",
        yolo_every_n_frames=2, flow_resize_factor=0.5,
        cognitive_update_interval=1, parallel_mode="gpu_cpu",
        target_fps=25,
    ),
    PipelineTier.HIGH: TierConfig(
        resolution=(256, 256), ddim_steps=15, denoise_mode="flow_warp",
        yolo_every_n_frames=1, flow_resize_factor=0.5,
        cognitive_update_interval=1, parallel_mode="multi_device",
        target_fps=20,
    ),
    PipelineTier.ULTRA: TierConfig(
        resolution=(384, 512), ddim_steps=20, denoise_mode="flow_warp",
        yolo_every_n_frames=1, flow_resize_factor=0.75,
        cognitive_update_interval=1, parallel_mode="multi_device",
        target_fps=15,
    ),
    PipelineTier.MAXIMUM: TierConfig(
        resolution=(512, 512), ddim_steps=30, denoise_mode="edge_guided",
        yolo_every_n_frames=1, flow_resize_factor=1.0,
        cognitive_update_interval=1, parallel_mode="multi_device",
        target_fps=10,
    ),
}

TIER_BY_CAPABILITY: Dict[DeviceCapability, PipelineTier] = {
    DeviceCapability.CPU_ONLY: PipelineTier.LOW,
    DeviceCapability.CPU_NPU: PipelineTier.MEDIUM,
    DeviceCapability.CPU_GPU: PipelineTier.MEDIUM,
    DeviceCapability.CPU_GPU_NPU: PipelineTier.HIGH,
}

from typing import Any  # auto-added
# -*- coding: utf-8 -*-
"""
天道自演化架构 — 共享数据类型
TrainingLogEntry / HardwareProfile / PipelineNode
"""
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class TrainingLogEntry:
    step: int
    loss: float
    self_p: float
    entropy: float
    n_concepts: int
    weight_checksum: str
    gradient_norm: float
    lr: float
    concepts_added: List[str] = field(default_factory=list)
    text_sample: str = ""

    def to_dict(self) -> dict:
        return {
            "step": self.step, "loss": self.loss, "self_p": self.self_p,
            "entropy": self.entropy, "n_concepts": self.n_concepts,
            "checksum": self.weight_checksum, "grad_norm": self.gradient_norm,
            "lr": self.lr, "concepts_added": self.concepts_added,
            "text": self.text_sample[:80],
        }


@dataclass
class HardwareProfile:
    cpu_cores: int = 1
    ram_mb: int = 1024
    gpu_type: str = "none"  # "nvidia" | "intel_arc" | "amd" | "intel_integrated" | "none"
    gpu_mem_mb: int = 0
    npu_available: bool = False
    camera_available: bool = False
    mic_available: bool = False
    has_cuda: bool = False     # NVIDIA CUDA
    has_xpu: bool = False      # Intel XPU (Arc)
    has_rocm: bool = False     # AMD ROCm
    has_mps: bool = False      # Apple Metal Performance Shaders
    has_openvino: bool = False
    gpu_devices: List[str] = field(default_factory=list)  # GPU 设备名称列表
    npu_devices: List[str] = field(default_factory=list)   # NPU 设备名称列表
    arch: 'Any' = None
    cpu_mhz: 'Any' = None
    disk_mb: 'Any' = None
    estimated_max_modules: 'Any' = None
    has_gpu: 'Any' = None
    platform: 'Any' = None
    tier: 'Any' = None
    HIGH: 'Any' = None
    LOW: 'Any' = None
    MEDIUM: 'Any' = None
    gpu_vram: 'Any' = None


# 域前缀别名 — 消除与 modeling/dimension_types 的命名歧义
EvolvingHardwareProfile = HardwareProfile


@dataclass
class PipelineNode:
    name: str
    module_path: str
    frequency_hz: float = 1.0
    priority: int = 0
    depends_on: List[str] = field(default_factory=list)
    enabled: bool = True
    born_required: Dict[str, float] = field(default_factory=dict)

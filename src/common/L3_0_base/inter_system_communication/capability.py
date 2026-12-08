# -*- coding: utf-8 -*-
"""
能力声明（Capability Declaration）

P144: 每个天道系统实例启动时声明自己的能力，包括：
- 模型类型和配置（脑区数、d_model、层数、头数）
- 硬件设备（GPU/CPU/NPU）
- 传感器（摄像头、麦克风、触摸屏）
- 执行器（扬声器、显示器）
- 网络状态（连接类型、带宽）
- 当前负载（CPU/GPU/内存使用率）
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class SystemCapability:
    """系统能力声明"""
    # 实例标识
    instance_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    instance_name: str = "tiandao-instance"
    startup_time: float = field(default_factory=time.time)

    # 模型能力
    model_type: str = "whole_brain"  # whole_brain / llm / hybrid
    brain_regions: int = 22
    d_model: int = 128
    num_layers: int = 1
    num_heads: int = 4
    vocab_size: int = 10000
    max_context_length: int = 4096

    # 硬件设备
    devices: List[str] = field(default_factory=lambda: ["cpu"])  # cpu/gpu/npu
    gpu_memory_mb: int = 0
    cpu_cores: int = 1
    memory_gb: float = 4.0

    # 传感器
    sensors: List[str] = field(default_factory=list)  # camera/microphone/touchscreen/gps
    camera_count: int = 0
    microphone_count: int = 0

    # 执行器
    actuators: List[str] = field(default_factory=list)  # speaker/display/motor
    speaker_count: int = 0

    # 网络
    network_type: str = "unknown"  # wifi/ethernet/cellular/none
    network_bandwidth_mbps: float = 0.0
    ip_address: str = ""

    # 载体类型
    carrier_type: str = "laptop"  # laptop/desktop/server/mobile/embedded

    # 当前负载（动态更新）
    cpu_usage: float = 0.0
    gpu_usage: float = 0.0
    memory_usage: float = 0.0

    # 状态
    status: str = "active"  # active/idle/busy/offline
    last_heartbeat: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)

    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SystemCapability":
        """从字典创建"""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_json(cls, json_str: str) -> "SystemCapability":
        """从JSON字符串创建"""
        return cls.from_dict(json.loads(json_str))

    def update_load(self, cpu_usage: float, gpu_usage: float, memory_usage: float):
        """更新负载信息"""
        self.cpu_usage = cpu_usage
        self.gpu_usage = gpu_usage
        self.memory_usage = memory_usage
        self.last_heartbeat = time.time()

    def get_capability_score(self, task_requirements: Dict[str, Any]) -> float:
        """计算对特定任务的能力匹配度（0-1）

        Args:
            task_requirements: 任务需求，如 {"devices": ["gpu"], "min_d_model": 256, "sensors": ["camera"]}

        Returns:
            匹配度分数，0-1之间
        """
        score = 0.0
        total = 0

        # 设备匹配
        if "devices" in task_requirements:
            total += 1
            required_devices = set(task_requirements["devices"])
            if required_devices.issubset(set(self.devices)):
                score += 1

        # d_model匹配
        if "min_d_model" in task_requirements:
            total += 1
            if self.d_model >= task_requirements["min_d_model"]:
                score += 1

        # 层数匹配
        if "min_layers" in task_requirements:
            total += 1
            if self.num_layers >= task_requirements["min_layers"]:
                score += 1

        # 传感器匹配
        if "sensors" in task_requirements:
            total += 1
            required_sensors = set(task_requirements["sensors"])
            if required_sensors.issubset(set(self.sensors)):
                score += 1

        # 执行器匹配
        if "actuators" in task_requirements:
            total += 1
            required_actuators = set(task_requirements["actuators"])
            if required_actuators.issubset(set(self.actuators)):
                score += 1

        # 负载惩罚（负载越低分数越高）
        if total > 0:
            load_penalty = (self.cpu_usage + self.gpu_usage + self.memory_usage) / 300.0
            score = (score / total) * (1.0 - load_penalty * 0.5)

        return score


class CapabilityDeclaration:
    """能力声明管理器

    负责：
    1. 生成本实例的能力声明
    2. 从OSAL硬件扫描结果构建能力声明
    3. 定期更新负载信息
    4. 序列化/反序列化能力声明
    """

    def __init__(self, instance_name: str = "tiandao-instance"):
        self._capability = SystemCapability(instance_name=instance_name)
        self._osal = None

    def initialize_from_osal(self) -> SystemCapability:
        """从OSAL硬件扫描结果初始化能力声明"""
        try:
            from common.L3_0_base.os_abstraction import get_os_adapter
            self._osal = get_os_adapter()
            hw = self._osal.scan_hardware()
            platform_info = self._osal.get_platform_info()
            adaptive_config = self._osal.generate_adaptive_config(hw)

            cap = self._capability
            cap.carrier_type = platform_info.carrier_type
            cap.cpu_cores = hw.cpu.cores
            cap.memory_gb = hw.memory.total_gb

            # 设备
            cap.devices = ["cpu"]
            if any(g.is_available for g in hw.gpus):
                cap.devices.append("gpu")
                cap.gpu_memory_mb = max(g.memory_mb for g in hw.gpus if g.is_available)
            if hw.npu and hw.npu.is_available:
                cap.devices.append("npu")

            # 传感器
            if hw.sensors.cameras:
                cap.sensors.append("camera")
                cap.camera_count = len(hw.sensors.cameras)
            if hw.sensors.microphones:
                cap.sensors.append("microphone")
                cap.microphone_count = len(hw.sensors.microphones)

            # 执行器
            if hw.sensors.speakers:
                cap.actuators.append("speaker")
                cap.speaker_count = len(hw.sensors.speakers)
            cap.actuators.append("display")  # 默认有显示器

            # 网络
            cap.network_type = hw.network.connection_type
            cap.ip_address = hw.network.ip_address

            # 模型配置（从自适应配置获取）
            cap.d_model = adaptive_config.d_model
            cap.num_layers = adaptive_config.transformer_layers
            cap.num_heads = adaptive_config.transformer_heads
            cap.max_context_length = adaptive_config.max_context_length

            # 初始负载
            cap.cpu_usage = hw.cpu.usage_percent / 100.0
            cap.memory_usage = hw.memory.used_percent / 100.0

            return cap
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning("从OSAL初始化能力声明失败: %s", e)
            return self._capability

    def get_capability(self) -> SystemCapability:
        """获取当前能力声明"""
        return self._capability

    def update_load(self, cpu_usage: float, gpu_usage: float, memory_usage: float):
        """更新负载信息"""
        self._capability.update_load(cpu_usage, gpu_usage, memory_usage)

    def to_json(self) -> str:
        """序列化为JSON"""
        return self._capability.to_json()

    @classmethod
    def from_json(cls, json_str: str) -> "CapabilityDeclaration":
        """从JSON反序列化"""
        cap = SystemCapability.from_json(json_str)
        decl = cls(instance_name=cap.instance_name)
        decl._capability = cap
        return decl

# -*- coding: utf-8 -*-
"""
OS抽象层（OSAL）— 统一操作系统接口，屏蔽平台差异

P143: 天道系统通过此层访问传统操作系统功能，支持Windows/Linux/macOS/Android/嵌入式。

用法：
    from common.L3_0_base.os_abstraction import get_os_adapter
    osal = get_os_adapter()

    # 平台信息
    info = osal.get_platform_info()

    # 硬件扫描
    hw = osal.scan_hardware()

    # 自适应配置
    cfg = osal.generate_adaptive_config(hw)

    # 文件操作
    data = osal.read_file("path/to/file")
    osal.write_file("path/to/file", data)

    # 进程管理
    pid = osal.start_process("python", ["script.py"])
    osal.stop_process(pid)

    # 网络
    response = osal.http_get("https://example.com")

    # 系统交互
    osal.show_notification("标题", "消息")
"""
from .base import (
    OSAbstractionLayer,
    PlatformInfo, CpuInfo, GpuInfo, NpuInfo,
    MemoryInfo, StorageInfo, SensorData, NetworkInfo, PowerInfo,
    HardwareInfo, AdaptiveConfig,
)
from .generic import GenericOSAdapter
from .mobile_adapter import MobileOSAdapter
from .factory import get_os_adapter, get_mobile_os_adapter, reset_os_adapter

__all__ = [
    "OSAbstractionLayer",
    "PlatformInfo", "CpuInfo", "GpuInfo", "NpuInfo",
    "MemoryInfo", "StorageInfo", "SensorData", "NetworkInfo", "PowerInfo",
    "HardwareInfo", "AdaptiveConfig",
    "GenericOSAdapter",
    "MobileOSAdapter",
    "get_os_adapter", "get_mobile_os_adapter", "reset_os_adapter",
]

# -*- coding: utf-8 -*-
"""Self Optimizing 数据类型定义 — re-export 桥接
类型已下沉到 L1_0_definitions.types.self_optimizing.hardware_types。
本文件保留向后兼容，禁止添加新逻辑。
"""
# [修复 2026-08-17 代码内部死引用专项] __all__ 声明 HardwareFingerprint，实际符号为 HardwareFingerprintL1
from common.L1_0_definitions.types.self_optimizing.hardware_types import HardwareFingerprintL1 as HardwareFingerprint

__all__ = ["HardwareFingerprint"]

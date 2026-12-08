# -*- coding: utf-8 -*-
"""hardware 子包（系统侧硬件层）

P321过渡方案：
- 现有硬件功能暂保留在 L4_0_engines/hardware（大量引用，171处）
- 本包通过重导出提供正确路径，新代码请从这里导入
- 后续逐步迁移，最终将系统侧功能全部下沉到本包
"""

# === P319 权重存储层级组件（已下沉到本层） ===
from .four_level_storage_scheduler import FourLevelStorageScheduler
from .incremental_update_manager import IncrementalUpdateManager
from .cognitive_driven_storage import CognitiveDrivenStorageManager

# === 过渡重导出：从 L4_0_engines/hardware 重导出 ===
# 新代码请使用 from common.L3_0_base.hardware import ...
# 旧代码仍可使用 from common.L4_0_engines.hardware import ...
# 后续逐步迁移引用路径

try:
    # 硬件能力检测
    from common.L4_0_engines.hardware.capabilities import HardwareCapabilities

    # 统一传感器池
    from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
        UnifiedSensorPool,
    )
    from common.L4_0_engines.hardware.sensors.sensor.pool._types import SensorType

    # 传感器训练桥接
    from common.L4_0_engines.hardware.sensors.sensor.training_bridge import (
        SensorDataBridge,
    )

    # 预处理管道
    from common.L4_0_engines.hardware.sensors.preprocessing import (
        StandardizedFrame,
        QualityChecker,
        MultiSensorTimeAligner,
        FeatureExtractor,
        PreprocessingPipeline,
    )

    # 计算编排
    from common.L4_0_engines.hardware.compute.orchestrator import (
        MultiComputeOrchestrator,
    )

    # 设备管理
    from common.L4_0_engines.hardware.device.manager import DeviceManager

    # 统一硬件池
    from common.L4_0_engines.hardware.unified.hardware.pool import (
        get_unified_hardware_pool,
    )

    __all__ = [
        # P319存储组件
        "FourLevelStorageScheduler",
        "IncrementalUpdateManager",
        "CognitiveDrivenStorageManager",
        # 硬件能力
        "HardwareCapabilities",
        # 传感器池
        "UnifiedSensorPool",
        "SensorType",
        # 训练桥接
        "SensorDataBridge",
        # 预处理
        "StandardizedFrame",
        "QualityChecker",
        "MultiSensorTimeAligner",
        "FeatureExtractor",
        "PreprocessingPipeline",
        # 计算
        "MultiComputeOrchestrator",
        # 设备
        "DeviceManager",
        # 统一硬件池
        "get_unified_hardware_pool",
    ]

except ImportError as e:
    # 某些模块可能不可用，不影响基本功能
    import logging
    logging.getLogger(__name__).debug("部分硬件模块导入失败（过渡方案）: %s", e)
    __all__ = [
        "FourLevelStorageScheduler",
        "IncrementalUpdateManager",
        "CognitiveDrivenStorageManager",
    ]

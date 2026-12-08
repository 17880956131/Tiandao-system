# -*- coding: utf-8 -*-
"""硬件模块 - 统一动态路径配置

子模块列表:
  - core.py      硬件抽象层
  - camera.py    摄像头接口
  - audio.py     音频接口
  - network.py   网络接口
  - sensor.py    传感器接口
  - device_factory.py    设备工厂 (多平台支持)
  - action_executor.py   动作执行器
  - snn_action_generator.py  SNN动作生成器（新增）
  - backend/     硬件后端（多种实现）

注: registry.py（HardwareRegistry）经四重审计确认零引用，已收纳至
    「过期硬编码接线文件统一收纳」，HAL 由 core.py 直接提供。
"""

import os as _os
import logging as _logging

_logger = _logging.getLogger(__name__)
_MODULE_DIR = _os.path.dirname(_os.path.abspath(__file__))
_PACKAGE_NAME = 'common.L0_0_adapters.hardware'

_SUB_MODULES = {
    'core': ('core', ['HardwareAbstractionLayer']),
    'camera': ('camera', ['CameraInterface']),
    'audio': ('audio', ['AudioInterface']),
    'network': ('network', ['NetworkInterface']),
    'sensor': ('sensor', ['SensorManager']),
    'device_factory': ('device_factory', ['DeviceFactory', 'DeviceType', 'BaseDeviceBackend']),
    'action_executor': ('action_executor', ['ActionRegistry', 'ExecutionResult']),
    'snn_action_generator': ('snn_action_generator', ['SNNActionGenerator', 'HybridVLASystem']),
    'backend': ('backend', ['SimulatedBackend', 'ADBBackend', 'HDCBackend', 'PhysicalBackend', 'IOSBackend']),
}


def _import_submodule(alias):
    if alias not in _SUB_MODULES:
        raise ImportError(f"未知子模块: {alias}")
    filename, symbols = _SUB_MODULES[alias]
    mod = __import__(f"{_PACKAGE_NAME}.{filename}", fromlist=symbols)
    return mod, symbols


def get_submodule(alias):
    mod, _ = _import_submodule(alias)
    return mod


def list_submodules():
    return {a: {'file': f"{f}.py", 'exports': s,
                'full_path': _os.path.join(_MODULE_DIR, f"{f}.py")}
            for a, (f, s) in _SUB_MODULES.items()}


def get_module_info():
    return {'package': _PACKAGE_NAME, 'directory': _MODULE_DIR,
            'submodules': list(_SUB_MODULES.keys()),
            'total_submodules': len(_SUB_MODULES)}


try:
    _mod, _ = _import_submodule('core')
    HardwareAbstractionLayer = _mod.HardwareAbstractionLayer
except (ImportError, AttributeError): HardwareAbstractionLayer = None

try:
    _mod, _ = _import_submodule('camera')
    CameraInterface = _mod.CameraInterface
except (ImportError, AttributeError): CameraInterface = None

try:
    _mod, _ = _import_submodule('audio')
    AudioInterface = _mod.AudioInterface
except (ImportError, AttributeError): AudioInterface = None

try:
    _mod, _ = _import_submodule('network')
    NetworkInterface = _mod.NetworkInterface
except (ImportError, AttributeError): NetworkInterface = None

try:
    _mod, _ = _import_submodule('sensor')
    SensorManager = _mod.SensorManager
except (ImportError, AttributeError): SensorManager = None

try:
    from .device_factory import (
        DeviceFactory, DeviceType, DeviceConnectionType,
        DeviceInfo, ActionResult, BaseDeviceBackend,
        get_device_factory, set_device_type
    )
except ImportError as e:
    _logger.warning(f"Failed to import device_factory: {e}")
    DeviceFactory = None
    DeviceType = None
    DeviceConnectionType = None
    DeviceInfo = None
    ActionResult = None
    BaseDeviceBackend = None
    get_device_factory = None
    set_device_type = None

try:
    from .action_executor import ActionRegistry, ExecutionResult, get_action_registry
except ImportError as e:
    _logger.warning(f"Failed to import action_executor: {e}")
    ActionRegistry = None
    ExecutionResult = None
    get_action_registry = None

try:
    from .backend import (
        SimulatedBackend, ADBBackend, HDCBackend, PhysicalBackend, IOSBackend,
    )
except ImportError as e:
    _logger.warning(f"Failed to import backend: {e}")
    SimulatedBackend = None
    ADBBackend = None
    HDCBackend = None
    PhysicalBackend = None
    IOSBackend = None


__all__ = [
    'HardwareAbstractionLayer', 'CameraInterface', 'AudioInterface',
    'NetworkInterface', 'SensorManager',
    'get_submodule', 'list_submodules', 'get_module_info',
    'DeviceFactory', 'DeviceType', 'DeviceConnectionType',
    'DeviceInfo', 'ActionResult', 'BaseDeviceBackend',
    'get_device_factory', 'set_device_type',
    'ActionRegistry', 'ExecutionResult', 'get_action_registry',
    'SimulatedBackend', 'ADBBackend', 'HDCBackend', 'PhysicalBackend', 'IOSBackend',
]

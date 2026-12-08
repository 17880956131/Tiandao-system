# -*- coding: utf-8 -*-
"""
设备工厂 - Device Factory Pattern

来自 Open-AutoGLM 架构设计灵感
支持多平台设备抽象层 (Android/HarmonyOS/iOS/物理硬件)
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class DeviceType(Enum):
    """设备类型枚举"""
    ADB = "adb"
    HDC = "hdc"
    IOS = "ios"
    PHYSICAL = "physical"
    SIMULATED = "simulated"
    CPU = 'CPU'
    GPU_CUDA = 'GPU_CUDA'
    GPU_METAL = 'GPU_METAL'
    NPU = 'NPU'
    UNKNOWN = 'UNKNOWN'


class DeviceConnectionType(Enum):
    """连接类型"""
    USB = "usb"
    WIFI = "wifi"
    BLUETOOTH = "bluetooth"
    LOCAL = "local"


@dataclass
class DeviceInfo:
    """设备信息"""
    device_id: str
    device_type: DeviceType
    connection_type: DeviceConnectionType
    name: str
    platform: str
    screen_width: Optional[int] = None
    screen_height: Optional[int] = None
    capabilities: List[str] = None
    compute_capability: 'Any' = None
    memory_available_bytes: 'Any' = None
    memory_total_bytes: 'Any' = None
    
    def __post_init__(self):
        if self.capabilities is None:
            self.capabilities = []


@dataclass
class ActionResult:
    """动作执行结果（统一结果类，合并原 ExecutionResult）"""
    success: bool
    message: Optional[str] = None
    data: Optional[Dict[str, Any]] = None
    screenshot: Optional[Any] = None
    duration_ms: float = 0.0
    action: 'Any' = None
    should_finish: 'Any' = None


class BaseDeviceBackend:
    """设备后端基类"""
    
    def __init__(self, device_id: Optional[str] = None):
        self.device_id = device_id
        
    def connect(self) -> bool:
        """连接设备"""
        raise NotImplementedError
    
    def disconnect(self) -> bool:
        """断开连接"""
        raise NotImplementedError
    
    def is_connected(self) -> bool:
        """检查连接状态"""
        raise NotImplementedError
    
    def get_screenshot(self, timeout: int = 10):
        """获取截图"""
        raise NotImplementedError
    
    def get_current_app(self) -> str:
        """获取当前应用"""
        raise NotImplementedError
    
    def tap(self, x: int, y: int):
        """点击"""
        raise NotImplementedError
    
    def swipe(self, start_x: int, start_y: int, end_x: int, end_y: int, duration_ms: int = 300):
        """滑动"""
        raise NotImplementedError
    
    def type_text(self, text: str):
        """输入文本"""
        raise NotImplementedError
    
    def back(self):
        """返回"""
        raise NotImplementedError
    
    def home(self):
        """主页"""
        raise NotImplementedError
    
    def launch_app(self, app_name: str) -> bool:
        """启动应用"""
        raise NotImplementedError
    
    def get_device_info(self) -> DeviceInfo:
        """获取设备信息"""
        raise NotImplementedError


class DeviceFactory:
    """
    设备工厂 - 统一设备抽象层
    
    支持多种设备后端：
    - ADB (Android)
    - HDC (HarmonyOS)
    - XCUITest (iOS)
    - Physical (物理硬件)
    - Simulated (模拟设备)
    """
    
    _instance = None
    _backends: Dict[DeviceType, type] = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._current_backend: Optional[BaseDeviceBackend] = None
        self._device_type = DeviceType.PHYSICAL
        self._register_default_backends()
    
    def _register_default_backends(self):
        """注册默认后端（可选设备后端，缺失时优雅降级）"""
        # [修复 2026-08-17 代码内部死引用专项] adb/hdc/ios/physical 后端
        # 未实现 → try/except 包裹，缺失时跳过不崩溃（L8 降级）
        #
        # [M2 2026-09-12 行动落地硬件] 死引用修复（D5）：真实模块位于同级
        # hardware/backend/variants/（backend/__init__ 已再导出），原
        # .adb_backend/.hdc_backend/.ios_backend/.physical_backend 路径不存在
        # → 四个 backend 恒为 None → _backends 恒空（DeviceFactory 从未可用）。
        # 改为从 .backend 导入；仍以 try/except 包裹，后端包不可用 → 整体跳过
        # （L8：优雅降级，不 crash）。
        try:
            from .backend import (
                ADBBackend, HDCBackend, IOSBackend, PhysicalBackend)
        except Exception:  # noqa: BLE001 — L8
            ADBBackend = HDCBackend = IOSBackend = PhysicalBackend = None

        if ADBBackend is not None:
            self._backends[DeviceType.ADB] = ADBBackend
        if HDCBackend is not None:
            self._backends[DeviceType.HDC] = HDCBackend
        if IOSBackend is not None:
            self._backends[DeviceType.IOS] = IOSBackend
        if PhysicalBackend is not None:
            self._backends[DeviceType.PHYSICAL] = PhysicalBackend
    
    def register_backend(self, device_type: DeviceType, backend_class: type):
        """注册设备后端"""
        if not issubclass(backend_class, BaseDeviceBackend):
            raise TypeError(f"Backend must inherit from BaseDeviceBackend, got {backend_class}")
        self._backends[device_type] = backend_class
        logger.info(f"Registered backend for {device_type.value}: {backend_class.__name__}")
    
    def set_device_type(self, device_type: DeviceType, device_id: Optional[str] = None):
        """设置设备类型"""
        if device_type not in self._backends:
            raise ValueError(f"No backend registered for device type: {device_type.value}")
        
        self._device_type = device_type
        backend_class = self._backends[device_type]
        self._current_backend = backend_class(device_id)
        logger.info(f"Device type set to {device_type.value}, device_id: {device_id}")
    
    @property
    def backend(self) -> BaseDeviceBackend:
        """获取当前后端"""
        if self._current_backend is None:
            self.set_device_type(DeviceType.PHYSICAL)
        return self._current_backend
    
    @property
    def device_type(self) -> DeviceType:
        """获取当前设备类型"""
        return self._device_type
    
    def list_devices(self) -> List[DeviceInfo]:
        """列出所有可用设备"""
        devices = []
        for device_type, backend_class in self._backends.items():
            try:
                backend = backend_class()
                if hasattr(backend, 'list_devices'):
                    devices.extend(backend.list_devices())
            except Exception as e:
                logger.warning(f"Failed to list devices for {device_type.value}: {e}")
        return devices
    
    def get_screenshot(self, timeout: int = 10):
        """获取截图"""
        return self.backend.get_screenshot(timeout)
    
    def get_current_app(self) -> str:
        """获取当前应用"""
        return self.backend.get_current_app()
    
    def tap(self, x: int, y: int):
        """点击"""
        return self.backend.tap(x, y)
    
    def swipe(self, start_x: int, start_y: int, end_x: int, end_y: int, duration_ms: int = 300):
        """滑动"""
        return self.backend.swipe(start_x, start_y, end_x, end_y, duration_ms)
    
    def type_text(self, text: str):
        """输入文本"""
        return self.backend.type_text(text)
    
    def back(self):
        """返回"""
        return self.backend.back()
    
    def home(self):
        """主页"""
        return self.backend.home()
    
    def launch_app(self, app_name: str) -> bool:
        """启动应用"""
        return self.backend.launch_app(app_name)
    
    def get_device_info(self) -> DeviceInfo:
        """获取设备信息"""
        return self.backend.get_device_info()
    
    def execute_action(self, action: Dict[str, Any]) -> ActionResult:
        """执行动作"""
        action_type = action.get("action")
        handlers = {
            "tap": lambda: self.tap(action["x"], action["y"]),
            "swipe": lambda: self.swipe(**action),
            "type": lambda: self.type_text(action["text"]),
            "back": lambda: self.back(),
            "home": lambda: self.home(),
            "launch": lambda: self.launch_app(action.get("app", "")),
        }
        
        handler = handlers.get(action_type)
        if handler is None:
            return ActionResult(False, f"Unknown action: {action_type}")
        
        try:
            handler()
            return ActionResult(True, f"Action {action_type} executed successfully")
        except Exception as e:
            return ActionResult(False, f"Action failed: {str(e)}")


def get_device_factory() -> DeviceFactory:
    """获取全局设备工厂实例"""
    return DeviceFactory()


def set_device_type(device_type: DeviceType, device_id: Optional[str] = None):
    """设置全局设备类型"""
    factory = get_device_factory()
    factory.set_device_type(device_type, device_id)


__all__ = [
    "DeviceType",
    "DeviceConnectionType", 
    "DeviceInfo",
    "ActionResult",
    "BaseDeviceBackend",
    "DeviceFactory",
    "get_device_factory",
    "set_device_type",
]

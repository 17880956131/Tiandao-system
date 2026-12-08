# -*- coding: utf-8 -*-
"""
物理硬件设备后端

支持物理硬件设备的直接控制（执行器/传感器分发）。
动作方法通过可注入的 action_handler 执行；无 handler 时仅记录到 _action_log，
便于 mock 验证跑通全流程。
"""

from typing import Optional, List, TYPE_CHECKING

try:
    from ...device_factory import BaseDeviceBackend, DeviceInfo, DeviceType, DeviceConnectionType
except ImportError:
    BaseDeviceBackend = object
    DeviceInfo = None
    DeviceType = None
    DeviceConnectionType = None

if TYPE_CHECKING:
    from ...device_factory import BaseDeviceBackend, DeviceInfo, DeviceType, DeviceConnectionType


class PhysicalBackend(BaseDeviceBackend):
    """物理硬件设备后端"""

    def __init__(self, device_id: Optional[str] = None, action_handler=None):
        super().__init__(device_id)
        self._sensors = {}
        self._actuators = {}
        # 物理执行器回调：外部注入的 handler(action_name, **params) -> bool；
        # 无 handler 时动作仅记录到 _action_log（便于 mock 验证）。
        self._action_handler = action_handler
        self._action_log: List[tuple] = []

    def _exec(self, action: str, **params):
        """分发物理动作：记录日志 + 调用注入的执行器。"""
        self._action_log.append((action, params))
        if self._action_handler is not None:
            return bool(self._action_handler(action, **params))
        return True

    def connect(self) -> bool:
        """连接设备"""
        return True

    def disconnect(self) -> bool:
        """断开连接"""
        return True

    def is_connected(self) -> bool:
        """检查连接状态"""
        return True

    def get_screenshot(self, timeout: int = 10):
        """获取截图"""
        return None

    def get_current_app(self) -> str:
        """获取当前应用"""
        return "physical_hardware"

    def tap(self, x: int, y: int):
        """点击 (物理执行器)"""
        return self._exec("tap", x=x, y=y)

    def swipe(self, start_x: int, start_y: int, end_x: int, end_y: int, duration_ms: int = 300):
        """滑动 (物理执行器)"""
        return self._exec("swipe", start_x=start_x, start_y=start_y,
                          end_x=end_x, end_y=end_y, duration_ms=duration_ms)

    def type_text(self, text: str):
        """输入文本 (物理键盘)"""
        return self._exec("type_text", text=text)

    def back(self):
        """返回"""
        return self._exec("back")

    def home(self):
        """主页"""
        return self._exec("home")

    def launch_app(self, app_name: str) -> bool:
        """启动应用"""
        return True

    def get_device_info(self) -> DeviceInfo:
        """获取设备信息"""
        return DeviceInfo(
            device_id=self.device_id or "physical_001",
            device_type=DeviceType.PHYSICAL,
            connection_type=DeviceConnectionType.LOCAL,
            name="Physical Hardware",
            platform="physical",
            capabilities=["sensors", "actuators", "motor_control", "sensor_fusion"],
        )

    def list_devices(self) -> List[DeviceInfo]:
        """列出设备"""
        return [self.get_device_info()]

    def read_sensor(self, sensor_name: str):
        """读取传感器"""
        return self._sensors.get(sensor_name, 0.0)

    def write_actuator(self, actuator_name: str, value: float):
        """写入执行器"""
        self._actuators[actuator_name] = value

    def register_sensor(self, sensor_name: str, initial_value: float = 0.0):
        """注册传感器"""
        self._sensors[sensor_name] = initial_value

    def register_actuator(self, actuator_name: str):
        """注册执行器"""
        self._actuators[actuator_name] = 0.0

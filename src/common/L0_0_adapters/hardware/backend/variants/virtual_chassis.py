# -*- coding: utf-8 -*-
"""
虚拟差速底盘后端（VirtualChassisBackend）— 控制层仿真出口

定位：行动执行/电机控制工程的**零成本仿真验证载体**（用户拍板"先仿真验证"，
硬件测试后置）。系统决策 → write_actuator("left_wheel"/"right_wheel") →
差速运动学更新位置/朝向 → 感知反馈（位置/摄像头视角）→ 行动-感知闭环。

与 PhysicalBackend（内存模拟）的区别：本后端提供**真实的差速运动学**，
可验证"前进/后退/转弯"的运动学正确性与闭环收敛性；未来真机接入时
同一套 write_actuator 接口改接串口即可（不重造控制层）。

差速运动学（标准 2D 平面模型，确定性）：
  v = (vl + vr) / 2 * max_speed          线速度
  w = (vr - vl) / wheel_base             角速度
  x += v*cos(heading)*dt ; y += v*sin(heading)*dt ; heading += w*dt

硬约束：配置驱动（wheel_base/max_speed/dt 可配置）/ L8 兜底（非法参数不 crash）/
零第三方依赖（纯 math）。
"""
import math
import logging
from typing import Any, Dict, List, Optional

from ...device_factory import (  # noqa: E402 — 兼容相对导入
    BaseDeviceBackend,
    DeviceConnectionType,
    DeviceInfo,
    DeviceType,
)

logger = logging.getLogger(__name__)


def _clip(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    return max(lo, min(hi, v))


def _norm_angle(a: float) -> float:
    """归一化角度到 (-pi, pi]"""
    while a > math.pi:
        a -= 2 * math.pi
    while a <= -math.pi:
        a += 2 * math.pi
    return a


class VirtualDifferentialChassis:
    """虚拟差速底盘 — 2D 平面运动学仿真（确定性，零依赖）"""

    def __init__(self, wheel_base: float = 0.5, max_speed: float = 1.0, dt: float = 0.1):
        # 配置驱动：轮距(m) / 最大线速度(m/s) / 步进时长(s)
        self.wheel_base = max(0.01, float(wheel_base or 0.5))
        self.max_speed = max(0.01, float(max_speed or 1.0))
        self.dt = max(0.001, float(dt or 0.1))
        self.reset()

    def reset(self, x: float = 0.0, y: float = 0.0, heading: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)
        self.heading = _norm_angle(float(heading))
        self._left = 0.0
        self._right = 0.0
        self._steps = 0

    # ── 执行器输入 ──

    def set_wheel_speed(self, left: float, right: float) -> None:
        """设置左右轮速度（归一化 -1~1；正=前进，负=后退）"""
        self._left = _clip(left)
        self._right = _clip(right)

    def step(self, n: int = 1) -> None:
        """推进 n 步差速运动学（确定性）"""
        n = max(0, int(n or 0))
        for _ in range(n):
            v = (self._left + self._right) / 2.0 * self.max_speed
            w = (self._right - self._left) / self.wheel_base
            self.x += v * math.cos(self.heading) * self.dt
            self.y += v * math.sin(self.heading) * self.dt
            self.heading = _norm_angle(self.heading + w * self.dt)
            self._steps += 1

    # ── 感知反馈 ──

    def get_state(self) -> Dict[str, float]:
        """底盘状态（感知读回：位置/朝向/轮速）"""
        return {
            "x": round(self.x, 6),
            "y": round(self.y, 6),
            "heading": round(self.heading, 6),
            "left_wheel": round(self._left, 4),
            "right_wheel": round(self._right, 4),
            "steps": float(self._steps),
        }

    def get_camera_view(self) -> Dict[str, Any]:
        """摄像头视角摘要（感知反馈：摄像头朝向 + 相对原点方位）"""
        dist = math.hypot(self.x, self.y)
        # 摄像头看向 heading 方向，相对原点(0,0)的方位角（相机坐标系）
        bearing = _norm_angle(math.atan2(self.y, self.x) - self.heading)
        # 方位语义（8 方向）
        dirs = ["前", "右前", "右", "右后", "后", "左后", "左", "左前"]
        idx = int(round(bearing / (math.pi / 4))) % 8
        return {
            "distance_to_origin": round(dist, 4),
            "origin_bearing": round(bearing, 4),
            "origin_direction": dirs[idx],
            "heading_deg": round(math.degrees(self.heading), 2),
        }

    def __repr__(self) -> str:  # pragma: no cover — 调试
        return (f"VirtualDifferentialChassis(x={self.x:.2f}, y={self.y:.2f}, "
                f"h={math.degrees(self.heading):.1f}°) "
                f"L={self.wheel_base} vmax={self.max_speed} dt={self.dt}")


class VirtualChassisBackend(BaseDeviceBackend):
    """虚拟底盘后端 — 控制层仿真出口（write_actuator → 差速运动学）"""

    def __init__(self, device_id: str = "virtual_chassis_001",
                 wheel_base: float = 0.5, max_speed: float = 1.0, dt: float = 0.1):
        super().__init__(device_id)
        self.chassis = VirtualDifferentialChassis(wheel_base, max_speed, dt)
        self._actuators: Dict[str, float] = {}  # 非轮速执行器内存兜底

    # ── 生命周期 ──

    def connect(self) -> bool:
        self.chassis.reset()
        return True

    def disconnect(self) -> bool:
        self.chassis.set_wheel_speed(0.0, 0.0)
        return True

    def is_connected(self) -> bool:
        return True

    # ── 执行器（控制层出口） ──

    def write_actuator(self, actuator_name: str, value: float) -> None:
        """驱动执行器：left_wheel/right_wheel → 差速底盘；其他 → 内存兜底（L8）"""
        try:
            if actuator_name == "left_wheel":
                self.chassis.set_wheel_speed(value, self.chassis._right)
            elif actuator_name == "right_wheel":
                self.chassis.set_wheel_speed(self.chassis._left, value)
            else:
                self._actuators[actuator_name] = _clip(value)
        except Exception as e:  # noqa: BLE001 — L8 非法参数不 crash
            logger.warning("virtual chassis write_actuator(%s) 失败: %s",
                           actuator_name, e)

    def register_actuator(self, actuator_name: str) -> None:
        if actuator_name not in ("left_wheel", "right_wheel"):
            self._actuators[actuator_name] = 0.0

    # ── 传感器（感知读回） ──

    def read_sensor(self, sensor_name: str):
        state = self.chassis.get_state()
        if sensor_name in state:
            return state[sensor_name]
        if sensor_name == "camera_view":
            return self.chassis.get_camera_view()
        return self._actuators.get(sensor_name, 0.0)

    def register_sensor(self, sensor_name: str, initial_value: float = 0.0) -> None:
        pass  # 底盘状态即传感器，无需注册

    # ── 仿真推进 ──

    def step(self, n: int = 1) -> None:
        """推进仿真（行动执行后的环境演化）"""
        self.chassis.step(n)

    def get_chassis_state(self) -> Dict[str, float]:
        return self.chassis.get_state()

    def get_camera_view(self) -> Dict[str, Any]:
        return self.chassis.get_camera_view()

    def get_device_info(self) -> DeviceInfo:
        return DeviceInfo(
            device_id=self.device_id,
            device_type=DeviceType.SIMULATED,
            connection_type=DeviceConnectionType.LOCAL,
            name="Virtual Differential Chassis",
            platform="simulation",
            capabilities=["sensors", "actuators", "motor_control", "simulation"],
        )

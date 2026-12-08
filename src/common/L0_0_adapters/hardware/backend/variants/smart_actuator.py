# -*- coding: utf-8 -*-
"""
智能执行后端（SmartActuatorBackend）— 组件编排（智能驱动本质落地）

定位：控制层执行出口的"组件选择器"——不是写驱动，而是**编排现成组件**：
  探测真实串口（pyserial 联网组件）→ 可用 → 走串口路径（薄适配：命令模板发送）；
  不可用/无设备 → L8 降级虚拟差速底盘（VirtualChassisBackend，仿真闭环不中断）。

组件编排链（connect 时）：
  pyserial 可用?
    ├─ 否 → mode=virtual（reason=pyserial_missing）
    └─ 是 → 枚举 COM 口
            ├─ 配置 port 非空且可打开 → mode=serial（真实驱动路径）
            └─ 否则 → mode=virtual（reason=no_port / open_failed）

硬约束：配置驱动（actuator_backend.yaml）/ L8 降级（缺组件/打不开不 crash）/
组件复用（pyserial 现成库 + VirtualChassis 现成实现，零重写协议栈）/
默认关零回归。
"""
import logging
import os
from typing import Any, Dict, List, Optional

from ...device_factory import (  # noqa: E402 — 兼容相对导入
    BaseDeviceBackend,
    DeviceConnectionType,
    DeviceInfo,
    DeviceType,
)

logger = logging.getLogger(__name__)

# 组件探测：pyserial（联网组件，未安装时 L8 降级虚拟）
try:  # noqa: WPS229 — 组件探测 L8
    import serial  # type: ignore  # noqa: F401
    import serial.tools.list_ports  # type: ignore

    _SERIAL_AVAILABLE = True
except Exception:  # noqa: BLE001 — 组件缺失 L8
    _SERIAL_AVAILABLE = False

# 默认协议模板（执行器名 → 命令模板；{v}=归一化值）
DEFAULT_CMD_TEMPLATES: Dict[str, str] = {
    "left_wheel": "L{v:.2f}\n",
    "right_wheel": "R{v:.2f}\n",
    "pan": "P{v:.2f}\n",
    "tilt": "T{v:.2f}\n",
}


class SmartActuatorBackend(BaseDeviceBackend):
    """智能执行后端 — 组件编排（pyserial 串口 / 虚拟底盘 双路径 L8 降级）"""

    def __init__(self, device_id: str = "smart_actuator_001",
                 port: str = "", baudrate: int = 115200,
                 cmd_templates: Optional[Dict[str, str]] = None,
                 config_path: Optional[str] = None):
        super().__init__(device_id)
        self.config_path = config_path
        self._port = port
        self._baudrate = int(baudrate or 115200)
        self._templates = dict(DEFAULT_CMD_TEMPLATES)
        if cmd_templates:
            self._templates.update(cmd_templates)
        # 组件：虚拟底盘（兜底）+ 串口句柄（可选）
        from .virtual_chassis import VirtualChassisBackend
        self._virtual = VirtualChassisBackend(
            device_id="virtual_chassis_fallback")
        self._serial_conn: Any = None
        self._mode = "virtual"  # serial | virtual
        self._reason: Optional[str] = None
        self._enabled = False

    # ── 配置驱动 ──

    def load_config(self, cfg: Optional[dict] = None) -> bool:
        """加载 actuator_backend 配置段（L8：缺失/异常 → 默认关零回归）"""
        try:
            if cfg is None and self.config_path:
                import yaml
                with open(self.config_path, "r", encoding="utf-8") as f:
                    cfg = (yaml.safe_load(f) or {}).get("actuator_backend", {})
            cfg = cfg or {}
            self._enabled = bool(cfg.get("enabled", False))
            serial_cfg = cfg.get("serial", {}) or {}
            if serial_cfg.get("port"):
                self._port = str(serial_cfg["port"])
            self._baudrate = int(serial_cfg.get("baudrate", self._baudrate) or self._baudrate)
            tmpl = serial_cfg.get("cmd_templates") or {}
            if isinstance(tmpl, dict):
                self._templates.update({str(k): str(v) for k, v in tmpl.items()})
            self._fallback = str(cfg.get("fallback", "virtual") or "virtual")
            return True
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("smart actuator 配置加载失败(默认关): %s", e)
            self._enabled = False
            return False

    # ── 组件编排：探测 ──

    @staticmethod
    def detect_serial_ports() -> List[str]:
        """枚举串口（pyserial 组件，L8：组件缺失返回空）"""
        if not _SERIAL_AVAILABLE:
            return []
        try:
            return [p.device for p in serial.tools.list_ports.comports()]
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("串口枚举失败: %s", e)
            return []

    # ── 生命周期 ──

    def connect(self) -> bool:
        """组件选择：pyserial 可用 + 配置端口可开 → serial；否则 → virtual（L8）"""
        if not self._enabled:
            self._mode = "virtual"
            self._reason = "disabled"
            return True
        try:
            if not _SERIAL_AVAILABLE:
                self._mode = "virtual"
                self._reason = "pyserial_missing"
                logger.warning("[智能执行] 组件 pyserial 缺失 → 降级虚拟底盘")
                return True
            ports = self.detect_serial_ports()
            if not self._port:
                self._mode = "virtual"
                self._reason = "no_port_configured"
                logger.info("[智能执行] 未配置串口(可用 %s) → 降级虚拟底盘",
                            ports or "无")
                return True
            if self._port not in ports:
                self._mode = "virtual"
                self._reason = f"port_not_found:{self._port}"
                logger.warning("[智能执行] 端口 %s 不存在(枚举 %s) → 降级虚拟",
                               self._port, ports or "无")
                return True
            self._serial_conn = serial.Serial(
                port=self._port, baudrate=self._baudrate, timeout=0.2)
            self._mode = "serial"
            self._reason = None
            logger.info("[智能执行] 组件编排：串口 %s 就绪（pyserial）", self._port)
            return True
        except Exception as e:  # noqa: BLE001 — L8
            self._mode = "virtual"
            self._reason = f"open_failed:{e}"
            logger.warning("[智能执行] 串口打开失败(%s) → 降级虚拟底盘", e)
            return True

    def disconnect(self) -> bool:
        if self._serial_conn is not None:
            try:
                self._serial_conn.close()
            except Exception as e:
                logger.debug("disconnect 操作失败: %s", e)
            self._serial_conn = None
        self._virtual.disconnect()
        return True

    def is_connected(self) -> bool:
        return True

    # ── 执行器（控制层出口，双路径） ──

    def write_actuator(self, actuator_name: str, value: float) -> None:
        """驱动执行器：serial 模式 → 命令模板发送；virtual 模式 → 虚拟底盘（L8）"""
        if self._mode == "serial" and self._serial_conn is not None:
            template = self._templates.get(actuator_name)
            if template is None:
                return  # 无模板的执行器忽略（不 crash）
            try:
                cmd = template.format(v=float(value))
                self._serial_conn.write(cmd.encode("utf-8"))
                return
            except Exception as e:  # noqa: BLE001 — 发送失败回退虚拟一次
                logger.warning("[智能执行] 串口发送 %s 失败(%s) → 回退虚拟", actuator_name, e)
                self._mode = "virtual"
                self._reason = f"write_failed:{e}"
        # virtual 模式：left_wheel/right_wheel → 底盘；pan/tilt → 内存兜底
        self._virtual.write_actuator(actuator_name, value)

    def register_actuator(self, actuator_name: str) -> None:
        self._virtual.register_actuator(actuator_name)

    # ── 传感器（感知读回） ──

    def read_sensor(self, sensor_name: str):
        return self._virtual.read_sensor(sensor_name)

    def register_sensor(self, sensor_name: str, initial_value: float = 0.0) -> None:
        # [2026-10-04] 与 register_actuator 委托保持一致：智能执行后端通过虚拟底盘
        # 承载传感器（read_sensor 亦委托 self._virtual）。virtual 的 register_sensor
        # 为"底盘状态即传感器"故意空实现，委托调用保持编排链一致。
        self._virtual.register_sensor(sensor_name, initial_value)

    def step(self, n: int = 1) -> None:
        """推进仿真（virtual 模式环境演化；serial 模式无本地环境，仅底盘保持）"""
        self._virtual.step(n)

    def get_chassis_state(self) -> Dict[str, float]:
        return self._virtual.get_chassis_state()

    def get_camera_view(self) -> Dict[str, Any]:
        return self._virtual.get_camera_view()

    def get_activation_report(self) -> Dict[str, Any]:
        """L13 激活报告：组件编排状态（mode/reason/ports/端口）"""
        return {
            "ok": True,
            "enabled": self._enabled,
            "mode": self._mode,
            "reason": self._reason,
            "pyserial_available": _SERIAL_AVAILABLE,
            "ports": self.detect_serial_ports(),
            "port": self._port if self._mode == "serial" else None,
            "baudrate": self._baudrate,
            "fallback": getattr(self, "_fallback", "virtual"),
            "virtual_steps": int(self._virtual.chassis.get_state().get("steps", 0)),
        }

    def get_device_info(self) -> DeviceInfo:
        return DeviceInfo(
            device_id=self.device_id,
            device_type=DeviceType.PHYSICAL,
            connection_type=DeviceConnectionType.USB,
            name="Smart Actuator Backend (pyserial / virtual)",
            platform="physical+simulation",
            capabilities=["sensors", "actuators", "motor_control", "orchestration"],
        )

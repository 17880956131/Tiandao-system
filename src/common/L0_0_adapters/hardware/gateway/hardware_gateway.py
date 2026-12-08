# -*- coding: utf-8 -*-
"""
硬件网关适配层（HardwareGateway）— 手机硬件网关专项的服务端/桌面端侧实现

定位：服务端控制核心 ↔ 外接硬件（摄像头/无人机/蓝牙耳机）的双向网关。
本模块=专项文档 §四"手机硬件网关适配层"的**服务端侧机制实现**（虚拟硬件验证级），
手机端 Android 接线（一核多念阶段 2）待移动端实现后接入同一协议。

三通道（配置驱动 + L8 降级链，专项文档 §四）：
  ① OpenProtocolChannel  开放协议直连（RTSP/ONVIF/串口/USB OTG/蓝牙/WiFi）→ 虚拟设备后端
  ② CloudAPIChannel      厂商云 API（HTTP 占位；未配置 → 不可用如实降级）
  ③ GuiChannel           APP GUI 兜底（Open-AutoGLM 引擎；未真实化 → 不可用如实降级）

虚拟设备（模拟测试载体，明示合成）：
  VirtualBluetoothHeadset（听力：环境声音采样）
  VirtualCameraSensor     （视觉：RTSP/ONVIF 模拟，云台 PTZ）
  VirtualDroneActuator    （无人机：3D 运动学简化，遥测+飞行控制）
  VirtualFanActuator      （呼吸风扇：PWM 转速控制+回读；写通路默认关，见下）

[2026-09-11 呼吸控制通路专项] 呼吸风扇「写」通路（默认关闭，配置驱动）：
  fan_control.enabled=false（默认）→ 不注册 fan 设备 → 无写路径（零回归）；
  开启后经本模块多重门控（动作白名单+数值硬上限 max_pwm+痛觉反射优先+审计）
  下发 VirtualFanActuator.set_speed，并经 read_sensor("fan") 回读（反馈上行）。
  下意识自动调节层（AutonomicRegulator，默认关）复用同一 fan 设备与门控。

方法：scan_devices() 枚举 / read_sensor() 感知上行 / control() 控制下行（门控+审计）/
      get_activation_report()（L13）。

硬约束：配置驱动（hardware_gateway.yaml）/ L8（设备缺失/通道不可用 → 降级不 crash）/
零训练零网络（虚拟设备纯本地，模拟测试可用）/ 门控（动作白名单+参数校验+审计）。
"""
import logging
import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("hardware_gateway")

# ── 动作白名单（门控：只允许登记的 action+参数范围，拒绝任意代码）──
_ALLOWED_CONTROL = {
    "bluetooth_headset": {"set_volume": {"volume": (0.0, 1.0)}},
    "camera": {"pan": {"angle": (-180.0, 180.0)},
               "tilt": {"angle": (-90.0, 90.0)},
               "zoom": {"level": (0.5, 10.0)}},
    # [2026-10-27] 物理云台 ONVIF 执行器（真实电机，见 _register_ptz_device）
    "camera_ptz": {"ptz_move": {"direction": ("left", "right", "up", "down"),
                                "step": (0.1, 3.0)},
                   "ptz_stop": {},
                   "ptz_home": {}},
    "drone": {"takeoff": {}, "land": {},
              "move": {"direction": ("forward", "back", "left", "right", "up", "down"),
                       "distance": (0.0, 100.0)},
              "turn": {"angle": (-360.0, 360.0)}},
    # [2026-08-22 公网蜂窝专项] 无人机远程控制双通道（复用 drone 动作白名单）：
    #   drone_cloud  —— 方案①厂商云（CloudAPIBackend，未配置如实降级）
    #   drone_relay  —— 方案②自建中继（RelayClient，手机经公网 broker 下发）
    "drone_cloud": {"takeoff": {}, "land": {},
                    "move": {"direction": ("forward", "back", "left", "right", "up", "down"),
                             "distance": (0.0, 100.0)},
                    "turn": {"angle": (-360.0, 360.0)}},
    "drone_relay": {"takeoff": {}, "land": {},
                    "move": {"direction": ("forward", "back", "left", "right", "up", "down"),
                             "distance": (0.0, 100.0)},
                    "turn": {"angle": (-360.0, 360.0)}},
    # [2026-08-20 ADB 通道] phone=真实手机（通道①开放协议真实化）
    # 坐标范围上限由配置 screen_w/screen_h 注入（门控时用实例值校验）
    "phone": {"open_app": {"pkg": "(whitelist)"},
              "tap": {"x": (0.0, 4096.0), "y": (0.0, 4096.0)},
              "swipe": {"x1": (0.0, 4096.0), "y1": (0.0, 4096.0),
                        "x2": (0.0, 4096.0), "y2": (0.0, 4096.0)},
              "keyevent": {"code": ("home", "back", "wakeup", "menu", "enter")}},
    # [2026-09-11 呼吸控制通路专项] fan=呼吸风扇（主动写 + 下意识自动调节，双通路）。
    # 语义：本表=「能力登记」（静态在册，含绝对外层硬上限 0..100）；**真正的开关是
    # 设备注册**（fan_control.enabled，默认 false）。设备未注册 → 写请求止于
    # 「设备不存在」（写路径实际不通）；注册后由实例 max_pwm（config 数值硬上限）
    # 进一步收紧（见 control() 门控 2）。详见专项文档 §六附.5。
    "fan": {"set_speed": {"pwm": (0.0, 100.0)}},
}

# keyevent 名称 → Android keycode（白名单按键映射）
_KEYCODES = {"home": 3, "back": 4, "menu": 82, "enter": 66,
             "wakeup": 224, "power": 26, "volume_up": 24, "volume_down": 25}

# ── 能量域禁令（2026-09-12 安全硬边界）──
# 宿主机的电源 / 电池 / 供电 / 充电 / 关机 / 重启 = 只读内感受，永不进 _ALLOWED_CONTROL。
# 本禁令是**代码级硬拒绝**：即使未来有人在白名单/设备表误登记能量域目标，control() 也会在
# 门控最外层（先于痛觉反射）直接拒绝 + 审计留痕，且**不可被配置关闭**。
# 唯一例外：受控非宿主外设（如手机电源键 keyevent code="power"）——那是**参数值**而非目标
# device/action，本禁令只匹配 device/action 名，故不受影响。详见专项文档 §15.4。
# 语义：能量供给不可逆（写错电池/供电→不可恢复），故只能读不能写（对比风扇 PWM 可回读可恢复）。
_ENERGY_DOMAIN_DENY = (
    "power", "battery", "charge", "charging", "shutdown", "reboot",
    "poweroff", "hibernate", "suspend", "voltage", "vcore", "acpi",
    "host_power", "host_battery",
    "电源", "电池", "供电", "充电", "关机", "重启", "电压",
)


def _is_energy_domain(device: str, action: str, extra: Tuple[str, ...] = ()) -> bool:
    """设备名/动作名是否落在能量域（宿主供电相关）→ True 即硬拒绝。

    只匹配 device/action 名，**不匹配参数值**（避免误伤 phone keyevent code="power"
    这类受控非宿主外设动作）。extra=配置追加的**收紧**词（只能加严，不能放宽）。
    """
    _tokens = _ENERGY_DOMAIN_DENY + tuple(extra or ())
    _hay = f"{device or ''} {action or ''}".lower()
    return any(tok and tok.lower() in _hay for tok in _tokens)


def _load_energy_cfg(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """读取 hardware_gateway.yaml → energy_domain 段（能量域禁令，只读边界）

    结构：energy_domain.read_only（信息位，恒为真，不可关闭）/ extra_deny（追加收紧词）。
    Rule E：禁令本身恒定生效，配置**只能追加收紧**，不能放宽/关闭。L8：缺失/异常 →
    仅基础禁令零回归。
    """
    cfg: Dict[str, Any] = {"read_only": True, "extra_deny": []}
    try:
        from common.L2_0_tools.path.canon import path_canon
        import yaml as _yaml
        if config:
            _d = config
        else:
            _p = path_canon.get_configs_dir("hardware_gateway.yaml")
            _d = _yaml.safe_load(_p.read_text(encoding="utf-8")) if _p and _p.exists() else {}
        _c = (_d.get("hardware_gateway", {}) or {}).get("energy_domain") \
            or _d.get("energy_domain") or {}
        if _c:
            _x = _c.get("extra_deny") or []
            cfg["extra_deny"] = [str(t) for t in _x] if isinstance(_x, (list, tuple)) else []
    except Exception as _e:  # noqa: BLE001 — L8
        logger.debug("energy_domain 配置读取失败，使用基础禁令: %s", _e)
    return cfg


class AdbDeviceBackend:
    """真实 ADB 通道后端（手机，专项 §四 通道① open_protocol 真实化）

    能力：打开已装 APP / 坐标触控（tap/swipe）/ 白名单按键 / 截屏感知上行。
    门控由 HardwareGateway.control 层执行（动作白名单 + 包名白名单 + 坐标/枚举校验），
    本类只做 adb 指令封装执行（L8：adb 不可用/指令失败 → 返回 ok=False 不 crash）。
    """

    def __init__(self, adb_path: str, screen_w: int = 1080, screen_h: int = 2400,
                 app_whitelist: Optional[List[str]] = None,
                 timeout: int = 25):
        self._adb = adb_path
        self._w = int(screen_w or 1080)
        self._h = int(screen_h or 2400)
        self._whitelist = set(app_whitelist or [])
        self._timeout = timeout

    def available(self) -> bool:
        try:
            import subprocess
            r = subprocess.run([self._adb, "devices"], capture_output=True,
                               text=True, timeout=10)
            return any("device" in line and "devices" not in line
                       for line in r.stdout.splitlines())
        except Exception:  # noqa: BLE001 — L8
            return False

    def device_info(self) -> Dict[str, Any]:
        """真实设备信息（serial/model/android/屏幕）"""
        info = {"serial": None, "model": None, "android": None, "screen": f"{self._w}x{self._h}"}
        try:
            import subprocess
            for key, args in (("serial", ["get-serialno"]),
                              ("model", ["shell", "getprop", "ro.product.model"]),
                              ("android", ["shell", "getprop", "ro.build.version.release"])):
                r = subprocess.run([self._adb] + args, capture_output=True,
                                   text=True, timeout=10)
                info[key] = (r.stdout or "").strip() or None
        except Exception as e:
            logger.debug("device_info 操作失败: %s", e)
        return info

    def open_app(self, pkg: str) -> Dict[str, Any]:
        """打开已装 APP（monkey LAUNCHER 启动，无需 activity 名）"""
        import subprocess
        r = subprocess.run([self._adb, "shell", "monkey", "-p", pkg,
                            "-c", "android.intent.category.LAUNCHER", "1"],
                           capture_output=True, text=True, timeout=self._timeout)
        return {"ok": r.returncode == 0, "pkg": pkg,
                "error": (r.stderr or "").strip()[:80] or None}

    def tap(self, x: int, y: int) -> Dict[str, Any]:
        import subprocess
        r = subprocess.run([self._adb, "shell", "input", "tap", str(int(x)), str(int(y))],
                           capture_output=True, text=True, timeout=15)
        return {"ok": r.returncode == 0, "x": int(x), "y": int(y)}

    def swipe(self, x1: int, y1: int, x2: int, y2: int,
              duration_ms: int = 300) -> Dict[str, Any]:
        import subprocess
        r = subprocess.run([self._adb, "shell", "input", "swipe",
                            str(int(x1)), str(int(y1)), str(int(x2)), str(int(y2)),
                            str(int(duration_ms))],
                           capture_output=True, text=True, timeout=20)
        return {"ok": r.returncode == 0, "x1": int(x1), "y1": int(y1),
                "x2": int(x2), "y2": int(y2)}

    def keyevent(self, code: str) -> Dict[str, Any]:
        import subprocess
        key = _KEYCODES.get(code)
        if key is None:
            return {"ok": False, "error": f"按键 {code!r} 不在白名单"}
        r = subprocess.run([self._adb, "shell", "input", "keyevent", str(key)],
                           capture_output=True, text=True, timeout=15)
        return {"ok": r.returncode == 0, "code": code}

    def screencap(self) -> Dict[str, Any]:
        """感知上行：截屏 → 临时文件 → 返回元数据（供上层视觉理解消费）"""
        import hashlib
        import os
        import subprocess
        out = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..",
                           "data", "cache", "_phone_capture.png")
        try:
            subprocess.run([self._adb, "shell", "screencap", "-p", "/sdcard/_gw.png"],
                           capture_output=True, timeout=self._timeout)
            r = subprocess.run([self._adb, "pull", "/sdcard/_gw.png", out],
                               capture_output=True, timeout=self._timeout)
            subprocess.run([self._adb, "shell", "rm", "/sdcard/_gw.png"],
                           capture_output=True, timeout=10)
            if os.path.exists(out) and os.path.getsize(out) > 500:
                with open(out, "rb") as f:
                    md5 = hashlib.md5(f.read()).hexdigest()[:10]
                return {"source": "phone_adb", "path": out,
                        "size_kb": round(os.path.getsize(out) / 1024, 1),
                        "md5": md5, "screen": f"{self._w}x{self._h}",
                        "ok": True}
            return {"source": "phone_adb", "ok": False, "error": "截屏为空"}
        except Exception as e:  # noqa: BLE001 — L8
            return {"source": "phone_adb", "ok": False, "error": str(e)[:80]}


# ═══════════════════════════════════════════════════════
# 虚拟设备（明示合成：模拟测试载体，非真实采集）
# ═══════════════════════════════════════════════════════

class VirtualBluetoothHeadset:
    """虚拟蓝牙耳机（听力设备）— 模拟环境声音采样"""

    def __init__(self):
        self.volume = 0.7
        self._scenario = "quiet"  # quiet / speech / noise（模拟场景，明示合成）

    def listen(self) -> Dict[str, Any]:
        """感知上行：返回环境声音摘要（合成模拟）"""
        return {"source": "virtual_bt_headset", "scenario": self._scenario,
                "energy_db": {"quiet": -60.0, "speech": -18.0,
                              "noise": -9.0}.get(self._scenario, -60.0),
                "speech_text": "模拟环境语音（合成）" if self._scenario == "speech" else None}

    def set_volume(self, volume: float) -> Dict[str, Any]:
        v = max(0.0, min(1.0, float(volume)))
        self.volume = v
        return {"ok": True, "volume": v}


class VirtualCameraSensor:
    """虚拟摄像头（视觉设备，RTSP/ONVIF 模拟）— 云台 PTZ + 场景摘要"""

    def __init__(self):
        self.pan = 0.0
        self.tilt = 0.0
        self.zoom = 1.0
        self._scene = "office"  # office / corridor / outdoor（合成场景）

    def capture(self) -> Dict[str, Any]:
        """感知上行：返回帧摘要（合成场景标签，明示合成）"""
        return {"source": "virtual_camera", "protocol": "rtsp(模拟)",
                "scene": self._scene, "pan": self.pan, "tilt": self.tilt,
                "zoom": self.zoom, "frame_res": "1280x720(模拟)"}

    def pan_tilt_zoom(self, pan: float = 0.0, tilt: float = 0.0,
                      zoom: float = 1.0) -> Dict[str, Any]:
        self.pan = max(-180.0, min(180.0, float(pan)))
        self.tilt = max(-90.0, min(90.0, float(tilt)))
        self.zoom = max(0.5, min(10.0, float(zoom)))
        return {"ok": True, "pan": self.pan, "tilt": self.tilt, "zoom": self.zoom}


class VirtualDroneActuator:
    """虚拟无人机（执行设备）— 3D 简化运动学 + 遥测"""

    def __init__(self):
        self.x = self.y = self.z = 0.0
        self.heading = 0.0
        self.airborne = False
        self.battery = 100.0
        self._speed = 1.0  # m/步

    def telemetry(self) -> Dict[str, Any]:
        """感知上行：返回遥测"""
        return {"source": "virtual_drone", "x": self.x, "y": self.y, "z": self.z,
                "heading": round(self.heading, 2), "airborne": self.airborne,
                "battery": round(self.battery, 1)}

    def takeoff(self) -> Dict[str, Any]:
        if not self.airborne:
            self.airborne = True
            self.z = 1.0
        return {"ok": True, "airborne": True, "z": self.z}

    def land(self) -> Dict[str, Any]:
        self.airborne = False
        self.z = 0.0
        return {"ok": True, "airborne": False, "z": self.z}

    def move(self, direction: str, distance: float = 1.0) -> Dict[str, Any]:
        d = max(0.0, min(100.0, float(distance))) * self._speed
        rad = math.radians(self.heading)
        dx, dy = math.cos(rad) * d, math.sin(rad) * d
        if direction == "forward":
            self.x += dx; self.y += dy
        elif direction == "back":
            self.x -= dx; self.y -= dy
        elif direction == "left":
            self.x -= dy; self.y += dx
        elif direction == "right":
            self.x += dy; self.y -= dx
        elif direction == "up":
            self.z += d
        elif direction == "down":
            self.z = max(0.0, self.z - d)
        self.battery = max(0.0, self.battery - 0.5)
        return {"ok": True, **self.telemetry()}

    def turn(self, angle: float) -> Dict[str, Any]:
        self.heading = (self.heading + float(angle)) % 360.0
        return {"ok": True, "heading": round(self.heading, 2)}


class VirtualFanActuator:
    """虚拟呼吸风扇（执行设备）— PWM 转速控制 + 回读（写通路下行执行体）

    max_pwm 为「数值硬上限」（来自 config fan_control.max_pwm）：即便越过外层
    白名单绝对上限，实例层仍再夹紧一次（防御性双重上限）。纯本地零网络。
    """

    def __init__(self, max_pwm: float = 60.0):
        self.max_pwm = float(max_pwm)
        self._pwm = 0.0

    def set_speed(self, pwm: float) -> Dict[str, Any]:
        """控制下行：设置 PWM 转速（超出 [0, max_pwm] 夹紧）"""
        self._pwm = max(0.0, min(self.max_pwm, float(pwm)))
        return {"ok": True, "pwm": round(self._pwm, 2)}

    def read_speed(self) -> Dict[str, Any]:
        """感知上行：回读当前 PWM 转速（写后反馈通路）"""
        return {"source": "virtual_fan", "pwm": round(self._pwm, 2),
                "max_pwm": self.max_pwm}


def _load_fan_cfg(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """读取 hardware_gateway.yaml → fan_control 段（呼吸风扇写通路开关，默认关）

    结构：fan_control.enabled（主开关）/ backend / max_pwm（数值硬上限）/
          autonomic.enabled（下意识层子开关，依赖主开关）/ interval_s /
          target_max_pwm。Rule E：默认全关。L8：配置缺失/异常 → 默认（关）零回归。
    """
    cfg: Dict[str, Any] = {
        "enabled": False, "backend": "virtual", "max_pwm": 60.0,
        "autonomic": {"enabled": False, "interval_s": 5.0, "target_max_pwm": 40.0},
    }
    try:
        from common.L2_0_tools.path.canon import path_canon
        import yaml as _yaml
        if config:
            _d = config
        else:
            _p = path_canon.get_configs_dir("hardware_gateway.yaml")
            _d = _yaml.safe_load(_p.read_text(encoding="utf-8")) if _p and _p.exists() else {}
        _c = (_d.get("hardware_gateway", {}) or {}).get("fan_control") \
            or _d.get("fan_control") or {}
        if _c:
            cfg["enabled"] = bool(_c.get("enabled", False))
            cfg["backend"] = str(_c.get("backend", "virtual") or "virtual")
            cfg["max_pwm"] = float(_c.get("max_pwm", 60.0))
            _a = _c.get("autonomic") or {}
            if _a:
                cfg["autonomic"]["enabled"] = bool(_a.get("enabled", False))
                cfg["autonomic"]["interval_s"] = float(_a.get("interval_s", 5.0))
                cfg["autonomic"]["target_max_pwm"] = float(
                    _a.get("target_max_pwm", 40.0))
    except Exception as _e:  # noqa: BLE001 — L8
        logger.debug("fan_control 配置读取失败，使用默认(关): %s", _e)
    return cfg


# ═══════════════════════════════════════════════════════
# 硬件网关
# ═══════════════════════════════════════════════════════

class HardwareGateway:
    """硬件网关 — 三通道 + 虚拟设备 + 门控/审计"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._cfg = config or {}
        self._devices: Dict[str, Any] = {}
        self._audit: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        # [主动安全预规避 2026-08-21] 世界模型预判阈值（配置驱动，缺省默认）
        self._wm_pre = dict(self._cfg.get("world_model_precheck") or {})
        # [2026-08-22 公网蜂窝专项] 自建中继遥测缓存（drone 侧回传，read_sensor 消费）
        self._relay_telemetry: Dict[str, Any] = {}
        # [2026-09-11 呼吸控制通路专项] fan 配置（默认关；设备注册=真正开关）
        self._fan_cfg = _load_fan_cfg(self._cfg)
        # [2026-09-12 能量域禁令] 宿主电源/电池/供电=只读内感受（代码级硬拒绝，不可配置关闭）
        self._energy_cfg = _load_energy_cfg(self._cfg)
        self._energy_deny = tuple(self._energy_cfg.get("extra_deny") or ())
        # [R8-B2 2026-10-27] 云台频控状态（P898 挂账"无频控"闭环）：按设备记录上次转动
        # 时间/方向/连击，防振荡（最小间隔 + 连续同向上限；stop 安全豁免见 control()）。
        # 配置驱动：ptz.min_gap_s（默认 2.0）+ 连击上限写死在门内（3 次，防振荡硬边界）。
        self._ptz_freq: Dict[str, Dict[str, Any]] = {}
        # 虚拟设备注册（模拟测试载体；真实硬件接入后走 OpenProtocolChannel 探测）
        self._register_virtual_devices()
        # [2026-08-20 ADB 通道] 真实手机注册（通道①开放协议真实化）
        self._register_adb_channel()
        # [2026-08-22 公网蜂窝专项] 无人机远程控制双通道（方案①厂商云 + 方案②自建中继）
        self._register_cloud_channel()
        self._register_relay_channel()
        # [2026-09-11 呼吸控制通路专项] 呼吸风扇（主动写 + 下意识自动调节，默认关）
        self._register_fan_device()
        # [2026-10-27] 物理云台 ONVIF 执行器（真实电机，camera_ptz_executor）
        self._register_ptz_device()

    def _register_adb_channel(self) -> None:
        """ADB 通道：配置 enabled + adb 可用 → 注册 phone 设备（真实手机）"""
        adb_cfg = self._cfg.get("adb") or {}
        if not bool(adb_cfg.get("enabled", False)):
            return
        try:
            backend = AdbDeviceBackend(
                adb_path=adb_cfg.get("adb_path", "adb"),
                screen_w=adb_cfg.get("screen_w", 1080),
                screen_h=adb_cfg.get("screen_h", 2400),
                app_whitelist=adb_cfg.get("app_whitelist") or [])
            if backend.available():
                self._devices["phone"] = {
                    "type": "sensor+actuator", "modality": "screen+control",
                    "channel": "open_protocol", "instance": backend,
                    "description": "真实手机（ADB：打开APP/触控/截屏）"}
                logger.info("ADB 通道已注册: phone (真实手机)")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("ADB 通道注册失败(跳过): %s", e)

    def _register_virtual_devices(self) -> None:
        devs = self._cfg.get("virtual_devices") or {}
        if devs.get("bluetooth_headset", True):
            self._devices["bluetooth_headset"] = {
                "type": "sensor", "modality": "audio",
                "channel": "open_protocol", "instance": VirtualBluetoothHeadset(),
                "description": "蓝牙耳机（听力，虚拟模拟）"}
        if devs.get("camera", True):
            self._devices["camera"] = {
                "type": "sensor", "modality": "vision",
                "channel": "open_protocol", "instance": VirtualCameraSensor(),
                "description": "摄像头（RTSP/ONVIF 模拟）"}
        if devs.get("drone", True):
            self._devices["drone"] = {
                "type": "actuator", "modality": "motion",
                "channel": "open_protocol", "instance": VirtualDroneActuator(),
                "description": "无人机（飞行控制，虚拟模拟）"}

    # [2026-08-22 公网蜂窝专项] 方案①厂商云通道（CloudAPIBackend，未配置如实降级）
    def _register_cloud_channel(self) -> None:
        try:
            from .cloud_relay import CloudAPIBackend, _load_cloud_cfg
            cfg = _load_cloud_cfg(self._cfg)
            if not cfg.get("enabled"):
                return
            backend = CloudAPIBackend(cfg)
            self._devices["drone_cloud"] = {
                "type": "actuator", "modality": "motion",
                "channel": "cloud_api", "instance": backend,
                "description": "无人机（厂商云 API，蜂窝远程）"}
            logger.info("CloudAPI 通道已注册: drone_cloud")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("CloudAPI 通道注册失败(跳过): %s", e)

    # [2026-08-22 公网蜂窝专项] 方案②自建中继通道（RelayClient，蜂窝三方中转）
    def _register_relay_channel(self) -> None:
        try:
            from .self_relay import RelayClient, _load_relay_cfg
            cfg = _load_relay_cfg(self._cfg)
            if not cfg.get("enabled"):
                return

            def _on_relay(msg: Dict[str, Any]) -> None:
                """broker 消息回调解密/落地：drone/telemetry → 缓存供 read_sensor"""
                try:
                    payload = msg.get("payload") or {}
                    if msg.get("topic") == "drone/telemetry":
                        self._relay_telemetry = payload
                except Exception as e:
                    logger.debug("_on_relay 操作失败: %s", e)

            client = RelayClient(broker_url=cfg.get("broker_url", "ws://127.0.0.1:5053"),
                                 role=cfg.get("role", "core"),
                                 topic=cfg.get("topic", "drone/command"),
                                 on_message=_on_relay)
            if client.connect():
                self._devices["drone_relay"] = {
                    "type": "actuator", "modality": "motion",
                    "channel": "relay", "instance": client,
                    "description": "无人机（自建中继，蜂窝远程）"}
                logger.info("SelfRelay 通道已注册: drone_relay -> %s",
                            cfg.get("broker_url"))
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("SelfRelay 通道注册失败(跳过): %s", e)

    # [2026-09-11 呼吸控制通路专项] 呼吸风扇设备（配置门控；默认关 → 不注册）
    def _register_fan_device(self) -> None:
        """注册 fan 设备（VirtualFanActuator）：fan_control.enabled=true 才注册。

        真正的开关是**设备注册**而非白名单：白名单静态在册（能力登记+绝对外层
        上限），启用才把执行体放入设备表，写通路方实际打通。默认 false → 零回归。
        """
        try:
            if not self._fan_cfg.get("enabled", False):
                return
            backend_kind = self._fan_cfg.get("backend", "virtual")
            if backend_kind != "virtual":
                logger.warning("fan backend=%r 暂不支持（仅 virtual）", backend_kind)
                return
            self._devices["fan"] = {
                "type": "actuator", "modality": "cooling",
                "channel": "open_protocol",
                "instance": VirtualFanActuator(
                    max_pwm=float(self._fan_cfg.get("max_pwm", 60.0))),
                "description": "呼吸风扇（PWM 转速，虚拟模拟）"}
            logger.info("fan 设备已注册: max_pwm=%s", self._fan_cfg.get("max_pwm"))
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("fan 设备注册失败(跳过): %s", e)

    # [2026-10-27] 物理云台 ONVIF 执行器（真实电机，行动控制闭环）
    def _register_ptz_device(self) -> None:
        """注册 camera_ptz 设备（CameraPtzExecutor）：配置驱动（device_manager.yaml
        camera_ptz 段）+ 可用性如实探测（probe 失败不注册、绝不冒充可执行）。

        Rule E/P363：url/凭据/超时全走配置（device_manager.yaml），代码零硬编码。
        status=enabled 才注册；probe（GetSystemDateAndTime 匿名 200）不通过
        → 明示 unavailable 跳过（禁假：不注册即无写路径，零回归）。
        """
        try:
            from common.L2_0_tools.path.canon import path_canon
            import yaml as _yaml
            _p = path_canon.get_configs_dir("common/hardware/device_manager.yaml")
            _d = _yaml.safe_load(_p.read_text(encoding="utf-8")) if _p and _p.exists() else {}
            _dev = (_d.get("devices") or {}).get("camera_ptz") or {}
            if not _dev or str(_dev.get("status", "enabled")) != "enabled":
                return
            from common.L0_0_adapters.hardware.backend.variants.camera_ptz_executor import (
                get_ptz_executor_from_config)
            inst = get_ptz_executor_from_config({
                "url": _dev.get("url", ""),
                "username": _dev.get("username", "admin"),
                "password": _dev.get("password", ""),
                "timeout": float((_dev.get("params") or {}).get("timeout", 5.0)),
                "id": "camera_ptz",
            })
            st = inst.probe()
            if not st.get("available"):
                logger.warning("camera_ptz 注册跳过: ONVIF 不可达 (%s)",
                               st.get("reason") or "probe 未通过")
                return
            self._devices["camera_ptz"] = {
                "type": "actuator", "modality": "vision+motion",
                "channel": "open_protocol",
                "instance": inst,
                "description": _dev.get("description", "物理云台 (ONVIF PTZ 执行器)")}
            logger.info("camera_ptz 已注册: ONVIF 可用 url=%s", _dev.get("url"))
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("camera_ptz 设备注册失败(跳过): %s", e)

    # ── 设备扫描（专项文档 §六 V1：三通道探测）──

    def scan_devices(self) -> Dict[str, Any]:
        """枚举可用设备/通道"""
        channels = {
            "open_protocol": {"available": len(self._devices) > 0,
                              "count": len(self._devices)},
            "cloud_api": {"available": bool(self._cfg.get("cloud_api", {}).get("enabled", False)),
                          "note": "厂商云 API 未配置，如实不可用"},
            "relay": {"available": "drone_relay" in self._devices,
                      "note": "自建中继（蜂窝三方中转）"},
            "gui": {"available": False,
                    "note": "Open-AutoGLM 引擎未真实化（候选，专项文档 §三）"},
        }
        devices = [
            {"name": n, "type": d["type"], "modality": d["modality"],
             "channel": d["channel"], "description": d["description"]}
            for n, d in self._devices.items()
        ]
        return {"channels": channels, "devices": devices}

    # ── 感知上行（专项文档 §六 V2：感知上行）──

    def read_sensor(self, device: str, modality: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """读取设备感知数据（虚拟设备返回合成采样）"""
        dev = self._devices.get(device)
        if dev is None:
            logger.warning("感知上行失败：设备 %r 不存在", device)
            return None
        inst = dev["instance"]
        try:
            if device == "bluetooth_headset":
                return inst.listen()
            if device == "camera":
                return inst.capture()
            if device == "drone":
                return inst.telemetry()
            if device == "fan":
                # [2026-09-11 呼吸控制通路专项] 反馈上行：回读风扇 PWM 转速
                return inst.read_speed()
            if device == "drone_relay":
                # 自建中继通道：遥测由 drone 侧经 broker 回传缓存（L8 空 → None）
                return self._relay_telemetry or None
            if device == "phone":
                return inst.screencap()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("感知上行异常(设备 %s): %s", device, e)
            return None
        return None

    # ── 控制下行（专项文档 §六 V3：控制下行；门控 V5）──

    def control(self, device: str, action: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """控制指令下发 — 能量域禁令 + 动作白名单门控 + 参数校验 + 审计"""
        params = params or {}
        # [2026-09-12 能量域禁令] 门控 0（最高优先，硬拒绝，不可配置关闭）：
        # 宿主电源/电池/供电/充电/关机/重启 = 只读内感受，永不进入控制下行。即使白名单/
        # 设备表被误登记，此处也直接拒绝 + 审计留痕（Rule E：能量供给不可逆，硬边界）。
        if _is_energy_domain(device, action, self._energy_deny):
            self._audit_append(device, action, params, ok=False,
                               reason="能量域禁令（宿主供电只读，硬边界）")
            return {"ok": False,
                    "error": f"能量域禁令: 目标 {device!r}/{action!r} 属宿主供电域，只读不可写",
                    "energy_domain_blocked": True}
        # [痛觉反馈 2026-08-21] 反射式规避门控（优先级最高）：高伤害事件（坠落/碰撞）
        # 后 reflex_hold_s 窗口内，危险动作被阻断 + 建议安全动作。L8：引擎禁用/异常 → 零回归。
        try:
            from common.L4_0_engines.cognitive.nociception import NociceptionEngine
            _noc = NociceptionEngine.get_instance()
            if _noc.is_reflex_blocked(action):
                self._audit_append(device, action, params, ok=False,
                                   reason="痛觉反射阻断（安全优先）")
                _noc._stats["blocked"] = _noc._stats.get("blocked", 0) + 1
                return {"ok": False,
                        "error": f"痛觉反射阻断: 动作 {action!r} 禁止（建议: "
                                 f"{_noc.reflex_actions_now()}）",
                        "reflex_blocked": True,
                        "reflex_actions": _noc.reflex_actions_now()}
        except Exception as e:
            logger.debug("control 操作失败: %s", e)
        # 门控 1：动作白名单
        allowed = _ALLOWED_CONTROL.get(device, {})
        spec = allowed.get(action)
        if spec is None:
            self._audit_append(device, action, params, ok=False, reason="动作不在白名单")
            return {"ok": False, "error": f"action {action!r} 不在设备 {device!r} 白名单"}
        dev = self._devices.get(device)
        if dev is None:
            self._audit_append(device, action, params, ok=False, reason="设备不存在")
            return {"ok": False, "error": f"设备 {device!r} 不存在"}
        inst = dev["instance"]
        # [R8-B2 2026-10-27] 云台频控门（P898 挂账闭环）：ptz_move 最小间隔 ≥2s + 连续
        # 同方向 ≤3 次（防 检测→转向→再转向 振荡；无触发源时零拒绝零回归）。ptz_stop
        # 安全豁免不拦（急停永远可用）；ptz_home 受间隔约束但重置连击方向。
        if device == "camera_ptz" and action in ("ptz_move", "ptz_home"):
            _fq = self._ptz_freq.setdefault(device, {
                "last_mv_ts": 0.0, "last_dir": "", "streak": 0})
            _now_fq = time.time()
            _gap = float((self._cfg.get("ptz") or {}).get("min_gap_s", 2.0))
            if _now_fq - float(_fq.get("last_mv_ts", 0.0)) < _gap:
                self._audit_append(device, action, params, ok=False,
                                   reason=f"云台频控: 距上次转动不足 {_gap}s")
                return {"ok": False,
                        "error": f"云台频控: 距上次转动 "
                                 f"{_now_fq - float(_fq.get('last_mv_ts', 0.0)):.1f}s "
                                 f"不足 {_gap}s（防振荡）",
                        "ptz_rate_limited": True}
            if action == "ptz_move":
                _dir_fq = str(params.get("direction", ""))
                if _dir_fq in ("left", "right", "up", "down") \
                        and _dir_fq == _fq.get("last_dir") \
                        and int(_fq.get("streak", 0)) >= 3:
                    self._audit_append(device, action, params, ok=False,
                                       reason="云台频控: 连续同方向转动达上限")
                    return {"ok": False,
                            "error": "云台频控: 连续同方向转动已达上限(3 次)，"
                                     "需反向或 home（防振荡）",
                            "ptz_rate_limited": True}
        # 门控 2：参数校验（数值范围 tuple / 字符串枚举 tuple / "(whitelist)" 包名白名单）
        for key, rule in spec.items():
            if key not in params:
                self._audit_append(device, action, params, ok=False, reason=f"缺参数 {key}")
                return {"ok": False, "error": f"缺少参数 {key}"}
            if isinstance(rule, str) and rule == "(whitelist)":
                # 包名白名单（AdbDeviceBackend 注入）
                wl = getattr(inst, "_whitelist", set())
                if params[key] not in wl:
                    self._audit_append(device, action, params, ok=False,
                                       reason=f"包名 {params[key]} 不在白名单")
                    return {"ok": False, "error": f"包名 {params[key]} 不在白名单"}
            elif isinstance(rule, (list, tuple)) and all(isinstance(i, str) for i in rule):
                # 字符串枚举（如 direction=["forward",...] / keyevent）
                if params[key] not in rule:
                    self._audit_append(device, action, params, ok=False,
                                       reason=f"参数 {key}={params[key]} 不在枚举 {list(rule)}")
                    return {"ok": False, "error": f"参数 {key} 不在允许枚举"}
            elif isinstance(rule, (list, tuple)) and len(rule) == 2:
                # 数值范围（lo, hi）
                lo, hi = rule[0], rule[1]
                # [2026-09-11 呼吸控制通路专项] 设备级数值硬上限（如风扇 config max_pwm）：
                # 实例若暴露 max_pwm，则以更紧者为上限（外层白名单上限再收紧）。
                _ceil = getattr(inst, "max_pwm", None)
                if _ceil is not None:
                    try:
                        hi = min(float(hi), float(_ceil))
                    except (TypeError, ValueError) as e:
                        logger.debug("control 操作失败: %s", e)
                try:
                    val = float(params[key])
                except (TypeError, ValueError):
                    self._audit_append(device, action, params, ok=False,
                                       reason=f"参数 {key}={params[key]} 非数值")
                    return {"ok": False, "error": f"参数 {key} 非数值"}
                if not (lo <= val <= hi):
                    self._audit_append(device, action, params, ok=False,
                                       reason=f"参数 {key}={val} 超出 [{lo},{hi}]")
                    return {"ok": False, "error": f"参数 {key} 超出范围"}
        # 门控 3：phone 坐标按真实屏幕尺寸收紧（x<width, y<height）
        if device == "phone" and hasattr(inst, "_w"):
            scr = {"x": inst._w, "y": inst._h, "x1": inst._w, "y1": inst._h,
                   "x2": inst._w, "y2": inst._h}
            for k, hi in scr.items():
                if k in params:
                    try:
                        if not (0 <= float(params[k]) <= hi):
                            self._audit_append(device, action, params, ok=False,
                                               reason=f"坐标 {k}={params[k]} 超出屏幕 0..{hi}")
                            return {"ok": False, "error": f"坐标 {k} 超出屏幕范围"}
                    except (TypeError, ValueError) as e:
                        logger.debug("control 操作失败: %s", e)
        # [主动安全预规避 2026-08-21] 世界模型预测：执行前预判动作后果——
        # 位置改变动作预测下一状态，越界/耗尽能量 → 预阻断（先于痛觉反射的"事前"安全）。
        # L8：世界模型不可用/非目标 → None 放行，原门控零回归。
        _pre = self._world_model_precheck(device, inst, action, params)
        if _pre is not None:  # 预判阻断（主动安全）
            self._audit_append(device, action, params, ok=False,
                               reason="世界模型预判阻断（主动安全）")
            return _pre
        try:
            result = self._dispatch_control(inst, device, action, params)
        except Exception as e:  # noqa: BLE001 — L8
            self._audit_append(device, action, params, ok=False, reason=str(e)[:80])
            return {"ok": False, "error": f"执行异常: {e}"}
        self._audit_append(device, action, params, ok=True)
        # [R8-B2] 云台频控记账（仅真实分发成功后）：ptz_move 记方向连击，ptz_home 重置
        if device == "camera_ptz" and result.get("ok"):
            _fq = self._ptz_freq.setdefault(device, {
                "last_mv_ts": 0.0, "last_dir": "", "streak": 0})
            if action == "ptz_move":
                _dir_fq = str(params.get("direction", ""))
                if _dir_fq in ("left", "right", "up", "down"):
                    _fq["last_mv_ts"] = time.time()
                    if _dir_fq == _fq.get("last_dir"):
                        _fq["streak"] = int(_fq.get("streak", 0)) + 1
                    else:
                        _fq["last_dir"], _fq["streak"] = _dir_fq, 1
            elif action == "ptz_home":
                _fq["last_mv_ts"] = time.time()
                _fq["last_dir"], _fq["streak"] = "", 0
        return result

    def _world_model_precheck(self, device: str, inst: Any, action: str,
                              params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """世界模型预判（主动安全）：预测动作后果 → 危险（越界/耗尽能量）预阻断

        仅对 drone 位置改变动作（move/takeoff）预判。预测用**规则世界模型**
        （wm._wm 确定性转移，趋势语义，可解释——安全门控不依赖矩阵/KAN
        学习式后端，真实飞行用 DroneBackend 后校准）。
        Returns: 阻断 dict（ok=False + precheck 详情）或 None（安全/不可用 → 放行）。
        """
        try:
            if device != "drone" or action not in ("move", "takeoff"):
                return None
            from common.L4_0_engines.cognitive.world_model_gateway import (
                WorldModelGateway)
            wm = WorldModelGateway.get_instance()
            if wm is None or not getattr(wm, "ok", False) \
                    or not hasattr(wm, "_wm"):
                return None
            t = inst.telemetry() if hasattr(inst, "telemetry") else {}
            state = np.array([
                max(-1.0, min(1.0, float(t.get("x", 0.0)) / 50.0)),
                max(-1.0, min(1.0, float(t.get("y", 0.0)) / 50.0)),
                max(-1.0, min(1.0, float(t.get("z", 0.0)) / 20.0)),
                0.0, 0.0,
                max(0.0, min(1.0, float(t.get("battery", 100.0)) / 100.0)),
                1.0, 1.0,
            ], dtype=np.float32)
            pred = wm._wm.predict_next(state, action)
            if pred is None:
                return None
            pre = self._wm_pre
            e_lo = float(pre.get("energy_min", 0.10))
            z_max = float(pre.get("z_max", 0.90))
            z_min = float(pre.get("z_min", -0.05))
            xy_max = float(pre.get("xy_max", 0.95))
            p = pred
            if float(p[5]) < e_lo:
                return {"ok": False,
                        "error": "世界模型预判阻断: 该动作将耗尽能量",
                        "precheck": True,
                        "predicted_energy": round(float(p[5]), 3)}
            if float(p[2]) > z_max or float(p[2]) < z_min:
                return {"ok": False,
                        "error": "世界模型预判阻断: 该动作将越界（高度）",
                        "precheck": True,
                        "predicted_z": round(float(p[2]), 3)}
            if abs(float(p[0])) > xy_max or abs(float(p[1])) > xy_max:
                return {"ok": False,
                        "error": "世界模型预判阻断: 该动作将越界（水平）",
                        "precheck": True,
                        "predicted_pos": [round(float(p[0]), 3),
                                          round(float(p[1]), 3)]}
            return None  # 预测安全 → 放行
        except Exception as e:  # noqa: BLE001 — L8 预判不可用 → 放行零回归
            logger.debug("世界模型预判降级(放行): %s", str(e)[:80])
            return None

    def _dispatch_control(self, inst: Any, device: str, action: str,
                          params: Dict[str, Any]) -> Dict[str, Any]:
        if device == "bluetooth_headset":
            return inst.set_volume(params["volume"])
        if device == "camera":
            if action == "pan":
                return inst.pan_tilt_zoom(pan=params["angle"])
            if action == "tilt":
                return inst.pan_tilt_zoom(tilt=params["angle"])
            if action == "zoom":
                return inst.pan_tilt_zoom(zoom=params["level"])
            return {"ok": False, "error": "未知摄像头控制"}
        # [2026-10-27] 物理云台（camera_ptz_executor）：模型动作 → ONVIF 真实电机。
        #   ptz_move+direction → left/right/up/down（step 秒数）；ptz_stop/ptz_home → stop/home。
        if device == "camera_ptz":
            _step = float(params.get("step", 0.6))
            if action == "ptz_move":
                _act = str(params.get("direction", ""))
                if _act in ("left", "right", "up", "down"):
                    _r = inst.execute(_act, step=_step)
                else:
                    return {"ok": False, "error": f"ptz_move direction 非法: {_act}"}
            elif action == "ptz_stop":
                _r = inst.execute("stop")
            elif action == "ptz_home":
                _r = inst.execute("home")
            else:
                return {"ok": False, "error": f"未知云台动作 {action}"}
            if not _r.success:
                return {"ok": False, "error": _r.message,
                        "extra": getattr(_r, "extra", {})}
            return {"ok": True, "message": _r.message,
                    "extra": getattr(_r, "extra", {})}
        if device == "drone":
            if action == "takeoff":
                return inst.takeoff()
            if action == "land":
                return inst.land()
            if action == "move":
                return inst.move(params["direction"], params["distance"])
            if action == "turn":
                return inst.turn(params["angle"])
        if device == "drone_cloud":
            # 方案①厂商云：指令透传厂商云 API（L8：不可用 → ok=False 不 crash）
            return inst.control(action, params)
        if device == "drone_relay":
            # 方案②自建中继：指令经公网 broker 下发（drone 侧执行后回传遥测）
            ok = inst.publish("drone/command", {
                "action": action, "params": params, "ts": time.time()})
            if not ok:
                return {"ok": False, "error": "自建中继不可用（broker 未连接）"}
            return {"ok": True, "relay": True,
                    "action": action, "params": params,
                    "telemetry": self._relay_telemetry or None}
        if device == "phone":
            if action == "open_app":
                return inst.open_app(params["pkg"])
            if action == "tap":
                return inst.tap(params["x"], params["y"])
            if action == "swipe":
                return inst.swipe(params["x1"], params["y1"],
                                  params["x2"], params["y2"])
            if action == "keyevent":
                return inst.keyevent(params["code"])
        if device == "fan":
            # [2026-09-11 呼吸控制通路专项] 控制下行：呼吸风扇 PWM 转速
            if action == "set_speed":
                return inst.set_speed(params["pwm"])
        return {"ok": False, "error": "未知控制"}

    def _audit_append(self, device: str, action: str, params: Dict[str, Any],
                      ok: bool, reason: Optional[str] = None) -> None:
        with self._lock:
            self._audit.append({
                "ts": round(time.time(), 2), "device": device, "action": action,
                "params": dict(params), "ok": ok, "reason": reason,
            })
            if len(self._audit) > 200:
                self._audit = self._audit[-200:]

    def get_audit(self) -> List[Dict[str, Any]]:
        return list(self._audit)

    # ── 激活报告（L13）──

    def get_activation_report(self) -> Dict[str, Any]:
        scan = self.scan_devices()
        return {
            "gateway": {"enabled": bool(self._cfg.get("enabled", False)),
                        "device_count": len(self._devices)},
            "channels": scan["channels"],
            "devices": scan["devices"],
            "audit_count": len(self._audit),
            "last_controls": self._audit[-5:],
        }

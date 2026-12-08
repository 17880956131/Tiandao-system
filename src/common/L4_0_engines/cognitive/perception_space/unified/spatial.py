# -*- coding: utf-8 -*-
"""
spatial — 统一感知空间的 5 个物理通道实现

对应 space/__init__.py 的架构声明（P231 §3.3 缺陷 B / §5.2-2）:
  视觉 128D / 听觉 64D / 触觉 64D / 本体 64D / 镜像 128D

设计约束:
  - L8 优雅降级: 任一硬件/依赖库缺失时 _available=False，open() 返回 False，
    read()/extract_features() 返回安全零值或 None，绝不抛异常。
  - ⛔ 不做自我截屏: 不使用 mss / pyautogui / pillow-grab 抓取桌面。
    视觉通道只允许使用物理摄像头 (cv2.VideoCapture)。
  - 诚实标注: 无硬件就不造数据 (None/0)，不伪造读数。

接口契约 (由 core.UnifiedPerceptionSpace 消费):
  vision : open() close() read()->frame|None  extract_features(frame)->128D
  audio  : open() close() read_chunk() get_level() _available  extract_features()->64D
  haptic : open() close() _available  extract_features()->64D
  proprio: open() close() _available _psutil  extract_features()->64D
  mirror : open() close() available(property) attach() set_active() extract_features()->128D
"""


from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np
import logging
_logger = logging.getLogger(__name__)

__all__ = [
    "WorkspaceTool",
    "_AudioChannel",
    "_HapticChannel",
    "_ProprioChannel",
    "_VisionChannel",
    "_WorkspaceMirrorChannel",
]


class WorkspaceTool:
    """工作空间工具（输出侧）。

    ⛔ 不是感知输入；禁止用于自我截屏。仅作为镜像通道 attach() 的挂接对象占位，
    真实"工作空间虚拟屏"由上层 AVS 注入（set_snapshot）。
    """

    def __init__(self, name: str = "workspace"):
        self.name = name
        self.active = False

    def __repr__(self) -> str:
        return f"WorkspaceTool(name={self.name!r}, active={self.active})"


class _ChannelBase:
    """通道基类：统一 open/close 与可用性语义（L8 优雅降级）。"""

    dim = 0

    def __init__(self):
        self._available = False
        self._opened = False

    def open(self) -> bool:
        self._opened = self._available
        return self._available

    def close(self):
        self._opened = False

    @property
    def available(self) -> bool:
        return self._available

    @staticmethod
    def _zeros(dim: int) -> np.ndarray:
        return np.zeros(dim, dtype=np.float32)

    @staticmethod
    def _unit(v: Any) -> float:
        try:
            return max(0.0, min(1.0, float(v)))
        except Exception as e:
            _logger.warning("_unit 执行失败: %s", e)
            return 0.0


class _VisionChannel(_ChannelBase):
    """视觉通道 — 物理摄像头 (cv2.VideoCapture) → 128D。

    ⛔ 只允许物理摄像头；不做任何桌面截屏（不 import mss/pyautogui/pillow-grab）。
    无摄像头或 cv2 缺失时降级为"盲感知模式"（read()→None，特征全零）。
    """

    dim = 128

    def __init__(self):
        super().__init__()
        self._cv2 = None
        self._cap = None

    def open(self) -> bool:
        if os.environ.get("TIANDAO_SKIP_HW_DETECT") == "1":
            self._available = False
            return False
        try:
            import cv2
            cap = cv2.VideoCapture(0)
            if cap is not None and cap.isOpened():
                self._cv2 = cv2
                self._cap = cap
                self._available = True
            else:
                self._available = False
        except Exception as e:
            _logger.debug("open 执行失败: %s", e)
            self._available = False
        self._opened = self._available
        return self._available

    def close(self):
        try:
            if self._cap is not None:
                self._cap.release()
        except Exception as e:
            _logger.warning("close 执行失败: %s", e)
        self._cap = None
        self._available = False
        self._opened = False

    def read(self) -> Optional[Any]:
        if not self._opened or self._cap is None:
            return None
        try:
            ok, frame = self._cap.read()
            return frame if ok else None
        except Exception as e:
            _logger.warning("read 执行失败: %s", e)
            return None

    def extract_features(self, frame: Any = None) -> np.ndarray:
        """从单帧提取 128D 视觉特征。亮度=[31]/对比度=[32]/轮廓数=[35]（归一化）。"""
        vec = self._zeros(self.dim)
        if frame is None or self._cv2 is None:
            return vec
        try:
            cv2 = self._cv2
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            vec[31] = float(gray.mean()) / 255.0
            vec[32] = float(gray.std()) / 255.0
            edges = cv2.Canny(gray, 60, 160)
            contours = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            vec[35] = self._unit(len(contours) / 50.0)
        except Exception as e:
            _logger.debug("extract_features 执行失败: %s", e)
            return vec
        return vec


class _AudioChannel(_ChannelBase):
    """听觉通道 — 麦克风 (sounddevice) → 64D。

    无麦克风或依赖缺失时降级（_available=False，level=0，特征全零）。
    """

    dim = 64

    def __init__(self):
        super().__init__()
        self._sd = None
        self._np = None
        self._chunk = None
        self._level = 0.0

    def open(self) -> bool:
        if os.environ.get("TIANDAO_SKIP_HW_DETECT") == "1":
            self._available = False
            return False
        try:
            import numpy as _np
            import sounddevice as sd
            self._np = _np
            self._sd = sd
            self._available = True
        except Exception as e:
            _logger.debug("open 执行失败: %s", e)
            self._available = False
        self._opened = self._available
        return self._available

    def close(self):
        self._sd = None
        self._chunk = None
        self._level = 0.0
        self._available = False
        self._opened = False

    def read_chunk(self) -> Optional[np.ndarray]:
        if not self._opened or self._sd is None or self._np is None:
            return None
        try:
            rec = self._sd.rec(1024, samplerate=16000, channels=1, dtype="float32")
            self._sd.wait()
            self._chunk = rec.reshape(-1)
            return self._chunk
        except Exception as e:
            _logger.warning("read_chunk 执行失败: %s", e)
            return None

    def get_level(self) -> float:
        if self._chunk is None or self._np is None:
            self._level = 0.0
        else:
            try:
                self._level = float(self._np.abs(self._chunk).mean())
            except Exception as e:
                _logger.warning("get_level 执行失败: %s", e)
                self._level = 0.0
        return self._level

    def extract_features(self) -> np.ndarray:
        vec = self._zeros(self.dim)
        if self._chunk is None or self._np is None:
            return vec
        try:
            vec[0] = self._unit(float(self._np.abs(self._chunk).mean()))
        except Exception as e:
            _logger.debug("extract_features 执行失败: %s", e)
            return vec
        return vec


class _HapticChannel(_ChannelBase):
    """触觉通道 — 鼠标/触控板 (pynput) → 64D。

    [0] x/屏宽  [1] y/屏高  [2] 移动速率(归一化)。
    无输入设备或依赖缺失时降级（_available=False，特征全零）。
    """

    dim = 64

    def __init__(self):
        super().__init__()
        self._mouse = None
        self._last = None
        self._screen = None

    def open(self) -> bool:
        if os.environ.get("TIANDAO_SKIP_HW_DETECT") == "1":
            self._available = False
            return False
        try:
            from pynput import mouse
            self._mouse = mouse.Controller()
            self._last = self._mouse.position
            self._screen = self._screen_size()
            self._available = True
        except Exception as e:
            _logger.debug("open 执行失败: %s", e)
            self._available = False
        self._opened = self._available
        return self._available

    def close(self):
        self._mouse = None
        self._last = None
        self._available = False
        self._opened = False

    @staticmethod
    def _screen_size():
        try:
            import ctypes
            user32 = ctypes.windll.user32
            return (float(user32.GetSystemMetrics(0) or 1920),
                    float(user32.GetSystemMetrics(1) or 1080))
        except Exception as e:
            _logger.warning("_screen_size 执行失败: %s", e)
            return (1920.0, 1080.0)

    def extract_features(self) -> np.ndarray:
        vec = self._zeros(self.dim)
        if not self._available or self._mouse is None:
            return vec
        try:
            x, y = self._mouse.position
            sw, sh = self._screen or (1920.0, 1080.0)
            vec[0] = self._unit(x / (sw or 1.0))
            vec[1] = self._unit(y / (sh or 1.0))
            if self._last is not None:
                dx, dy = x - self._last[0], y - self._last[1]
                vec[2] = self._unit((dx * dx + dy * dy) ** 0.5 / 100.0)
            self._last = (x, y)
        except Exception as e:
            _logger.debug("extract_features 执行失败: %s", e)
            return vec
        return vec


class _ProprioChannel(_ChannelBase):
    """本体通道 — CPU/内存/磁盘/温度/电池/风扇 (psutil) → 64D。

    向量契约（由 core.describe() 消费）:
      [0] cpu_pct/100   [1] mem_pct/100   [2] disk_pct/100
      [5] temp_c/100    [6] battery_pct/100   [7] fan_norm

    psutil 为纯软件只读探测（不开设备），构造即尽力探测，便于 tick()/describe() 直接可用。
    风扇维度 (D3/D4) 采集侧未接入 → 0.0，不伪造（由 set_fan_norm() 预留回填接口）。
    """

    dim = 64

    def __init__(self):
        super().__init__()
        self._psutil = None
        self._fan_norm = 0.0
        self._probe()

    def _probe(self):
        try:
            if os.name == "nt":
                # [P515 修复] Windows 去 psutil（Job Object 下可触发静默退出/崩溃）：
                # 探测改 ctypes 内存直读，不加载 psutil、不调 cpu_percent。
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                self._psutil = None
                _st = _w32.mem_status()
                self._available = _st is not None
                return
            import psutil
            self._psutil = psutil
            psutil.cpu_percent(interval=None)
            self._available = True
        except Exception as e:
            _logger.debug("_probe 执行失败: %s", e)
            self._psutil = None
            self._available = False

    def open(self) -> bool:
        if not self._available:
            self._probe()
        self._opened = self._available
        return self._available

    def close(self):
        self._opened = False

    def set_fan_norm(self, norm: Optional[float]):
        """供 D3/D4 呼吸采集侧回填风扇归一化转速 ∈ [0,1]；None 表示无数据。"""
        self._fan_norm = 0.0 if norm is None else self._unit(norm)

    @staticmethod
    def _pct(v: Any) -> float:
        try:
            return max(0.0, min(100.0, float(v)))
        except Exception as e:
            _logger.warning("_pct 执行失败: %s", e)
            return 0.0

    def _read_temp_c(self) -> Optional[float]:
        if os.name == "nt":
            # [P515 修复] Windows 去 psutil（Job Object 下可触发静默退出）；
            # 温度非进程/内存类，保守 None。
            return None
        try:
            temps = self._psutil.sensors_temperatures()
        except Exception as e:
            _logger.warning("_read_temp_c 执行失败: %s", e)
            return None
        if not temps:
            return None
        for key in ("coretemp", "k10temp", "cpu_thermal", "acpitz"):
            for entry in temps.get(key, []) or []:
                cur = getattr(entry, "current", None)
                if cur is not None:
                    return float(cur)
        for entries in temps.values():
            for entry in entries or []:
                cur = getattr(entry, "current", None)
                if cur is not None:
                    return float(cur)
        return None

    def _read_battery_pct(self) -> Optional[float]:
        if os.name == "nt":
            # [P515 修复] Windows ctypes 直读电池（去 psutil）
            try:
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _b = _w32.battery_status()
                if _b and _b[1] not in (0xFF, 128) and _b[2] != 255:
                    return float(_b[2])
                return None
            except Exception as e:
                _logger.debug("_read_battery_pct 执行失败: %s", e)
                return None
        try:
            batt = self._psutil.sensors_battery()
        except Exception as e:
            _logger.debug("_read_battery_pct 执行失败: %s", e)
            return None
        if batt is None:
            return None
        try:
            return float(batt.percent)
        except Exception as e:
            _logger.debug("_read_battery_pct 执行失败: %s", e)
            return None

    def extract_features(self) -> np.ndarray:
        vec = self._zeros(self.dim)
        if not self._available:
            return vec
        try:
            if os.name == "nt":
                # [P515 修复] Windows ctypes 直读内存（去 psutil）
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                vec[0] = 0.0  # CPU 非进程/内存类，Windows 保守 0
                vec[1] = self._pct(_st[2]) / 100.0 if _st else 0.0
            elif self._psutil is not None:
                psutil = self._psutil
                vec[0] = self._pct(psutil.cpu_percent(interval=None)) / 100.0
                vec[1] = self._pct(psutil.virtual_memory().percent) / 100.0
            try:
                if os.name != "nt" and self._psutil is not None:
                    root = os.path.abspath(os.sep)
                    vec[2] = self._pct(self._psutil.disk_usage(root).percent) / 100.0
            except Exception as e:
                _logger.debug("extract_features 执行失败: %s", e)
            temp = self._read_temp_c()
            if temp is not None:
                vec[5] = self._unit(temp / 100.0)
            batt = self._read_battery_pct()
            if batt is not None:
                vec[6] = self._pct(batt) / 100.0
            vec[7] = self._unit(self._fan_norm)
        except Exception as e:
            _logger.debug("extract_features 执行失败: %s", e)
            return vec
        return vec


class _WorkspaceMirrorChannel(_ChannelBase):
    """镜像通道 — 工作空间虚拟屏反馈 → 128D。

    "工作空间"是输出工具，不是感知输入:
      - 默认未挂接 → available=False，extract_features() 全零，describe() 输出"未激活"。
      - attach(avs) + set_active(True) 后才标记可用。
      - 本类不抓屏；镜像特征由工作空间侧主动回填 (set_snapshot)。
    """

    dim = 128

    def __init__(self):
        super().__init__()
        self._avs = None
        self._active = False
        self._snapshot = None

    def open(self) -> bool:
        self._opened = self.available
        return self._opened

    def close(self):
        self._active = False
        self._opened = False

    def attach(self, avs: Any):
        self._avs = avs
        return self

    def set_active(self, flag: bool):
        self._active = bool(flag)
        return self.available

    def set_snapshot(self, snapshot: Optional[dict]):
        self._snapshot = snapshot

    @property
    def available(self) -> bool:
        return bool(self._avs is not None and self._active)

    def extract_features(self) -> np.ndarray:
        vec = self._zeros(self.dim)
        if not self.available or self._snapshot is None:
            return vec
        try:
            snap = self._snapshot
            vec[24] = self._unit(snap.get("left_ratio", 0.0))
            vec[25] = self._unit(snap.get("right_ratio", 0.0))
            vec[27] = self._unit(snap.get("edge_density", 0.0))
            vec[28] = self._unit(snap.get("text_density", 0.0))
            vec[29] = self._unit(snap.get("changed", 0.0))
        except Exception as e:
            _logger.debug("extract_features 执行失败: %s", e)
            return vec
        return vec

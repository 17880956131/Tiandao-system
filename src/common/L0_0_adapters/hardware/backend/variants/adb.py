# -*- coding: utf-8 -*-
"""
ADB Android 设备后端

支持 Android 设备的 ADB 控制（通过 adb CLI，subprocess 调用）。
无真实 adb/设备时由调用方以 mock 驱动（指向假 adb 可执行）跑通逻辑。
"""

from typing import Optional, List, TYPE_CHECKING

import logging
import shutil
import subprocess

from .adb_governance_mixin import ADBGovernanceMixin

logger = logging.getLogger("ADBBackend")

try:
    from ...device_factory import BaseDeviceBackend, DeviceInfo, DeviceType, DeviceConnectionType
except ImportError:
    BaseDeviceBackend = object
    DeviceInfo = None
    DeviceType = None
    DeviceConnectionType = None

if TYPE_CHECKING:
    from ...device_factory import BaseDeviceBackend, DeviceInfo, DeviceType, DeviceConnectionType


class ADBBackend(ADBGovernanceMixin, BaseDeviceBackend):
    """Android 设备 ADB 后端"""

    def __init__(self, device_id: Optional[str] = None, adb_path: str = "adb"):
        super().__init__(device_id)
        self._adb_path = adb_path
        self._connected = False
        self._last_error: Optional[str] = None

    # ── 底层命令执行（可在测试中以 mock adb 可执行替换 _adb_path） ──

    def _run(self, args: List[str], timeout: int = 15, allow_fail: bool = False):
        """执行 adb 命令；失败记录错误。allow_fail=True 时不抛异常。"""
        cmd = [self._adb_path] + args
        try:
            r = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout,
            )
            if r.returncode != 0 and not allow_fail:
                self._last_error = (r.stderr or r.stdout or "").strip()[:200]
                logger.warning("adb 命令失败(%s): %s", " ".join(cmd)[:120],
                               self._last_error)
            return r
        except FileNotFoundError:
            self._last_error = f"adb 可执行不存在: {self._adb_path}"
            logger.warning("%s", self._last_error)
            return None
        except subprocess.TimeoutExpired:
            self._last_error = f"adb 命令超时: {' '.join(cmd)[:120]}"
            logger.warning("%s", self._last_error)
            return None

    def _s(self) -> List[str]:
        """返回 -s device_id 前缀（指定设备时）。"""
        return ["-s", self.device_id] if self.device_id else []

    def _devices(self) -> List[str]:
        """解析 `adb devices` 输出中的设备序列号（在线）。"""
        r = self._run(["devices"], allow_fail=True)
        if not r or r.returncode != 0:
            return []
        out = []
        for line in (r.stdout or "").splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2 and parts[1].strip() in ("device", "unauthorized"):
                out.append(parts[0].strip())
        return out

    # ── 连接生命周期 ──

    def connect(self) -> bool:
        """连接设备：network 设备 adb connect；USB 设备检查出现在 devices 列表。"""
        if self.is_connected():
            self._connected = True
            return True
        if self.device_id and ":" in self.device_id:
            r = self._run(["connect", self.device_id], allow_fail=True)
            self._connected = bool(r and r.returncode == 0 and "connected" in (r.stdout or "").lower())
        else:
            # USB 设备：确认设备在线即视为已连接
            self._connected = bool(self.device_id and self.device_id in self._devices())
        if not self._connected:
            logger.info("ADB connect 失败: device=%s err=%s", self.device_id, self._last_error)
        return self._connected

    def disconnect(self) -> bool:
        """断开连接（network 设备 adb disconnect；USB 设备仅置位）。"""
        if self.device_id and ":" in self.device_id:
            r = self._run(["disconnect", self.device_id], allow_fail=True)
            if r and r.returncode == 0:
                self._connected = False
                return True
            return False
        self._connected = False
        return True

    def is_connected(self) -> bool:
        """检查连接状态：有 device_id 则实时查 devices 列表。"""
        if self._connected and self.device_id:
            # 已连接时也做一次轻量存活校验（设备可能掉线）
            if self.device_id in self._devices():
                return True
            self._connected = False
            return False
        if not self.device_id:
            return False
        return self.device_id in self._devices()

    # ── 输入与截图 ──

    def get_screenshot(self, timeout: int = 10):
        """获取截图：`adb exec-out screencap -p` 返回 PNG bytes，失败返回 None。"""
        try:
            rb = subprocess.run(
                [self._adb_path] + self._s() + ["exec-out", "screencap", "-p"],
                capture_output=True, timeout=timeout,
            )
            if rb.returncode == 0 and rb.stdout:
                return rb.stdout
            self._last_error = (rb.stderr or rb.stdout or b"").decode("utf-8", "replace")[:200]
            logger.warning("adb 截图失败: %s", self._last_error)
            return None
        except FileNotFoundError:
            self._last_error = f"adb 可执行不存在: {self._adb_path}"
            logger.warning("%s", self._last_error)
            return None
        except subprocess.TimeoutExpired:
            self._last_error = "adb 截图超时"
            logger.warning("%s", self._last_error)
            return None

    def get_current_app(self) -> str:
        """获取当前前台应用包名（失败返回空串）。"""
        r = self._run(self._s() + ["shell", "dumpsys", "activity", "activities"], allow_fail=True)
        if not r or r.returncode != 0:
            return ""
        for line in (r.stdout or "").splitlines():
            if "mResumedActivity" in line or "topResumedActivity" in line:
                parts = line.split()
                for i, p in enumerate(parts):
                    if "/" in p:
                        return p.split("/")[0].strip()
        return ""

    def tap(self, x: int, y: int):
        """点击 (x,y)。"""
        return self._run(self._s() + ["shell", "input", "tap", str(int(x)), str(int(y))], allow_fail=True)

    def swipe(self, start_x: int, start_y: int, end_x: int, end_y: int, duration_ms: int = 300):
        """滑动。"""
        return self._run(
            self._s() + ["shell", "input", "swipe",
                         str(int(start_x)), str(int(start_y)),
                         str(int(end_x)), str(int(end_y)), str(int(duration_ms))],
            allow_fail=True,
        )

    def type_text(self, text: str):
        """输入文本（空格转 %s，规避 adb 参数切分）。"""
        safe = text.replace(" ", "%s")
        return self._run(self._s() + ["shell", "input", "text", safe], allow_fail=True)

    def back(self):
        """返回键（KEYCODE_BACK=4）。"""
        return self._run(self._s() + ["shell", "input", "keyevent", "4"], allow_fail=True)

    def home(self):
        """主页键（KEYCODE_HOME=3）。"""
        return self._run(self._s() + ["shell", "input", "keyevent", "3"], allow_fail=True)

    def launch_app(self, app_name: str) -> bool:
        """启动应用：app_name 为包名时用 monkey 拉起；否则尝试 am start。"""
        if not app_name:
            return False
        r = self._run(
            self._s() + ["shell", "monkey", "-p", app_name, "1"], allow_fail=True,
        )
        if r and r.returncode == 0:
            return True
        r2 = self._run(
            self._s() + ["shell", "am", "start", "-n", app_name], allow_fail=True,
        )
        return bool(r2 and r2.returncode == 0)

    def get_device_info(self) -> DeviceInfo:
        """获取设备信息。"""
        return DeviceInfo(
            device_id=self.device_id or "unknown",
            device_type=DeviceType.ADB,
            connection_type=DeviceConnectionType.USB,
            name="Android Device",
            platform="android",
        )

    def list_devices(self) -> List[DeviceInfo]:
        """列出在线设备。"""
        out = []
        for did in self._devices():
            out.append(DeviceInfo(
                device_id=did,
                device_type=DeviceType.ADB,
                connection_type=DeviceConnectionType.USB,
                name="Android Device",
                platform="android",
            ))
        return out

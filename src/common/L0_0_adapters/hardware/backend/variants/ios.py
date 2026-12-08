# -*- coding: utf-8 -*-
"""
iOS 设备后端（通过 idb — iOS 调试桥 CLI）

支持 iOS 设备的 idb 控制（subprocess 调用）。
无真实 idb/设备时由调用方以 mock 驱动（指向假 idb 可执行）跑通逻辑。
"""

from typing import Optional, List, TYPE_CHECKING

import logging
import subprocess

logger = logging.getLogger("IOSBackend")

try:
    from ...device_factory import BaseDeviceBackend, DeviceInfo, DeviceType, DeviceConnectionType
except ImportError:
    BaseDeviceBackend = object
    DeviceInfo = None
    DeviceType = None
    DeviceConnectionType = None

if TYPE_CHECKING:
    from ...device_factory import BaseDeviceBackend, DeviceInfo, DeviceType, DeviceConnectionType


class IOSBackend(BaseDeviceBackend):
    """iOS 设备 idb 后端"""

    def __init__(self, device_id: Optional[str] = None, idb_path: str = "idb"):
        super().__init__(device_id)
        self._idb_path = idb_path
        self._connected = False
        self._last_error: Optional[str] = None

    # ── 底层命令执行（测试时可指向 mock idb 可执行） ──

    def _run(self, args: List[str], timeout: int = 15, allow_fail: bool = False):
        cmd = [self._idb_path] + args
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            if r.returncode != 0 and not allow_fail:
                self._last_error = (r.stderr or r.stdout or "").strip()[:200]
                logger.warning("idb 命令失败(%s): %s", " ".join(cmd)[:120], self._last_error)
            return r
        except FileNotFoundError:
            self._last_error = f"idb 可执行不存在: {self._idb_path}"
            logger.warning("%s", self._last_error)
            return None
        except subprocess.TimeoutExpired:
            self._last_error = f"idb 命令超时: {' '.join(cmd)[:120]}"
            logger.warning("%s", self._last_error)
            return None

    def _udid(self) -> List[str]:
        """设备限定参数：--udid <id>。"""
        return ["--udid", self.device_id] if self.device_id else []

    def _targets(self) -> List[str]:
        """解析 `idb list-targets` 输出中的设备 UDID。"""
        r = self._run(["list-targets"], allow_fail=True)
        if not r or r.returncode != 0:
            return []
        out = []
        for line in (r.stdout or "").splitlines():
            line = line.strip()
            if not line or line.startswith("Target"):
                continue
            parts = line.split()
            if parts:
                out.append(parts[0].strip())
        return out

    # ── 连接生命周期 ──

    def connect(self) -> bool:
        if self.is_connected():
            self._connected = True
            return True
        self._connected = bool(self.device_id and self.device_id in self._targets())
        if not self._connected:
            logger.info("idb connect 失败: device=%s err=%s", self.device_id, self._last_error)
        return self._connected

    def disconnect(self) -> bool:
        self._connected = False
        return True

    def is_connected(self) -> bool:
        if not self.device_id:
            return False
        present = self.device_id in self._targets()
        if not present:
            self._connected = False
        return present

    # ── 输入与截图 ──

    def get_screenshot(self, timeout: int = 10):
        """获取截图：`idb screenshot` 输出 PNG bytes，失败返回 None。"""
        try:
            rb = subprocess.run(
                [self._idb_path] + self._udid() + ["screenshot"],
                capture_output=True, timeout=timeout,
            )
            if rb.returncode == 0 and rb.stdout:
                return rb.stdout
            self._last_error = (rb.stderr or rb.stdout or b"").decode("utf-8", "replace")[:200]
            logger.warning("idb 截图失败: %s", self._last_error)
            return None
        except FileNotFoundError:
            self._last_error = f"idb 可执行不存在: {self._idb_path}"
            logger.warning("%s", self._last_error)
            return None
        except subprocess.TimeoutExpired:
            self._last_error = "idb 截图超时"
            logger.warning("%s", self._last_error)
            return None

    def get_current_app(self) -> str:
        """获取当前前台应用（返回空串表示未知）。"""
        return ""

    def tap(self, x: int, y: int):
        """点击：idb ui tap x y。"""
        return self._run(["ui", "tap", str(int(x)), str(int(y))] + self._udid(), allow_fail=True)

    def swipe(self, start_x: int, start_y: int, end_x: int, end_y: int, duration_ms: int = 300):
        """滑动：idb ui swipe x1 y1 x2 y2 --duration ms。"""
        return self._run(
            ["ui", "swipe", str(int(start_x)), str(int(start_y)),
             str(int(end_x)), str(int(end_y)), "--duration", str(int(duration_ms))] + self._udid(),
            allow_fail=True,
        )

    def type_text(self, text: str):
        """输入文本：idb ui text <text>。"""
        return self._run(["ui", "text", text] + self._udid(), allow_fail=True)

    def back(self):
        """返回（iOS 无实体返回键，模拟 key back）。"""
        return self._run(["ui", "key", "back"] + self._udid(), allow_fail=True)

    def home(self):
        """主页：idb ui key home。"""
        return self._run(["ui", "key", "home"] + self._udid(), allow_fail=True)

    def launch_app(self, app_name: str) -> bool:
        """启动应用：idb launch <bundle_id>。"""
        if not app_name:
            return False
        r = self._run(["launch", app_name] + self._udid(), allow_fail=True)
        return bool(r and r.returncode == 0)

    def get_device_info(self) -> DeviceInfo:
        return DeviceInfo(
            device_id=self.device_id or "unknown",
            device_type=DeviceType.IOS,
            connection_type=DeviceConnectionType.USB,
            name="iOS Device",
            platform="ios",
        )

    def list_devices(self) -> List[DeviceInfo]:
        out = []
        for did in self._targets():
            out.append(DeviceInfo(
                device_id=did,
                device_type=DeviceType.IOS,
                connection_type=DeviceConnectionType.USB,
                name="iOS Device",
                platform="ios",
            ))
        return out

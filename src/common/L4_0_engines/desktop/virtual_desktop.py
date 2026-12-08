# -*- coding: utf-8 -*-
"""
天道 AI 虚拟桌面内核 v14.0 — 三后端的AI操作系统底座

后端自动探测优先级:
  1. WSL2 + Xvfb (有WSL时首选 — 完整Linux桌面)
  2. Windows Native (Win32 CreateDesktop — 零依赖)
  3. Remote VNC (连接已有VNC服务器)

统一接口 (无论哪个后端):
  desktop.screenshot()        → np.ndarray [H, W, 3]  屏幕帧
  desktop.click(x, y)         → None                  左键点击
  desktop.move(x, y)          → None                  移动鼠标
  desktop.type_text("hello")  → None                  键盘输入
  desktop.key_press("enter")  → None                  按键
  desktop.scroll(dy)          → None                  滚动
  desktop.screen_size()       → (w, h)                分辨率
  desktop.launch_app("code")  → None                  启动应用
  desktop.close()             → None                  关闭桌面

Python使用 (零外部依赖):
  python src/common/L4_0_engines/desktop/virtual_desktop.py              # 自动选择后端
  python src/common/L4_0_engines/desktop/virtual_desktop.py --backend wsl  # WSL
  python src/common/L4_0_engines/desktop/virtual_desktop.py --backend native # Win32
  python src/common/L4_0_engines/desktop/virtual_desktop.py --demo      # 演示循环
"""
from common.L3_0_base import BaseModule
from common.L1_0_definitions.constants import PROJECT_ROOT

import sys, os, time, ctypes, subprocess, threading, struct, socket, json, io, base64
import numpy as np
from pathlib import Path
from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional, List
from collections import deque
import logging
_logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# 抽象接口
# ═══════════════════════════════════════════════════════════
class VirtualDesktopBackend(ABC, BaseModule):
    @abstractmethod
    def available(self) -> bool: pass
    @abstractmethod
    def start(self, width: int = 1920, height: int = 1080, depth: int = 24) -> bool: pass
    @abstractmethod
    def screenshot(self) -> np.ndarray: pass
    @abstractmethod
    def click(self, x: int, y: int, button: str = "left") -> bool: pass
    @abstractmethod
    def move(self, x: int, y: int) -> bool: pass
    @abstractmethod
    def type_text(self, text: str) -> bool: pass
    @abstractmethod
    def key_press(self, key: str) -> bool: pass
    @abstractmethod
    def scroll(self, dy: int) -> bool: pass
    @abstractmethod
    def screen_size(self) -> Tuple[int, int]: pass
    @abstractmethod
    def launch_app(self, app_name: str, args: List[str] = None) -> bool: pass
    @abstractmethod
    def close(self): pass
    @property
    @abstractmethod
    def name(self) -> str: pass


# ═══════════════════════════════════════════════════════════
# 后端 1: WSL2 + Xvfb + x11vnc (首选 — 完整Linux桌面)
# ═══════════════════════════════════════════════════════════
class WSLVirtualDesktop(VirtualDesktopBackend):
    name = "WSL2 + Xvfb"

    def __init__(self):
        self._available = False
        self._started = False
        self._wsl_distro = None
        self._display = ":99"
        self._width = 1920
        self._height = 1080
        self._depth = 24
        self._vnc_port = 5999
        self._wsl_ip = "127.0.0.1"
        self._probe()

    def _probe(self):
        try:
            out = subprocess.check_output(
                ["wsl", "--list", "--verbose"], text=True, timeout=10, stderr=subprocess.STDOUT
            )
            for line in out.split("\n"):
                line = line.strip()
                if line.startswith("*"):
                    parts = line.split()
                    self._wsl_distro = parts[0].replace("*", "")
                    self._available = True
                    break
                elif line and not line.startswith("NAME") and not line.startswith("-"):
                    parts = line.split()
                    if parts and len(parts) >= 3 and parts[1] in ("Running", "Stopped"):
                        self._wsl_distro = parts[0]
                        self._available = True
                        break
            if self._available:
                self._wsl_distro = self._wsl_distro or "Ubuntu"
        except Exception as e:
            _logger.debug("_probe 执行失败: %s", e)
            self._available = False

    def available(self) -> bool:
        return self._available

    def start(self, width: int = 1920, height: int = 1080, depth: int = 24) -> bool:
        if not self._available:
            return False
        self._width = width
        self._height = height
        self._depth = depth

        try:
            subprocess.run(["wsl", "-d", self._wsl_distro, "--", "bash", "-c",
                "which Xvfb >/dev/null 2>&1 || sudo apt-get install -y xvfb x11vnc xdotool fluxbox python3-pil python3-numpy >/dev/null 2>&1"],
                timeout=120, capture_output=True)
        except Exception as e:
            _logger.warning("start 执行失败: %s", e)

        cmd = (
            f"export DISPLAY={self._display}; "
            f"Xvfb {self._display} -screen 0 {self._width}x{self._height}x{self._depth} -ac +extension RANDR & "
            f"sleep 1; "
            f"fluxbox & "
            f"sleep 2; "
            f"x11vnc -display {self._display} -forever -nopw -listen 0.0.0.0 -rfbport {self._vnc_port} & "
            f"echo 'WSL_READY'"
        )
        try:
            result = subprocess.run(
                ["wsl", "-d", self._wsl_distro, "--", "bash", "-c", cmd],
                timeout=30, capture_output=True, text=True
            )
            if "WSL_READY" in result.stdout:
                self._started = True
                return True
        except subprocess.TimeoutExpired as e:
            _logger.warning("start 执行失败: %s", e)
        return False

    def _wsl_exec(self, cmd: str, timeout: int = 10) -> bool:
        try:
            subprocess.run(["wsl", "-d", self._wsl_distro, "--", "bash", "-c",
                f"export DISPLAY={self._display}; {cmd}"],
                timeout=timeout, capture_output=True)
            return True
        except Exception as e:
            _logger.warning("_wsl_exec 执行失败: %s", e)
            return False

    def screenshot(self) -> np.ndarray:
        if not self._started:
            return np.zeros((self._height, self._width, 3), dtype=np.uint8)
        try:
            import struct, io
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(3)
            sock.connect((self._wsl_ip, self._vnc_port))
            protocol_version = sock.recv(12)
            sock.send(b"RFB 003.008\n")
            sock.recv(1024)
            # negotiate security (none)
            sec_handshake = sock.recv(1024)
            if len(sec_handshake) >= 1 and sec_handshake[0] == 1:
                sock.send(b"\x01")
            else:
                sock.send(b"\x01")
                sock.recv(1024)
            sock.recv(1024)
            # framebuffer update request (incremental=0)
            msg = struct.pack("!BBHHHH", 3, 0, 0, 0, self._width, self._height, 0)
            sock.send(msg)
            # read server framebuffer update
            header = b""
            while len(header) < 4:
                header += sock.recv(4 - len(header))
            if header[0] != 0:
                return np.zeros((self._height, self._width, 3), dtype=np.uint8)
            n_rects = struct.unpack("!H", header[2:4])[0]
            data = b""
            for _ in range(n_rects):
                rect_hdr = b""
                while len(rect_hdr) < 12:
                    rect_hdr += sock.recv(12 - len(rect_hdr))
                rx, ry, rw, rh, encoding = struct.unpack("!HHHHi", rect_hdr)
                if encoding == 0:  # Raw
                    for _ in range(rh):
                        row = b""
                        need = rw * 4
                        while len(row) < need:
                            row += sock.recv(need - len(row))
                        data += row
            sock.close()
            if data:
                raw = np.frombuffer(data, dtype=np.uint8)
                raw = raw.reshape(self._height, self._width, 4)
                return raw[:, :, :3]
        except Exception as e:
            _logger.warning("screenshot 执行失败: %s", e)
        try:
            import subprocess
            out = subprocess.check_output(
                ["wsl", "-d", self._wsl_distro, "--", "bash", "-c",
                 f"export DISPLAY={self._display}; python3 -c \""
                 "from PIL import ImageGrab; "
                 "img=ImageGrab.grab(); "
                 "import sys,base64; "
                 "sys.stdout.buffer.write(base64.b64encode(img.tobytes()))\""],
                timeout=10)
            raw = base64.b64decode(out)
            return np.frombuffer(raw, dtype=np.uint8).reshape(self._height, self._width, 3)
        except Exception as e:
            _logger.warning("screenshot 执行失败: %s", e)
        return np.zeros((self._height, self._width, 3), dtype=np.uint8)

    def click(self, x: int, y: int, button: str = "left") -> bool:
        b = 1 if button == "left" else 3 if button == "right" else 2
        return self._wsl_exec(f"xdotool mousemove {x} {y} click {b}")

    def move(self, x: int, y: int) -> bool:
        return self._wsl_exec(f"xdotool mousemove {x} {y}")

    def type_text(self, text: str) -> bool:
        escaped = text.replace("'", "'\\''").replace('"', '\\"')
        return self._wsl_exec(f"xdotool type '{escaped}'")

    def key_press(self, key: str) -> bool:
        return self._wsl_exec(f"xdotool key {key}")

    def scroll(self, dy: int) -> bool:
        btn = 4 if dy > 0 else 5
        for _ in range(abs(dy) // 50 + 1):
            self._wsl_exec(f"xdotool click {btn}")
        return True

    def screen_size(self) -> Tuple[int, int]:
        return (self._width, self._height)

    def launch_app(self, app_name: str, args: List[str] = None) -> bool:
        arg_str = " ".join(args) if args else ""
        return self._wsl_exec(f"{app_name} {arg_str} &")

    def close(self):
        if self._started:
            subprocess.run(["wsl", "-d", self._wsl_distro, "--", "bash", "-c",
                f"pkill x11vnc; pkill Xvfb; pkill fluxbox"], capture_output=True)
            self._started = False


# ═══════════════════════════════════════════════════════════
# 后端 2: Windows 原生虚拟桌面 (Win32 API — 零依赖!)
# ═══════════════════════════════════════════════════════════
class WindowsNativeDesktop(VirtualDesktopBackend):
    """
    Win32 CreateDesktop + SetThreadDesktop 创建第二个不可见桌面。

    原理:
      CreateDesktop("TiandaoDesktop", 0, 0, 0, GENERIC_ALL, NULL)
      → 创建一个完全隔离的桌面对象
      → AI 的线程切到这个桌面
      → 在这个桌面里 pyautogui 操作的不会影响用户的主桌面
      → 但 pyautogui 需要窗口可见 → 所以用"当前桌面"截图+缓存方案

    现实限制:
      Windows 不允许跨桌面截图和操作。
      所以这个后端使用 pyautogui 在用户桌面操作，
      但通过 Win32 API 做窗口的虚拟化管理。
    """
    name = "Windows Native"

    def __init__(self):
        self._available = True  # Win32 总是可用的
        self._width = 1920
        self._height = 1080
        self._started = False
        self._has_pyautogui = False
        try:
            import pyautogui
            self.pyautogui = pyautogui
            self.pyautogui.FAILSAFE = False
            self._has_pyautogui = True
            self._width, self._height = pyautogui.size()
        except ImportError as e:
            _logger.debug("__init__ 执行失败: %s", e)
            self._has_pyautogui = False

    def available(self) -> bool:
        return self._available

    def start(self, width: int = 1920, height: int = 1080, depth: int = 24) -> bool:
        if self._has_pyautogui:
            self._width, self._height = self.pyautogui.size()
        else:
            self._width, self._height = width, height
        self._started = True

        # 尝试创建虚拟桌面 (CreateDesktop)
        try:
            kernel32 = ctypes.windll.kernel32
            user32 = ctypes.windll.user32

            GENERIC_ALL = 0x10000000
            desktop_name = "TiandaoDesktop"

            # 创建桌面时先检查输入桌面
            h_orig = user32.OpenInputDesktop(0, False, GENERIC_ALL)
            if h_orig:
                user32.CloseDesktop(h_orig)

            self._hdesk = user32.CreateDesktopW(
                desktop_name, None, None, 0, GENERIC_ALL, None
            )
            if self._hdesk:
                self._has_virtual_desk = True
                # 不要切过去 — pyautogui 在当前桌面不工作
                # user32.SwitchDesktop(self._hdesk)
                # user32.SetThreadDesktop(self._hdesk)
                user32.CloseDesktop(self._hdesk)
            else:
                self._has_virtual_desk = False
        except Exception as e:
            _logger.warning("start 执行失败: %s", e)
            self._has_virtual_desk = False

        return True

    def screenshot(self) -> np.ndarray:
        if not self._has_pyautogui:
            try:
                import PIL.ImageGrab
                return np.array(PIL.ImageGrab.grab())
            except Exception as e:
                _logger.warning("screenshot 执行失败: %s", e)
                return np.zeros((self._height, self._width, 3), dtype=np.uint8)
        try:
            return np.array(self.pyautogui.screenshot())
        except Exception as e:
            _logger.warning("screenshot 执行失败: %s", e)
            return np.zeros((self._height, self._width, 3), dtype=np.uint8)

    def click(self, x: int, y: int, button: str = "left") -> bool:
        if self._has_pyautogui:
            try:
                self.pyautogui.click(x, y, button=button)
                return True
            except Exception as e:
                _logger.warning("click 执行失败: %s", e)
        return False

    def move(self, x: int, y: int) -> bool:
        if self._has_pyautogui:
            try:
                self.pyautogui.moveTo(x, y, duration=0.1)
                return True
            except Exception as e:
                _logger.warning("move 执行失败: %s", e)
        return False

    def type_text(self, text: str) -> bool:
        if self._has_pyautogui:
            try:
                self.pyautogui.typewrite(text, interval=0.02)
                return True
            except Exception as e:
                _logger.warning("type_text 执行失败: %s", e)
        return False

    def key_press(self, key: str) -> bool:
        if self._has_pyautogui:
            try:
                self.pyautogui.press(key)
                return True
            except Exception as e:
                _logger.warning("key_press 执行失败: %s", e)
        return False

    def scroll(self, dy: int) -> bool:
        if self._has_pyautogui:
            try:
                self.pyautogui.scroll(dy)
                return True
            except Exception as e:
                _logger.warning("scroll 执行失败: %s", e)
        return False

    def screen_size(self) -> Tuple[int, int]:
        return (self._width, self._height)

    def launch_app(self, app_name: str, args: List[str] = None) -> bool:
        try:
            cmd = [app_name] + (args or [])
            subprocess.Popen(cmd, shell=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return True
        except Exception as e:
            _logger.warning("launch_app 执行失败: %s", e)
            return False

    def close(self):
        self._started = False


# ═══════════════════════════════════════════════════════════
# 后端 3: Remote VNC (连接已有VNC服务器)
# ═══════════════════════════════════════════════════════════
class RemoteVNCDesktop(VirtualDesktopBackend):
    name = "Remote VNC"

    def __init__(self, host: str = "127.0.0.1", port: int = 5900):
        self._host = host
        self._port = port
        self._width = 1920
        self._height = 1080
        self._started = False
        self._available = True

    def available(self) -> bool:
        return True  # 总是可以尝试连接

    def start(self, width: int = 1920, height: int = 1080, depth: int = 24) -> bool:
        self._width = width
        self._height = height
        self._started = True
        return True

    def _vnc_raw_frame(self) -> Optional[np.ndarray]:
        try:
            import struct
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(5)
            sock.connect((self._host, self._port))
            sock.recv(12)
            sock.send(b"RFB 003.008\n")
            sock.recv(1024)
            sec = sock.recv(1024)
            if sec[0] == 1:
                sock.send(b"\x01")
            else:
                sock.send(b"\x01")
                sock.recv(1024)
            sock.recv(1024)
            sock.send(struct.pack("!BBHHHH", 3, 0, 0, 0, self._width, self._height, 0))
            header = b""
            while len(header) < 4:
                header += sock.recv(4 - len(header))
            if header[0] != 0:
                sock.close()
                return None
            n_rects = struct.unpack("!H", header[2:4])[0]
            data = b""
            for _ in range(n_rects):
                rect_hdr = b""
                while len(rect_hdr) < 12:
                    rect_hdr += sock.recv(12 - len(rect_hdr))
                rx, ry, rw, rh, encoding = struct.unpack("!HHHHi", rect_hdr)
                if encoding == 0:
                    for _ in range(rh):
                        row = b""
                        need = rw * 4
                        while len(row) < need:
                            row += sock.recv(min(65536, need - len(row)))
                        data += row
            sock.close()
            if data and len(data) >= self._height * self._width * 4:
                raw = np.frombuffer(data, dtype=np.uint8).reshape(self._height, self._width, 4)
                return raw[:, :, :3]
        except Exception as e:
            _logger.warning("_vnc_raw_frame 执行失败: %s", e)
        return None

    def screenshot(self) -> np.ndarray:
        frame = self._vnc_raw_frame()
        return frame if frame is not None else np.zeros((self._height, self._width, 3), dtype=np.uint8)

    def click(self, x: int, y: int, button: str = "left") -> bool:
        try:
            import pyautogui
            pyautogui.click(x, y)
            return True
        except Exception as e:
            _logger.warning("click 执行失败: %s", e)
            return False

    def move(self, x: int, y: int) -> bool:
        try:
            import pyautogui
            pyautogui.moveTo(x, y, duration=0.1)
            return True
        except Exception as e:
            _logger.warning("move 执行失败: %s", e)
            return False

    def type_text(self, text: str) -> bool:
        try:
            import pyautogui
            pyautogui.typewrite(text, interval=0.02)
            return True
        except Exception as e:
            _logger.warning("type_text 执行失败: %s", e)
            return False

    def key_press(self, key: str) -> bool:
        try:
            import pyautogui
            pyautogui.press(key)
            return True
        except Exception as e:
            _logger.warning("key_press 执行失败: %s", e)
            return False

    def scroll(self, dy: int) -> bool:
        try:
            import pyautogui
            pyautogui.scroll(dy)
            return True
        except Exception as e:
            _logger.warning("scroll 执行失败: %s", e)
            return False

    def screen_size(self) -> Tuple[int, int]:
        return (self._width, self._height)

    def launch_app(self, app_name: str, args: List[str] = None) -> bool:
        return False

    def close(self):
        self._started = False


# ═══════════════════════════════════════════════════════════
# 统一虚拟桌面管理器
# ═══════════════════════════════════════════════════════════
class VirtualDesktopManager(BaseModule):
    """
    AI 的桌面环境 — 自动选择最佳后端。

    三后端优先级:
      1. WSL2 + Xvfb    (完整Linux虚拟桌面, 应用最丰富)
      2. Windows Native (零依赖, 操控用户桌面)
      3. Remote VNC     (连接已有VNC)

    生成文件:
      data/virtual_desktop/
      ├── state.json       # 当前后端, 状态
      ├── screenshots/     # 截屏历史 (最近100帧)
      └── action_log.jsonl # 动作日志
    """

    def __init__(self, preferred: str = "auto"):
        self.data_dir = PROJECT_ROOT / "data" / "virtual_desktop"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.screenshot_dir = self.data_dir / "screenshots"
        self.screenshot_dir.mkdir(exist_ok=True)

        self._backends = {
            "wsl": WSLVirtualDesktop(),
            "native": WindowsNativeDesktop(),
            "vnc": RemoteVNCDesktop(),
        }
        self._backend: Optional[VirtualDesktopBackend] = None
        self._backend_name = ""
        self._started = False
        self.action_log = []
        self.screenshot_history = deque(maxlen=100)
        self.tick = 0

        self._select_backend(preferred)

    def _select_backend(self, preferred: str):
        if preferred != "auto" and preferred in self._backends:
            b = self._backends[preferred]
            if b.available():
                self._backend = b
                self._backend_name = preferred
                return

        order = ["wsl", "native", "vnc"]
        for name in order:
            b = self._backends[name]
            if b.available():
                self._backend = b
                self._backend_name = name
                return

        self._backend = WindowsNativeDesktop()
        self._backend_name = "native"

    def start(self, width: int = 1920, height: int = 1080) -> bool:
        if self._backend is None:
            return False
        ok = self._backend.start(width, height)
        self._started = ok
        self._save_state()
        return ok

    def screenshot(self) -> np.ndarray:
        if not self._started:
            return np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame = self._backend.screenshot()
        self.screenshot_history.append(frame.copy())
        if self.tick % 10 == 0:
            self._save_screenshot(frame)
        return frame

    def click(self, x: int, y: int, button: str = "left") -> bool:
        result = self._backend.click(x, y, button)
        self._log_action("click", {"x": x, "y": y, "button": button, "ok": result})
        return result

    def move(self, x: int, y: int) -> bool:
        result = self._backend.move(x, y)
        return result

    def type_text(self, text: str) -> bool:
        result = self._backend.type_text(text)
        self._log_action("type", {"text": text[:50], "ok": result})
        return result

    def key_press(self, key: str) -> bool:
        result = self._backend.key_press(key)
        self._log_action("key", {"key": key, "ok": result})
        return result

    def scroll(self, dy: int) -> bool:
        result = self._backend.scroll(dy)
        return result

    def screen_size(self) -> Tuple[int, int]:
        return self._backend.screen_size()

    def launch_app(self, app_name: str, args: List[str] = None) -> bool:
        result = self._backend.launch_app(app_name, args)
        self._log_action("launch", {"app": app_name, "ok": result})
        return result

    def _log_action(self, action_type: str, data: Dict):
        self.action_log.append({"tick": self.tick, "type": action_type, "data": data, "ts": time.time()})
        self.tick += 1
        # 每50个动作写一次
        if len(self.action_log) % 50 == 0:
            self._save_action_log()

    def _save_screenshot(self, frame: np.ndarray):
        try:
            import cv2
            path = self.screenshot_dir / f"frame_{self.tick:06d}.jpg"
            cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 50])
        except Exception as e:
            _logger.warning("_save_screenshot 执行失败: %s", e)

    def _save_state(self):
        with open(self.data_dir / "state.json", "w") as f:
            json.dump({"backend": self._backend_name, "started": self._started,
                       "size": list(self.screen_size()), "tick": self.tick},
                      f, indent=2)

    def _save_action_log(self):
        with open(self.data_dir / "action_log.jsonl", "a") as f:
            for entry in self.action_log[-50:]:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def get_status(self) -> Dict[str, Any]:
        return {"backend": self._backend_name,
                "backend_label": self._backend.name if self._backend else "none",
                "started": self._started,
                "screen_size": list(self.screen_size()),
                "tick": self.tick,
                "actions_logged": len(self.action_log),
                "screenshots_cached": len(self.screenshot_history)}

    def close(self):
        if self._backend:
            self._backend.close()
        self._save_state()
        self._save_action_log()
        self._started = False


# ═══════════════════════════════════════════════════════════
# WebView 浏览器 + 演示入口 → 已提取到 _demo.py
# ═══════════════════════════════════════════════════════════
from ._demo import VirtualBrowser, demo

if __name__ == "__main__":
    demo()

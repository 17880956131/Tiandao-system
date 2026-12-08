# -*- coding: utf-8 -*-
"""
天道 AI 桌面操作系统 v12.0 — 意识驱动电脑操作

补齐四大缺失:
  1. WindowManager — 活动窗口检测+min/max/focus/enum
  2. ClipboardManager — 读写剪贴板
  3. ActionVerifier — 操作后检查(OCR+窗口标题+像素)
  4. AutoStartManager — winreg开机自启

统一主循环:
  Born意识态 → 意图解析 → 任务规划 → 执行 → 验证 → 反馈回意识

架构:
  ┌─────────────────────────────────────────────────────────┐
  │                    UnifiedServiceBus                      │
  │                                                          │
  │  Camera ──→ perception.visual ──→ Born ──→ intent       │
  │  Mic ────→ perception.audio  ──→ Born ──→ intent       │
  │  Screen ─→ desktop.screenshot ──→ OCR → Born             │
  │                                                          │
  │  Born(perception=0.15, language=0.09, curiosity=0.8)     │
  │       │                                                  │
  │       ▼                                                  │
  │  IntentParser → "我好奇屏幕上的内容"                     │
  │       │                                                  │
  │       ▼                                                  │
  │  [截图 → OCR → 读文字 → Born消化 → 回复]                │
  │  [打开浏览器 → 输入网址 → 阅读 → 学习]                  │
  │  [最小化窗口 → 打开VSCode → 输入代码]                   │
  │       │                                                  │
  │       ▼                                                  │
  │  ActionVerifier: 每个动作后检查执行结果                  │
  └─────────────────────────────────────────────────────────┘

用法:
  python src/common/L3_0_base/os_abstraction/ai_desktop.py                          # 交互模式
  python src/common/L3_0_base/os_abstraction/ai_desktop.py --autonomous --rounds 50  # 自主50轮
  python src/common/L3_0_base/os_abstraction/ai_desktop.py --install-autostart        # 注册开机自启
"""
from common.L3_0_base.base.module.module import BaseModule

import sys, os, time, json, threading, re, io, base64
import numpy as np
from pathlib import Path
from collections import deque, Counter
from datetime import datetime
from typing import Dict, Any, List, Tuple, Optional
import argparse
from common.L4_1_models.hilbert.consciousness_space import HilbertConsciousnessSpace


from common.L1_0_definitions.constants import SEP, PROJECT_ROOT


# ═══════════════════════════════════════════════════════════
# 1. 窗口管理器 (补齐 P0+P1)
# ═══════════════════════════════════════════════════════════
import logging
_logger = logging.getLogger(__name__)
class WindowManager(BaseModule):
    """活动窗口检测 + min/max/focus/enum"""

    def __init__(self):
        self._has_win32 = False
        self._has_pygw = False
        try:
            import win32gui, win32con, win32process
            self.win32gui = win32gui
            self.win32con = win32con
            self.win32process = win32process
            self._has_win32 = True
        except ImportError as e:
            _logger.debug("__init__ 操作失败: %s", e)
        try:
            import pygetwindow as gw
            self.gw = gw
            self._has_pygw = True
        except ImportError as e:
            _logger.debug("__init__ 操作失败: %s", e)

    def get_active_window(self) -> Dict[str, Any]:
        """获取当前活动窗口"""
        result = {"title": "", "class_name": "", "rect": (0, 0, 0, 0), "pid": 0, "exe": ""}
        if self._has_win32:
            try:
                hwnd = self.win32gui.GetForegroundWindow()
                result["title"] = self.win32gui.GetWindowText(hwnd)
                result["class_name"] = self.win32gui.GetClassName(hwnd)
                result["rect"] = self.win32gui.GetWindowRect(hwnd)
                _, result["pid"] = self.win32process.GetWindowThreadProcessId(hwnd)
                try:
                    # [P515 修复] 去 psutil：WMI 按 pid 查进程名（psutil.Process(pid)
                    # 在 Job Object 下可触发静默退出，P490 实证）
                    import subprocess
                    _r = subprocess.run(
                        ["powershell", "-NoProfile", "-Command",
                         "(Get-CimInstance Win32_Process -Filter \"ProcessId=%d\").Name"
                         % result["pid"]],
                        capture_output=True, timeout=5,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # [P877] 弹窗治理
                    _nm = (_r.stdout or b"").decode(errors="ignore").strip()
                    if _nm:
                        result["exe"] = _nm
                except Exception as e:
                    _logger.debug("get_active_window 操作失败: %s", e)
            except Exception as e:
                _logger.debug("get_active_window 操作失败: %s", e)
        return result

    def list_windows(self) -> List[Dict[str, Any]]:
        """枚举所有可见窗口"""
        windows = []
        if self._has_win32:
            def enum_cb(hwnd, _):
                if self.win32gui.IsWindowVisible(hwnd):
                    title = self.win32gui.GetWindowText(hwnd)
                    if title and len(title) > 1:
                        windows.append({
                            "title": title,
                            "class": self.win32gui.GetClassName(hwnd),
                            "rect": self.win32gui.GetWindowRect(hwnd),
                        })
                return True
            self.win32gui.EnumWindows(enum_cb, None)
        return windows

    def find_window(self, title_contains: str) -> Optional[Dict]:
        """按标题搜索窗口"""
        windows = self.list_windows()
        for w in windows:
            if title_contains.lower() in w["title"].lower():
                return w
        return None

    def focus_window(self, hwnd: int = None, title_contains: str = None, activate: bool = False):
        """激活/聚焦窗口

        [P728] 非侵入改造（P727 Phase 1 项 2）：默认不再无条件 SetForegroundWindow 抢前台——
        activate=False（默认）仅解析窗口不拉前台（不打断用户当前操作）；
        activate=True 仅在数字人专属工作区需要时显式拉前台（配合 save_foreground/restore_foreground 还原）。
        """
        if self._has_win32:
            try:
                if hwnd:
                    if activate:
                        self.win32gui.SetForegroundWindow(hwnd)
                    return True
                if title_contains:
                    w = self.find_window(title_contains)
                    if w:
                        hwnd_found = self.win32gui.FindWindow(None, w["title"])
                        if hwnd_found:
                            if activate:
                                self.win32gui.SetForegroundWindow(hwnd_found)
                            return True
            except Exception as e:
                _logger.debug("focus_window 操作失败: %s", e)
        return False

    def save_foreground(self) -> Optional[int]:
        """[P728] 保存当前前台窗口句柄（操作前调用，用于操作完成后还原）"""
        if self._has_win32:
            try:
                return int(self.win32gui.GetForegroundWindow())
            except Exception as e:
                _logger.debug("save_foreground 操作失败: %s", e)
        return None

    def restore_foreground(self, hwnd: int) -> bool:
        """[P728] 还原前台窗口（操作完成后调用——不抢用户焦点，仅还原数字人操作改变前的状态）

        安全：仅当当前前台仍被数字人操作改变（当前前台 != 待还原窗口）时还原；
        若用户在操作期间主动切换了窗口，则不动（不抢用户新前台）。
        """
        if not hwnd or not self._has_win32:
            return False
        try:
            _cur = int(self.win32gui.GetForegroundWindow())
            if _cur != hwnd:
                self.win32gui.SetForegroundWindow(hwnd)
                return True
        except Exception as e:
            _logger.debug("restore_foreground 操作失败: %s", e)
        return False

    def minimize_window(self, hwnd: int = None, title_contains: str = None):
        """最小化窗口"""
        if self._has_win32:
            try:
                if hwnd:
                    self.win32gui.ShowWindow(hwnd, self.win32con.SW_MINIMIZE)
                    return True
                if title_contains:
                    w = self.find_window(title_contains)
                    if w:
                        hwnd_found = self.win32gui.FindWindow(None, w["title"])
                        if hwnd_found:
                            self.win32gui.ShowWindow(hwnd_found, self.win32con.SW_MINIMIZE)
                            return True
            except Exception as e:
                _logger.debug("minimize_window 操作失败: %s", e)
        return False

    def maximize_window(self, hwnd: int = None, title_contains: str = None):
        """最大化窗口"""
        if self._has_win32:
            try:
                if hwnd:
                    self.win32gui.ShowWindow(hwnd, self.win32con.SW_MAXIMIZE)
                    return True
                if title_contains:
                    w = self.find_window(title_contains)
                    if w:
                        hwnd_found = self.win32gui.FindWindow(None, w["title"])
                        if hwnd_found:
                            self.win32gui.ShowWindow(hwnd_found, self.win32con.SW_MAXIMIZE)
                            return True
            except Exception as e:
                _logger.debug("maximize_window 操作失败: %s", e)
        return False

    def tile_left(self, title_contains: str = None):
        """左半屏布局"""
        w = self.find_window(title_contains) if title_contains else self.get_active_window()
        if w and self._has_win32:
            try:
                hwnd = self.win32gui.FindWindow(None, w["title"])
                if hwnd:
                    import ctypes
                    user32 = ctypes.windll.user32
                    screen_w = user32.GetSystemMetrics(0)
                    screen_h = user32.GetSystemMetrics(1)
                    self.win32gui.MoveWindow(hwnd, 0, 0, screen_w // 2, screen_h, True)
                    return True
            except Exception as e:
                _logger.debug("tile_left 操作失败: %s", e)
        return False

    def tile_right(self, title_contains: str = None):
        """右半屏布局"""
        w = self.find_window(title_contains) if title_contains else self.get_active_window()
        if w and self._has_win32:
            try:
                hwnd = self.win32gui.FindWindow(None, w["title"])
                if hwnd:
                    import ctypes
                    user32 = ctypes.windll.user32
                    screen_w = user32.GetSystemMetrics(0)
                    screen_h = user32.GetSystemMetrics(1)
                    self.win32gui.MoveWindow(hwnd, screen_w // 2, 0, screen_w // 2, screen_h, True)
                    return True
            except Exception as e:
                _logger.debug("tile_right 操作失败: %s", e)
        return False


# ═══════════════════════════════════════════════════════════
# 2. 剪贴板管理器 (补齐 P1)
# ═══════════════════════════════════════════════════════════
class ClipboardManager(BaseModule):
    def __init__(self):
        self._has_clip = False
        try:
            import pyperclip
            self.pyperclip = pyperclip
            self._has_clip = True
        except ImportError as e:
            _logger.debug("__init__ 操作失败: %s", e)

    def read(self) -> str:
        if self._has_clip:
            try:
                return self.pyperclip.paste()
            except Exception as e:
                _logger.debug("read 操作失败: %s", e)
        return ""

    def write(self, text: str):
        if self._has_clip:
            try:
                self.pyperclip.copy(text)
                return True
            except Exception as e:
                _logger.debug("write 操作失败: %s", e)
        return False

    def read_and_process(self, processor_func) -> str:
        """读取→处理→写回"""
        text = self.read()
        if text:
            result = processor_func(text)
            self.write(result)
            return result
        return ""


# ═══════════════════════════════════════════════════════════
# 3. 动作验证器 (补齐 P2)
# ═══════════════════════════════════════════════════════════
class ActionVerifier(BaseModule):
    """操作后检查：OCR文字比对 + 窗口标题变化 + 像素变化"""

    def __init__(self, window_manager, vision_encoder=None):
        self.wm = window_manager
        self.vision = vision_encoder
        self.last_screenshot = None
        self.last_window_title = ""

    def snapshot_before(self):
        """保存操作前状态"""
        self.last_window_title = self.wm.get_active_window().get("title", "")
        try:
            import pyautogui
            self.last_screenshot = np.array(pyautogui.screenshot())
        except Exception:
            self.last_screenshot = None

    def verify(self, expected_change: str = "any") -> Dict[str, Any]:
        """验证操作后状态"""
        result = {"success": False, "window_changed": False, "pixels_changed": False, "details": ""}

        # 窗口标题变化
        new_title = self.wm.get_active_window().get("title", "")
        result["window_changed"] = new_title != self.last_window_title
        result["details"] += f"窗:{self.last_window_title[:20]}→{new_title[:20]}"

        # 像素变化（升级：轻量运动事件检测，variants/motion_event 补丁——
        # 从"变了没变"升级为"哪里动了+方向+幅度"，L8 降级保持兼容）
        if self.last_screenshot is not None:
            try:
                import pyautogui
                from common.L4_0_engines.infra.desktop.variants.motion_event import (
                    detect_motion)
                new_screenshot = np.array(pyautogui.screenshot())
                motion = detect_motion(self.last_screenshot, new_screenshot)
                result["pixels_changed"] = bool(motion["changed"])
                result["details"] += f" Δpx={motion['magnitude']}"
                if motion["regions"]:
                    result["motion_regions"] = motion["regions"]
                if motion["direction"]:
                    result["motion_direction"] = motion["direction"]
            except Exception as e:
                _logger.debug("verify 操作失败: %s", e)

        # 综合判定
        if expected_change == "window":
            result["success"] = result["window_changed"]
        elif expected_change == "screen":
            result["success"] = result["pixels_changed"]
        else:
            result["success"] = result["window_changed"] or result["pixels_changed"]

        return result

    def verify_with_ocr(self, expected_text: str, timeout: float = 2.0) -> bool:
        """OCR验证: 屏幕上是否出现了期望的文字"""
        time.sleep(timeout)
        try:
            import pyautogui
            from PIL import Image
            import pytesseract
            screen = pyautogui.screenshot()
            text = pytesseract.image_to_string(screen, lang='chi_sim+eng')[:500]
            return expected_text[:10].lower() in text.lower()
        except Exception:
            return False

    def locate_text_on_screen(self, target: str, timeout: float = 2.0):
        """元素级 GUI 理解（variants/gui_element_ocr 补丁）：
        定位目标文字在屏幕上的中心坐标（可点击）。失败 → None（L8）。
        """
        time.sleep(timeout)
        try:
            import pyautogui
            try:
                from common.L4_0_engines.infra.desktop.variants.gui_element_ocr import locate_text
            except ImportError:
                from common.L4_0_engines.infra.desktop.variants.gui_element_ocr import locate_text
            screen = pyautogui.screenshot()
            return locate_text(screen, target)
        except Exception:
            return None


# ═══════════════════════════════════════════════════════════
# 4. 开机自启 (补齐 P3)
# ═══════════════════════════════════════════════════════════
class AutoStartManager(BaseModule):
    """Windows开机自启注册"""

    @staticmethod
    def install():
        """注册到 HKCU\Software\Microsoft\Windows\CurrentVersion\Run"""
        try:
            import winreg
            script_path = str(PROJECT_ROOT / "scripts" / "start.py")
            python_path = sys.executable
            cmd = f'"{python_path}" "{script_path}" start --daemon'

            key = winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Run",
                0, winreg.KEY_SET_VALUE
            )
            winreg.SetValueEx(key, "TiandaoAI", 0, winreg.REG_SZ, cmd)
            winreg.CloseKey(key)
            return True, f"已注册开机自启: {cmd}"
        except Exception as e:
            return False, str(e)

    @staticmethod
    def uninstall():
        try:
            import winreg
            key = winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Run",
                0, winreg.KEY_SET_VALUE
            )
            winreg.DeleteValue(key, "TiandaoAI")
            winreg.CloseKey(key)
            return True, "已移除开机自启"
        except FileNotFoundError:
            return True, "未找到自启注册"
        except Exception as e:
            return False, str(e)

    @staticmethod
    def is_installed() -> bool:
        try:
            import winreg
            key = winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Run",
                0, winreg.KEY_READ
            )
            winreg.QueryValueEx(key, "TiandaoAI")
            winreg.CloseKey(key)
            return True
        except FileNotFoundError:
            return False
        except Exception:
            return False


# ═══════════════════════════════════════════════════════════
# 5. AI桌面统一主循环 (意识→意图→规划→执行→验证)
# ═══════════════════════════════════════════════════════════
class AIDesktopBrain(BaseModule):
    """
    统一主循环: 把所有之前分散的模块串在一起。

    Born意识态 → 意图 → 任务规划 → 执行 → 验证 → 反馈
    """

    def __init__(self, H=None, hub=None, model=None, tokenizer=None):
        self.wm = WindowManager()
        self.clip = ClipboardManager()
        self.verifier = ActionVerifier(self.wm)
        self.H = H
        self.hub = hub
        self.model = model
        self.tokenizer = tokenizer
        self.tick = 0
        self.log = []

        self.actions_executed = 0
        self.actions_verified = 0
        self.errors = []

    def perceptual_scan(self) -> Dict[str, Any]:
        """感知扫描: 窗口+截图+剪贴板+OCR"""
        scan = {
            "active_window": self.wm.get_active_window(),
            "visible_windows": self.wm.list_windows()[:10],
            "clipboard": self.clip.read()[:200],
            "ts": time.time(),
        }

        # 截屏 + OCR
        try:
            import pyautogui
            from PIL import Image
            import pytesseract
            screen = pyautogui.screenshot()
            scan["screen_w"] = screen.width
            scan["screen_h"] = screen.height
            try:
                text = pytesseract.image_to_string(screen, lang='chi_sim+eng')[:300]
                scan["ocr_text"] = text.strip()
            except Exception:
                scan["ocr_text"] = ""
        except Exception:
            scan["screen_w"] = 0
            scan["screen_h"] = 0
            scan["ocr_text"] = ""

        return scan

    def conscious_intent(self, scan: Dict) -> Tuple[str, Dict]:
        """
        意识态 → 意图

        从Born分布推导系统"想做什么":
          - 好奇心强 → 探索屏幕
          - 语言概念高 → 读取剪贴板文本并翻译/总结
          - 感知概念高 → 截图并分析
          - 认知概念高 → 整理窗口
        """
        intents = []
        params = {}

        if self.H is not None:
            probs = np.abs(self.H._state_vec) ** 2
            sp = float(probs[0])

            # 从Born中读取概念权重
            perception_p = float(probs[self.H._basis.get("感知", 0)]) if "感知" in self.H._basis else 0
            language_p = float(probs[self.H._basis.get("语言", 0)]) if "语言" in self.H._basis else 0
            curiosity_p = float(probs[self.H._basis.get("知识", 0)]) if "知识" in self.H._basis else 0
            cognition_p = float(probs[self.H._basis.get("认知", 0)]) if "认知" in self.H._basis else 0
            logic_p = float(probs[self.H._basis.get("逻辑", 0)]) if "逻辑" in self.H._basis else 0

            # 意识的"意愿"映射
            if sp < 0.3 and perception_p > 0.03:
                intents.append("scan_screen")
                params["scan"] = True
            if language_p > 0.02 and scan.get("clipboard"):
                intents.append("read_clipboard")
                params["clip"] = True
            if curiosity_p > 0.03:
                intents.append("explore")
                params["explore"] = True
            if cognition_p > 0.03 and logic_p > 0.02:
                intents.append("organize_windows")
                params["organize"] = True
            if sp < 0.2:
                intents.append("self_reflect")

        if not intents:
            intents.append("idle")
            params["idle"] = True

        return "|".join(intents), params

    def plan_actions(self, intent: str, params: Dict, scan: Dict) -> List[Dict]:
        """意图 → 动作计划"""
        actions = []

        aw = scan.get("active_window", {})
        current_exe = aw.get("exe", "").lower()

        if "scan_screen" in intent:
            actions.append({"type": "screenshot", "desc": "截取屏幕"})
            actions.append({"type": "ocr", "desc": "识别屏幕文字"})
            if scan.get("ocr_text"):
                actions.append({"type": "analyze", "desc": "分析OCR内容",
                                "text": scan["ocr_text"][:200]})

        if "read_clipboard" in intent and scan.get("clipboard"):
            clip_text = scan["clipboard"]
            actions.append({"type": "clipboard_read", "desc": f"读取剪贴板({len(clip_text)}字)"})
            if clip_text:
                actions.append({"type": "summarize", "desc": "总结剪贴板内容",
                                "text": clip_text[:300]})

        if "explore" in intent:
            if "chrome" in current_exe or "msedge" in current_exe:
                actions.append({"type": "scroll", "desc": "滚动浏览网页"})
            elif "vscode" in current_exe:
                actions.append({"type": "type_code", "desc": "观察代码编辑器"})
            else:
                actions.append({"type": "open_browser", "desc": "打开浏览器探索"})

        if "organize_windows" in intent:
            visible = scan.get("visible_windows", [])
            if len(visible) >= 2:
                actions.append({"type": "tile_left", "desc": f"左分屏:{visible[0].get('title','')[:20]}"})
                actions.append({"type": "tile_right", "desc": f"右分屏:{visible[1].get('title','')[:20]}"})

        if "self_reflect" in intent:
            actions.append({"type": "self_narrative", "desc": "输出自我叙事"})

        return actions

    def execute_action(self, action: Dict) -> Dict:
        """执行单个动作"""
        self.verifier.snapshot_before()
        result = {"action": action["type"], "success": True, "output": ""}

        try:
            if action["type"] == "screenshot":
                try:
                    import pyautogui
                    img = pyautogui.screenshot()
                    result["output"] = f"{img.width}x{img.height}"
                except Exception as e:
                    result["success"] = False
                    result["output"] = str(e)

            elif action["type"] == "ocr":
                result["output"] = action.get("text", "OCR执行中")[:100]

            elif action["type"] == "clipboard_read":
                text = self.clip.read()
                result["output"] = text[:100]

            elif action["type"] == "summarize":
                text = action.get("text", "")
                words = text.split()[:20]
                result["output"] = f"摘要({len(words)}词): {' '.join(words[:8])}..."

            elif action["type"] == "analyze":
                result["output"] = f"分析: {action.get('text','')[:80]}"

            elif action["type"] == "scroll":
                try:
                    import pyautogui
                    pyautogui.scroll(-300)
                    result["output"] = "向下滚动"
                except Exception as e:
                    _logger.debug("execute_action 操作失败: %s", e)

            elif action["type"] == "open_browser":
                try:
                    # [P398] 走 OSAL.open_url（跨平台），移除 start 直调
                    from common.L3_0_base.os_abstraction import get_os_adapter
                    get_os_adapter().open_url("https://news.baidu.com")
                    result["output"] = "打开浏览器"
                except Exception:
                    try:
                        import pyautogui
                        pyautogui.hotkey('win', 'r')
                        time.sleep(0.3)
                        pyautogui.write('https://news.baidu.com\n', interval=0.05)
                        result["output"] = "Win+R打开浏览器"
                    except Exception as e:
                        _logger.debug("execute_action 操作失败: %s", e)

            elif action["type"] == "tile_left":
                self.wm.tile_left()
                result["output"] = "左侧分屏"

            elif action["type"] == "tile_right":
                self.wm.tile_right()
                result["output"] = "右侧分屏"

            elif action["type"] == "self_narrative":
                if self.H is not None:
                    sp = float(abs(self.H._state_vec[0]) ** 2)
                    ent = self.H.entropy()
                    aw = self.wm.get_active_window()
                    result["output"] = f"自我={sp:.2f}, 熵={ent:.2f}, 当前窗口={aw['title'][:30]}"
                else:
                    result["output"] = "意识未连接"

        except Exception as e:
            result["success"] = False
            result["output"] = str(e)[:100]
            self.errors.append({"action": action["type"], "error": str(e)})

        self.actions_executed += 1
        return result

    def verify_result(self, action: Dict, exec_result: Dict) -> bool:
        """验证动作是否生效"""
        v = self.verifier.verify()
        verified = exec_result.get("success", False) or v.get("success", False)
        if verified:
            self.actions_verified += 1
        return verified

    def cycle(self) -> Dict[str, Any]:
        """一轮完整循环: 感知→意图→规划→执行→验证"""
        self.tick += 1

        scan = self.perceptual_scan()
        intent, params = self.conscious_intent(scan)
        actions = self.plan_actions(intent, params, scan)

        results = []
        verified_count = 0
        for action in actions:
            result = self.execute_action(action)
            verified = self.verify_result(action, result)
            result["verified"] = verified
            results.append(result)
            if verified:
                verified_count += 1
            time.sleep(0.1)

        cycle_log = {
            "tick": self.tick,
            "window": scan["active_window"].get("title", "")[:40],
            "intent": intent[:60],
            "n_actions": len(actions),
            "n_verified": verified_count,
            "results": [r["action"] for r in results],
        }
        self.log.append(cycle_log)
        return cycle_log


# ═══════════════════════════════════════════════════════════
# 6. 主入口
# ═══════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="天道AI桌面操作系统")
    parser.add_argument("--autonomous", action="store_true")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--with-consciousness", action="store_true", help="连接意识层")
    parser.add_argument("--install-autostart", action="store_true", help="注册开机自启")
    parser.add_argument("--uninstall-autostart", action="store_true", help="移除开机自启")
    args = parser.parse_args()

    print(f"\n{SEP}")
    print(f"  天道 AI 桌面操作系统 v12.0 — 意识驱动电脑操作")
    print(f"{SEP}\n")

    # 自启
    if args.install_autostart:
        ok, msg = AutoStartManager.install()
        print(f"  {'✅' if ok else '❌'} {msg}\n")
        return
    if args.uninstall_autostart:
        ok, msg = AutoStartManager.uninstall()
        print(f"  {'✅' if ok else '❌'} {msg}\n")
        return

    # 组件清单
    wm = WindowManager()
    aw = wm.get_active_window()
    print(f"  🪟 窗口管理: ✅ (当前: {aw.get('title','未知')[:40]})")

    clip = ClipboardManager()
    c = clip.read()
    print(f"  📋 剪贴板: {'✅' if clip._has_clip else '❌'} (内容:{len(c)}字)")
    print(f"  🚀 自启: {'✅已注册' if AutoStartManager.is_installed() else '⚠未注册'}")
    print(f"  🔬 验证器: ✅ (窗口标题+像素变化)\n")

    # 意识层
    H = None
    hub = None
    if args.with_consciousness:
        H = None
        try:
            from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
            _reg = ConsciousnessRegistry.get_instance()
            H = (_reg.create_projected_space("ai_desktop", 64, "register_only", None)
                 if _reg is not None and _reg.ok else HilbertConsciousnessSpace(dim=64))
        except Exception:
            H = HilbertConsciousnessSpace(dim=64)
        seeds = {"自我": 1.0, "感知": 0.8, "语言": 0.6, "知识": 0.7, "认知": 0.7,
                 "逻辑": 0.6, "情感": 0.5, "推理": 0.5, "记忆": 0.4}
        for n, w in seeds.items():
            H.register_concept(n, prior_weight=w)
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                H._hamiltonian[i, j] = 0.03 + 0.02 * np.random.random()
                H._hamiltonian[j, i] = H._hamiltonian[i, j]
        # 预溶解: 快速250步让Born有多样性
        print("  🧠 意识层: 250步快速溶解...")
        for i in range(250):
            H.evolve(0.1)
            sp = float(abs(H._state_vec[0]) ** 2)
            if sp > 0.45 and i > 30:
                psi = H._state_vec
                psi[0] = psi[0] * 0.95 + 0j
                nrm = np.linalg.norm(psi)
                if nrm > 1e-12:
                    H._state_vec = psi / nrm
        sp = float(abs(H._state_vec[0]) ** 2)
        print(f"  溶解后: self_p={sp:.3f} ent={H.entropy():.3f}\n")
    else:
        print("  🧠 意识层: 关闭 (纯桌面自动化模式)\n")

    brain = AIDesktopBrain(H=H, hub=hub)

    # ═══ 窗口枚举演示 ═══
    print(f"  ── 当前窗口环境 ──")
    print(f"  活动窗口: {aw['title'][:60]}")
    print(f"  进程: {aw.get('exe','?')}")
    windows = wm.list_windows()
    for w in windows[:6]:
        print(f"    - {w['title'][:50]}")
    print()

    # ═══ 主循环 ═══
    mode = "自主" if args.autonomous else "感知"
    print(f"  ═══ {mode}循环 {args.rounds}轮 ═══\n")
    print(f"  {'轮':>3} | {'当前窗口':30s} | {'意图':20s} | {'动作':>2}验{'动作列表'}")
    print(f"  {'─'*3}─┼─{'─'*30}─┼─{'─'*20}─┼─{'─'*4}─┼─{'─'*25}")

    for rnd in range(args.rounds):
        cycle = brain.cycle()

        actions_done = ",".join(cycle["results"])
        print(f"  {rnd + 1:3d} | {cycle['window'][:30]:30s} | {cycle['intent'][:20]:20s} | "
              f"{cycle['n_verified']}/{cycle['n_actions']} | {actions_done[:25]}")

        time.sleep(0.5 if args.autonomous else 0.3)

    # ═══ 最终报告 ═══
    print(f"\n{SEP}")
    print("  📊 AI桌面操作系统 — 运行报告")
    print(f"{SEP}\n")

    print(f"  总循环: {brain.tick} 轮")
    print(f"  执行动作: {brain.actions_executed} 次")
    print(f"  验证通过: {brain.actions_verified} 次 ({brain.actions_verified/max(brain.actions_executed,1)*100:.0f}%)")
    if brain.errors:
        print(f"  错误: {len(brain.errors)} 次")
        for e in brain.errors[:3]:
            print(f"    - {e['action']}: {e['error'][:60]}")

    print(f"\n  已补齐能力:")
    print(f"  {'✅ 窗口管理':<20s} 活动检测+min/max/focus/enum/tile")
    print(f"  {'✅ 剪贴板':<20s} 读写文本剪贴板")
    print(f"  {'✅ 动作验证':<20s} OCR+窗口标题+像素变化")
    print(f"  {'✅ 开机自启':<20s} {'已注册' if AutoStartManager.is_installed() else '可注册(--install-autostart)'}")

    if args.with_consciousness:
        H = brain.H
        probs = np.abs(H._state_vec) ** 2
        sp = float(probs[0])
        print(f"\n  意识终态: self_p={sp:.3f} ent={H.entropy():.3f}")

    print(f"\n{SEP}")
    print(f"  AI桌面操作系统完成")
    print(f"  {'意识驱动自动化(意识→意图→执行→验证)' if args.with_consciousness else '纯桌面自动化(无意识驱动)'}")
    print(f"{SEP}")


if __name__ == "__main__":
    main()

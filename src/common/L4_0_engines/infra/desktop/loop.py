"""
桌面控制闭环 — 虚拟屏动作 → 真实桌面操作 → 截图学习

核心闭环:
  ┌─────────┐    ┌──────────┐    ┌───────────┐    ┌──────────┐
  │ 截屏观察 │ → │ 视觉分析  │ → │ 动作决策   │ → │ 执行操作  │
  │PIL.Grab │    │256D特征  │    │Action指令  │    │pyautogui │
  └────┬────┘    └──────────┘    └───────────┘    └────┬─────┘
       ↑                                               │
       └─────────────── 反馈验证 ←──────────────────────┘
                          ↓
                    VisualPipeline
                          ↓
                意识矩阵 → learn_orchestrator → KG注入
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import base64
import io
import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

_l = logging.getLogger(__name__)
_logger = get_logger("desktop_loop")


class DesktopBackend(BaseModule):
    """真实桌面控制 — pyautogui 后端"""

    def __init__(self):
        self._pg = None
        self._available = False
        self._init_pyautogui()

    def _init_pyautogui(self):
        try:
            import pyautogui
            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = 0.05
            self._pg = pyautogui
            self._available = True
            self._screen_w, self._screen_h = pyautogui.size()
            _logger.info("[Desktop] pyautogui 就绪 | 屏幕: %dx%d", self._screen_w, self._screen_h)
        except ImportError as e:
            _logger.debug("_init_pyautogui 执行失败: %s", e)
            _logger.warning("[Desktop] pyautogui 未安装 — pip install pyautogui")
            self._screen_w, self._screen_h = 1920, 1080

    @property
    def available(self) -> bool:
        return self._available

    def screen_size(self) -> Tuple[int, int]:
        return self._screen_w, self._screen_h

    def click(self, x: int, y: int):
        if self._pg:
            self._pg.click(x, y)

    def double_click(self, x: int, y: int):
        if self._pg:
            self._pg.doubleClick(x, y)

    def move_to(self, x: int, y: int, duration: float = 0.3):
        if self._pg:
            self._pg.moveTo(x, y, duration=duration)

    def drag(self, x1: int, y1: int, x2: int, y2: int, duration: float = 0.5):
        if self._pg:
            self._pg.moveTo(x1, y1, duration=0.1)
            self._pg.drag(x2 - x1, y2 - y1, duration=duration)

    def type_text(self, text: str, interval: float = 0.02):
        if self._pg:
            self._pg.typewrite(text, interval=interval)

    def press_key(self, key: str):
        if self._pg:
            self._pg.press(key)

    def hotkey(self, *keys):
        if self._pg:
            self._pg.hotkey(*keys)

    def scroll(self, clicks: int, x: int = None, y: int = None):
        if self._pg:
            self._pg.scroll(clicks, x=x, y=y)

    def screenshot(self) -> Optional[np.ndarray]:
        if not self._pg:
            return None
        try:
            img = self._pg.screenshot()
            return np.array(img)[:, :, ::-1]
        except Exception as e:
            _logger.debug("[Desktop] 截屏失败: %s", e)
            return None


class DesktopActionMapper(BaseModule):
    """虚拟屏坐标(0-999) → 真实桌面坐标映射"""

    def __init__(self, backend: DesktopBackend):
        self._w, self._h = backend.screen_size()

    def map_point(self, vx: int, vy: int) -> Tuple[int, int]:
        rx = int(vx / 999 * (self._w - 1))
        ry = int(vy / 999 * (self._w - 1) * self._h / self._w)
        return rx, ry

    def map_click(self, action: Dict) -> Dict:
        x = action.get("params", {}).get("x", 500)
        y = action.get("params", {}).get("y", 500)
        rx, ry = self.map_point(x, y)
        return {"type": "click", "x": rx, "y": ry}

    def map_draw(self, action: Dict) -> list:
        points = action.get("params", {}).get("points", [])
        mapped = []
        for p in points:
            rx, ry = self.map_point(p[0], p[1])
            mapped.append((rx, ry))
        return mapped

    def map_swipe(self, action: Dict) -> Dict:
        params = action.get("params", {})
        x1, y1 = self.map_point(params.get("x1", 100), params.get("y1", 500))
        x2, y2 = self.map_point(params.get("x2", 900), params.get("y2", 500))
        return {"type": "drag", "x1": x1, "y1": y1, "x2": x2, "y2": y2}


class DesktopLoop(BaseModule):
    """
    桌面控制闭环 — 完整 OpenAutoGLM 风格管道

    使用方式:
      loop = DesktopLoop()
      loop.ensure_backend()

      # 单次闭环: 虚拟屏动作→真实桌面+截图学习
      result = loop.run_cycle("打开记事本写Hello", cognitive_loop, learn_orch)
    """

    def __init__(self, data_dir: str = "data"):
        self._data_dir = data_dir
        self._backend = DesktopBackend()
        self._mapper = DesktopActionMapper(self._backend)
        self._running = False
        self._stats = {
            "cycles": 0,
            "actions_executed": 0,
            "screenshots_taken": 0,
            "features_sent": 0,
            "learn_triggered": 0,
            "last_action": "",
        }

    def is_ready(self) -> bool:
        return self._backend.available

    def get_stats(self) -> Dict:
        return dict(self._stats)

    def screenshot(self) -> Optional[np.ndarray]:
        img = self._backend.screenshot()
        if img is not None:
            self._stats["screenshots_taken"] += 1
        return img

    def screenshot_to_base64(self, scale: float = 0.5) -> str:
        img = self.screenshot()
        if img is None:
            return ""
        try:
            from PIL import Image
            h, w = img.shape[:2]
            if scale != 1.0:
                img = cv2_resize(img, int(w * scale), int(h * scale))
            pil = Image.fromarray(img[:, :, ::1].astype(np.uint8))
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=70)
            return base64.b64encode(buf.getvalue()).decode()
        except Exception as e:
            _logger.warning("screenshot_to_base64 执行失败: %s", e)
            return ""

    def execute_virtual_action(self, action: Dict[str, Any]) -> bool:
        if not action.get("_arbiter_bypass"):
            try:
                from common.L4_0_engines.infra.control.arbiter import CONTROL_ARBITER
                route = CONTROL_ARBITER.route_action(action, source="desktop_loop")
                if route.get("decision") != "allow_real":
                    self._stats["last_action"] = f"{route.get('target')}:{action.get('action_type', '')}"
                    self._stats["actions_executed"] += 1
                    return route.get("decision") in ("handled", "queued")
                action["_route"] = route
            except Exception as e:
                _logger.debug("[Desktop] 仲裁器跳过: %s", e)

        if not self._backend.available:
            _logger.warning("[Desktop] 后端不可用，无法执行动作")
            return False

        action_type = action.get("action_type", "")
        params = action.get("params", {})

        try:
            if action_type == "tap":
                x = int(params.get("x", 500))
                y = int(params.get("y", 500))
                rx, ry = self._mapper.map_point(x, y)
                self._backend.click(rx, ry)
                self._stats["last_action"] = f"click({rx},{ry})"

            elif action_type == "click":
                x = int(params.get("x", 500))
                y = int(params.get("y", 500))
                self._backend.click(x, y)
                self._stats["last_action"] = f"click_abs({x},{y})"

            elif action_type == "draw":
                points = self._mapper.map_draw(action)
                if points:
                    self._backend.move_to(points[0][0], points[0][1], 0.1)
                    self._backend._pg.mouseDown() if self._backend._pg else None
                    for px, py in points[1:]:
                        self._backend.move_to(px, py, 0.02)
                    self._backend._pg.mouseUp() if self._backend._pg else None
                self._stats["last_action"] = f"draw({len(points)}pts)"

            elif action_type == "swipe":
                m = self._mapper.map_swipe(action)
                self._backend.drag(m["x1"], m["y1"], m["x2"], m["y2"], 0.5)
                self._stats["last_action"] = f"drag({m['x1']},{m['y1']})→({m['x2']},{m['y2']})"

            elif action_type == "text":
                text = params.get("text", "")
                self._backend.type_text(text)
                self._stats["last_action"] = f"type({len(text)}chars)"

            elif action_type == "key":
                key = params.get("key", "")
                self._backend.press_key(key)
                self._stats["last_action"] = f"key({key})"

            elif action_type == "hotkey":
                keys = params.get("keys", [])
                if keys:
                    self._backend.hotkey(*keys)
                self._stats["last_action"] = f"hotkey({'+'.join(keys)})"

            elif action_type == "move":
                x = int(params.get("x", 500))
                y = int(params.get("y", 500))
                rx, ry = self._mapper.map_point(x, y)
                self._backend.move_to(rx, ry, 0.3)
                self._stats["last_action"] = f"move({rx},{ry})"

            elif action_type == "scroll":
                clicks = params.get("clicks", 3)
                self._backend.scroll(clicks)
                self._stats["last_action"] = f"scroll({clicks})"

            else:
                return False

            self._stats["actions_executed"] += 1

            for follow in action.get("_follow", []):
                import time as _time
                _time.sleep(follow.get("interval", 0.3))
                self.execute_virtual_action(follow)

            try:
                from common.L4_0_engines.infra.control.arbiter import CONTROL_ARBITER
                CONTROL_ARBITER.after_real_action(action.get("_route", {}))
            except Exception as e:
                _l.debug("TAG-DL-1: %s", e)

            return True

        except Exception as e:
            _logger.warning("[Desktop] 动作执行失败: %s → %s", action_type, e)
            return False

    def screenshot_to_feature(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if h < 16 or w < 16:
            return np.random.randn(256).astype(np.float32) * 0.05
        small = img[::max(1, h // 16), ::max(1, w // 16), :][:16, :16, :]
        flat = small.astype(np.float32).reshape(-1)[:256] / 255.0
        if flat.shape[0] < 256:
            flat = np.pad(flat, (0, 256 - flat.shape[0]), mode="constant")
        return flat

    def run_cycle(self, instruction: str,
                  cognitive_loop=None,
                  learn_orch=None) -> Dict[str, Any]:
        """
        完整桌面控制闭环

        1. 截屏当前桌面
        2. 视觉管道分析截屏
        3. 自然语言指令 → 动作决策
        4. 在真实桌面执行动作
        5. 截屏验证
        6. 前后对比 → 特征提取 → 意识矩阵 → 学习修正
        """
        self._stats["cycles"] += 1
        t0 = time.time()

        # Phase 1: 先截屏
        before_img = self.screenshot()
        if before_img is None:
            return {"status": "error", "error": "截屏失败"}

        before_feature = self.screenshot_to_feature(before_img)

        # Phase 2: 生成动作 — 用简单规则
        action = _parse_desktop_command(instruction)

        # Phase 3: 如果有认知闭环，在虚拟屏也执行
        vs_result = None
        if cognitive_loop is not None:
            try:
                vs_result = cognitive_loop.execute_cycle(action, goal=instruction)
            except Exception as e:
                _l.debug("TAG-DL-2: %s", e)

        # Phase 4: 在真实桌面上执行
        executed = self.execute_virtual_action(action)
        time.sleep(0.5)

        # Phase 5: 截屏验证
        after_img = self.screenshot()
        after_feature = self.screenshot_to_feature(after_img) if after_img is not None else before_feature

        # Phase 6: 计算画布变化 → 注入学习
        diff = float(np.mean(np.abs(after_feature - before_feature)))
        self._stats["features_sent"] += 1

        if learn_orch is not None:
            try:
                if learn_orch._consciousness is not None:
                    learn_orch._consciousness.update(after_feature, residual=True, residual_weight=0.2)
            except Exception as e:
                _l.debug("TAG-DL-3: %s", e)

            if diff > 0.02:
                try:
                    learn_orch.run_learn_cycle(
                        goal=instruction,
                        source_type="verify",
                        sensory_input=after_feature,
                    )
                    self._stats["learn_triggered"] += 1
                except Exception as e:
                    _l.debug("TAG-DL-4: %s", e)

        return {
            "status": "ok",
            "instruction": instruction,
            "action_type": action.get("action_type", ""),
            "executed": executed,
            "screen_diff": round(diff, 4),
            "loop_ms": round((time.time() - t0) * 1000),
            "virtual_result": vs_result,
        }


def _parse_desktop_command(text: str) -> Dict[str, Any]:
    text_lower = text.lower()

    if any(w in text_lower for w in ["记事本", "notepad", "打开记事本"]):
        return {"action_type": "hotkey", "params": {"keys": ["win", "r"]}, "_follow": [
            {"action_type": "text", "params": {"text": "notepad"}, "interval": 0.5},
            {"action_type": "key", "params": {"key": "enter"}, "interval": 0.5},
            {"action_type": "text", "params": {"text": "Hello from Tiandao"}, "interval": 1.0},
        ]}

    if any(w in text_lower for w in ["画图", "mspaint", "paint"]):
        return {"action_type": "hotkey", "params": {"keys": ["win", "r"]}, "_follow": [
            {"action_type": "text", "params": {"text": "mspaint"}, "interval": 0.5},
            {"action_type": "key", "params": {"key": "enter"}, "interval": 1.5},
        ]}

    if any(w in text_lower for w in ["计算器", "calc", "calculator"]):
        return {"action_type": "hotkey", "params": {"keys": ["win", "r"]}, "_follow": [
            {"action_type": "text", "params": {"text": "calc"}, "interval": 0.5},
            {"action_type": "key", "params": {"key": "enter"}, "interval": 0.5},
        ]}

    if any(w in text_lower for w in ["浏览器", "chrome", "edge", "browser", "上网"]):
        return {"action_type": "hotkey", "params": {"keys": ["win", "r"]}, "_follow": [
            {"action_type": "text", "params": {"text": "https://www.baidu.com"}, "interval": 0.5},
            {"action_type": "key", "params": {"key": "enter"}, "interval": 1.0},
        ]}

    if any(w in text_lower for w in ["截图", "screenshot", "screen"]):
        return {"action_type": "key", "params": {"key": "printscreen"}}

    if any(w in text_lower for w in ["打字", "输入", "type", "write", "写"]):
        content = text.split("写", 1)[-1].strip() if "写" in text else text.split("type", 1)[-1].strip() if "type" in text_lower else text
        return {"action_type": "text", "params": {"text": content or "Tiandao"}}

    return {"action_type": "move", "params": {"x": 500, "y": 300}}


def cv2_resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    try:
        import cv2
        return cv2.resize(img, (w, h))
    except ImportError as e:
        _logger.debug("cv2_resize 执行失败: %s", e)
        return img[::max(1, img.shape[0] // h), ::max(1, img.shape[1] // w)][:h, :w]


DESKTOP_LOOP = DesktopLoop()

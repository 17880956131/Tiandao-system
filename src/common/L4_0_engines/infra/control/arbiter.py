from __future__ import annotations
from common.L3_0_base import BaseModule

import time
from collections import deque
from typing import Any, Dict, Optional, Tuple

from common.L4_0_engines.modeling.model.desktop import MODEL_DESKTOP
from common.L4_0_engines.infra.resources.system.resource.scanner import RESOURCE_SCANNER
import logging
_logger = logging.getLogger(__name__)


class WindowsVirtualDesktopController(BaseModule):
    def __init__(self):
        self._pg = None
        self._on_model_desktop = False
        try:
            import pyautogui
            self._pg = pyautogui
        except Exception as e:
            _logger.warning("__init__ 执行失败: %s", e)
            self._pg = None

    def create_or_switch_to_model(self) -> bool:
        if not self._pg:
            return False
        try:
            self._pg.hotkey("win", "ctrl", "right")
            time.sleep(0.4)
            self._on_model_desktop = True
            return True
        except Exception as e:
            _logger.warning("create_or_switch_to_model 执行失败: %s", e)
            return False

    def switch_back_user(self) -> bool:
        if not self._pg:
            return False
        try:
            self._pg.hotkey("win", "ctrl", "left")
            time.sleep(0.4)
            self._on_model_desktop = False
            return True
        except Exception as e:
            _logger.warning("switch_back_user 执行失败: %s", e)
            return False

    def get_status(self) -> Dict[str, Any]:
        return {"available": self._pg is not None, "on_model_desktop": self._on_model_desktop}


class ControlArbiter(BaseModule):
    MODE_USER_PRIORITY = "user_priority"
    MODE_AGENT_CONTROL = "agent_control"
    MODE_WINDOWS_DESKTOP = "windows_desktop"
    MODE_MODEL_DESKTOP = "model_desktop"
    MODE_AUTO = "auto"

    def __init__(self):
        self._mode = self.MODE_USER_PRIORITY
        self._idle_seconds = 3.0
        self._last_user_activity = time.time()
        self._last_mouse: Optional[Tuple[int, int]] = None
        self._queue = deque(maxlen=200)
        self._stats = {
            "routed_real": 0,
            "routed_model_desktop": 0,
            "routed_windows_desktop": 0,
            "queued": 0,
            "blocked": 0,
            "last_decision": "",
            "last_action": "",
        }
        self._windows_desktop = WindowsVirtualDesktopController()

    def set_mode(self, mode: str) -> Dict[str, Any]:
        allowed = {self.MODE_USER_PRIORITY, self.MODE_AGENT_CONTROL, self.MODE_WINDOWS_DESKTOP, self.MODE_MODEL_DESKTOP, self.MODE_AUTO}
        if mode not in allowed:
            return {"status": "error", "error": f"unsupported mode: {mode}", "allowed": sorted(allowed)}
        self._mode = mode
        self._stats["last_decision"] = f"mode={mode}"
        return {"status": "ok", "mode": self._mode}

    def mark_user_activity(self):
        self._last_user_activity = time.time()

    def detect_user_activity(self) -> bool:
        try:
            import pyautogui
            pos = pyautogui.position()
            cur = (int(pos.x), int(pos.y)) if hasattr(pos, "x") else (int(pos[0]), int(pos[1]))
            if self._last_mouse is None:
                self._last_mouse = cur
                return False
            moved = abs(cur[0] - self._last_mouse[0]) + abs(cur[1] - self._last_mouse[1])
            self._last_mouse = cur
            if moved > 8:
                self.mark_user_activity()
                return True
        except Exception as e:
            _logger.debug("detect_user_activity 执行失败: %s", e)
        return self.user_active

    @property
    def user_active(self) -> bool:
        return time.time() - self._last_user_activity < self._idle_seconds

    def route_action(self, action: Dict[str, Any], source: str = "agent") -> Dict[str, Any]:
        self.detect_user_activity()
        at = action.get("action_type", "")
        self._stats["last_action"] = at
        target = self._choose_target(action, source)
        if target == "real_desktop":
            self._stats["routed_real"] += 1
            self._stats["last_decision"] = "real_desktop"
            return {"decision": "allow_real", "target": target}
        if target == "windows_desktop":
            switched = self._windows_desktop.create_or_switch_to_model()
            if switched:
                self._stats["routed_windows_desktop"] += 1
                self._stats["last_decision"] = "windows_desktop"
                return {"decision": "allow_real", "target": target, "switched": True}
            self._stats["last_decision"] = "windows_desktop_fallback_model"
            return self._execute_model(action, fallback=True)
        if target == "queue":
            self._queue.append({"ts": time.time(), "action": action, "source": source})
            self._stats["queued"] += 1
            self._stats["last_decision"] = "queued"
            return {"decision": "queued", "target": "queue", "queue_size": len(self._queue)}
        return self._execute_model(action)

    def after_real_action(self, route: Dict[str, Any]):
        if route.get("target") == "windows_desktop" and route.get("switched"):
            self._windows_desktop.switch_back_user()

    def drain_queue_to_model(self, limit: int = 20) -> Dict[str, Any]:
        count = 0
        while self._queue and count < limit:
            item = self._queue.popleft()
            self._execute_model(item["action"])
            count += 1
        return {"status": "ok", "drained": count, "queue_size": len(self._queue)}

    def get_status(self) -> Dict[str, Any]:
        resources = RESOURCE_SCANNER.scan()
        return {
            "mode": self._mode,
            "user_active": self.user_active,
            "user_idle_seconds": round(time.time() - self._last_user_activity, 2),
            "queue_size": len(self._queue),
            "stats": dict(self._stats),
            "resources": resources,
            "windows_desktop": self._windows_desktop.get_status(),
            "model_desktop": MODEL_DESKTOP.get("stats", MODEL_DESKTOP),
        }

    def _choose_target(self, action: Dict[str, Any], source: str) -> str:
        if action.get("force_target"):
            return action.get("force_target")
        if self._mode == self.MODE_AGENT_CONTROL:
            return "real_desktop"
        if self._mode == self.MODE_MODEL_DESKTOP:
            return "model_desktop"
        if self._mode == self.MODE_WINDOWS_DESKTOP:
            return "windows_desktop"
        if self._mode == self.MODE_USER_PRIORITY:
            return "model_desktop" if self.user_active else "real_desktop"
        resources = RESOURCE_SCANNER.scan()
        recommended = resources.get("recommended_target", "model_desktop")
        if self.user_active:
            return "model_desktop"
        if recommended == "windows_virtual_desktop":
            return "windows_desktop"
        if recommended == "secondary_screen":
            return "real_desktop"
        return "model_desktop"

    def _execute_model(self, action: Dict[str, Any], fallback: bool = False) -> Dict[str, Any]:
        result = MODEL_DESKTOP.execute(action)
        self._stats["routed_model_desktop"] += 1
        self._stats["last_decision"] = "model_desktop_fallback" if fallback else "model_desktop"
        return {"decision": "handled", "target": "model_desktop", "result": result}


CONTROL_ARBITER = ControlArbiter()

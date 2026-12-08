from __future__ import annotations
from common.L3_0_base import BaseModule

import time
from typing import Any, Dict, List


class SystemResourceScanner(BaseModule):
    def __init__(self):
        self._last_scan = 0.0
        self._cache: Dict[str, Any] = {}

    def scan(self, force: bool = False) -> Dict[str, Any]:
        now = time.time()
        if not force and self._cache and now - self._last_scan < 2.0:
            return dict(self._cache)
        resources = {
            "screens": self._scan_screens(),
            "windows": self._scan_windows(),
            "virtual_desktop_supported": True,
            "recommended_target": "model_desktop",
            "reason": "用户活跃时使用内置模型桌面；用户授权后可切换Windows虚拟桌面或真实桌面",
        }
        resources["recommended_target"] = self._choose_target(resources)
        self._cache = resources
        self._last_scan = now
        return dict(resources)

    def _scan_screens(self) -> List[Dict[str, Any]]:
        try:
            import pyautogui
            w, h = pyautogui.size()
            return [{"id": "primary", "x": 0, "y": 0, "width": int(w), "height": int(h), "primary": True}]
        except Exception as e:
            return [{"id": "primary", "x": 0, "y": 0, "width": 1920, "height": 1080, "primary": True, "error": str(e)}]

    def _scan_windows(self) -> List[Dict[str, Any]]:
        windows: List[Dict[str, Any]] = []
        try:
            import pygetwindow as gw
            for idx, win in enumerate(gw.getAllWindows()[:80]):
                title = (getattr(win, "title", "") or "").strip()
                if not title:
                    continue
                windows.append({
                    "id": idx,
                    "title": title[:120],
                    "left": int(getattr(win, "left", 0) or 0),
                    "top": int(getattr(win, "top", 0) or 0),
                    "width": int(getattr(win, "width", 0) or 0),
                    "height": int(getattr(win, "height", 0) or 0),
                    "active": bool(getattr(win, "isActive", False)),
                    "visible": bool(getattr(win, "visible", True)),
                })
        except Exception as e:
            windows.append({"id": "scanner_error", "title": str(e), "left": 0, "top": 0, "width": 0, "height": 0, "active": False})
        return windows

    def _choose_target(self, resources: Dict[str, Any]) -> str:
        screens = resources.get("screens", [])
        if len(screens) > 1:
            return "secondary_screen"
        if resources.get("virtual_desktop_supported"):
            return "windows_virtual_desktop"
        return "model_desktop"


RESOURCE_SCANNER = SystemResourceScanner()

# -*- coding: utf-8 -*-
"""
天道 AI 虚拟桌面内核 — 演示与浏览器组件

提取自 virtual_desktop.py，包含:
  VirtualBrowser  — 在虚拟桌面内运行 Chromium
  demo()          — 演示 + 测试入口
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import time
import numpy as np

from common.L1_0_definitions.constants import SEP
import logging
_logger = logging.getLogger(__name__)


def _get_backend_classes():
    """延迟导入以避免循环依赖"""
    from .virtual_desktop import (
        VirtualDesktopManager, WSLVirtualDesktop,
        WindowsNativeDesktop, RemoteVNCDesktop,
    )
    return VirtualDesktopManager, WSLVirtualDesktop, WindowsNativeDesktop, RemoteVNCDesktop


class VirtualBrowser(BaseModule):
    """
    在虚拟桌面内运行 Chromium 浏览器，使用 playwright 控制。
    截图从虚拟桌面获取。
    """
    def __init__(self, desktop):
        self.desktop = desktop
        self._browser = None
        self._playwright = None

    def open(self, url: str = "about:blank") -> bool:
        try:
            if self.desktop._backend_name == "wsl":
                self.desktop._backend._wsl_exec(f"chromium-browser {url} &")
            else:
                # [P398] 走 OSAL.open_url（跨平台），移除 start msedge 直调
                from common.L3_0_base.os_abstraction import get_os_adapter
                if not get_os_adapter().open_url(url):
                    return False
            time.sleep(2)
            return True
        except Exception as e:
            _logger.warning("open 执行失败: %s", e)
            return False

    def navigate(self, url: str) -> bool:
        return self.open(url)

    def get_page_screenshot(self) -> np.ndarray:
        return self.desktop.screenshot()


# ═══════════════════════════════════════════════════════════
# 演示 + 测试入口
# ═══════════════════════════════════════════════════════════
def demo():
    VirtualDesktopManager, WSLVirtualDesktop, WindowsNativeDesktop, RemoteVNCDesktop = _get_backend_classes()

    print(f"\n{SEP}")
    print(f"  天道 AI 虚拟桌面内核 v14.0 — 三后端自动探测")
    print(f"{SEP}\n")

    # 探测
    print("  ── 后端探测 ──")
    backends_info = {}
    for name, cls in [("wsl", WSLVirtualDesktop), ("native", WindowsNativeDesktop), ("vnc", RemoteVNCDesktop)]:
        inst = cls()
        avail = inst.available()
        backends_info[name] = {"name": inst.name, "available": avail}
        status = "✅ 可用" if avail else "⚠ 不可用(回退)"
        print(f"  {name:8s}: {inst.name:25s} → {status}")

    print(f"\n  ── 自动选择 ──")
    desktop = VirtualDesktopManager(preferred="auto")
    status = desktop.get_status()
    print(f"  选中: {status['backend_label']}")
    print(f"  后端key: {status['backend']}")
    print()

    # 启动
    print("  ── 启动虚拟桌面 ──")
    ok = desktop.start(width=1920, height=1080)
    print(f"  {'✅ 启动成功' if ok else '⚠ 启动失败(回退到当前桌面截图)'}")
    print(f"  屏幕大小: {desktop.screen_size()}")
    print()

    # 演示操作循环
    print(f"  ── 10步演示 ──")
    print(f"  {'步':>3} | {'操作':10s} | {'参数':20s} | 截图尺寸 | 耗时")
    print(f"  {'─'*3}─┼─{'─'*10}─┼─{'─'*20}─┼─{'─'*8}─┼─{'─'*6}")

    for i in range(10):
        t0 = time.time()

        if i == 0:
            frame = desktop.screenshot()
            action = "screenshot"
            params = f"init"
        elif i == 1:
            frame = desktop.screenshot()
            action = "screenshot"
            params = f"warm"
        elif i == 2:
            desktop.move(100, 100)
            action = "move"
            params = "(100,100)"
            frame = desktop.screenshot()
        elif i == 3:
            desktop.move(500, 400)
            action = "move"
            params = "(500,400)"
            frame = desktop.screenshot()
        elif i == 4:
            desktop.click(500, 400)
            action = "click"
            params = "(500,400)"
            frame = desktop.screenshot()
        elif i == 5:
            desktop.scroll(-300)
            action = "scroll"
            params = "down 300"
            frame = desktop.screenshot()
        elif i == 6:
            desktop.scroll(300)
            action = "scroll"
            params = "up 300"
            frame = desktop.screenshot()
        elif i == 7:
            desktop.launch_app("notepad")
            action = "launch"
            params = "notepad"
            frame = desktop.screenshot()
        elif i == 8:
            desktop.type_text("Hello from AI")
            action = "type"
            params = "Hello from AI"
            frame = desktop.screenshot()
        elif i == 9:
            frame = desktop.screenshot()
            action = "screenshot"
            params = "final"
        else:
            frame = desktop.screenshot()
            action = "screenshot"
            params = ""

        dt = (time.time() - t0) * 1000
        shape = frame.shape if frame is not None else (0, 0)
        print(f"  {i + 1:3d} | {action:10s} | {params:20s} | {shape[1]}x{shape[0]} | "
              f"{dt:4.0f}ms")

        time.sleep(0.3)

    desktop.close()

    # 最终报告
    print(f"\n{SEP}")
    print("  📊 虚拟桌面最终状态")
    print(f"{SEP}\n")
    status = desktop.get_status()
    print(f"  {'后端':<15s}: {status['backend_label']}")
    print(f"  {'分辨率':<15s}: {status['screen_size']}")
    print(f"  {'动作记录':<15s}: {status['actions_logged']} 条")
    print(f"  {'截图缓存':<15s}: {status['screenshots_cached']} 帧")
    print(f"\n  💾 数据目录: {desktop.data_dir}")

    print(f"\n{SEP}")
    print(f"  虚拟桌面内核就绪 — AI现在有了自己的桌面环境")
    print(f"  后端: {status['backend_label']} ({status['backend']})")
    print(f"  {'通过WSL提供完整Linux桌面' if status['backend']=='wsl' else '通过Win32/PyAutoGUI操作当前桌面'}")
    print(f"{SEP}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="天道AI虚拟桌面内核")
    parser.add_argument("--backend", choices=["auto", "wsl", "native", "vnc"], default="auto")
    parser.add_argument("--demo", action="store_true", help="运行演示")
    parser.add_argument("--start", action="store_true", help="启动虚拟桌面守护进程")
    args = parser.parse_args()

    if args.demo or not args.start:
        demo()
    else:
        VirtualDesktopManager = _get_backend_classes()[0]
        desktop = VirtualDesktopManager(preferred=args.backend)
        desktop.start()
        print(f"虚拟桌面启动: {desktop.get_status()}")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt as e:
            _logger.warning("_demo 执行失败: %s", e)
            desktop.close()

# -*- coding: utf-8 -*-
"""
离屏工作区容器 (Offscreen Workspace) — P729 Phase 2 最小雏形

功能：
    在 headless 浏览器（playwright）中渲染"数字人专属电脑"的应用界面，
    并将渲染结果作为真实图像帧捕获，供全脑视觉感知批次消费。
    与主桌面 mss 捕获通道完全独立：不触碰前台窗口、不创建可见窗口、
    不干扰 training_step_mixin.py 中 P726 块的主桌面感知路径。

依赖：
    - playwright (sync_api)：headless chromium / Edge 渲染
    - numpy：帧数组与批次格式转换
    - PIL (Pillow)：截图字节 -> numpy 数组（playwright screenshot 原生支持 png bytes）

创建时间：2026-10-16
所属包：common.L4_0_engines.vision.visual.virtual_screen
路线依据：P727 设计重定向 — CreateDesktop 虚拟桌面实测不可行，走离屏表面渲染。

使用示例：
    ws = OffscreenWorkspace(viewport_width=1280, viewport_height=720)
    ws.start()
    ws.open_page("https://example.com")          # 或本地 HTML 路径 / HTML 字符串
    frame = ws.capture_frame()                    # -> np.ndarray (H,W,3) uint8 RGB
    batch_img = ws.frame_for_batch(frame)         # -> np.ndarray (1,3,64,64) float32
    ws.close()
"""
from __future__ import annotations

import io
import logging
import os
import time
from typing import Any, Dict, Optional, Union

import numpy as np
_logger = logging.getLogger(__name__)

try:
    from PIL import Image
    _PIL_AVAILABLE = True
except ImportError as e:  # pragma: no cover
    _logger.debug("offscreen_workspace 执行失败: %s", e)
    _PIL_AVAILABLE = False

from playwright.sync_api import sync_playwright, Browser, BrowserContext, Page, Playwright


logger = logging.getLogger(__name__)


class OffscreenWorkspace:
    """离屏工作区容器 — headless 浏览器渲染 + 帧捕获。

    生命周期：
        start() -> open_page(url_or_html) -> capture_frame()* -> close()

    属性：
        viewport_width / viewport_height：渲染视口尺寸（像素）
        channel：浏览器通道，"chromium"（默认，playwright 自带）或 "msedge"
        headless：默认 True（无窗口，离屏）
    """

    def __init__(
        self,
        viewport_width: int = 1280,
        viewport_height: int = 720,
        channel: str = "chromium",
        headless: bool = True,
        navigation_timeout_ms: int = 30000,
        shared_playwright: Optional[Any] = None,
        shared_browser: Optional[Any] = None,
    ):
        self.viewport_width = int(viewport_width)
        self.viewport_height = int(viewport_height)
        self.channel = channel
        self.headless = headless
        self.navigation_timeout_ms = int(navigation_timeout_ms)

        # [P733] 共享 driver 模式：多实例并行时由 Hub 提供同一 playwright/browser
        #   （playwright sync 同线程只允许一个 driver——多实例各自 start() 会触发
        #   "Sync API inside asyncio loop" 冲突），每实例独立 context/page。
        self._shared_pw = shared_playwright
        self._shared_browser = shared_browser

        self._pw: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None
        self._started = False

    # ------------------------------------------------------------------ #
    # 生命周期
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        """启动 headless 浏览器。无可见窗口，不改变前台窗口。

        共享 driver 模式（shared_playwright/shared_browser 已提供）：直接复用
        Hub 的 playwright/browser，本实例只建独立 context/page——多实例并行
        无 asyncio loop 冲突。独立模式：自身启动 playwright+browser（P729 行为）。
        """
        if self._started:
            logger.warning("OffscreenWorkspace 已启动，跳过重复 start()")
            return

        if self._shared_pw is not None and self._shared_browser is not None:
            # [P733] 共享 driver：复用 Hub 的 playwright/browser
            self._context = self._shared_browser.new_context(
                viewport={"width": self.viewport_width, "height": self.viewport_height},
            )
            self._context.set_default_navigation_timeout(self.navigation_timeout_ms)
            self._page = self._context.new_page()
            self._started = True
            logger.info(
                "OffscreenWorkspace 就绪（共享 driver）：视口 %dx%d",
                self.viewport_width, self.viewport_height,
            )
            return

        self._pw = sync_playwright().start()

        launch_kwargs = {
            "headless": self.headless,
            "args": [
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-gpu",
                "--mute-audio",
            ],
        }
        if self.channel == "msedge":
            launch_kwargs["channel"] = "msedge"
            logger.info("OffscreenWorkspace 启动：headless Edge (msedge channel)")
        else:
            logger.info("OffscreenWorkspace 启动：headless chromium")

        self._browser = self._pw.chromium.launch(**launch_kwargs)
        self._context = self._browser.new_context(
            viewport={"width": self.viewport_width, "height": self.viewport_height},
        )
        self._context.set_default_navigation_timeout(self.navigation_timeout_ms)
        self._page = self._context.new_page()
        self._started = True
        logger.info(
            "OffscreenWorkspace 就绪：视口 %dx%d headless=%s",
            self.viewport_width, self.viewport_height, self.headless,
        )

    def open_page(self, url_or_html: str) -> None:
        """加载页面。

        Args:
            url_or_html: 三种形式之一：
                1. http(s):// URL — 真实网页
                2. 本地文件绝对路径（.html）— file:// 协议加载
                3. 以 "<" 开头的 HTML 字符串 — set_content 直接渲染
        """
        if not self._started or self._page is None:
            raise RuntimeError("OffscreenWorkspace 未启动，请先调用 start()")

        target = url_or_html.strip()

        if target.startswith("<"):
            # 内联 HTML 字符串
            logger.info("加载内联 HTML（长度=%d）", len(target))
            self._page.set_content(target, wait_until="load")
        elif target.startswith(("http://", "https://")):
            logger.info("加载远程 URL：%s", target)
            self._page.goto(target, wait_until="load")
        else:
            # 本地文件路径
            abs_path = os.path.abspath(target)
            if not os.path.exists(abs_path):
                raise FileNotFoundError(f"本地 HTML 文件不存在：{abs_path}")
            file_url = "file:///" + abs_path.replace("\\", "/")
            logger.info("加载本地文件：%s", file_url)
            self._page.goto(file_url, wait_until="load")

        # 等待一小段时间让字体/布局稳定
        try:
            self._page.wait_for_load_state("networkidle", timeout=5000)
        except Exception as e:
            # networkidle 在某些页面（持续轮询）会超时，忽略即可
            logger.warning("open_page 执行失败: %s", e)

    # ------------------------------------------------------------------ #
    # 帧捕获
    # ------------------------------------------------------------------ #
    def capture_frame(self) -> np.ndarray:
        """捕获当前页面帧。

        Returns:
            np.ndarray：形状 (H, W, 3)，dtype=uint8，RGB 顺序。
            失败时抛出 RuntimeError（不返回零矩阵，避免静默假帧）。
        """
        if not self._started or self._page is None:
            raise RuntimeError("OffscreenWorkspace 未启动，请先调用 start() + open_page()")

        png_bytes = self._page.screenshot(type="png", full_page=False)

        if _PIL_AVAILABLE:
            img = Image.open(io.BytesIO(png_bytes))
            img = img.convert("RGB")
            frame = np.asarray(img, dtype=np.uint8)
        else:
            # 兜底：不依赖 PIL，用 numpy 直接解 PNG（较慢，仅在 PIL 缺失时）
            import cv2  # type: ignore
            arr = np.frombuffer(png_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            frame = bgr[:, :, ::-1].copy()  # BGR -> RGB

        return frame

    # ------------------------------------------------------------------ #
    # 批次格式转换
    # ------------------------------------------------------------------ #
    @staticmethod
    def frame_for_batch(
        frame: np.ndarray,
        out_size: int = 64,
    ) -> np.ndarray:
        """将捕获帧转换为 P726 感知批次契约格式。

        Args:
            frame: capture_frame() 返回的 (H,W,3) uint8 RGB 帧
            out_size: 输出边长（默认 64）

        Returns:
            np.ndarray：形状 (1, 3, out_size, out_size)，dtype=float32，
                        像素值归一化到 [0.0, 1.0]（pixel / 255.0）。
                        对应 batch["images"] 格式。
        """
        if frame is None or frame.size == 0:
            raise ValueError("frame 为空，无法转换为批次格式")

        # 缩放
        if _PIL_AVAILABLE:
            img = Image.fromarray(frame)
            img = img.resize((out_size, out_size), Image.BILINEAR)
            resized = np.asarray(img, dtype=np.uint8)
        else:
            import cv2  # type: ignore
            resized = cv2.resize(frame, (out_size, out_size), interpolation=cv2.INTER_LINEAR)

        # HWC -> CHW
        chw = np.transpose(resized, (2, 0, 1)).astype(np.float32) / 255.0
        # 加 batch 维
        nchw = np.expand_dims(chw, axis=0)
        return np.ascontiguousarray(nchw, dtype=np.float32)

    # ------------------------------------------------------------------ #
    # 关闭
    # ------------------------------------------------------------------ #
    def close(self) -> None:
        """关闭浏览器并释放资源。可重复调用。

        共享 driver 模式：只关闭本实例 context/page，共享 playwright/browser
        由 Hub.close_all() 统一关闭。
        """
        if self._shared_pw is not None and self._shared_browser is not None:
            # [P733] 共享模式：只关 context，不动共享 browser/playwright
            try:
                if self._context is not None:
                    self._context.close()
            except Exception as e:
                logger.debug("共享 context 关闭异常：%s", e)
            self._page = None
            self._context = None
            self._started = False
            logger.info("OffscreenWorkspace 已关闭（共享 driver，context 释放）")
            return

        try:
            if self._context is not None:
                self._context.close()
        except Exception as e:
            logger.debug("context 关闭异常：%s", e)
        try:
            if self._browser is not None:
                self._browser.close()
        except Exception as e:
            logger.debug("browser 关闭异常：%s", e)
        try:
            if self._pw is not None:
                self._pw.stop()
        except Exception as e:
            logger.debug("playwright 停止异常：%s", e)

        self._page = None
        self._context = None
        self._browser = None
        self._pw = None
        self._started = False
        logger.info("OffscreenWorkspace 已关闭")

    # ------------------------------------------------------------------ #
    # 上下文管理器支持
    # ------------------------------------------------------------------ #
    def __enter__(self) -> "OffscreenWorkspace":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception as e:
            logger.warning("__del__ 执行失败: %s", e)


def create_offscreen_workspace(
    viewport_width: int = 1280,
    viewport_height: int = 720,
    channel: str = "chromium",
    headless: bool = True,
) -> OffscreenWorkspace:
    """工厂函数：创建离屏工作区容器（未 start，需调用方显式 start()）。"""
    return OffscreenWorkspace(
        viewport_width=viewport_width,
        viewport_height=viewport_height,
        channel=channel,
        headless=headless,
    )


class OffscreenWorkspaceHub:
    """离屏工作区 Hub — 多应用并行 + 动作闭环（P733 Phase 3 完整版）

    功能：
        1. 多实例并行：管理多个 OffscreenWorkspace 实例（每实例独立 headless
           页面/URL/本地文件），创建/列出/关闭/切换。
        2. 通道分流供给：capture_active_batch() 输出 P726 批次契约 (1,3,64,64)
           float32——训练侧帧步优先取离屏帧（images_source="offscreen"），
           主桌面帧保持 "main"（P726 管道不混）。
        3. 动作闭环：execute_action() 将数字人操作命令（navigate/click/type/
           scroll/wait）作用于活动工作区（playwright），动作后重新捕获帧——
           "数字人在专属电脑里干活"。

    单例：get_offscreen_hub() 供训练侧通道分流与 action_dispatcher offscreen
    后端共用（同一 Hub 实例，避免多浏览器进程）。
    """

    def __init__(self):
        self._workspaces: Dict[str, OffscreenWorkspace] = {}
        self._active_id: Optional[str] = None
        self._seq = 0
        # [P733] 共享 playwright driver（单 driver 多 context/page——多实例并行）
        self._pw: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._channel = "chromium"

    # ------------------------------------------------------------------ #
    # 共享 driver
    # ------------------------------------------------------------------ #
    def _ensure_driver(self, channel: str = "chromium", headless: bool = True) -> None:
        """确保共享 playwright driver 就绪（懒启动，仅一次）。

        playwright sync 同线程只允许一个 driver——多实例共享同一 browser，
        各自独立 context/page，避免 "Sync API inside asyncio loop" 冲突。
        """
        if self._pw is not None:
            return
        self._channel = channel
        self._pw = sync_playwright().start()
        launch_kwargs = {
            "headless": headless,
            "args": [
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-gpu",
                "--mute-audio",
            ],
        }
        if channel == "msedge":
            launch_kwargs["channel"] = "msedge"
        self._browser = self._pw.chromium.launch(**launch_kwargs)
        logger.info("OffscreenWorkspaceHub 共享 driver 就绪（channel=%s headless=%s）",
                    channel, headless)

    # ------------------------------------------------------------------ #
    # 多实例管理
    # ------------------------------------------------------------------ #
    def create_workspace(
        self,
        name: Optional[str] = None,
        url_or_html: Optional[str] = None,
        viewport_width: int = 1280,
        viewport_height: int = 720,
        channel: str = "chromium",
        headless: bool = True,
        auto_start: bool = True,
    ) -> str:
        """创建（并可选启动+加载页面）一个离屏工作区，返回工作区 id。

        name 缺省时自动生成 ws_<n>；首实例自动设为活动工作区。
        多实例共享同一 playwright/browser（第一个实例的 channel 生效），
        每实例独立 context/page（独立会话/URL/页面）。
        """
        wid = name or f"ws_{self._seq}"
        self._seq += 1
        if wid in self._workspaces:
            raise ValueError(f"工作区 id 已存在: {wid}")
        ws = OffscreenWorkspace(
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            channel=channel,
            headless=headless,
        )
        if auto_start:
            self._ensure_driver(channel=channel, headless=headless)
            ws = OffscreenWorkspace(
                viewport_width=viewport_width,
                viewport_height=viewport_height,
                channel=channel,
                headless=headless,
                shared_playwright=self._pw,
                shared_browser=self._browser,
            )
            ws.start()
            if url_or_html:
                ws.open_page(url_or_html)
        self._workspaces[wid] = ws
        if self._active_id is None:
            self._active_id = wid
        logger.info("OffscreenWorkspaceHub 创建工作区: %s (active=%s)", wid, wid == self._active_id)
        return wid

    def list_workspaces(self) -> list:
        """列出全部工作区（id/active/started）。"""
        return [
            {
                "id": wid,
                "active": wid == self._active_id,
                "started": ws._started,
            }
            for wid, ws in self._workspaces.items()
        ]

    def close_workspace(self, wid: str) -> bool:
        """关闭指定工作区并释放浏览器资源。"""
        ws = self._workspaces.pop(wid, None)
        if ws is None:
            logger.warning("OffscreenWorkspaceHub 关闭不存在的工作区: %s", wid)
            return False
        ws.close()
        if self._active_id == wid:
            self._active_id = next(iter(self._workspaces), None)
        logger.info("OffscreenWorkspaceHub 已关闭工作区: %s", wid)
        return True

    def switch_workspace(self, wid: str) -> bool:
        """切换活动工作区（后续帧捕获/动作均作用于该工作区）。"""
        if wid not in self._workspaces:
            logger.warning("OffscreenWorkspaceHub 切换不存在的工作区: %s", wid)
            return False
        self._active_id = wid
        logger.info("OffscreenWorkspaceHub 切换到工作区: %s", wid)
        return True

    def get_active(self) -> Optional[OffscreenWorkspace]:
        """当前活动工作区实例。"""
        if self._active_id is None:
            return None
        return self._workspaces.get(self._active_id)

    def has_active(self) -> bool:
        """是否有可捕获的活动工作区（started + 已开页面）。"""
        ws = self.get_active()
        return ws is not None and ws._started and ws._page is not None

    # ------------------------------------------------------------------ #
    # 通道分流供给
    # ------------------------------------------------------------------ #
    def capture_active_frame(self) -> Optional[np.ndarray]:
        """活动工作区帧 (H,W,3) uint8 RGB。无活动工作区返回 None。"""
        ws = self.get_active()
        if ws is None or not ws._started:
            return None
        return ws.capture_frame()

    def capture_active_batch(self, out_size: int = 64) -> Optional[np.ndarray]:
        """活动工作区帧 → P726 批次契约 (1,3,64,64) float32。

        训练侧帧步优先取此值（images_source="offscreen"）；返回 None 时
        训练侧回退主桌面帧（images_source="main"，P726 原路径）。
        """
        frame = self.capture_active_frame()
        if frame is None:
            return None
        return OffscreenWorkspace.frame_for_batch(frame, out_size=out_size)

    # ------------------------------------------------------------------ #
    # 动作闭环（数字人操作命令 → 离屏执行 → 动作后帧）
    # ------------------------------------------------------------------ #
    def execute_action(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """执行动作命令（作用于活动工作区），动作后重捕获帧。

        action 支持类型：
            navigate: {"type": "navigate", "url": "..."}
            click:    {"type": "click", "selector": "#btn"}
            type:     {"type": "type", "selector": "#input", "text": "..."}
            scroll:   {"type": "scroll", "delta_y": 300}
            wait:     {"type": "wait", "ms": 500}

        Returns:
            {"ok": bool, "frame_norm": float, "message": str}
        """
        ws = self.get_active()
        if ws is None or not ws._started or ws._page is None:
            return {"ok": False, "frame_norm": 0.0, "message": "无活动工作区"}
        page = ws._page
        act_type = action.get("type", "")
        try:
            if act_type == "navigate":
                page.goto(action["url"], wait_until="load")
                try:
                    page.wait_for_load_state("networkidle", timeout=5000)
                except Exception as e:
                    logger.warning("execute_action 执行失败: %s", e)
            elif act_type == "click":
                page.click(action["selector"])
            elif act_type == "type":
                page.fill(action["selector"], action["text"])
            elif act_type == "scroll":
                page.mouse.wheel(0, int(action.get("delta_y", 0)))
            elif act_type == "wait":
                time.sleep(int(action.get("ms", 500)) / 1000.0)
            else:
                return {"ok": False, "frame_norm": 0.0,
                        "message": f"未知动作类型: {act_type}"}
            # 动作后帧变化 → 重新捕获（自动进批次由训练侧帧步消费）
            _frame = ws.capture_frame()
            _batch = OffscreenWorkspace.frame_for_batch(_frame)
            return {
                "ok": True,
                "frame_norm": float(np.linalg.norm(_batch)),
                "message": f"{act_type} 执行成功（帧 norm={np.linalg.norm(_batch):.4f}）",
            }
        except Exception as e:
            return {"ok": False, "frame_norm": 0.0, "message": str(e)[:120]}

    def close_all(self) -> None:
        """关闭全部工作区并释放共享 playwright driver。"""
        for wid in list(self._workspaces):
            self.close_workspace(wid)
        self._active_id = None
        try:
            if self._browser is not None:
                self._browser.close()
        except Exception as e:
            logger.debug("共享 browser 关闭异常：%s", e)
        try:
            if self._pw is not None:
                self._pw.stop()
        except Exception as e:
            logger.debug("共享 playwright 停止异常：%s", e)
        self._browser = None
        self._pw = None
        logger.info("OffscreenWorkspaceHub 已关闭全部工作区与共享 driver")


_HUB: Optional[OffscreenWorkspaceHub] = None


def get_offscreen_hub() -> OffscreenWorkspaceHub:
    """全局单例 Hub（懒创建）——训练侧通道分流与 action_dispatcher offscreen
    后端共用。playwright 依赖缺失时仍返回 Hub（创建工作区时才报错）。"""
    global _HUB
    if _HUB is None:
        _HUB = OffscreenWorkspaceHub()
    return _HUB


__all__ = [
    "OffscreenWorkspace",
    "OffscreenWorkspaceHub",
    "create_offscreen_workspace",
    "get_offscreen_hub",
]

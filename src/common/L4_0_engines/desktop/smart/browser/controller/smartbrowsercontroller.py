# -*- coding: utf-8 -*-
"""
smart_browser_controller - SmartBrowserController
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Optional

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.desktop.smart.browser.controller.browsermode import BrowserMode
from common.L4_0_engines.desktop.smart.browser.controller.smartbrowserconfig import SmartBrowserConfig
from common.L4_0_engines.desktop.smart.browser.controller.useractivitystate import UserActivityState

logger = logging.getLogger(__name__)


class SmartBrowserController(BaseModule):
    """
    智能浏览器控制器
    
    自动检测用户状态并切换模式：
    - 用户空闲 > 5秒 → 可视化模式
    - 用户开始操作 → 无头模式
    - AI主动请求 → 切换到对应模式
    """
    
    _instance: Optional['SmartBrowserController'] = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, config: SmartBrowserConfig = None):
        if self._initialized:
            return
        
        self._config = config or SmartBrowserConfig()
        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None
        
        # 模式状态
        self._current_mode: BrowserMode = self._config.default_mode
        self._effective_mode: BrowserMode = BrowserMode.HEADLESS  # 实际运行模式
        
        # 用户活动检测
        self._user_state = UserActivityState()
        self._activity_thread: Optional[threading.Thread] = None
        self._running = False
        
        # 模式切换回调
        self._on_mode_change: Optional[Callable] = None
        
        self._initialized = True
        logger.info("🧠 SmartBrowserController 已初始化")
    
    # ═══════════════════════════════════════════════════════════
    # 用户活动检测
    # ═══════════════════════════════════════════════════════════
    
    def _get_last_input_time_windows(self) -> float:
        """获取Windows最后输入时间（自系统启动以来的毫秒tick）"""
        try:
            import win32api
            return float(win32api.GetLastInputInfo())
        except Exception as e:
            logger.debug(f"获取最后输入时间失败: {e}")
            return 0.0
    
    def _detect_user_activity(self):
        """检测用户活动 - 在后台线程运行"""
        import win32api
        
        last_mouse_pos = win32api.GetCursorPos()
        last_input_tick = win32api.GetLastInputInfo()
        last_time = time.time()
        
        while self._running:
            try:
                current_time = time.time()
                
                # 检测鼠标活动
                try:
                    current_pos = win32api.GetCursorPos()
                    if current_pos != last_mouse_pos:
                        self._user_state.last_mouse_time = current_time
                        last_mouse_pos = current_pos
                except Exception as e:
                    logger.debug("_detect_user_activity 执行失败: %s", e)
                
                # 检测键盘/综合输入活动（GetLastInputInfo 覆盖鼠标+键盘）
                try:
                    current_input_tick = win32api.GetLastInputInfo()
                    if current_input_tick != last_input_tick:
                        self._user_state.last_keyboard_time = current_time
                        last_input_tick = current_input_tick
                except Exception as e:
                    logger.debug("_detect_user_activity 执行失败: %s", e)
                
                # 计算空闲时间
                last_input = max(
                    self._user_state.last_mouse_time,
                    self._user_state.last_keyboard_time
                )
                self._user_state.idle_duration = current_time - last_input
                
                # 判断用户是否活跃
                was_active = self._user_state.is_user_active
                self._user_state.is_user_active = (
                    self._user_state.idle_duration < self._config.idle_threshold_seconds
                )
                
                # 状态变化时切换模式
                if was_active != self._user_state.is_user_active:
                    self._auto_switch_mode()
                
                time.sleep(self._config.poll_interval)
                
            except Exception as e:
                logger.debug(f"活动检测异常: {e}")
                time.sleep(self._config.poll_interval)
    
    def _auto_switch_mode(self):
        """根据用户状态自动切换模式"""
        if self._current_mode != BrowserMode.AUTO:
            return
        
        old_mode = self._effective_mode
        
        if self._user_state.is_user_active:
            # 用户活跃 → 无头模式
            if self._effective_mode != BrowserMode.HEADLESS:
                self._switch_to_headless()
        else:
            # 用户空闲 → 可视化模式
            if self._effective_mode != BrowserMode.VISIBLE:
                self._switch_to_visible()
        
        if old_mode != self._effective_mode and self._config.show_transition_notice:
            self._show_transition_notice(old_mode, self._effective_mode)
    
    def _show_transition_notice(self, from_mode: BrowserMode, to_mode: BrowserMode):
        """显示切换提示"""
        if to_mode == BrowserMode.HEADLESS:
            print("🔒 [SmartBrowser] 检测到用户操作 → 切换到无头模式（后台运行）")
        else:
            print("👁️ [SmartBrowser] 用户空闲 → 切换到可视化模式")
    
    def _switch_to_headless(self):
        """切换到无头模式"""
        try:
            if self._browser:
                self._browser.close()
                self._browser = None
                self._context = None
                self._page = None
            
            from playwright.sync_api import sync_playwright
            if self._playwright is None:
                self._playwright = sync_playwright().start()
            self._browser = self._playwright.chromium.launch(headless=True)
            self._context = self._browser.new_context(viewport={"width": 1280, "height": 720})
            self._page = self._context.new_page()
            self._effective_mode = BrowserMode.HEADLESS
            
            logger.info("✅ 已切换到无头模式")
            
            if self._on_mode_change:
                self._on_mode_change(BrowserMode.HEADLESS)
                
        except Exception as e:
            logger.error(f"❌ 切换到无头模式失败: {e}")

    def _switch_to_visible(self):
        """切换到可视化模式"""
        try:
            if self._browser:
                self._browser.close()
                self._browser = None
                self._context = None
                self._page = None
            
            from playwright.sync_api import sync_playwright
            if self._playwright is None:
                self._playwright = sync_playwright().start()
            self._browser = self._playwright.chromium.launch(headless=False)
            self._context = self._browser.new_context(viewport={"width": 1280, "height": 720})
            self._page = self._context.new_page()
            self._effective_mode = BrowserMode.VISIBLE
            
            logger.info("✅ 已切换到可视化模式")
            
            if self._on_mode_change:
                self._on_mode_change(BrowserMode.VISIBLE)
                
        except Exception as e:
            logger.error(f"❌ 切换到可视化模式失败: {e}")
    
    # ═══════════════════════════════════════════════════════════
    # 公共接口
    # ═══════════════════════════════════════════════════════════
    
    def start(self):
        """启动控制器"""
        self._running = True
        
        # 启动用户活动检测线程
        if self._current_mode == BrowserMode.AUTO:
            self._activity_thread = threading.Thread(
                target=self._detect_user_activity,
                daemon=True
            )
            self._activity_thread.start()
            logger.info("🔍 用户活动检测已启动")
        
        # 初始化浏览器
        if self._effective_mode == BrowserMode.HEADLESS:
            self._switch_to_headless()
        else:
            self._switch_to_visible()
    
    def stop(self):
        """停止控制器"""
        self._running = False
        
        try:
            if self._page:
                self._page.close()
            if self._context:
                self._context.close()
            if self._browser:
                self._browser.close()
            if self._playwright:
                self._playwright.stop()
        except Exception as e:
            logger.warning("stop 执行失败: %s", e)
        
        self._page = None
        self._context = None
        self._browser = None
        self._playwright = None
        
        logger.info("✅ SmartBrowserController 已停止")
    
    def set_mode(self, mode: BrowserMode):
        """
        手动设置模式
        
        Args:
            mode: HEADLESS / VISIBLE / AUTO
        """
        self._current_mode = mode
        
        if mode == BrowserMode.HEADLESS:
            self._switch_to_headless()
        elif mode == BrowserMode.VISIBLE:
            self._switch_to_visible()
        else:  # AUTO
            self._auto_switch_mode()
        
        logger.info(f"📌 模式已设置为: {mode.value}")
    
    def request_visible_mode(self, duration: float = 0):
        """
        请求切换到可视化模式
        
        Args:
            duration: 持续时间（秒），0表示直到手动切换
        """
        logger.info("👁️ 请求切换到可视化模式")
        self.set_mode(BrowserMode.VISIBLE)
        
        if duration > 0:
            threading.Timer(duration, lambda: self.set_mode(BrowserMode.AUTO)).start()
    
    def request_headless_mode(self, duration: float = 0):
        """
        请求切换到无头模式
        
        Args:
            duration: 持续时间（秒），0表示直到手动切换
        """
        logger.info("🔒 请求切换到无头模式")
        self.set_mode(BrowserMode.HEADLESS)
        
        if duration > 0:
            threading.Timer(duration, lambda: self.set_mode(BrowserMode.AUTO)).start()
    
    def open_url(self, url: str) -> bool:
        """打开URL"""
        if not self._page:
            logger.error("❌ 浏览器未初始化")
            return False
        
        try:
            self._page.goto(url, wait_until="domcontentloaded", timeout=30000)
            return True
        except Exception as e:
            logger.error(f"❌ 打开URL失败: {e}")
            return False
    
    def get_content(self) -> str:
        """获取页面内容"""
        if not self._page:
            return ""
        try:
            return self._page.content()
        except Exception as e:
            logger.warning("get_content 执行失败: %s", e)
            return ""
    
    def get_text(self) -> str:
        """获取页面文本"""
        if not self._page:
            return ""
        try:
            return self._page.inner_text("body")
        except Exception as e:
            logger.warning("get_text 执行失败: %s", e)
            return ""
    
    def take_screenshot(self, path: str = None) -> Optional[bytes]:
        """截图"""
        if not self._page:
            return None
        try:
            if path:
                self._page.screenshot(path=path, full_page=False)
            else:
                return self._page.screenshot(full_page=False)
        except Exception as e:
            logger.warning("take_screenshot 执行失败: %s", e)
            return None
        return None
    
    def search_douyin(self, query: str) -> list:
        """搜索抖音"""
        if not self.open_url(f"https://www.douyin.com/search/{query}"):
            return []
        
        time.sleep(2)
        
        videos = []
        try:
            self._page.wait_for_selector("div", timeout=10000)
            
            titles = self._page.query_selector_all("h3, .title, [class*='title']")
            for title in titles[:10]:
                try:
                    text = title.inner_text()
                    if text.strip():
                        videos.append({
                            "title": text.strip(),
                            "platform": "douyin",
                        })
                except Exception as e:
                    logger.warning("search_douyin 执行失败: %s", e)
                    continue
        except Exception as e:
            logger.warning("search_douyin 执行失败: %s", e)
        
        return videos
    
    @property
    def current_mode(self) -> BrowserMode:
        """当前设置的模式"""
        return self._current_mode
    
    @property
    def effective_mode(self) -> BrowserMode:
        """实际运行的模式"""
        return self._effective_mode
    
    @property
    def user_state(self) -> UserActivityState:
        """用户活动状态"""
        return self._user_state
    
    @property
    def is_user_active(self) -> bool:
        """用户是否正在操作"""
        return self._user_state.is_user_active


# ═══════════════════════════════════════════════════════════
# 全局单例
# ═══════════════════════════════════════════════════════════

_global_controller: Optional[SmartBrowserController] = None


def get_smart_browser() -> SmartBrowserController:
    """获取全局智能浏览器控制器"""
    global _global_controller
    if _global_controller is None:
        _global_controller = SmartBrowserController()
        _global_controller.start()
    return _global_controller


def close_smart_browser():
    """关闭全局智能浏览器控制器"""
    global _global_controller
    if _global_controller:
        _global_controller.stop()
        _global_controller = None


# ═══════════════════════════════════════════════════════════
# 使用示例
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("    天道系统 - 智能浏览器控制器")
    print("=" * 60)
    print()
    
    print("📋 三种模式说明:")
    print("  1. AUTO (自动) - 根据用户状态自动切换")
    print("  2. HEADLESS - 无头模式，后台运行")
    print("  3. VISIBLE - 可视化模式")
    print()
    
    # 启动控制器
    controller = SmartBrowserController()
    controller.start()
    
    print(f"✅ 智能浏览器已启动")
    print(f"   当前模式: {controller.effective_mode.value}")
    print(f"   用户状态: {'活跃' if controller.is_user_active else '空闲'}")
    print()
    
    try:
        # 演示：搜索抖音
        print("🔍 搜索抖音...")
        videos = controller.search_douyin("AI人工智能")
        print(f"找到 {len(videos)} 个视频")
        
        # 演示：手动切换模式
        print("\n📌 演示手动切换...")
        controller.set_mode(BrowserMode.VISIBLE)
        input("按 Enter 切换回自动模式...")
        controller.set_mode(BrowserMode.AUTO)
        
        print("\n✅ 演示完成")
        
    finally:
        controller.stop()
        print("\n✅ 智能浏览器已关闭")


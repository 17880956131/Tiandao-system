#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
天道系统 - 安全浏览器控制器

特点：
1. 支持无头模式（headless）- 不会干扰用户操作
2. 支持可视化模式（用户可监控）
3. 自动降级机制
4. 抖音学习支持
"""
from common.L3_0_base import BaseModule

import os
import sys
import time
import logging
from typing import Optional, List, Dict, Any

from ._types import BrowserConfig

logger = logging.getLogger(__name__)


class SafeBrowserController(BaseModule):
    """
    安全浏览器控制器
    
    两种模式：
    1. headless=True: 无头模式，后台运行，不干扰用户操作
    2. headless=False: 可视化模式，可以看到浏览器操作
    """
    
    _instance: Optional['SafeBrowserController'] = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, config: BrowserConfig = None):
        if self._initialized:
            return
        
        self._config = config or BrowserConfig()
        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None
        self._initialized = True
        self._is_running = False
    
    def _ensure_playwright(self) -> bool:
        """确保 playwright 可用"""
        if self._playwright is not None:
            return True
        
        try:
            from playwright.sync_api import sync_playwright
            self._playwright = sync_playwright().start()
            return True
        except ImportError as e:
            logger.debug("_ensure_playwright 执行失败: %s", e)
            logger.error("❌ Playwright 未安装，请运行: pip install playwright && playwright install chromium")
            return False
        except Exception as e:
            logger.error(f"❌ Playwright 启动失败: {e}")
            return False
    
    def _ensure_browser(self) -> bool:
        """确保浏览器可用"""
        if self._browser is not None:
            return True
        
        if not self._ensure_playwright():
            return False
        
        try:
            # 启动浏览器
            launch_kwargs = {
                "headless": self._config.headless,
                "slow_mo": self._config.slow_mo,
            }
            
            if self._config.browser_channel == "chromium":
                self._browser = self._playwright.chromium.launch(**launch_kwargs)
            elif self._config.browser_channel == "firefox":
                self._browser = self._playwright.firefox.launch(**launch_kwargs)
            elif self._config.browser_channel == "webkit":
                self._browser = self._playwright.webkit.launch(**launch_kwargs)
            else:
                self._browser = self._playwright.chromium.launch(**launch_kwargs)
            
            # 创建上下文
            context_kwargs = {
                "viewport": {
                    "width": self._config.viewport_width,
                    "height": self._config.viewport_height,
                },
            }
            
            if self._config.user_agent:
                context_kwargs["user_agent"] = self._config.user_agent
            
            self._context = self._browser.new_context(**context_kwargs)
            self._page = self._context.new_page()
            self._is_running = True
            
            logger.info(f"✅ 浏览器已启动 (headless={self._config.headless})")
            return True
            
        except Exception as e:
            logger.error(f"❌ 浏览器启动失败: {e}")
            return False
    
    def open_url(self, url: str) -> bool:
        """打开 URL"""
        if not self._ensure_browser():
            return False
        
        try:
            self._page.goto(url, wait_until="domcontentloaded", timeout=30000)
            logger.info(f"✅ 已打开: {url}")
            return True
        except Exception as e:
            logger.error(f"❌ 打开失败: {e}")
            return False
    
    def get_content(self) -> str:
        """获取页面内容"""
        if not self._ensure_browser():
            return ""
        
        try:
            return self._page.content()
        except Exception as e:
            logger.warning("get_content 执行失败: %s", e)
            return ""
    
    def get_text(self) -> str:
        """获取页面文本"""
        if not self._ensure_browser():
            return ""
        
        try:
            return self._page.inner_text("body")
        except Exception as e:
            logger.warning("get_text 执行失败: %s", e)
            return ""
    
    def take_screenshot(self, path: str = None) -> Optional[bytes]:
        """截图"""
        if not self._ensure_browser():
            return None
        
        try:
            if path:
                self._page.screenshot(path=path, full_page=False)
                logger.info(f"✅ 截图已保存: {path}")
                return None
            else:
                return self._page.screenshot(full_page=False)
        except Exception as e:
            logger.error(f"❌ 截图失败: {e}")
            return None
    
    def search_douyin(self, query: str) -> List[Dict[str, str]]:
        """搜索抖音内容"""
        if not self.open_url(f"https://www.douyin.com/search/{query}"):
            return []
        
        time.sleep(2)  # 等待页面加载
        
        videos = []
        try:
            # 等待视频列表加载
            self._page.wait_for_selector("div", timeout=10000)
            
            # 提取视频信息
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
            logger.warning(f"⚠️ 提取视频信息失败: {e}")
        
        return videos
    
    def learn_from_douyin(self, url: str, max_scrolls: int = 5) -> Dict[str, Any]:
        """从抖音视频学习"""
        if not self.open_url(url):
            return {"success": False, "error": "无法打开页面"}
        
        time.sleep(2)
        
        content = self.get_text()
        screenshot = self.take_screenshot()
        
        # 滚动页面加载更多内容
        for _ in range(max_scrolls):
            try:
                self._page.evaluate("window.scrollBy(0, 500)")
                time.sleep(1)
            except Exception as e:
                logger.warning("learn_from_douyin 执行失败: %s", e)
                break
        
        return {
            "success": True,
            "url": url,
            "content": content[:5000],
            "has_screenshot": screenshot is not None,
        }
    
    def close(self):
        """关闭浏览器"""
        try:
            if self._page:
                self._page.close()
            if self._context:
                self._context.close()
            if self._browser:
                self._browser.close()
            if self._playwright:
                self._playwright.stop()
            
            self._page = None
            self._context = None
            self._browser = None
            self._playwright = None
            self._is_running = False
            
            logger.info("✅ 浏览器已关闭")
        except Exception as e:
            logger.error(f"❌ 关闭浏览器失败: {e}")
    
    @property
    def is_running(self) -> bool:
        return self._is_running
    
    @property
    def config(self) -> BrowserConfig:
        return self._config


def create_safe_browser(headless: bool = True) -> SafeBrowserController:
    """创建安全浏览器控制器"""
    config = BrowserConfig(headless=headless)
    return SafeBrowserController(config)


def learn_from_douyin_safe(query: str, headless: bool = True) -> Dict[str, Any]:
    """安全地从抖音学习（自动管理浏览器生命周期）"""
    browser = create_safe_browser(headless=headless)
    try:
        videos = browser.search_douyin(query)
        return {
            "success": True,
            "query": query,
            "videos": videos,
            "mode": "headless" if headless else "visible",
        }
    finally:
        browser.close()


# 使用示例
if __name__ == "__main__":
    print("=" * 60)
    print("    天道系统 - 安全浏览器控制器")
    print("=" * 60)
    print()
    
    # 1. 无头模式（不干扰用户）- 推荐
    print("🔍 模式1: 无头模式（后台运行，不干扰用户）")
    browser = create_safe_browser(headless=True)
    if browser._ensure_browser():
        print("✅ 浏览器启动成功")
        
        # 搜索抖音
        print("\n📺 搜索抖音视频...")
        videos = browser.search_douyin("AI人工智能")
        print(f"找到 {len(videos)} 个视频")
        
        browser.close()
    
    # 2. 可视化模式（可以看到操作）
    print("\n" + "-" * 60)
    print("🔍 模式2: 可视化模式（可见但会干扰）")
    print("⚠️ 注意: 此模式会控制您的鼠标和键盘!")
    
    browser = create_safe_browser(headless=False)
    if browser._ensure_browser():
        browser.open_url("https://www.douyin.com")
        input("按 Enter 关闭浏览器...")
        browser.close()
    
    print("\n✅ 测试完成")

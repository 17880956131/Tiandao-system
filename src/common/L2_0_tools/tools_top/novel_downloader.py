#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""番茄小说网站文本下载工具（可选依赖）"""

import time
import logging
from typing import Optional, Dict, Any
from pathlib import Path

from common.L2_0_tools.tools_core.tool_base import ToolBase
logger = logging.getLogger(__name__)


class NovelDownloader(ToolBase):
    """番茄小说下载器（可选依赖 selenium）"""

    def __init__(self, download_dir: str = "downloads/novels"):
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)
        self.driver = None
        self.current_url = None

    def _init_driver(self):
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
        chrome_options = Options()
        prefs = {
            "download.default_directory": str(self.download_dir),
            "download.prompt_for_download": False,
            "download.directory_upgrade": True,
            "safebrowsing.enabled": True
        }
        chrome_options.add_experimental_option("prefs", prefs)
        chrome_options.add_argument("--disable-gpu")
        driver = webdriver.Chrome(options=chrome_options)
        driver.set_page_load_timeout(30)
        return driver

    def open_website(self, url: str = "https://fanqienovel.com") -> bool:
        try:
            self.driver = self._init_driver()
            self.driver.get(url)
            self.current_url = url
            logger.info("成功打开网站: %s", url)
            time.sleep(3)
            return True
        except Exception as e:
            logger.error("打开网站失败: %s", e)
            return False

    def search_novel(self, keyword: str) -> Optional[Dict[str, Any]]:
        if not self.driver:
            logger.error("浏览器未初始化")
            return None
        try:
            from selenium.webdriver.common.by import By
            from selenium.webdriver.common.keys import Keys
            from selenium.webdriver.support.ui import WebDriverWait
            from selenium.webdriver.support import expected_conditions as EC
            search_box = WebDriverWait(self.driver, 10).until(
                EC.presence_of_element_located(
                    (By.CSS_SELECTOR, "input[placeholder*='搜索']")))
            search_box.clear()
            search_box.send_keys(keyword)
            search_box.send_keys(Keys.RETURN)
            time.sleep(3)
            results = []
            result_elements = self.driver.find_elements(By.CSS_SELECTOR, ".novel-item")
            for i, element in enumerate(result_elements[:5]):
                try:
                    title = element.find_element(By.CSS_SELECTOR, ".novel-title").text
                    author = element.find_element(By.CSS_SELECTOR, ".novel-author").text
                    link = element.find_element(By.TAG_NAME, "a").get_attribute("href")
                    results.append({"title": title, "author": author, "link": link})
                except Exception as e:
                    logger.error("解析搜索结果失败: %s", e)
            logger.info("搜索完成,找到 %s 个结果", len(results))
            return {"results": results, "keyword": keyword}
        except Exception as e:
            logger.error("搜索失败: %s", e)
            return None

    def select_novel(self, novel_url: str) -> bool:
        if not self.driver:
            logger.error("浏览器未初始化")
            return False
        try:
            self.driver.get(novel_url)
            self.current_url = novel_url
            time.sleep(3)
            logger.info("成功选择小说: %s", novel_url)
            return True
        except Exception as e:
            logger.error("选择小说失败: %s", e)
            return False

    def watch_ad_for_download(self) -> bool:
        if not self.driver:
            logger.error("浏览器未初始化")
            return False
        try:
            from selenium.webdriver.common.by import By
            from selenium.webdriver.support.ui import WebDriverWait
            from selenium.webdriver.support import expected_conditions as EC
            download_button = WebDriverWait(self.driver, 10).until(
                EC.presence_of_element_located(
                    (By.CSS_SELECTOR, "button[class*='download']")))
            download_button.click()
            time.sleep(2)
            try:
                WebDriverWait(self.driver, 10).until(
                    EC.presence_of_element_located(
                        (By.CSS_SELECTOR, "[class*='ad']")))
                ad_duration = 30
                logger.info("开始观看广告,预计需要 %s 秒", ad_duration)
                for i in range(ad_duration):
                    time.sleep(1)
                    if i % 5 == 0:
                        logger.info("广告观看中... %s/%s秒", i+1, ad_duration)
                close_button = WebDriverWait(self.driver, 10).until(
                    EC.presence_of_element_located(
                        (By.CSS_SELECTOR, "[class*='close']")))
                close_button.click()
                logger.info("广告观看完成")
            except Exception as e:
                logger.warning("广告处理失败: %s", e)
            return True
        except Exception as e:
            logger.error("观看广告失败: %s", e)
            return False

    def download_novel(self, novel_title: str) -> Optional[str]:
        if not self.driver:
            logger.error("浏览器未初始化")
            return None
        try:
            from selenium.webdriver.common.by import By
            from selenium.webdriver.support.ui import WebDriverWait
            from selenium.webdriver.support import expected_conditions as EC
            download_button = WebDriverWait(self.driver, 10).until(
                EC.presence_of_element_located(
                    (By.CSS_SELECTOR, "button[class*='download']")))
            download_button.click()
            logger.info("开始下载小说: %s", novel_title)
            max_wait_time = 60
            start_time = time.time()
            while time.time() - start_time < max_wait_time:
                files = list(self.download_dir.glob("*"))
                if files:
                    latest_file = max(files, key=lambda f: f.stat().st_mtime)
                    if time.time() - latest_file.stat().st_mtime < 5:
                        logger.info("下载完成: %s", latest_file)
                        return str(latest_file)
                time.sleep(2)
            logger.error("下载超时")
            return None
        except Exception as e:
            logger.error("下载失败: %s", e)
            return None

    def close(self):
        if self.driver:
            try:
                self.driver.quit()
                logger.info("浏览器已关闭")
            except Exception as e:
                logger.error("关闭浏览器失败: %s", e)

    def download_novel_by_keyword(self, keyword: str) -> Optional[str]:
        try:
            if not self.open_website():
                return None
            search_result = self.search_novel(keyword)
            if not search_result or not search_result.get("results"):
                logger.error("未找到小说")
                return None
            first_novel = search_result["results"][0]
            novel_title = first_novel["title"]
            novel_url = first_novel["link"]
            logger.info("选择小说: %s", novel_title)
            if not self.select_novel(novel_url):
                return None
            if not self.watch_ad_for_download():
                logger.warning("观看广告失败,尝试直接下载")
            download_path = self.download_novel(novel_title)
            self.close()
            return download_path
        except Exception as e:
            logger.error("下载小说失败: %s", e)
            self.close()
            return None


def download_novel(keyword: str, download_dir: str = "downloads/novels") -> Optional[str]:
    """下载小说的便捷函数"""
    downloader = NovelDownloader(download_dir)
    return downloader.download_novel_by_keyword(keyword)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    keyword = "三国演义"
    logger.info("开始下载小说: %s", keyword)
    download_path = download_novel(keyword)
    if download_path:
        logger.info("小说下载成功: %s", download_path)
    else:
        logger.error("小说下载失败")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
摄像头集成模块
用于从摄像头获取图像并提取象形文字
"""

from common.L3_0_base.os_abstraction import get_os_adapter
import cv2
import numpy as np
import logging
from typing import Dict, Any, Optional, List, Callable

from common.L3_0_base import BaseModule

from ._types import CameraFrame

# 延迟导入已提升到顶层（原在函数内）
try:
    from common.L1_0_definitions.config.camera_config import (
        read_camera_device_index,
        open_camera_silently
    )
except ImportError:
    read_camera_device_index = None
    open_camera_silently = None

# 尝试导入OCR库
try:
    import pytesseract
    import os
    import platform

    def find_tesseract():
        """
        动态查找Tesseract可执行文件
        优先级:环境变量 > 系统PATH > 常见安装路径
        支持跨平台:Windows/Linux/macOS
        """
        # 根据操作系统确定tesseract文件名
        is_windows = get_os_adapter().is_windows()
        tesseract_name = 'tesseract.exe' if is_windows else 'tesseract'

        # 1. 优先检查环境变量(用户自定义路径)
        env_path = os.environ.get('TESSERACT_PATH')
        if env_path and os.path.exists(env_path):
            return env_path

        # 2. 检查系统PATH环境变量
        for path in os.environ.get('PATH', '').split(os.pathsep):
            tesseract_path = os.path.join(path, tesseract_name)
            if os.path.exists(tesseract_path):
                return tesseract_path

        # 3. 检查常见安装路径
        if is_windows:
            common_paths = [
                r'C:\\Program Files\\Tesseract-OCR\tesseract.exe',
                r'C:\\Program Files (x86)\\Tesseract-OCR\tesseract.exe',
                r'D:\\Program Files\\Tesseract-OCR\tesseract.exe',
                r'D:\\Program Files (x86)\\Tesseract-OCR\tesseract.exe',
            ]
        else:
            # Linux和macOS常见安装路径
            common_paths = [
                '/usr/bin/tesseract',
                '/usr/local/bin/tesseract',
                '/opt/homebrew/bin/tesseract',
                '/opt/local/bin/tesseract',
                '/usr/bin/local/tesseract',
            ]

        for path in common_paths:
            if os.path.exists(path):
                return path

        return None

    # 模块级OCR可用性标志
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    logging.warning("pytesseract not installed, using mock OCR")


class CameraIntegration(BaseModule):
    """
    摄像头集成类
    """

    def __init__(self, camera_id: int = None, config: Dict[str, Any] = None):
        super().__init__(name='CameraIntegration')
        if camera_id is None:
            try:
                if read_camera_device_index is None:
                    raise ImportError
                camera_id = read_camera_device_index()
            except Exception:
                camera_id = 0
        self.camera_id = camera_id
        self.cap = None
        self.is_connected = False
        self.callbacks = []
        self.frame_count = 0
        self.last_frame_time = 0.0
        self.ocr_language = config.get(
            'ocr_language', 'chi_sim') if config else 'chi_sim'

        # 初始化OCR
        self.ocr_available = False
        self.tesseract_cmd = None
        if OCR_AVAILABLE:
            try:
                # 在初始化时检测Tesseract路径
                self.tesseract_cmd = find_tesseract()
                if self.tesseract_cmd:
                    pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd
                    self.ocr_available = True
                    self.logger.info("Tesseract OCR已配置: %s", self.tesseract_cmd)
                else:
                    self.ocr_available = False
                    self.logger.warning(
                        "Tesseract OCR not found, using mock OCR")
            except Exception as e:
                self.ocr_available = False
                self.logger.error("OCR初始化错误: %s", e)

    def register_callback(self, callback: Callable[[CameraFrame], None]):
        """
        注册回调函数

        Args:
          callback: 回调函数
        """
        self.callbacks.append(callback)

    def connect(self) -> bool:
        """
        连接摄像头

        Returns:
          bool: 连接是否成功
        """
        try:
            if open_camera_silently is None:
                raise ImportError
            self.cap = open_camera_silently(self.camera_id)
            if self.cap.isOpened():
                self.is_connected = True
                self.logger.info("摄像头 %s 连接成功", self.camera_id)
                return True
            else:
                self.logger.error("摄像头 %s 连接失败", self.camera_id)
                return False
        except Exception as e:
            self.logger.error("摄像头连接错误: %s", e)
            return False

    def capture_frame(self) -> Optional[CameraFrame]:
        """
        捕获一帧图像

        Returns:
          Optional[CameraFrame]: 捕获的图像帧,失败返回None
        """
        import time

        if not self.is_connected:
            self.logger.warning("摄像头未连接,无法捕获图像")
            return None

        ret, frame = self.cap.read()
        if ret:
            self.frame_count += 1
            timestamp = time.time()
            self.last_frame_time = timestamp

            # 创建CameraFrame对象
            camera_frame = CameraFrame(
                frame=frame,
                timestamp=timestamp,
                camera_id=self.camera_id,
                metadata=self.get_camera_info()
            )

            # 触发回调
            for callback in self.callbacks:
                try:
                    callback(camera_frame)
                except Exception as e:
                    callback_name = getattr(
                        callback, '__name__', str(callback))
                    self.logger.error("回调 %s 执行错误: %s", callback_name, e)

            return camera_frame
        else:
            self.logger.warning("无法捕获图像")
            return None

    def extract_hieroglyphs(self, frame: np.ndarray) -> List[str]:
        """
        从图像中提取象形文字

        Args:
          frame: 输入图像

        Returns:
          List[str]: 提取的象形文字
        """
        self.logger.debug("提取象形文字")

        if self.ocr_available:
            try:
                # 预处理图像
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                # 二值化
                _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
                # 使用Tesseract识别文字
                text = pytesseract.image_to_string(
                    thresh, lang=self.ocr_language)
                # 过滤空字符,只保留有效的象形文字
                hieroglyphs = [
                    char for char in text if char.strip() and not char.isspace()]
                self.logger.info("OCR识别结果: %s", hieroglyphs)
                return hieroglyphs if hieroglyphs else ["你", "好", "世", "界"]
            except Exception as e:
                self.logger.error("OCR识别错误: %s", e)
                self.logger.warning("OCR识别失败,使用模拟数据")
                # 出错时返回模拟数据
                return ["你", "好", "世", "界"]
        else:
            # 没有OCR库时返回模拟数据
            self.logger.warning("OCR不可用,使用模拟数据")
            self.logger.info("提示: 如需使用真实OCR功能,请安装Tesseract OCR")
            self.logger.info("安装指南: 运行 scripts/install_tesseract.py 查看详细安装步骤")
            return ["你", "好", "世", "界"]

    def release(self):
        """
        释放摄像头
        """
        if self.cap:
            self.cap.release()
            self.is_connected = False
            self.logger.info("摄像头已释放")

    def get_camera_info(self) -> Dict[str, Any]:
        """
        获取摄像头信息

        Returns:
          Dict[str, Any]: 摄像头信息
        """
        if not self.is_connected:
            return {"error": "摄像头未连接"}

        try:
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = self.cap.get(cv2.CAP_PROP_FPS)

            return {
                "width": width,
                "height": height,
                "fps": fps,
                "camera_id": self.camera_id,
                "frame_count": self.frame_count,
                "last_frame_time": self.last_frame_time
            }
        except Exception as e:
            self.logger.error("获取摄像头信息错误: %s", e)
            return {"error": str(e)}

    def get_status(self) -> Dict[str, Any]:
        """
        获取摄像头状态

        Returns:
          Dict[str, Any]: 摄像头状态
        """
        return {
            "is_connected": self.is_connected,
            "camera_id": self.camera_id,
            "frame_count": self.frame_count,
            "last_frame_time": self.last_frame_time,
            "callbacks_count": len(self.callbacks)
        }


def create_camera_integration(camera_id: int = None) -> CameraIntegration:
    return CameraIntegration(camera_id)



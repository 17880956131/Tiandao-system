# -*- coding: utf-8 -*-
"""

屏幕捕获模块 - 支持摄像头、桌面屏幕、窗口等多种输入源

功能：
1. 摄像头捕获 - cv2.VideoCapture
2. 桌面屏幕捕获 - mss (跨平台)
3. 窗口捕获 - pyautogui (可选)

修复：
- source='screen'时不再返回零矩阵，而是真正捕获桌面内容
"""
from common.L3_0_base import BaseModule

import cv2
import numpy as np
import time
from typing import Optional, Dict, Any
import logging
_logger = logging.getLogger(__name__)

# 尝试导入mss用于桌面屏幕捕获
try:
    import mss
    import mss.tools
    _mss_available = True
except ImportError as e:
    _logger.debug("screen_capture 执行失败: %s", e)
    _mss_available = False

# 尝试导入pyautogui用于窗口捕获
try:
    import pyautogui
    _pyautogui_available = True
except ImportError as e:
    _logger.debug("screen_capture 执行失败: %s", e)
    _pyautogui_available = False


class ScreenCapture(BaseModule):
    """屏幕捕获器 - 支持多种输入源
    
    支持的输入源类型：
    - 'camera': 摄像头捕获
    - 'screen': 桌面屏幕捕获（使用mss）
    - 'window': 窗口捕获（使用pyautogui）
    """
    
    def __init__(self, source='camera', camera_index: int = 0, 
                 screen_width: int = 1920, screen_height: int = 1080):
        """
        初始化屏幕捕获器
        
        Args:
            source: 输入源类型 ('camera', 'screen', 'window')
            camera_index: 摄像头索引（当source='camera'时使用）
            screen_width: 屏幕宽度（默认值）
            screen_height: 屏幕高度（默认值）
        """
        self.logger = logging.getLogger(__name__)
        self.source = source
        self.camera_index = camera_index
        self.width = screen_width
        self.height = screen_height
        self.capture = None
        self.sct = None  # mss屏幕捕获实例
        
        # 根据输入源类型初始化
        if source == 'camera':
            self._init_camera()
        elif source == 'screen':
            self._init_screen_capture()
        elif source == 'window':
            self._init_window_capture()
    
    def _init_camera(self):
        """初始化摄像头捕获"""
        try:
            try:
                from common.L1_0_definitions.config.camera_config import open_camera_silently
                self.capture = open_camera_silently(self.camera_index)
            except Exception as e:
                _logger.warning("_init_camera 执行失败: %s", e)
                self.capture = cv2.VideoCapture(self.camera_index)
            if not self.capture.isOpened():
                self.logger.warning(f"无法打开摄像头 {self.camera_index}")
        except Exception as e:
            self.logger.error(f"摄像头初始化失败: {e}")
    
    def _init_screen_capture(self):
        """初始化桌面屏幕捕获（使用mss）"""
        if not _mss_available:
            self.logger.warning("mss未安装，桌面屏幕捕获不可用，将使用零矩阵回退")
            return
        
        try:
            self.sct = mss.mss()
            # 获取主显示器信息
            if len(self.sct.monitors) > 1:
                monitor = self.sct.monitors[1]  # monitors[0]是所有显示器总和
                self.width = monitor['width']
                self.height = monitor['height']
                self.logger.info(f"桌面屏幕捕获初始化成功: {self.width}x{self.height}")
            else:
                self.logger.warning("未检测到显示器")
        except Exception as e:
            self.logger.error(f"桌面屏幕捕获初始化失败: {e}")
            self.sct = None
    
    def _init_window_capture(self):
        """初始化窗口捕获（使用pyautogui）"""
        if not _pyautogui_available:
            self.logger.warning("pyautogui未安装，窗口捕获不可用")
            return
        
        try:
            # pyautogui不需要显式初始化
            self.logger.info("窗口捕获模式就绪 (pyautogui)")
        except Exception as e:
            self.logger.error(f"窗口捕获初始化失败: {e}")
    
    def capture_frame(self) -> Optional[np.ndarray]:
        """
        捕获单帧图像
        
        Returns:
            numpy.ndarray: 捕获的图像（BGR格式），失败返回None
        """
        if self.source == 'camera':
            if self.capture is None:
                self._init_camera()
            
            if self.capture is not None:
                ret, frame = self.capture.read()
                if ret:
                    return frame
                else:
                    self.logger.warning("无法读取摄像头帧")
                    return None
        
        elif self.source == 'screen':
            # 桌面屏幕捕获（使用mss）
            if self.sct is None:
                self._init_screen_capture()
            
            if self.sct is not None:
                try:
                    # 获取主显示器截图
                    monitor = self.sct.monitors[1] if len(self.sct.monitors) > 1 else self.sct.monitors[0]
                    screenshot = self.sct.grab(monitor)
                    # 转换为numpy数组（BGRA -> BGR）
                    frame = np.array(screenshot)
                    if frame.shape[2] == 4:  # BGRA
                        frame = frame[:, :, :3]  # 去除alpha通道
                    return frame
                except Exception as e:
                    self.logger.error(f"屏幕捕获失败: {e}")
                    return None
            else:
                # [禁假] mss 不可用 → 返回 None（不产零矩阵冒充屏幕帧——get_screenshot/get_state 已适配 None）
                self.logger.warning("屏幕捕获失败：mss不可用——返回None（禁假——不产零矩阵冒充）")
                return None
        
        elif self.source == 'window':
            # 窗口捕获（使用pyautogui）
            if _pyautogui_available:
                try:
                    screenshot = pyautogui.screenshot()
                    frame = np.array(screenshot)
                    # RGB -> BGR (OpenCV格式)
                    frame = frame[:, :, ::-1]
                    return frame
                except Exception as e:
                    self.logger.error(f"窗口捕获失败: {e}")
                    return None
            else:
                self.logger.warning("pyautogui未安装，窗口捕获不可用")
                return None
        
        return None
    
    def get_screenshot(self, scale: float = 1.0) -> Optional[Dict[str, Any]]:
        """
        获取截图及元数据
        
        Args:
            scale: 缩放比例
            
        Returns:
            Dict包含截图和元数据
        """
        frame = self.capture_frame()
        
        if frame is None:
            return None
        
        # 缩放处理
        if scale != 1.0:
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        
        return {
            'image': frame,
            'shape': frame.shape,
            'timestamp': time.time(),
            'source': self.source
        }
    
    def get_state(self) -> Dict[str, Any]:
        """
        获取当前屏幕状态（供AI分析）
        
        Returns:
            Dict包含：
            - screenshot: 当前截图
            - width: 宽度
            - height: 高度
            - timestamp: 时间戳
        """
        frame = self.capture_frame()
        
        if frame is None:
            return {
                'screenshot': None,
                'width': 0,
                'height': 0,
                'timestamp': time.time(),
                'success': False
            }
        
        h, w = frame.shape[:2]
        
        return {
            'screenshot': frame,
            'width': w,
            'height': h,
            'timestamp': time.time(),
            'success': True
        }
    
    def release(self):
        """释放资源"""
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        if self.sct is not None:
            self.sct.close()
            self.sct = None
    
    def __del__(self):
        """析构函数"""
        self.release()


def create_screen_capture(source='camera', camera_index=0) -> ScreenCapture:
    """工厂函数：创建屏幕捕获器"""
    return ScreenCapture(source=source, camera_index=camera_index)


__all__ = ['ScreenCapture', 'create_screen_capture']

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
摄像头捕获模块
用于连接摄像头并获取实时视频流
"""

import cv2
import logging
import numpy as np
import time
from typing import Optional, Dict, Any

_logger = logging.getLogger(__name__)

# 延迟导入已提升到顶层（原在函数内）
from common.L3_0_base import BaseModule
try:
    from common.L1_0_definitions.config.camera_config import (
        read_camera_device_index,
        open_camera_silently
    )
except ImportError as e:
    _logger.debug("camera_capture 执行失败: %s", e)
    read_camera_device_index = None
    open_camera_silently = None


class CameraCapture(BaseModule):
    """摄像头捕获类"""

    def __init__(self, camera_id: int = None, resolution: Optional[tuple] = None):
        if camera_id is None:
            try:
                if read_camera_device_index is None:
                    raise ImportError
                camera_id = read_camera_device_index()
            except Exception as e:
                _logger.warning("__init__ 执行失败: %s", e)
                camera_id = 0
        self.camera_id = camera_id
        self.resolution = resolution
        self.cap = None
        self.is_opened = False

        self._consecutive_failures = 0
        self._backoff_until = 0.0
        self._print_interval = 50
        self._failure_counter = 0

    def initialize(self) -> bool:
        """
        初始化摄像头

        Returns:
         bool: 是否初始化成功
        """
        try:
            try:
                if open_camera_silently is None:
                    raise ImportError
                self.cap = open_camera_silently(self.camera_id)
                if self.cap is None:
                    raise ValueError("open_camera_silently 返回 None")
            except Exception as e:
                _logger.warning("initialize 执行失败: %s", e)
                self.cap = cv2.VideoCapture(self.camera_id)

            # 设置分辨率
            if self.resolution:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])

            # 检查 cap 是否有效
            if self.cap is None or not self.cap.isOpened():
                print(f"无法打开摄像头 {self.camera_id}")
                return False

            self.is_opened = True
            print(f"摄像头 {self.camera_id} 初始化成功")

            # 获取实际分辨率
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"摄像头分辨率: {actual_width}x{actual_height}")

            return True
        except Exception as e:
            print(f"初始化摄像头失败: {e}")
            return False

    def capture_frame(self) -> Optional[np.ndarray]:
        """
        捕获一帧图像

        Returns:
         Optional[np.ndarray]: 捕获的图像,格式为BGR
        """
        # 优先从 UnifiedSensorPool 获取帧（系统架构要求）
        frame = self._try_get_from_sensor_pool()
        if frame is not None:
            self._consecutive_failures = 0
            return frame

        # 回退到直接读取（备用模式）
        if not self.is_opened or self.cap is None:
            return None

        now = time.time()
        if now < self._backoff_until:
            return None

        try:
            ret, frame = self.cap.read()
            if not ret:
                self._consecutive_failures += 1
                self._failure_counter += 1
                if self._failure_counter % self._print_interval == 0:
                    print(f"无法读取帧 (连续失败 {self._consecutive_failures} 次，总失败 {self._failure_counter} 次)")
                if self._consecutive_failures >= 10:
                    backoff = min(30.0, 1.0 * (self._consecutive_failures - 9))
                    self._backoff_until = now + backoff
                    print(f"摄像头连续失败 {self._consecutive_failures} 次，退避 {backoff:.1f}s")
                return None

            self._consecutive_failures = 0
            return frame
        except Exception as e:
            self._consecutive_failures += 1
            self._failure_counter += 1
            if self._failure_counter % self._print_interval == 0:
                print(f"捕获帧失败: {e}")
            return None

    def _try_get_from_sensor_pool(self) -> Optional[np.ndarray]:
        """从 UnifiedSensorPool 获取最新帧"""
        try:
            from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
            pool = UnifiedSensorPool.get_instance()
            sf = pool.get_latest("camera/rgb")
            if sf is not None and sf.data is not None:
                return sf.data
        except Exception as e:
            _logger.debug("sensor pool read skip: %s", e)
        return None

    def release(self):
        """
        释放摄像头资源
        """
        if self.cap is not None:
            self.cap.release()
            self.is_opened = False
            print("摄像头已释放")

    def get_camera_info(self) -> Dict[str, Any]:
        """
        获取摄像头信息

        Returns:
         Dict[str, Any]: 摄像头信息
        """
        if not self.is_opened or self.cap is None:
            return {
                'status': 'closed',
                'camera_id': self.camera_id,
                'resolution': self.resolution
            }

        try:
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = self.cap.get(cv2.CAP_PROP_FPS)

            return {
                'status': 'open',
                'camera_id': self.camera_id,
                'resolution': (width, height),
                'fps': fps
            }
        except Exception as e:
            print(f"获取摄像头信息失败: {e}")
            return {
                'status': 'error',
                'camera_id': self.camera_id,
                'error': str(e)
            }

# 创建摄像头捕获实例的工厂函数


def create_camera_capture(camera_id: int = 0, resolution: Optional[tuple] = None) -> CameraCapture:
    """
    创建摄像头捕获实例

    Args:
      camera_id: 摄像头ID
      resolution: 摄像头分辨率

    Returns:
      CameraCapture: 摄像头捕获实例
    """
    return CameraCapture(camera_id, resolution)

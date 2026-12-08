# -*- coding: utf-8 -*-
"""摄像头源封装"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from typing import Optional
from common.L1_0_definitions.brand import get_logger
import threading
import time
import numpy as np

_logger = get_logger("perception.camera")

class CameraSourceWrapper(BaseModule):
    """摄像头源封装 - 对 CameraEye 的轻量封装
    
    提供连续帧给 ContinuousVideoUnderstanding，不依赖外部脚本
    """

    def __init__(self):
        self._camera = None
        self._available = False
        self._init_camera()

    def _init_camera(self):
        """初始化摄像头"""
        try:
            # [P494] 复用订阅激活的 camera_eye 单例（CAMERA_EYE，帧来自订阅池 cam0），
            # 原独立 new CameraEye() 未订阅→无帧→capture 恒 None（感知适配器感知未贯通）
            from common.L4_0_engines.vision.sources.camera_eye import CAMERA_EYE
            self._camera = CAMERA_EYE
            # available 用摄像头硬件检测（cv2.VideoCapture(0)，cam0 有物理摄像头）
            self._available = False
            try:
                import cv2
                _cap = cv2.VideoCapture(0)
                self._available = bool(_cap.isOpened())
                _cap.release()
            except Exception as e:
                _logger.debug("_init_camera 执行失败: %s", e)
                self._available = False
            _logger.info("[CameraSource] 摄像头初始化: %s",
                        "✅ 可用（复用订阅 camera_eye 单例）" if self._available else "⚠️ 不可用")
        except Exception as e:
            _logger.warning("[CameraSource] 摄像头初始化失败: %s", str(e)[:80])
            self._available = False

    def capture(self) -> Optional[np.ndarray]:
        """捕获一帧摄像头图像"""
        if not self._available:
            return None
        try:
            # [P494] camera_eye 无 capture_frame/capture，用实际接口 get_frame_jpeg/内部帧缓冲
            if hasattr(self._camera, 'get_frame_jpeg'):
                _jpg = self._camera.get_frame_jpeg()
                if _jpg:
                    try:
                        import cv2
                        _arr = cv2.imdecode(np.frombuffer(_jpg, np.uint8), cv2.IMREAD_COLOR)
                        if _arr is not None:
                            return _arr.astype(np.uint8)
                    except Exception as e:
                        _logger.warning("capture 执行失败: %s", e)
            _buf = getattr(self._camera, '_frame_buffer', None)
            if _buf is not None and getattr(_buf, 'size', 0) > 0:
                return np.asarray(_buf).astype(np.uint8)
            return None
        except Exception as e:
            _logger.debug("[CameraSource] 捕获失败: %s", str(e)[:40])
            return None

    @property
    def available(self) -> bool:
        return self._available

    def close(self):
        """释放摄像头"""
        if self._camera is not None:
            try:
                if hasattr(self._camera, 'release'):
                    self._camera.release()
                elif hasattr(self._camera, 'close'):
                    self._camera.close()
            except Exception as e:
                _logger.warning("close 执行失败: %s", e)
            self._camera = None
            self._available = False


# 屏幕源封装

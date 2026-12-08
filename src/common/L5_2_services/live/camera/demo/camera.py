# -*- coding: utf-8 -*-
"""LiveCameraDemo 相机模块"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

logger = logging.getLogger("LiveCameraDemo")

try:
    from common.L5_0_core.camera.config import (
        open_camera_silently,
        read_camera_device_index,
    )
except Exception as e:
    logger.debug("camera_config 导入失败: %s", e)
    open_camera_silently = None
    read_camera_device_index = None

# ═══ 相机初始化 ═══

def init_camera(camera_id: int) -> Optional[Any]:
    """初始化摄像头"""
    try:
        import cv2
        try:
            cap = open_camera_silently(camera_id)
        except Exception:
            cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            return None

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        return cap
    except Exception as e:
        logger.error("Camera init failed: %s", e)
        return None


def release_camera(cap: Any) -> None:
    """释放摄像头资源"""
    if cap is not None:
        cap.release()


def destroy_windows() -> None:
    """销毁所有OpenCV窗口"""
    try:
        import cv2
        cv2.destroyAllWindows()
    except Exception as e:
        logger.debug("destroy_windows 操作失败: %s", e)


# ═══ 默认相机ID获取 ═══

def get_default_camera_id() -> int:
    """获取默认相机ID"""
    try:
        return read_camera_device_index()
    except Exception:
        return 0

# -*- coding: utf-8 -*-
"""摄像头配置模块"""

from .config import (
    register_camera_owner,
    get_camera_owner,
    read_camera_device_index,
    scan_camera_index,
    open_camera_silently,
)
from .interface import (
    CameraInterface,
    create_camera_interface,
    list_available_cameras,
)

__all__ = [
    'register_camera_owner',
    'get_camera_owner',
    'read_camera_device_index',
    'scan_camera_index',
    'open_camera_silently',
    'CameraInterface',
    'create_camera_interface',
    'list_available_cameras',
]

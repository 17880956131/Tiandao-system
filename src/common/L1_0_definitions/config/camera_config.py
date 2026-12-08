# -*- coding: utf-8 -*-
"""
相机配置工具 — 兼容性 re-export 壳

实现已迁移到 adapters/hardware/camera_config.py（L0 硬件适配层）
本文件从 adapters 层 re-export，保持向后兼容。
"""
from __future__ import annotations

from common.L0_0_adapters.hardware.camera.config import (
    register_camera_owner,
    get_camera_owner,
    read_camera_device_index,
    scan_camera_index,
    open_camera_silently,
    resolve_camera_index,
    CameraIdentityError,
)

__all__ = [
    "register_camera_owner",
    "get_camera_owner",
    "read_camera_device_index",
    "scan_camera_index",
    "open_camera_silently",
    "resolve_camera_index",
    "CameraIdentityError",
]

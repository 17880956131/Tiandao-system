# -*- coding: utf-8 -*-
"""
摄像头接口 - HAL层（L0_0_adapters/hardware/camera/interface.py）

将CameraCapture的实际功能下沉到HAL层，提供统一的摄像头访问接口。
持续感知引擎通过本接口访问摄像头，符合项目分层架构设计。

架构：
    操作系统内核 → HAL(camera/interface.py) → CameraCapture(实际实现) → 持续感知引擎 → 全脑模型
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class CameraInterface:
    """摄像头接口（HAL层）

    统一的摄像头访问接口，内部使用CameraCapture实现实际硬件操作。
    支持多摄像头、分辨率配置、退避机制。
    """

    def __init__(
        self,
        camera_id: Optional[int] = None,
        resolution: Optional[Tuple[int, int]] = None,
    ):
        self.camera_id = camera_id
        self.resolution = resolution
        self._capture = None
        self.is_opened = False
        self._init_capture()

    def _init_capture(self) -> None:
        """初始化底层CameraCapture"""
        try:
            from common.L4_1_models.sensory.variants.camera_capture import CameraCapture
            self._capture = CameraCapture(
                camera_id=self.camera_id,
                resolution=self.resolution,
            )
            logger.debug("CameraCapture初始化成功")
        except Exception as e:
            logger.warning("CameraCapture初始化失败: %s", e)
            self._capture = None

    def initialize(self) -> bool:
        """初始化摄像头（打开设备）

        Returns:
            bool: 是否初始化成功
        """
        if self._capture is None:
            self._init_capture()

        if self._capture is None:
            logger.error("摄像头不可用：CameraCapture未初始化")
            return False

        try:
            success = self._capture.initialize()
            self.is_opened = success
            if success:
                logger.info("摄像头%d初始化成功", self.camera_id)
            else:
                logger.warning("摄像头%d初始化失败", self.camera_id)
            return success
        except Exception as e:
            logger.error("摄像头初始化异常: %s", e)
            self.is_opened = False
            return False

    def capture_frame(self) -> Optional[np.ndarray]:
        """捕获一帧图像

        Returns:
            Optional[np.ndarray]: 捕获的图像（BGR格式），失败返回None
        """
        if not self.is_opened or self._capture is None:
            return None

        try:
            frame = self._capture.capture_frame()
            return frame
        except Exception as e:
            logger.debug("捕获帧失败: %s", e)
            return None

    def release(self) -> None:
        """释放摄像头资源"""
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception as e:
                logger.debug("释放摄像头失败: %s", e)
        self.is_opened = False
        logger.info("摄像头已释放")

    def get_camera_info(self) -> Dict[str, Any]:
        """获取摄像头信息

        Returns:
            Dict[str, Any]: 摄像头信息（状态、分辨率、帧率等）
        """
        if self._capture is None:
            return {
                "status": "unavailable",
                "camera_id": self.camera_id,
                "resolution": self.resolution,
            }

        try:
            info = self._capture.get_camera_info()
            return info
        except Exception as e:
            return {
                "status": "error",
                "camera_id": self.camera_id,
                "error": str(e),
            }

    def get_status(self) -> Dict[str, Any]:
        """获取摄像头状态（简化版）

        Returns:
            Dict[str, Any]: 状态字典
        """
        return {
            "is_opened": self.is_opened,
            "camera_id": self.camera_id,
            "resolution": self.resolution,
            "available": self._capture is not None,
        }

    def __enter__(self):
        """上下文管理器：进入时打开摄像头"""
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器：退出时释放摄像头"""
        self.release()


def create_camera_interface(
    camera_id: Optional[int] = None,
    resolution: Optional[Tuple[int, int]] = None,
) -> CameraInterface:
    """创建摄像头接口实例（工厂函数）

    Args:
        camera_id: 摄像头ID（None表示自动选择）
        resolution: 分辨率（width, height）

    Returns:
        CameraInterface: 摄像头接口实例
    """
    return CameraInterface(camera_id=camera_id, resolution=resolution)


def list_available_cameras(max_check: int = 5) -> list:
    """列出可用的摄像头（探测前max_check个设备）

    Args:
        max_check: 最多检查的设备数量

    Returns:
        list: 可用摄像头ID列表
    """
    available = []
    try:
        import sys
        if sys.platform == "win32":
            # [P490 加固] 原实现 cv2.VideoCapture 循环枚举（obsensor/ffmpeg DLL
            # 加载失败会进程级崩溃 0xc06d007f）。Windows 改 PnP 预检，不触发 DLL。
            import subprocess
            _cf = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # [P877] 弹窗治理：powershell 子进程不弹控制台窗
            r = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "Get-PnpDevice -Class Camera -Status OK | Measure-Object | Select -Expand Count"],
                capture_output=True, text=True, timeout=10, creationflags=_cf)
            n = int((r.stdout or "0").strip() or "0")
            if n > 0:
                available.append(0)
            logger.info("检测到%d个可用摄像头（PnP 预检）", len(available))
            return available
        import cv2
        for i in range(max_check):
            try:
                cap = cv2.VideoCapture(i)
                if cap is not None and cap.isOpened():
                    available.append(i)
                    cap.release()
            except Exception:
                continue
    except Exception as e:
        logger.debug("列出摄像头失败: %s", e)

    logger.info("检测到%d个可用摄像头: %s", len(available), available)
    return available


__all__ = ["CameraInterface", "create_camera_interface", "list_available_cameras"]

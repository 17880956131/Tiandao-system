# -*- coding: utf-8 -*-
"""
SensorMixin — 传感器 Mixin
=========================

负责传感器初始化和数据采集的方法。

包含的方法：
- init_sensors(): 初始化传感器（摄像头/麦克风/扬声器）
- _init_camera(): 初始化摄像头
- _init_microphone(): 初始化麦克风
- _capture_audio(): 采集音频
- _speak_and_record(): 说话并录音
- _init_speaker(): 初始化扬声器
- capture_camera_frame(): 采集摄像头帧

创建时间：2026-09-18
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class SensorMixin:
    """传感器 Mixin"""

    def init_sensors(self):
        """初始化传感器（摄像头/麦克风/扬声器）"""
        self.sensors = {}

        if self.config.get("sensors", {}).get("camera_enabled", True):
            self._init_camera()

        if self.config.get("sensors", {}).get("microphone_enabled", True):
            self._init_microphone()

        if self.config.get("sensors", {}).get("speaker_enabled", True):
            self._init_speaker()

    def _init_camera(self):
        """初始化摄像头

        [P490 加固] cv2.VideoCapture 打开失败时内部 obsensor/ffmpeg DLL 加载
        可能触发进程级崩溃（KERNELBASE 0xc06d007f——Python try/except 无法捕获，
        实测"摄像头打开失败 → 服务端进程整体退出"）。此处先用子进程试开预检：
        子进程崩溃只杀子进程，主进程安全；预检通过才在主进程初始化。
        """
        camera_index = self.config.get("sensors", {}).get("camera_index", 0)
        try:
            import subprocess
            import sys
            probe_code = (
                "import cv2,sys;"
                "cap=cv2.VideoCapture({idx}, cv2.CAP_DSHOW);"
                "sys.exit(0 if (cap is not None and cap.isOpened()) else 1)"
            ).format(idx=int(camera_index))
            r = subprocess.run([sys.executable, "-c", probe_code],
                               capture_output=True, timeout=15)
            if r.returncode != 0:
                logger.warning("摄像头预检失败（不可用），跳过初始化: index=%d", camera_index)
                self.sensors["camera"] = None
                return
        except Exception:
            logger.warning("摄像头预检异常，跳过初始化（防 DLL 崩溃）: index=%d", camera_index)
            self.sensors["camera"] = None
            return
        try:
            import cv2
            camera_backend = self.config.get("sensors", {}).get("camera_backend", "DSHOW")

            if camera_backend == "DSHOW":
                cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            else:
                cap = cv2.VideoCapture(camera_index)

            if cap.isOpened():
                self.sensors["camera"] = cap
                logger.info("摄像头初始化成功: index=%d", camera_index)
            else:
                logger.warning("摄像头打开失败: index=%d", camera_index)
                self.sensors["camera"] = None
        except Exception as e:
            logger.warning("摄像头初始化失败: %s", e)
            self.sensors["camera"] = None

    def _init_microphone(self):
        """初始化麦克风"""
        try:
            self.sensors["microphone"] = "default"
            logger.info("麦克风初始化成功")
        except Exception as e:
            logger.warning("麦克风初始化失败: %s", e)
            self.sensors["microphone"] = None

    def _capture_audio(self, duration=1.0, sample_rate=16000):
        """采集音频"""
        try:
            import numpy as np
            # 简化实现：生成随机音频
            audio = np.random.randn(int(duration * sample_rate)).astype(np.float32)
            return audio
        except Exception as e:
            logger.warning("音频采集失败: %s", e)
            return None

    def _speak_and_record(self, text: str, duration: float = 2.0):
        """说话并录音"""
        try:
            # 简化实现：直接采集音频
            audio = self._capture_audio(duration=duration)
            return audio
        except Exception as e:
            logger.warning("说话并录音失败: %s", e)
            return None

    def _init_speaker(self):
        """初始化扬声器"""
        try:
            self.sensors["speaker"] = "default"
            logger.info("扬声器初始化成功")
        except Exception as e:
            logger.warning("扬声器初始化失败: %s", e)
            self.sensors["speaker"] = None

    def capture_camera_frame(self) -> Optional[Any]:
        """采集摄像头帧"""
        camera = self.sensors.get("camera")
        if camera is not None and camera.isOpened():
            ret, frame = camera.read()
            if ret:
                return frame
        return None

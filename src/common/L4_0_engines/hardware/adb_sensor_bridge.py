# -*- coding: utf-8 -*-
"""ADB 传感器桥接器 — 读取手机传感器数据，接入天道系统

通过 ADB shell 读取手机加速度计/陀螺仪/磁力计数据，
转换为张量后喂给天道系统的感知层。

用法：
    bridge = ADBSensorBridge(serial="f0dff076")
    accel = bridge.read_accelerometer()
    gyro = bridge.read_gyroscope()
"""
from __future__ import annotations

import logging
import os
import re
import subprocess
import time
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)


class ADBSensorBridge:
    """ADB 传感器桥接器

    通过 ADB shell dumpsys sensorservice 读取手机传感器数据
    """

    def __init__(self, serial: str, adb_path: str = "adb"):
        self.serial = serial
        self.adb_path = adb_path
        self._last_accel: Tuple[float, float, float] = (0.0, 0.0, 9.8)
        self._last_gyro: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        # 截图允许目录（P382：走 path_canon 规范化，不硬编码绝对路径字符串）
        # 无外部调用方指定目录，取项目 data/adb_screenshots 作为唯一允许落盘目录
        try:
            from common.L5_0_core.path_canon import path_canon as _pc
            self._allowed_dir: str = str(_pc.resolve_path("data/adb_screenshots"))
        except Exception as e:
            logger.warning("__init__ 执行失败: %s", e)
            self._allowed_dir = "data/adb_screenshots"
        os.makedirs(self._allowed_dir, exist_ok=True)

    def _run_adb(self, cmd: str) -> str:
        """执行 ADB 命令并返回输出"""
        try:
            result = subprocess.run(
                [self.adb_path, "-s", self.serial, "shell", cmd],
                capture_output=True, text=True, timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return result.stdout + result.stderr
        except Exception as e:
            logger.warning("[ADB] 命令执行失败: %s", e)
            return ""

    def read_accelerometer(self) -> Tuple[float, float, float]:
        """读取加速度计最近一次数据 (x, y, z)，单位 m/s²"""
        output = self._run_adb("dumpsys sensorservice | grep -A1 'lsm6dsv Accelerometer Non-wakeup: last'")

        # 解析格式: "1 (ts=..., wall=...) 0.00, 7.22, 6.58,"
        match = re.search(r'(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)', output)
        if match:
            x, y, z = float(match.group(1)), float(match.group(2)), float(match.group(3))
            self._last_accel = (x, y, z)
            return self._last_accel
        return self._last_accel

    def read_gyroscope(self) -> Tuple[float, float, float]:
        """读取陀螺仪最近一次数据 (x, y, z)，单位 rad/s"""
        output = self._run_adb("dumpsys sensorservice | grep -A1 'lsm6dsv Gyroscope Non-wakeup: last'")

        match = re.search(r'(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)', output)
        if match:
            x, y, z = float(match.group(1)), float(match.group(2)), float(match.group(3))
            self._last_gyro = (x, y, z)
            return self._last_gyro
        return self._last_gyro

    def read_magnetometer(self) -> Tuple[float, float, float]:
        """读取磁力计最近一次数据 (x, y, z)，单位 µT"""
        output = self._run_adb("dumpsys sensorservice | grep -A1 'qmc630x Magnetometer Non-wakeup: last'")

        match = re.search(r'(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)', output)
        if match:
            return (float(match.group(1)), float(match.group(2)), float(match.group(3)))
        return (0.0, 0.0, 0.0)

    def read_sensor_tensor(self, device: str = "cpu") -> torch.Tensor:
        """读取所有传感器数据，返回 [6] 维张量 [accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z]

        Args:
            device: 张量设备

        Returns:
            [6] 维传感器张量
        """
        ax, ay, az = self.read_accelerometer()
        gx, gy, gz = self.read_gyroscope()
        return torch.tensor([ax, ay, az, gx, gy, gz], dtype=torch.float32, device=device)

    def get_battery_level(self) -> int:
        """读取电池电量百分比"""
        output = self._run_adb("dumpsys battery | grep level:")
        match = re.search(r'level:\s*(\d+)', output)
        return int(match.group(1)) if match else -1

    def take_screenshot(self, save_path: str) -> bool:
        """截取手机屏幕"""
        try:
            # P382/安全审计：规范化并校验保存路径必须落在允许目录之内，禁止 shell 重定向
            target = os.path.normpath(save_path)
            allowed = os.path.normpath(self._allowed_dir)
            if not (target == allowed or target.startswith(allowed + os.sep)):
                raise ValueError(
                    f"截图保存路径越界: {save_path!r} 不在允许目录 {allowed} 之下"
                )
            os.makedirs(allowed, exist_ok=True)
            with open(target, "wb") as f:
                subprocess.run(
                    [self.adb_path, "-s", self.serial, "exec-out", "screencap", "-p"],
                    stdout=f, timeout=5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            return True
        except Exception as e:
            logger.warning("[ADB] 截图失败: %s", e)
            return False


# 全局单例
_sensor_bridge: Optional[ADBSensorBridge] = None


def get_sensor_bridge(serial: str = "f0dff076", adb_path: str = "adb") -> ADBSensorBridge:
    """获取全局 ADB 传感器桥接器单例"""
    global _sensor_bridge
    if _sensor_bridge is None:
        _sensor_bridge = ADBSensorBridge(serial=serial, adb_path=adb_path)
    return _sensor_bridge

# -*- coding: utf-8 -*-
"""IMU感知器模块 - IMU Perceptor"""

from typing import Dict, Any


from common.L3_0_base import BaseModule
class IMUPerceptor(BaseModule):
    """IMU感知器"""

    def __init__(self):
        self.accel_scale = 1.0
        self.gyro_scale = 1.0
        self.last_reading = {}

    def perceive(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return data

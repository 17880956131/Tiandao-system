# -*- coding: utf-8 -*-
"""
目标矩阵跟踪器 - 环境感知模块

从 target_matrix_tracker.py 拆分，处理光线检测和红外检测
"""

import numpy as np
import cv2
from typing import Dict, Any


from common.L3_0_base import BaseModule
class EnvironmentDetector(BaseModule):
    """环境感知检测器"""

    def __init__(self):
        self.light_thresholds = {
            'dark': 40,
            'low_light': 80,
            'normal': 150,
            'bright': 220
        }
        self.ir_detection_threshold = 0.25

    def detect_light(self, image: np.ndarray) -> Dict[str, Any]:
        """检测环境光线条件"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        avg_brightness = np.mean(gray)
        brightness_percentile = np.percentile(gray, [10, 50, 90])

        if avg_brightness <= self.light_thresholds['dark']:
            light_level = 'dark'
        elif avg_brightness <= self.light_thresholds['low_light']:
            light_level = 'low_light'
        elif avg_brightness <= self.light_thresholds['normal']:
            light_level = 'normal'
        else:
            light_level = 'bright'

        return {
            'average_brightness': float(avg_brightness),
            'brightness_percentiles': {
                'p10': float(brightness_percentile[0]),
                'p50': float(brightness_percentile[1]),
                'p90': float(brightness_percentile[2])
            },
            'light_level': light_level,
            'is_night': light_level in ['dark', 'low_light']
        }

    def detect_ir(self, image: np.ndarray) -> Dict[str, Any]:
        """检测红外信号"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        high_freq_content = self._compute_high_frequency(gray)
        ir_signal_strength = min(high_freq_content / 255.0, 1.0)
        has_ir_signal = ir_signal_strength > self.ir_detection_threshold

        return {
            'signal_strength': float(ir_signal_strength),
            'has_ir_signal': has_ir_signal,
            'threshold': float(self.ir_detection_threshold)
        }

    def _compute_high_frequency(self, image: np.ndarray) -> float:
        """计算高频分量"""
        laplacian = cv2.Laplacian(image, cv2.CV_64F)
        return np.mean(np.abs(laplacian))

    def adapt_environment(self, image: np.ndarray,
                          light_data: Dict[str, Any],
                          ir_data: Dict[str, Any]) -> np.ndarray:
        """根据环境条件调整图像处理"""
        adjusted = image.copy()

        if light_data.get('is_night', False):
            adjusted = self._enhance_low_light(adjusted)

        if ir_data.get('has_ir_signal', False):
            adjusted = self._enhance_ir_contrast(adjusted)

        return adjusted

    def _enhance_low_light(self, image: np.ndarray) -> np.ndarray:
        """低光环境增强"""
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l_enhanced = clahe.apply(l)
            lab_enhanced = cv2.merge((l_enhanced, a, b))
            return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
        return image

    def _enhance_ir_contrast(self, image: np.ndarray) -> np.ndarray:
        """增强红外对比度"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        enhanced = cv2.equalizeHist(gray)

        if len(image.shape) == 3:
            return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        return enhanced

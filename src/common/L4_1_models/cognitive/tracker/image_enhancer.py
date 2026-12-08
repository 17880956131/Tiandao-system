# -*- coding: utf-8 -*-
"""
图像增强器模块
包含低光增强、红外增强和亮度降低功能
"""

import numpy as np
import cv2


from common.L3_0_base import BaseModule
class ImageEnhancer(BaseModule):
    """图像增强器"""

    def enhance_low_light(self, image: np.ndarray) -> np.ndarray:
        """低光增强处理"""
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)

            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)

            limg = cv2.merge((cl, a, b))
            enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
            return enhanced
        else:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(image)
            return enhanced

    def reduce_brightness(self, image: np.ndarray) -> np.ndarray:
        """降低亮度处理"""
        alpha = 0.8
        beta = -20
        return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

    def enhance_ir(self, image: np.ndarray) -> np.ndarray:
        """红外增强处理"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        edges = cv2.Canny(gray, 50, 150)

        if len(image.shape) == 3:
            enhanced = cv2.addWeighted(image, 0.8, cv2.cvtColor(
                edges, cv2.COLOR_GRAY2BGR), 0.2, 0)
        else:
            enhanced = cv2.addWeighted(image, 0.8, edges, 0.2, 0)

        enhanced = cv2.convertScaleAbs(enhanced, alpha=1.2, beta=0)
        return enhanced

    def adapt_environment(self, image: np.ndarray, light_data: dict, ir_data: dict) -> np.ndarray:
        """根据环境条件调整图像处理"""
        adapted_image = image.copy()

        if light_data['is_night'] or light_data['is_low_light']:
            adapted_image = self.enhance_low_light(adapted_image)
            if ir_data['ir_detected']:
                adapted_image = self.enhance_ir(adapted_image)

        elif light_data['is_bright']:
            adapted_image = self.reduce_brightness(adapted_image)

        return adapted_image

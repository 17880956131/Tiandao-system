# -*- coding: utf-8 -*-
"""
分层色块叠合形状识别 — Hu矩模板匹配

提取自 extended.py。
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class HuTemplateMatcher(BaseModule):
    """
    Hu不变矩 + 凸包 + 宽高比 多特征模板匹配

    Hu矩: 对平移/旋转/缩放不变, 经典形状描述子
    凸包: Graham Scan → 紧凑性(面积/周长²×4π)
    宽高比: 直接几何特征

    预定义模板:
      - mario_silhouette      (人物轮廓)
      - circle                (蘑菇/金币)
      - rectangle             (砖块)
      - triangle              (三角形)
    """

    _PREDEFINED: Dict[str, Dict[str, Any]] = {
        "mario_silhouette": {
            "hu_bounds": [(-2, 2)] * 7,
            "aspect": (0.4, 2.5),
            "compactness": (0.2, 0.8),
        },
        "circle": {
            "hu_bounds": [(-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5),
                          (-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)],
            "aspect": (0.6, 1.4),
            "compactness": (0.7, 1.3),
        },
        "rectangle": {
            "hu_bounds": [(-1, 1)] * 7,
            "aspect": (0.3, 3.0),
            "compactness": (0.4, 0.9),
        },
    }

    @classmethod
    def hu_moments(cls, contour: np.ndarray) -> np.ndarray:
        """计算7个Hu不变矩"""
        n = len(contour)
        if n < 3:
            return np.zeros(7, dtype=np.float32)

        x, y = contour[:, 0], contour[:, 1]
        m00 = float(n)
        m10 = np.sum(x)
        m01 = np.sum(y)
        cx = m10 / m00
        cy = m01 / m00

        dx = x - cx
        dy = y - cy

        mu20 = np.sum(dx**2) / m00
        mu02 = np.sum(dy**2) / m00
        mu11 = np.sum(dx * dy) / m00
        mu30 = np.sum(dx**3) / m00
        mu03 = np.sum(dy**3) / m00
        mu21 = np.sum(dx**2 * dy) / m00
        mu12 = np.sum(dx * dy**2) / m00

        nu20 = mu20 / m00
        nu02 = mu02 / m00
        nu11 = mu11 / m00
        nu30 = mu30 / (m00 ** 2.5 + 1e-10)
        nu03 = mu03 / (m00 ** 2.5 + 1e-10)
        nu21 = mu21 / (m00 ** 2.5 + 1e-10)
        nu12 = mu12 / (m00 ** 2.5 + 1e-10)

        h1 = nu20 + nu02
        h2 = (nu20 - nu02)**2 + 4 * nu11**2
        h3 = (nu30 - 3*nu12)**2 + (3*nu21 - nu03)**2
        h4 = (nu30 + nu12)**2 + (nu21 + nu03)**2
        h5 = (nu30 - 3*nu12) * (nu30 + nu12) * ((nu30+nu12)**2 - 3*(nu21+nu03)**2) \
             + (3*nu21 - nu03) * (nu21 + nu03) * (3*(nu30+nu12)**2 - (nu21+nu03)**2)
        h6 = (nu20 - nu02) * ((nu30+nu12)**2 - (nu21+nu03)**2) \
             + 4 * nu11 * (nu30 + nu12) * (nu21 + nu03)
        h7 = (3*nu21 - nu03) * (nu30 + nu12) * ((nu30+nu12)**2 - 3*(nu21+nu03)**2) \
             - (nu30 - 3*nu12) * (nu21 + nu03) * (3*(nu30+nu12)**2 - (nu21+nu03)**2)

        raw = np.array([h1, h2, h3, h4, h5, h6, h7])
        raw[np.isnan(raw)] = 0
        raw[np.isinf(raw)] = 0
        return raw

    @classmethod
    def compactness(cls, contour: np.ndarray) -> float:
        """紧凑性: 4π×面积/周长² → 圆≈1, 条状→0, 多边形∈(0,1]"""
        if len(contour) < 3:
            return 0.0
        x, y = contour[:, 0], contour[:, 1]
        # Shoelace area
        area = 0.5 * abs(np.sum(x[:-1]*y[1:] - x[1:]*y[:-1])
                         + x[-1]*y[0] - x[0]*y[-1])
        # True perimeter (edge lengths, not point count)
        dx = np.roll(x, -1) - x
        dy = np.roll(y, -1) - y
        peri = float(np.sum(np.sqrt(dx*dx + dy*dy)))
        if peri < 1e-8:
            return 0.0
        return 4 * np.pi * area / (peri * peri)

    @classmethod
    def aspect_ratio(cls, contour: np.ndarray) -> float:
        if len(contour) < 2:
            return 1.0
        w = float(np.ptp(contour[:, 0]))
        h = float(np.ptp(contour[:, 1]))
        return w / max(h, 1.0)

    @classmethod
    def match(cls, contour: np.ndarray,
              template_name: Optional[str] = None,
              ) -> List[Tuple[str, float]]:
        if contour is None or len(contour) < 3:
            return [("unknown", 0.0)]

        hu = cls.hu_moments(contour)
        comp = cls.compactness(contour)
        aspect = cls.aspect_ratio(contour)

        scores = []
        templates = ([template_name] if template_name
                     else list(cls._PREDEFINED.keys()))

        for tname in templates:
            t = cls._PREDEFINED.get(tname)
            if t is None:
                continue

            hu_score = 1.0
            for i, (lo, hi) in enumerate(t["hu_bounds"]):
                if lo <= hu[i] <= hi:
                    continue
                dist = min(abs(hu[i]-lo), abs(hu[i]-hi)) / max(abs(hi-lo), 1e-8)
                hu_score *= max(0.01, 1.0 - min(dist, 1.0))

            a_low, a_high = t["aspect"]
            a_score = 1.0 if a_low <= aspect <= a_high else max(0.1, 1.0 - min(
                abs(aspect-a_low), abs(aspect-a_high)) / max(a_high-a_low, 0.1))

            c_low, c_high = t["compactness"]
            c_score = 1.0 if c_low <= comp <= c_high else max(0.1, 1.0 - min(
                abs(comp-c_low), abs(comp-c_high)) / max(c_high-c_low, 0.1))

            total = 0.5 * hu_score + 0.25 * a_score + 0.25 * c_score
            scores.append((tname, round(float(total), 4)))

        scores.sort(key=lambda x: -x[1])
        return scores

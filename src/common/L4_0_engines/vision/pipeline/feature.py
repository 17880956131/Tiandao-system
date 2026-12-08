# -*- coding: utf-8 -*-
from common.L3_0_base import BaseModule
"""视觉特征提取 — HOG/ORB/颜色直方图 + 编码器"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("Vision.Feature")


def compute_hog(img: np.ndarray) -> np.ndarray:
    try:
        import cv2
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hog = cv2.HOGDescriptor()
        resized = cv2.resize(gray, (64, 128))
        return hog.compute(resized).ravel().astype(np.float32)
    except ImportError as e:
        logger.debug("compute_hog 执行失败: %s", e)
        return np.zeros(3780, dtype=np.float32)
    except Exception as e:
        logger.warning("compute_hog 执行失败: %s", e)
        return np.zeros(3780, dtype=np.float32)


def compute_orb(img: np.ndarray, max_features: int = 500
                ) -> Tuple[np.ndarray, np.ndarray]:
    try:
        import cv2
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        orb = cv2.ORB_create(nfeatures=max_features)
        kp, desc = orb.detectAndCompute(gray, None)
        if desc is None:
            return np.zeros(32, dtype=np.float32), np.zeros(
                (0, 32), dtype=np.uint8)
        return np.array([p.pt + (p.size,) for p in kp],
                        dtype=np.float32), desc
    except ImportError as e:
        logger.debug("compute_orb 执行失败: %s", e)
        return np.zeros(32, dtype=np.float32), np.zeros(
            (0, 32), dtype=np.uint8)


def color_histogram(img: np.ndarray, bins_per_channel: int = 32
                     ) -> np.ndarray:
    try:
        import cv2
        hist = cv2.calcHist([img], [0, 1, 2], None,
                            [bins_per_channel] * 3, [0, 256] * 3)
        hist = cv2.normalize(hist, hist).ravel()
        return hist.astype(np.float32)
    except ImportError as e:
        logger.debug("color_histogram 执行失败: %s", e)
        return np.zeros(bins_per_channel ** 3, dtype=np.float32)


def compute_edge_map(img: np.ndarray, low: float = 50, high: float = 150
                      ) -> np.ndarray:
    try:
        import cv2
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.Canny(gray, low, high)
    except ImportError as e:
        logger.debug("compute_edge_map 执行失败: %s", e)
        return np.zeros_like(img[:, :, 0] if len(img.shape) > 2 else img,
                             dtype=np.uint8)


class VisionFeatureEncoder(BaseModule):
    def __init__(self, model_path: Optional[str] = None,
                 device: str = "cpu", feature_dim: int = 256):
        self._model = None
        self._device = device
        self._feature_dim = feature_dim
        self._model_path = model_path

    def load_model(self, model_path: str = None) -> bool:
        path = model_path or self._model_path
        if path and Path(path).exists() and path.endswith(".npz"):
            try:
                data = np.load(path)
                self._model = {"weights": data.get(
                    "weights", np.eye(self._feature_dim, 3))}
                logger.info("编码器模型已加载: %s", path)
                return True
            except Exception as e:
                logger.warning("编码器模型加载失败: %s", str(e)[:60])
        self._model = {"weights": np.eye(self._feature_dim, 3)}
        return False

    def encode(self, img: np.ndarray) -> np.ndarray:
        hog_feat = compute_hog(img)
        hist_feat = color_histogram(img, bins_per_channel=16)
        combined = np.concatenate([hog_feat[:self._feature_dim],
                                    hist_feat[:self._feature_dim]])
        if self._model:
            proj = self._model["weights"][:self._feature_dim, :]
            combined = (proj[:, :min(combined.size, proj.shape[1])] @ combined[
                                                                    :proj.shape[1]]) * 0.01
        padded = np.zeros(self._feature_dim, dtype=np.float32)
        padded[:min(len(combined), self._feature_dim)] = combined[:self._feature_dim]
        return padded

    def encode_batch(self, images: np.ndarray) -> np.ndarray:
        features = np.zeros(
            (len(images), self._feature_dim), dtype=np.float32)
        for i in range(len(images)):
            features[i] = self.encode(images[i])
        return features

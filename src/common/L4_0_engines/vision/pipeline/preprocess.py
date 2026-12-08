# -*- coding: utf-8 -*-
"""视觉预处理 — 缩放、归一化、色彩转换、Letterbox"""

from typing import Tuple

import numpy as np
import logging
_logger = logging.getLogger(__name__)


def normalize(img: np.ndarray, mean: tuple = (0.485, 0.456, 0.406),
               std: tuple = (0.229, 0.224, 0.225)) -> np.ndarray:
    img_f = img.astype(np.float32) / 255.0
    if len(img_f.shape) == 3 and img_f.shape[-1] == 3:
        img_f[:, :, 0] = (img_f[:, :, 0] - mean[0]) / std[0]
        img_f[:, :, 1] = (img_f[:, :, 1] - mean[1]) / std[1]
        img_f[:, :, 2] = (img_f[:, :, 2] - mean[2]) / std[2]
    return img_f


def denormalize(img: np.ndarray, mean: tuple = (0.485, 0.456, 0.406),
                 std: tuple = (0.229, 0.224, 0.225)) -> np.ndarray:
    result = img.copy()
    if len(result.shape) == 3 and result.shape[-1] == 3:
        result[:, :, 0] = result[:, :, 0] * std[0] + mean[0]
        result[:, :, 1] = result[:, :, 1] * std[1] + mean[1]
        result[:, :, 2] = result[:, :, 2] * std[2] + mean[2]
    return np.clip(result * 255.0, 0, 255).astype(np.uint8)


def min_max_norm(img: np.ndarray) -> np.ndarray:
    v_min = img.min()
    v_max = img.max()
    if v_max - v_min < 1e-8:
        return np.zeros_like(img, dtype=np.float32)
    return (img.astype(np.float32) - v_min) / (v_max - v_min)


def letterbox(img: np.ndarray, new_shape: Tuple[int, int] = (640, 640),
               color: tuple = (114, 114, 114)) -> Tuple[np.ndarray, float, float]:
    shape = img.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    ratio = (r, r)
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    try:
        import cv2
        img_resized = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        dh = new_shape[0] - new_unpad[1]
        dw = new_shape[1] - new_unpad[0]
        top, bottom = dh // 2, dh - dh // 2
        left, right = dw // 2, dw - dw // 2
        return cv2.copyMakeBorder(
            img_resized, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=color), r, (left, top)
    except ImportError as e:
        _logger.debug("letterbox 执行失败: %s", e)
        return img, 1.0, (0, 0)


def to_tensor(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 3 and img.shape[-1] in (1, 3):
        return img.transpose(2, 0, 1)[None]
    if len(img.shape) == 3 and img.shape[0] in (1, 3):
        return img[None]
    return img[None, None]


def resize_keep_ratio(img: np.ndarray, target_size: Tuple[int, int]
                       ) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(target_size[0] / h, target_size[1] / w)
    new_w, new_h = int(w * scale), int(h * scale)
    try:
        import cv2
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        canvas = np.full((target_size[0], target_size[1], 3), 114,
                         dtype=np.uint8)
        y_off = (target_size[0] - new_h) // 2
        x_off = (target_size[1] - new_w) // 2
        canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
        return canvas
    except ImportError as e:
        _logger.debug("resize_keep_ratio 执行失败: %s", e)
        return img[:target_size[0], :target_size[1]]

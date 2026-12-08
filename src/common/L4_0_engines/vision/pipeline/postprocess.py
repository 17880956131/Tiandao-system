# -*- coding: utf-8 -*-
"""视觉后处理 — NMS去重 + 渲染 + 视觉化输出"""

from typing import List, Optional, Tuple

import numpy as np
import logging
_logger = logging.getLogger(__name__)


def apply_nms(boxes: np.ndarray, scores: np.ndarray,
               iou_threshold: float = 0.5) -> np.ndarray:
    if len(boxes) == 0:
        return np.array([], dtype=np.int64)
    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        iou = (w * h) / (areas[i] + areas[order[1:]] - w * h + 1e-8)
        order = order[1:][iou <= iou_threshold]
    return np.array(keep, dtype=np.int64)


_DEFAULT_COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255),
    (255, 255, 0), (0, 255, 255), (255, 0, 255),
    (128, 255, 0), (255, 128, 0), (128, 0, 255),
]


def render_detections(img: np.ndarray, boxes: np.ndarray,
                       scores: np.ndarray = None,
                       class_ids: np.ndarray = None,
                       class_names: dict = None,
                       colors: List[Tuple[int, int, int]] = None
                       ) -> np.ndarray:
    try:
        import cv2
    except ImportError as e:
        _logger.debug("render_detections 执行失败: %s", e)
        return img
    result = img.copy()
    colors = colors or _DEFAULT_COLORS
    if scores is None:
        scores = np.full(len(boxes), 0.8, dtype=np.float32)
    if class_ids is None:
        class_ids = np.zeros(len(boxes), dtype=np.int32)
    if class_names is None:
        class_names = {}

    for i in range(len(boxes)):
        x1, y1, x2, y2 = [int(v) for v in boxes[i]]
        color = colors[int(class_ids[i]) % len(colors)]
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        label = class_names.get(int(class_ids[i]), f"obj{int(class_ids[i])}")
        text = f"{label} {scores[i]:.2f}"
        cv2.putText(result, text, (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return result


def render_attention_map(feature: np.ndarray,
                          size: Tuple[int, int] = (640, 480)) -> np.ndarray:
    try:
        import cv2
        att = feature.ravel()
        side = int(np.ceil(np.sqrt(len(att))))
        grid = np.resize(att, (side, side))
        grid = (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)
        grid = (grid * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(grid, cv2.COLORMAP_JET)
        return cv2.resize(heatmap, size)
    except ImportError as e:
        _logger.debug("render_attention_map 执行失败: %s", e)
        return np.zeros((size[1], size[0], 3), dtype=np.uint8)


def crop_objects(img: np.ndarray, boxes: np.ndarray,
                  target_size: Tuple[int, int] = (128, 128)
                  ) -> List[np.ndarray]:
    try:
        import cv2
    except ImportError as e:
        _logger.debug("crop_objects 执行失败: %s", e)
        return []
    crops = []
    h, w = img.shape[:2]
    for box in boxes:
        x1 = max(0, int(box[0]))
        y1 = max(0, int(box[1]))
        x2 = min(w, int(box[2]))
        y2 = min(h, int(box[3]))
        if x2 <= x1 or y2 <= y1:
            continue
        crop = img[y1:y2, x1:x2]
        resized = cv2.resize(crop, target_size)
        crops.append(resized)
    return crops

# -*- coding: utf-8 -*-
from common.L3_0_base import BaseModule
"""视觉目标检测 — YOLO后端 + 级联检测 + 检测结果封装"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from ._types import DetectionResult

logger = logging.getLogger("Vision.Detection")


_COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant",
    "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]


def _make_class_map() -> Dict[int, str]:
    return {i: name for i, name in enumerate(_COCO_CLASSES)}


class YOLODetector(BaseModule):
    def __init__(self, model_path: Optional[str] = None,
                 conf_threshold: float = 0.25,
                 nms_threshold: float = 0.45,
                 device: str = "cpu"):
        self._model_path = model_path
        self._conf_threshold = conf_threshold
        self._nms_threshold = nms_threshold
        self._device = device
        self._model: Any = None
        self._input_size = (640, 640)
        self._loaded = False

    def load_model(self, model_path: str = None) -> bool:
        path = model_path or self._model_path
        if not path or not Path(path).exists():
            logger.debug("YOLO模型路径无效，使用回退")
            return False
        try:
            import os
            import torch
            if path.endswith(".pt"):
                repo_dir = os.path.join(
                    torch.hub.get_dir(), "ultralytics_yolov5_master")
                if os.path.isdir(repo_dir):
                    self._model = torch.hub.load(
                        "ultralytics/yolov5", "custom", path=path,
                        force_reload=False, verbose=False)
                    self._loaded = True
                    logger.info("YOLO模型已加载: %s", path)
                    return True
                logger.debug(
                    "YOLOv5 hub 仓库未命中本地缓存，跳过加载（不触发联网下载）")
        except Exception as e:
            logger.warning("load_model 执行失败: %s", e)
        try:
            import onnxruntime as ort
            if path.endswith(".onnx"):
                self._model = ort.InferenceSession(
                    path, providers=["CPUExecutionProvider"])
                self._loaded = True
                return True
        except Exception as e:
            logger.warning("load_model 执行失败: %s", e)
        logger.info("YOLO模型不可用，使用传统检测")
        self._loaded = True
        return False

    def detect(self, img: np.ndarray) -> DetectionResult:
        if self._model is not None and hasattr(self._model, "__call__"):
            try:
                return self._detect_torch(img)
            except Exception as e:
                logger.debug("detect 执行失败: %s", e)
        return self._detect_fallback(img)

    def _detect_torch(self, img: np.ndarray) -> DetectionResult:
        import torch
        results = self._model(img, size=self._input_size[0])
        det = results.xyxy[0].cpu().numpy()
        if len(det) == 0:
            return DetectionResult(class_names=_make_class_map())
        boxes = det[:, :4].astype(np.float32)
        scores = det[:, 4].astype(np.float32)
        class_ids = det[:, 5].astype(np.int32)
        keep = _nms(boxes, scores, self._nms_threshold)
        return DetectionResult(
            boxes=boxes[keep], scores=scores[keep],
            class_ids=class_ids[keep],
            class_names=_make_class_map())

    def _detect_fallback(self, img: np.ndarray) -> DetectionResult:
        try:
            import cv2
            cascade_path = cv2.data.haarcascades + \
                           "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
            boxes = np.array([[x, y, x + w, y + h]
                               for (x, y, w, h) in faces],
                             dtype=np.float32)
            return DetectionResult(
                boxes=boxes,
                scores=np.full(len(boxes), 0.8, dtype=np.float32),
                class_ids=np.zeros(len(boxes), dtype=np.int32),
                class_names={0: "face"})
        except Exception as e:
            logger.debug("_detect_fallback 执行失败: %s", e)
        return DetectionResult(class_names={})


def _nms(boxes: np.ndarray, scores: np.ndarray,
          iou_threshold: float) -> np.ndarray:
    if len(boxes) == 0:
        return np.array([], dtype=np.int64)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-8)
        order = order[1:][iou <= iou_threshold]
    return np.array(keep, dtype=np.int64)

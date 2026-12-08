# -*- coding: utf-8 -*-
"""YOLO检测后端 — ONNX/PyTorch/传统回退"""

import logging
from common.L1_0_definitions.brand import get_logger
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from common.L3_0_base import BaseModule
logger = logging.getLogger("Detect.Backend")


def load_onnx_model(model_path: str, providers: list = None):
    try:
        import onnxruntime as ort
        providers = providers or ["CPUExecutionProvider"]
        return ort.InferenceSession(model_path, providers=providers)
    except ImportError as e:
        logger.debug("load_onnx_model 执行失败: %s", e)
        return None
    except Exception as e:
        logger.debug("ONNX加载失败: %s", str(e)[:60])
        return None


def load_torch_model(model_path: str, device: str = "cpu"):
    try:
        import os
        import torch
        if model_path.endswith(".pt"):
            if not os.path.exists(model_path):
                get_logger("detect").debug(
                    "Torch模型路径不存在，跳过 hub 加载: %s", model_path)
            else:
                repo_dir = os.path.join(
                    torch.hub.get_dir(), "ultralytics_yolov5_master")
                if not os.path.isdir(repo_dir):
                    get_logger("detect").debug(
                        "YOLOv5 hub 仓库未命中本地缓存，跳过加载（不触发联网下载）")
                else:
                    return torch.hub.load("ultralytics/yolov5", "custom",
                                           path=model_path,
                                           force_reload=False,
                                           verbose=False)
    except Exception as e:
        logger.warning("load_torch_model 执行失败: %s", e)
    try:
        import torch
        return torch.jit.load(model_path, map_location=device)
    except Exception as e:
        logger.debug("load_torch_model 执行失败: %s", e)
        import logging, traceback
        get_logger("detect").debug("返回None: %s", traceback.format_exc()[-120:])
        return None


def onnx_infer(session, img: np.ndarray, input_name: str = "images"
               ) -> np.ndarray:
    import onnxruntime
    if img.ndim == 3:
        img = img.transpose(2, 0, 1)[np.newaxis]
    if img.dtype != np.float32:
        img = img.astype(np.float32) / 255.0
    return session.run(None, {input_name: img})[0]


def torch_infer(model, img: np.ndarray, size: int = 640) -> np.ndarray:
    import torch
    results = model(img, size=size)
    det = results.xyxy[0]
    if isinstance(det, torch.Tensor):
        return det.cpu().numpy()
    return np.array(det)


def nms(boxes: np.ndarray, scores: np.ndarray,
         iou_threshold: float = 0.45) -> np.ndarray:
    if len(boxes) == 0:
        return np.array([], dtype=np.int64)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]; keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        iou = (w * h) / (areas[i] + areas[order[1:]] - w * h + 1e-8)
        order = order[1:][iou <= iou_threshold]
    return np.array(keep, dtype=np.int64)


class YOLOBackend(BaseModule):
    def __init__(self, model_path: Optional[str] = None,
                 conf_threshold: float = 0.25,
                 nms_threshold: float = 0.45,
                 device: str = "cpu"):
        self._model_path = model_path
        self._conf = conf_threshold
        self._nms = nms_threshold
        self._device = device
        self._model = None
        self._backend = "fallback"
        self._input_size = (640, 640)

    def load(self, model_path: str = None) -> bool:
        path = model_path or self._model_path
        if not path or not Path(path).exists():
            return False
        self._model = load_onnx_model(path)
        if self._model is not None:
            self._backend = "onnx"
            logger.info("YOLO ONNX后端已加载: %s", path)
            return True
        self._model = load_torch_model(path, self._device)
        if self._model is not None:
            self._backend = "torch"
            logger.info("YOLO Torch后端已加载: %s", path)
            return True
        return False

    def detect(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray,
                                                np.ndarray]:
        try:
            if self._backend == "onnx" and self._model is not None:
                raw = onnx_infer(self._model, img)
                return self._parse_output(raw)
            if self._backend == "torch" and self._model is not None:
                raw = torch_infer(self._model, img, self._input_size[0])
                return self._parse_output(raw)
        except Exception as e:
            logger.debug("detect 执行失败: %s", e)
        return self._fallback_detect(img)

    def _parse_output(self, raw: np.ndarray) -> Tuple[
            np.ndarray, np.ndarray, np.ndarray]:
        if len(raw) == 0:
            return (np.zeros((0, 4), dtype=np.float32),
                    np.zeros(0, dtype=np.float32),
                    np.zeros(0, dtype=np.int32))
        if raw.shape[1] >= 6:
            boxes = raw[:, :4].astype(np.float32)
            scores = raw[:, 4].astype(np.float32)
            class_ids = raw[:, 5].astype(np.int32)
        else:
            boxes = raw[:, :4].astype(np.float32)
            scores = np.full(len(boxes), 0.5, dtype=np.float32)
            class_ids = np.zeros(len(boxes), dtype=np.int32)
        mask = scores >= self._conf
        boxes, scores, class_ids = boxes[mask], scores[mask], class_ids[mask]
        keep = nms(boxes, scores, self._nms)
        return boxes[keep], scores[keep], class_ids[keep]

    def _fallback_detect(self, img: np.ndarray) -> Tuple[
            np.ndarray, np.ndarray, np.ndarray]:
        try:
            import cv2
            cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
            boxes = np.array([[x, y, x + w, y + h]
                               for (x, y, w, h) in faces], dtype=np.float32)
            return (boxes,
                    np.full(len(boxes), 0.8, dtype=np.float32),
                    np.zeros(len(boxes), dtype=np.int32))
        except Exception as e:
            logger.debug("_fallback_detect 执行失败: %s", e)
        return (np.zeros((0, 4), dtype=np.float32),
                np.zeros(0, dtype=np.float32),
                np.zeros(0, dtype=np.int32))

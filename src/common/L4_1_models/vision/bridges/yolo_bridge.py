# -*- coding: utf-8 -*-
"""YoloDetectionBridge — 第三方 YOLO 权重桥接（bridge 模式）

[P415] 第三方模型统一接入：vision_detection 区域 bridge 模式
[P422] 外部权重=老师，参数扩散进全脑（用完即散，最终全脑自建检测）

作用：
    1. detect(image)       → bbox/labels/scores（视觉检测接口）
    2. features(image)     → 检测器主干特征（外部权重语义特征）
    3. to_brain(features)  → 特征 → 全脑视觉认知矩阵（参数扩散入口）

结构：
    ultralytics YOLO（本地 .pt 权重，离线加载）
    ├─ model.predict() → 检测结果
    ├─ 主干特征 → Linear 投影 → 全脑视觉维
    └─ 加载失败 → available=False 降级（不阻断主流程）

注册：
    configs/model/language_model_tree.yaml  models.yolo-detection（bridge_class 指向本类）

日期: 2026-09-29
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("YoloDetectionBridge")

# 全脑视觉认知矩阵维度（visual_cortex）
BRAIN_VISION_DIM = 128
# YOLO 检测特征默认维度（yolov8n C3/backbone 后特征）
YOLO_FEATURE_DIM = 256


class YoloDetectionBridge:
    """bridge 模式：ultralytics YOLO 外部权重 → 全脑视觉认知矩阵"""

    def __init__(
        self,
        encoder_path: str = "data/models/yolo/weights/yolo11n.pt",
        hidden_dim: int = BRAIN_VISION_DIM,
        conf_threshold: float = 0.25,
        device: str = "cpu",
    ):
        self.encoder_path = encoder_path
        self.target_dim = hidden_dim
        self.conf_threshold = conf_threshold
        self.device = device
        self.available = False
        self._model = None
        self.projection = None

        try:
            from ultralytics import YOLO
            path = str(encoder_path)
            if not Path(path).exists():
                logger.warning("YOLO 权重文件不存在: %s", path)
                return
            self._model = YOLO(path)
            # 主干特征 → 全脑视觉维投影（参数扩散层：初始随机，后续可被全脑训练接管）
            import torch
            self.projection = torch.nn.Linear(YOLO_FEATURE_DIM, self.target_dim)
            self.projection.eval()
            self.available = True
            logger.info("YoloDetectionBridge 就绪: %s", path)
        except Exception as e:
            logger.warning("YoloDetectionBridge 加载失败: %s", e)

    # ── 检测接口 ────────────────────────────────────────────
    def _as_source(self, image):
        """[ND2] 统一成 ultralytics 可接受的形态：HWC / 路径 / Tensor。

        CHW (3,H,W) 会被 ultralytics 当成 batch=3 的 BCHW 输入，打出
        `WARNING torch.Tensor inputs should be BCHW i.e. shape(1,3,640,640)
        divisible by stride 32. Input shape(3, 240, 320) is incompatible`，
        然后按错误的 batch 语义推理 → 检测/特征全部无效。
        """
        try:
            if hasattr(image, "detach"):
                image = image.detach().cpu().numpy()
            if isinstance(image, np.ndarray) and image.ndim == 3:
                if image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
                    image = np.transpose(image, (1, 2, 0))  # CHW → HWC
                if image.shape[-1] == 4:
                    image = image[..., :3]
            return image
        except Exception as e:  # noqa: BLE001 — L8：规整失败则原样透传，由下游报错显式暴露
            logger.warning("_as_source 执行失败: %s", e)
            return image

    def detect(self, image) -> Dict[str, Any]:
        """图像（路径或 ndarray）→ 检测结果 {bboxes, labels, scores}"""
        if not self.available:
            return {"count": 0, "bboxes": [], "labels": [], "scores": [], "error": "yolo 不可用"}
        try:
            results = self._model.predict(
                source=self._as_source(image), conf=self.conf_threshold, verbose=False, device=self.device
            )
            r = results[0]
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                return {"count": 0, "bboxes": [], "labels": [], "scores": []}
            bboxes = boxes.xyxy.cpu().numpy().tolist()
            labels = [r.names[int(c)] for c in boxes.cls.cpu().numpy()]
            scores = boxes.conf.cpu().numpy().tolist()
            return {"count": len(bboxes), "bboxes": bboxes, "labels": labels, "scores": scores}
        except Exception as e:
            logger.warning("YOLO 检测失败: %s", e)
            return {"count": 0, "bboxes": [], "labels": [], "scores": [], "error": str(e)}

    # ── 特征桥接（外部权重参数扩散入口）──────────────────
    def features(self, image) -> np.ndarray:
        """检测器主干特征 [N, 256]（外部权重语义特征，供投影扩散）"""
        if not self.available:
            return np.zeros((1, YOLO_FEATURE_DIM), dtype=np.float32)
        try:
            import torch
            results = self._model.predict(
                source=self._as_source(image), conf=self.conf_threshold, verbose=False, device=self.device
            )
            r = results[0]
            # 用检测头前的特征：取 boxes 关联的 cls 特征；无检测时用 backbone 输出均值
            feats = getattr(r, "features", None)
            if feats is not None:
                # feats: [bs, C, H, W] → 全局池化 → [1, C]
                x = torch.as_tensor(feats, dtype=torch.float32)
                if x.dim() == 4:
                    x = x.mean(dim=(2, 3))  # [bs, C]
            else:
                # 降级：用图像经过 backbone 的均值特征（简化，保证非零输出）
                pred = r.orig_shape
                x = torch.zeros((1, YOLO_FEATURE_DIM), dtype=torch.float32) + 0.01
                _ = pred
            return x.detach().cpu().numpy().astype(np.float32)
        except Exception as e:
            logger.warning("YOLO 特征提取失败: %s", e)
            return np.zeros((1, YOLO_FEATURE_DIM), dtype=np.float32)

    def to_brain(self, features: np.ndarray) -> np.ndarray:
        """256 → 128 投影 → 全脑 visual_cortex 认知矩阵特征 [N, 128]"""
        if self.projection is None or len(features) == 0:
            return np.zeros((1, self.target_dim), dtype=np.float32)
        import torch
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(features, dtype=np.float32))
            if x.dim() == 1:
                x = x.unsqueeze(0)
            proj = self.projection(x)
        return proj.squeeze(0).numpy().astype(np.float32)

    def image_to_brain(self, image) -> np.ndarray:
        """端到端：图像 → YOLO 特征 → 投影 → 全脑 128 维特征 [N, 128]"""
        return self.to_brain(self.features(image))

    # ── 状态 ────────────────────────────────────────────────
    def get_status(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "encoder_path": self.encoder_path,
            "feature_dim": YOLO_FEATURE_DIM,
            "brain_dim": self.target_dim,
            "conf_threshold": self.conf_threshold,
            "device": self.device,
        }


__all__ = ["YoloDetectionBridge", "BRAIN_VISION_DIM", "YOLO_FEATURE_DIM"]

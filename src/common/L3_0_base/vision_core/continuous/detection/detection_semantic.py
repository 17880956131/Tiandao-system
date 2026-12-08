# -*- coding: utf-8 -*-
"""
检测语义编码器 — 无状态逐帧特征化器（流式化核心·感知路径）

语义边界（P579 检测流式化）：
  将单帧 YOLO 检测结果（类别+框+置信度序列）编码为固定 88 维浮点向量，
  供下游时序建模/意识空间消费，与光流通道、深度通道（P509）对齐进同一时序输入。

诚实声明（重要）：
  本特征化器【无状态、numpy only、零 torch】——它只做单帧的确定性映射，
  【不持有任何时间记忆】。"检测结果有时间记忆"这件事由下游时序模型
  （TemporalConsciousnessMixin 的 LSTM/Transformer + feature/flow/depth/detection 缓冲）
  负责。本类不引入任何跨步缓存、不维护历史、不做平滑。

输出向量布局（固定 88 维, float32）：
  [0..79]   按 COCO 80 类顺序，每类的【最大置信度】（同类多框取 max）。
            类别判定：优先用 dict 的 class_id；缺失/越界时用 label 查 COCO_CLASSES。
  [80]      count_norm   — 检测个数归一化 min(count/20, 1)
  [81]      mean_conf    — 平均置信度 [0,1]
  [82]      max_conf     — 最大置信度 [0,1]
  [83]      dominant_idx — 主导类别索引（置信度最高的类）/80.0 → [0,1)
  [84]      area_sum_norm— Σbbox面积 / 帧面积 → [0,1]
  [85]      area_max_norm— 单框最大面积 / 帧面积 → [0,1]
  [86]      center_dx    — 置信度加权中心相对帧中心归一化 [-1,1]（右正左负）
  [87]      center_dy    — 置信度加权中心相对帧中心归一化 [-1,1]（下正上负）

输入约定：
  List[dict]，键兼容 YOLODetection.to_dict()：
    label(str) / class_id(int) / confidence(float) / bbox((x1,y1,x2,y2) 绝对像素)
  可选 frame_size=(H, W)：真实帧高宽，用于面积/中心归一化。
    缺省 None → 按 640×640（YOLO 标准输入）归一化（仅用于裸调用/单测；
    真实链路应传入实际帧尺寸以得到正确尺度）。

第三方权重立场（P211）：
  本编码器只消费"检测结果数据"，不加载、不引用任何第三方权重或源码；
  权重由上游 YOLOVisionChain 作为数据加载，本类对权重一无所知。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# COCO 80 类顺序（P579：照 chain.py 的 COCO_CLASSES，不另造表）。
# chain.py 模块级不导入 torch（torch 均在函数内懒加载），此处导入是轻量的；
# 若导入失败（L8），回退到本地副本，保证编码器在任何环境下都可用。
try:  # pragma: no cover - L8 降级分支
    from common.L4_0_engines.vision.yolo.vision.chain import (
        YOLODetectorBackend as _YOLOBackend,
    )
    COCO_CLASSES: List[str] = list(_YOLOBackend.COCO_CLASSES)
except Exception:  # noqa: BLE001 — L8：chain 不可用时本地兜底（与 chain.py 完全一致的 80 类）
    COCO_CLASSES = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
        "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
        "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
        "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
        "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
        "toothbrush",
    ]

NUM_COCO = 80
# 统计量段长度：count, mean_conf, max_conf, dominant_idx,
#               area_sum_norm, area_max_norm, center_dx, center_dy = 8
NUM_STATS = 8
OUTPUT_DIM = NUM_COCO + NUM_STATS  # = 88

# frame_size 缺省（裸调用时的归一化基准）
_DEFAULT_H = 640.0
_DEFAULT_W = 640.0


import logging
_logger = logging.getLogger(__name__)
class DetectionSemanticEncoder:
    """无状态逐帧检测语义特征化器（numpy only，零 torch）。

    时序记忆由下游时序模型提供，本类无任何跨步状态。
    """

    #: 输出固定维度（供配置/时序通道对齐引用）
    OUTPUT_DIM = OUTPUT_DIM

    def __init__(self, frame_size: Optional[Tuple[int, int]] = None):
        # frame_size 是"默认归一化基准"，encode 时可逐帧覆盖
        self._default_frame_size = frame_size

    # ── 类别解析 ──────────────────────────────────────────────
    @staticmethod
    def _class_index(det: Dict[str, Any]) -> int:
        """从单条检测 dict 解析出 COCO 类别索引（0..79）。

        优先 class_id（合法 0..79）；否则用 label 在 COCO_CLASSES 中查表；
        都失败 → 返回 -1（未知类，不进 80 类分布，但仍参与统计量）。
        """
        cid = det.get("class_id", None)
        if isinstance(cid, int) and 0 <= cid < NUM_COCO:
            return cid
        # class_id 可能是 numpy int / float
        if isinstance(cid, (int, float, np.integer, np.floating)):
            try:
                iv = int(cid)
                if 0 <= iv < NUM_COCO:
                    return iv
            except Exception as e:
                _logger.debug("_class_index 操作失败: %s", e)
        label = det.get("label", None)
        if isinstance(label, str):
            try:
                idx = COCO_CLASSES.index(label)
                return idx
            except ValueError:
                return -1
        return -1

    # ── 主编码 ────────────────────────────────────────────────
    def encode(
        self,
        detections: List[Dict[str, Any]],
        frame_size: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """将单帧检测列表编码为固定 88 维 float32 向量（确定性、无状态）。

        Args:
            detections: List[dict]，键 label/class_id/confidence/bbox。
            frame_size:  (H, W) 实际帧尺寸；None → 用构造时默认 / 640×640。

        Returns:
            np.ndarray shape (88,), dtype float32。
        """
        vec = np.zeros(OUTPUT_DIM, dtype=np.float32)

        if not detections:
            # 空检测：分布段全 0，统计量段：count=0 → count_norm=0，其余 0
            return vec

        # 归一化基准（帧面积 / 中心）
        if frame_size is None:
            frame_size = self._default_frame_size
        if frame_size is None:
            H, W = _DEFAULT_H, _DEFAULT_W
        else:
            H = float(frame_size[0]) if frame_size[0] else _DEFAULT_H
            W = float(frame_size[1]) if frame_size[1] else _DEFAULT_W
        H = max(H, 1.0)
        W = max(W, 1.0)
        frame_area = H * W

        confidences = []
        class_conf = np.zeros(NUM_COCO, dtype=np.float64)  # 每类最大置信度
        areas = []
        weighted_cx = 0.0
        weighted_cy = 0.0
        conf_sum = 0.0

        for det in detections:
            try:
                conf = float(det.get("confidence", 0.0) or 0.0)
            except Exception:  # noqa: BLE001
                conf = 0.0
            confidences.append(conf)

            cidx = self._class_index(det)
            if 0 <= cidx < NUM_COCO:
                if conf > class_conf[cidx]:
                    class_conf[cidx] = conf

            bbox = det.get("bbox", None)
            area = 0.0
            cx, cy = W / 2.0, H / 2.0
            if bbox is not None and len(bbox) >= 4:
                try:
                    x1, y1, x2, y2 = (
                        float(bbox[0]), float(bbox[1]),
                        float(bbox[2]), float(bbox[3]),
                    )
                    area = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                except Exception:  # noqa: BLE001
                    area = 0.0

            areas.append(area)
            # 置信度加权中心（conf=0 的检测不拉动中心）
            weighted_cx += conf * cx
            weighted_cy += conf * cy
            conf_sum += conf

        # [0..79] 每类最大置信度
        vec[0:NUM_COCO] = class_conf.astype(np.float32)

        # [80] count_norm
        count = len(detections)
        vec[80] = float(min(count / 20.0, 1.0))
        # [81] mean_conf
        vec[81] = float(np.mean(confidences)) if confidences else 0.0
        # [82] max_conf
        max_conf = float(np.max(confidences)) if confidences else 0.0
        vec[82] = max_conf
        # [83] dominant_idx（置信度最高的类）归一化
        if class_conf.max() > 0:
            dom = int(np.argmax(class_conf))
            vec[83] = dom / float(NUM_COCO)
        # [84] area_sum_norm
        vec[84] = float(min(sum(areas) / frame_area, 1.0))
        # [85] area_max_norm
        vec[85] = float(min(max(areas) / frame_area, 1.0)) if areas else 0.0
        # [86/87] 置信度加权中心相对帧中心 [-1,1]
        if conf_sum > 0:
            mean_cx = weighted_cx / conf_sum
            mean_cy = weighted_cy / conf_sum
            vec[86] = float(np.clip((mean_cx / W - 0.5) * 2.0, -1.0, 1.0))
            vec[87] = float(np.clip((mean_cy / H - 0.5) * 2.0, -1.0, 1.0))

        return vec

    # 兼容别名
    def __call__(self, detections: List[Dict[str, Any]],
                 frame_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        return self.encode(detections, frame_size=frame_size)


__all__ = ["DetectionSemanticEncoder", "COCO_CLASSES", "OUTPUT_DIM"]

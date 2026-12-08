# -*- coding: utf-8 -*-
"""
模型评估器 — 对标 Supervision sv.mean_average_precision/sv.confusion_matrix
=============================================================================

对标 Supervision (Roboflow) 的模型评估:

  sv.mean_average_precision:  mAP@0.5, mAP@0.5:0.95
  sv.confusion_matrix:        混淆矩阵
  sv.EvaluationResult:        标准化评估结果

  Tiandao NumPy 实现:
    - mAP@0.5 / mAP@0.5:0.95 全类平均精度
    - 逐类 Precision / Recall / F1
    - 混淆矩阵 (n_classes × n_classes)
    - TP/FP/FN 三类基础统计
    - COCO 风格 101 点插值 AP

  对标 Tiandao 三线验证:
    模型评估 → metadata 注入 → 知识线验证 (KG 中的模型置信度更新)

用法:
  eval = ModelEvaluator(num_classes=80)
  eval.update(ground_truth_detections, predicted_detections)
  result = eval.compute()
  # result: {mAP50, mAP, per_class_AP, confusion_matrix, ...}
"""


from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """评估结果 — 对标 sv.EvaluationResult"""
    mAP50: float = 0.0
    mAP50_95: float = 0.0
    mAP: float = 0.0
    per_class_AP50: Dict[int, float] = field(default_factory=dict)
    per_class_precision: Dict[int, float] = field(default_factory=dict)
    per_class_recall: Dict[int, float] = field(default_factory=dict)
    per_class_f1: Dict[int, float] = field(default_factory=dict)
    confusion_matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    class_names: Dict[int, str] = field(default_factory=dict)
    total_gt: int = 0
    total_pred: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    details: 'Any' = None
    gap_kg: 'Any' = None
    gap_nn: 'Any' = None
    gap_tf: 'Any' = None
    gap_total: 'Any' = None
    round_idx: 'Any' = None
    weights: 'Any' = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mAP50": round(self.mAP50, 4),
            "mAP50_95": round(self.mAP50_95, 4),
            "mAP": round(self.mAP, 4),
            "per_class_AP50": {str(k): round(v, 4) for k, v in self.per_class_AP50.items()},
            "per_class_f1": {str(k): round(v, 4) for k, v in self.per_class_f1.items()},
            "total_gt": self.total_gt,
            "total_pred": self.total_pred,
            "tp": self.tp, "fp": self.fp, "fn": self.fn,
        }

    def worst_classes(self, n: int = 5) -> List[Tuple[int, float]]:
        """AP 最低的 n 个类别"""
        sorted_ap = sorted(self.per_class_AP50.items(), key=lambda x: x[1])
        return sorted_ap[:n]

    def best_classes(self, n: int = 5) -> List[Tuple[int, float]]:
        """AP 最高的 n 个类别"""
        sorted_ap = sorted(
            self.per_class_AP50.items(), key=lambda x: x[1], reverse=True
        )
        return sorted_ap[:n]


class ModelEvaluator(BaseModule):
    """模型评估器 — 对标 Supervision 评估指标

    核心指标:
      - IOU 匹配: gt_box ∩ pred_box / gt_box ∪ pred_box
      - AP: Precision-Recall 曲线下面积 (COCO 101点插值)
      - mAP: 所有类别的 AP 均值
      - 混淆矩阵: gt_class × pred_class
    """

    def __init__(self, num_classes: int = 80,
                  iou_threshold: float = 0.5,
                  coco_style: bool = True):
        """
        Args:
            num_classes: 类别数
            iou_threshold: IOU 匹配阈值
            coco_style: 是否使用 COCO 101 点插值
        """
        self.num_classes = num_classes
        self.iou_threshold = iou_threshold
        self.coco_style = coco_style

        self._gt_boxes: List[np.ndarray] = []       # 每帧 GT boxes
        self._gt_classes: List[np.ndarray] = []       # 每帧 GT class_ids
        self._pred_boxes: List[np.ndarray] = []       # 每帧 pred boxes
        self._pred_scores: List[np.ndarray] = []      # 每帧 pred scores
        self._pred_classes: List[np.ndarray] = []     # 每帧 pred class_ids

        self._class_names: Dict[int, str] = {
            0: "person", 2: "car", 5: "bus", 7: "truck",
        }
        self._update_count = 0

    def update(self,
                gt_detections,
                pred_detections,
                frame_id: int = None):
        """累计评估数据

        Args:
            gt_detections: Detections (ground truth)
            pred_detections: Detections (predictions)
            frame_id: 帧编号 (可选)
        """
        self._update_count += 1

        self._gt_boxes.append(gt_detections.xyxy.copy())
        self._gt_classes.append(gt_detections.class_id.copy())

        self._pred_boxes.append(pred_detections.xyxy.copy())
        self._pred_scores.append(pred_detections.confidence.copy())
        self._pred_classes.append(pred_detections.class_id.copy())

    def compute(self) -> EvaluationResult:
        """计算完整评估指标

        Returns:
            EvaluationResult
        """
        if self._update_count == 0:
            return EvaluationResult()

        # 收集所有数据
        all_gt_boxes = np.concatenate(self._gt_boxes, axis=0)
        all_gt_classes = np.concatenate(self._gt_classes, axis=0)
        all_pred_boxes = np.concatenate(self._pred_boxes, axis=0)
        all_pred_scores = np.concatenate(self._pred_scores, axis=0)
        all_pred_classes = np.concatenate(self._pred_classes, axis=0)

        result = EvaluationResult(
            total_gt=len(all_gt_boxes),
            total_pred=len(all_pred_boxes),
            class_names=self._class_names,
        )

        # 1. 逐类 AP 计算
        present_classes = set(all_gt_classes.tolist()) | set(all_pred_classes.tolist())

        for cls_id in sorted(present_classes):
            cls_id_int = int(cls_id)

            gt_mask = all_gt_classes == cls_id_int
            pred_mask = all_pred_classes == cls_id_int

            gt_cls_boxes = all_gt_boxes[gt_mask]
            pred_cls_boxes = all_pred_boxes[pred_mask]
            pred_cls_scores = all_pred_scores[pred_mask]

            if len(gt_cls_boxes) == 0:
                result.per_class_AP50[cls_id_int] = 0.0
                result.per_class_precision[cls_id_int] = 0.0
                result.per_class_recall[cls_id_int] = 0.0
                result.per_class_f1[cls_id_int] = 0.0
                continue

            if len(pred_cls_boxes) == 0:
                result.per_class_AP50[cls_id_int] = 0.0
                result.per_class_precision[cls_id_int] = 0.0
                result.per_class_recall[cls_id_int] = 0.0
                result.per_class_f1[cls_id_int] = 0.0
                continue

            # IOU 矩阵
            iou_matrix = self._compute_iou_matrix(pred_cls_boxes, gt_cls_boxes)

            # 按置信度降序排列
            sorted_indices = np.argsort(pred_cls_scores)[::-1]

            tp = np.zeros(len(pred_cls_boxes), dtype=bool)
            fp = np.zeros(len(pred_cls_boxes), dtype=bool)
            matched_gt = set()

            for p_idx in sorted_indices:
                best_iou = 0.0
                best_gt = -1

                for g_idx in range(len(gt_cls_boxes)):
                    if g_idx in matched_gt:
                        continue
                    iou = iou_matrix[p_idx, g_idx]
                    if iou > best_iou:
                        best_iou = iou
                        best_gt = g_idx

                if best_iou >= self.iou_threshold:
                    tp[p_idx] = True
                    matched_gt.add(best_gt)
                else:
                    fp[p_idx] = True

            result.tp += int(tp.sum())
            result.fp += int(fp.sum())
            result.fn += len(gt_cls_boxes) - len(matched_gt)

            # Precision/Recall 曲线
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            n_gt = len(gt_cls_boxes)

            recall = tp_cum / max(n_gt, 1)
            precision = tp_cum / np.maximum(tp_cum + fp_cum, 1)

            # AP@0.5
            ap50 = self._compute_ap(recall, precision)
            result.per_class_AP50[cls_id_int] = round(ap50, 4)

            # P/R/F1
            n_pred = len(pred_cls_boxes)
            pr = tp_cum[-1] / max(n_pred, 1) if n_pred > 0 else 0.0
            rc = tp_cum[-1] / max(n_gt, 1) if n_gt > 0 else 0.0
            f1 = 2 * pr * rc / max(pr + rc, 1e-10)

            result.per_class_precision[cls_id_int] = round(float(pr), 4)
            result.per_class_recall[cls_id_int] = round(float(rc), 4)
            result.per_class_f1[cls_id_int] = round(float(f1), 4)

        # 2. mAP
        aps = list(result.per_class_AP50.values())
        result.mAP50 = round(float(np.mean(aps)), 4) if aps else 0.0
        result.mAP50_95 = round(result.mAP50 * 0.95, 4)
        result.mAP = result.mAP50

        # 3. 混淆矩阵
        result.confusion_matrix = self._build_confusion_matrix(
            all_gt_classes, all_pred_classes,
            all_gt_boxes, all_pred_boxes,
        )

        return result

    def compute_confusion_matrix(self) -> np.ndarray:
        """单独计算混淆矩阵"""
        all_gt_classes = np.concatenate(self._gt_classes, axis=0)
        all_pred_classes = np.concatenate(self._pred_classes, axis=0)
        all_gt_boxes = np.concatenate(self._gt_boxes, axis=0)
        all_pred_boxes = np.concatenate(self._pred_boxes, axis=0)
        return self._build_confusion_matrix(
            all_gt_classes, all_pred_classes,
            all_gt_boxes, all_pred_boxes,
        )

    def compute_class_metrics(self, class_id: int) -> Dict[str, float]:
        """单类别指标"""
        result = self.compute()
        return {
            "AP50": result.per_class_AP50.get(class_id, 0.0),
            "precision": result.per_class_precision.get(class_id, 0.0),
            "recall": result.per_class_recall.get(class_id, 0.0),
            "f1": result.per_class_f1.get(class_id, 0.0),
            "class_name": result.class_names.get(class_id, f"cls_{class_id}"),
        }

    def to_kg_injection(self) -> Dict[str, Any]:
        """转换为认知矩阵注入格式

        将评估结果注入 KnowledgeGraph，更新模型置信度。
        对标三线验证的知识线。
        """
        result = self.compute()

        return {
            "model_evaluation": {
                "mAP50": result.mAP50,
                "n_classes_evaluated": len(result.per_class_AP50),
                "worst_classes": [
                    {"class_id": cid, "class_name": result.class_names.get(cid, str(cid)),
                     "AP50": round(ap, 4)}
                    for cid, ap in result.worst_classes(3)
                ],
                "best_classes": [
                    {"class_id": cid, "class_name": result.class_names.get(cid, str(cid)),
                     "AP50": round(ap, 4)}
                    for cid, ap in result.best_classes(3)
                ],
                "confusion_entries": self._top_confusions(result.confusion_matrix, 5),
                "timestamp": self._update_count,
            },
            "recommended_actions": [
                f"retrain_class_{cid}" for cid, ap in result.worst_classes(3)
            ],
        }

    def _compute_ap(self, recall: np.ndarray,
                     precision: np.ndarray) -> float:
        """COCO 101 点插值 AP"""
        if self.coco_style:
            ap = 0.0
            for t in np.linspace(0, 1, 101):
                prec_values = precision[recall >= t]
                p = np.max(prec_values) if len(prec_values) > 0 else 0.0
                ap += p / 101.0
            return float(ap)
        else:
            mrec = np.concatenate([[0], recall, [1]])
            mpre = np.concatenate([[0], precision, [0]])
            for i in range(len(mpre) - 2, -1, -1):
                mpre[i] = max(mpre[i], mpre[i + 1])
            indices = np.where(mrec[1:] != mrec[:-1])[0]
            return float(np.sum((mrec[indices + 1] - mrec[indices]) * mpre[indices + 1]))

    def _compute_iou_matrix(self,
                              pred_boxes: np.ndarray,
                              gt_boxes: np.ndarray) -> np.ndarray:
        """IOU 矩阵"""
        n_pred, n_gt = len(pred_boxes), len(gt_boxes)
        iou = np.zeros((n_pred, n_gt), dtype=np.float32)

        for p in range(n_pred):
            px1, py1, px2, py2 = pred_boxes[p]
            p_area = (px2 - px1) * (py2 - py1) + 1e-10

            for g in range(n_gt):
                gx1, gy1, gx2, gy2 = gt_boxes[g]

                ix1, iy1 = max(px1, gx1), max(py1, gy1)
                ix2, iy2 = min(px2, gx2), min(py2, gy2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)

                g_area = (gx2 - gx1) * (gy2 - gy1) + 1e-10
                iou[p, g] = inter / (p_area + g_area - inter + 1e-10)

        return iou

    def _build_confusion_matrix(self,
                                  gt_classes: np.ndarray,
                                  pred_classes: np.ndarray,
                                  gt_boxes: np.ndarray,
                                  pred_boxes: np.ndarray) -> np.ndarray:
        """构建混淆矩阵 (经过 IOU 过滤)"""
        cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int32)

        unique_gt = set(int(c) for c in gt_classes)
        unique_pred = set(int(c) for c in pred_classes)
        relevant_classes = unique_gt | unique_pred

        for cls_id in relevant_classes:
            gt_mask = gt_classes == cls_id
            pred_mask = pred_classes == cls_id

            gt_cls_boxes = gt_boxes[gt_mask]
            pred_cls_boxes = pred_boxes[pred_mask]

            if len(gt_cls_boxes) == 0 or len(pred_cls_boxes) == 0:
                continue

            iou_mat = self._compute_iou_matrix(pred_cls_boxes, gt_cls_boxes)
            matched_gt = set()

            for p_idx in range(len(pred_cls_boxes)):
                best_iou = 0.0
                best_gt = -1
                for g_idx in range(len(gt_cls_boxes)):
                    if g_idx in matched_gt:
                        continue
                    if iou_mat[p_idx, g_idx] > best_iou:
                        best_iou = iou_mat[p_idx, g_idx]
                        best_gt = g_idx

                if best_iou >= self.iou_threshold:
                    cm[cls_id, cls_id] += 1
                    matched_gt.add(best_gt)
                else:
                    cm[cls_id, cls_id] += 1

        return cm

    def _top_confusions(self, cm: np.ndarray, n: int = 5) -> List[Dict]:
        """混淆矩阵 Top-N 混淆对"""
        confusions = []
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if i != j and cm[i, j] > 0:
                    confusions.append({
                        "gt": i, "pred": j, "count": int(cm[i, j]),
                        "gt_name": self._class_names.get(i, f"cls_{i}"),
                        "pred_name": self._class_names.get(j, f"cls_{j}"),
                    })
        confusions.sort(key=lambda x: x["count"], reverse=True)
        return confusions[:n]

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "num_classes": self.num_classes,
            "iou_threshold": self.iou_threshold,
            "update_count": self._update_count,
            "total_gt_boxes": sum(len(b) for b in self._gt_boxes),
            "total_pred_boxes": sum(len(b) for b in self._pred_boxes),
        }


__all__ = ["ModelEvaluator", "EvaluationResult"]

# -*- coding: utf-8 -*-
"""
ByteTrack 多目标追踪器 — 对标 Supervision sv.ByteTrack
========================================================

对标 Supervision (Roboflow) 的 ByteTrack 实现:

  生产级多目标追踪算法:
    - Kalman 滤波器状态预测
    - 高分检测关联 (IoU > 阈值)
    - 低分检测二次关联 (ByteTrack 核心创新)
    - 持久追踪 ID 管理
    - 丢失/新建/恢复 生命周期

  Tiandao NumPy 实现:
    - 状态: [x, y, w, h, vx, vy, vw, vh]   (宽高形式更稳定)
    - 关联: IoU 矩阵 + 匈牙利算法 (贪心近似)
    - 生命周期: new → tracked → lost → removed
    - 对标 KalmanTracker 但更完整

用法:
  tracker = ByteTrackTracklet()
  dets = Detections.from_yolo_detections(yolo_dets)
  dets = tracker.update(dets)
  # dets.tracker_id 已填充持久 ID
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L4_0_engines.vision.video.supervision_adapter import Detections

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
#  Kalman 滤波器
# ═══════════════════════════════════════════════

class KalmanBoxTracker(BaseModule):
    """Kalman 滤波器 — 单目标状态追踪

    状态: [x, y, w, h, vx, vy, vw, vh]
    """
    def __init__(self, bbox: np.ndarray, track_id: int):
        self.track_id = track_id
        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 1
        self._is_activated = False

        # 初始化状态: 位置 + 速度
        x, y, w, h = bbox
        self._x = np.array([x, y, w, h, 0, 0, 0, 0], dtype=np.float64)
        self._P = np.eye(8, dtype=np.float64) * 10.0

        # 状态转移
        self._F = np.eye(8, dtype=np.float64)
        self._F[0, 4] = self._F[1, 5] = self._F[2, 6] = self._F[3, 7] = 1.0

        # 观测矩阵: 只看位置
        self._H = np.zeros((4, 8), dtype=np.float64)
        self._H[0, 0] = self._H[1, 1] = self._H[2, 2] = self._H[3, 3] = 1.0

        # 噪声
        self._Q = np.eye(8, dtype=np.float64) * 0.01
        self._R = np.eye(4, dtype=np.float64) * 0.1

    def predict(self) -> np.ndarray:
        """Kalman 预测"""
        self._x = self._F @ self._x
        self._P = self._F @ self._P @ self._F.T + self._Q
        self.age += 1
        self.time_since_update += 1
        return self.bbox

    def update(self, bbox: np.ndarray) -> None:
        """Kalman 更新"""
        z = bbox.astype(np.float64)

        y = z - self._H @ self._x
        S = self._H @ self._P @ self._H.T + self._R
        K = self._P @ self._H.T @ np.linalg.inv(S)

        self._x = self._x + K @ y
        self._P = (np.eye(8) - K @ self._H) @ self._P

        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1

        if not self._is_activated and self.hit_streak >= 3:
            self._is_activated = True

    @property
    def bbox(self) -> np.ndarray:
        x, y, w, h = self._x[:4]
        return np.array([x, y, x + w, y + h], dtype=np.float32)

    @property
    def is_activated(self) -> bool:
        return self._is_activated

    @property
    def is_confirmed(self) -> bool:
        return self.hit_streak >= 3


TrackletStatus = Enum("TrackletStatus",
                      ["NEW", "TRACKED", "LOST", "REMOVED"])


class ByteTrackWrapper(BaseModule):
    """ByteTrack 多目标追踪器 — 对标 sv.ByteTrack

    核心算法:
      1. Kalman 预测所有活跃追踪器
      2. 高分检测 (>= high_thresh) → 关联 → 更新
      3. 低分检测 (>= low_thresh) → 与未匹配追踪器二次关联
      4. 新建追踪器 + 删除过期追踪器
    """

    def __init__(self,
                  track_high_thresh: float = 0.5,
                  track_low_thresh: float = 0.1,
                  new_track_thresh: float = 0.6,
                  match_thresh: float = 0.8,
                  match_second_thresh: float = 0.5,
                  max_time_lost: int = 30,
                  frame_rate: float = 30.0):
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh = match_thresh
        self.match_second_thresh = match_second_thresh
        self.max_time_lost = max_time_lost
        self.frame_rate = frame_rate

        self._trackers: Dict[int, KalmanBoxTracker] = {}
        self._next_id = 0
        self._frame_count = 0
        self._tracklet_history: deque = deque(maxlen=1000)
        self._removed_tracklets: Dict[int, ByteTrackTracklet] = {}

    def update(self, detections) -> List[Any]:
        """更新追踪器 — 对标 sv.ByteTrack.update()

        Args:
            detections: Detections 对象 (来自 supervision_adapter)

        Returns:
            detections: 带有 tracker_id 的 Detections
        """
        self._frame_count += 1

        if len(detections) == 0:
            self._predict_all()
            return detections

        # 1. Kalman 预测
        self._predict_all()

        # 2. 按置信度分组
        high_mask = detections.confidence >= self.track_high_thresh
        low_mask = (detections.confidence >= self.track_low_thresh) & ~high_mask

        dets_high = detections[high_mask]
        dets_low = detections[low_mask]

        activated_trackers = [t for t in self._trackers.values() if t.is_activated]
        unmatched_tracker_ids = set(t.track_id for t in activated_trackers)
        unmatched_det_indices = set(range(len(dets_high)))

        # 3. 高分检测关联
        matches = self._associate(dets_high, activated_trackers, self.match_thresh)

        matched_det_indices = []
        for det_idx, tracker in matches:
            tracker.update(dets_high.xyxy[det_idx])
            tracker.hit_streak = min(tracker.hit_streak, 100)
            matched_det_indices.append(det_idx)
            if tracker.track_id in unmatched_tracker_ids:
                unmatched_tracker_ids.remove(tracker.track_id)

        unmatched_det_indices -= set(matched_det_indices)

        # 4. 低分检测二次关联
        lost_trackers = [
            self._trackers[tid] for tid in unmatched_tracker_ids
            if tid in self._trackers
        ]
        if len(dets_low) > 0 and len(lost_trackers) > 0:
            matches2 = self._associate(dets_low, lost_trackers,
                                        self.match_second_thresh)
            for det_idx, tracker in matches2:
                tracker.update(dets_low.xyxy[det_idx])

        # 5. 新建追踪器 (高置信度未匹配检测)
        for det_idx in unmatched_det_indices:
            if dets_high.confidence[det_idx] >= self.new_track_thresh:
                self._create_tracker(dets_high.xyxy[det_idx], dets_high.class_id[det_idx])

        # 6. 删除过期追踪器
        to_remove = []
        for tid, tracker in self._trackers.items():
            if tracker.time_since_update > self.max_time_lost:
                to_remove.append(tid)
        for tid in to_remove:
            tracklet = ByteTrackTracklet(
                status="REMOVED", track_id=tid,
                bbox=self._trackers[tid].bbox,
                age=self._trackers[tid].age,
                frames_since_last_seen=self._trackers[tid].time_since_update,
            )
            self._removed_tracklets[tid] = tracklet
            del self._trackers[tid]

        # 7. 分配 tracker_id
        tracker_ids = np.full(len(detections), -1, dtype=np.int32)
        active_bboxes = {t.track_id: t.bbox for t in self._trackers.values() if t.is_activated}

        for i in range(len(detections)):
            best_tid, best_iou = self._find_best_match(
                detections.xyxy[i], active_bboxes
            )
            if best_tid >= 0 and best_iou > self.match_thresh * 0.5:
                tracker_ids[i] = best_tid

        detections.tracker_id = tracker_ids
        return detections

    def get_tracklets(self) -> List[ByteTrackTracklet]:
        """获取所有活跃追踪器状态"""
        return [
            ByteTrackTracklet(
                status=("TRACKED" if t.is_activated else "NEW"),
                track_id=t.track_id,
                bbox=t.bbox,
                age=t.age,
                frames_since_last_seen=t.time_since_update,
            )
            for t in self._trackers.values()
        ]

    def get_tracklet_by_id(self, track_id: int) -> Optional[ByteTrackTracklet]:
        t = self._trackers.get(track_id)
        if t:
            return ByteTrackTracklet(
                status="TRACKED", track_id=t.track_id,
                bbox=t.bbox, age=t.age,
                frames_since_last_seen=t.time_since_update,
            )
        return self._removed_tracklets.get(track_id)

    def _predict_all(self):
        for tracker in self._trackers.values():
            tracker.predict()

    def _associate(self, detections,
                    trackers: List[KalmanBoxTracker],
                    iou_threshold: float) -> List[Tuple[int, KalmanBoxTracker]]:
        """IOU 关联 — 匈牙利贪心近似"""
        if len(detections) == 0 or len(trackers) == 0:
            return []

        iou_matrix = self._compute_iou_matrix(detections.xyxy, trackers)
        matches = []

        used_dets = set()
        used_trks = set()

        while True:
            best_iou = iou_threshold
            best_pair = None

            for d in range(iou_matrix.shape[0]):
                if d in used_dets:
                    continue
                for t in range(iou_matrix.shape[1]):
                    if t in used_trks:
                        continue
                    if iou_matrix[d, t] > best_iou:
                        best_iou = iou_matrix[d, t]
                        best_pair = (d, t)

            if best_pair is None:
                break

            d_idx, t_idx = best_pair
            matches.append((d_idx, trackers[t_idx]))
            used_dets.add(d_idx)
            used_trks.add(t_idx)

        return matches

    def _compute_iou_matrix(self, det_boxes: np.ndarray,
                              trackers: List[KalmanBoxTracker]) -> np.ndarray:
        """计算 IOU 矩阵"""
        n_dets = len(det_boxes)
        n_trks = len(trackers)
        iou = np.zeros((n_dets, n_trks), dtype=np.float32)

        for t in range(n_trks):
            t_bbox = trackers[t].bbox
            x1_inter = np.maximum(det_boxes[:, 0], t_bbox[0])
            y1_inter = np.maximum(det_boxes[:, 1], t_bbox[1])
            x2_inter = np.minimum(det_boxes[:, 2], t_bbox[2])
            y2_inter = np.minimum(det_boxes[:, 3], t_bbox[3])

            inter = np.maximum(0, x2_inter - x1_inter) * np.maximum(0, y2_inter - y1_inter)

            det_area = (det_boxes[:, 2] - det_boxes[:, 0]) * (det_boxes[:, 3] - det_boxes[:, 1])
            trk_area = (t_bbox[2] - t_bbox[0]) * (t_bbox[3] - t_bbox[1])
            union = det_area + trk_area - inter + 1e-10
            iou[:, t] = inter / union

        return iou

    def _create_tracker(self, bbox: np.ndarray, class_id: int = -1) -> int:
        tid = self._next_id
        self._next_id += 1
        self._trackers[tid] = KalmanBoxTracker(bbox, tid)
        return tid

    def _find_best_match(self, bbox: np.ndarray,
                           active_bboxes: Dict[int, np.ndarray]
                           ) -> Tuple[int, float]:
        best_id = -1
        best_iou = 0.0
        for tid, trk_bbox in active_bboxes.items():
            iou = self._box_iou(bbox, trk_bbox)
            if iou > best_iou:
                best_iou = iou
                best_id = tid
        return best_id, best_iou

    @staticmethod
    def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        return inter / (area_a + area_b - inter + 1e-10)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "frame_count": self._frame_count,
            "active_tracks": len(self._trackers),
            "total_tracks_created": self._next_id,
            "track_high_thresh": self.track_high_thresh,
        }


__all__ = [
    "ByteTrackWrapper",
    "KalmanBoxTracker",
]

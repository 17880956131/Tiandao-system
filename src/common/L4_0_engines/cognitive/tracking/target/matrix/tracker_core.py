
from __future__ import annotations

from common.L3_0_base import BaseModule
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    import cv2
    HAS_CV2 = True
except ImportError as e:
    logger.debug("tracker_core 执行失败: %s", e)
    HAS_CV2 = False


@dataclass
class TargetState:
    target_id: str
    bbox: Tuple[int, int, int, int]
    center: Tuple[float, float]
    velocity: Tuple[float, float]
    confidence: float
    feature_template: Optional[np.ndarray] = None
    lost_frames: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.target_id,
            "bbox": list(self.bbox),
            "center": [round(self.center[0], 2), round(self.center[1], 2)],
            "velocity": [round(self.velocity[0], 4), round(self.velocity[1], 4)],
            "confidence": round(self.confidence, 4),
            "lost_frames": self.lost_frames,
        }


class NoPretrainFeatureExtractor(BaseModule):
    def __init__(self):
        self._orb = None
        self._sift = None
        if HAS_CV2:
            try:
                self._orb = cv2.ORB_create(nfeatures=200)
            except Exception as e:
                logger.warning("__init__ 执行失败: %s", e)

    def extract_region(self, frame: np.ndarray,
                        bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2].copy()
        return self.extract_whole(crop)

    def extract_whole(self, frame: np.ndarray) -> np.ndarray:
        if len(frame.shape) == 3:
            rgb = frame
        else:
            rgb = np.stack([frame] * 3, axis=-1)

        color_hist = self._compute_color_histogram(rgb)
        edge_feat = self._compute_edge_density(rgb)
        kp_feat = self._compute_keypoint_count(rgb)
        texture = self._compute_texture(rgb)
        stats = self._compute_channel_stats(rgb)

        features = np.concatenate([color_hist, edge_feat, kp_feat, texture, stats])
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        return features.astype(np.float32)

    def _compute_color_histogram(self, rgb: np.ndarray) -> np.ndarray:
        feat = []
        for c in range(3):
            h, _ = np.histogram(rgb[:, :, c], bins=8, range=(0, 256))
            feat.extend(h)
        return np.array(feat, dtype=np.float32) / max(np.sum(feat), 1)

    def _compute_edge_density(self, rgb: np.ndarray) -> np.ndarray:
        gray = np.mean(rgb, axis=2).astype(np.uint8)
        gx = np.gradient(gray.astype(np.float32), axis=0)
        gy = np.gradient(gray.astype(np.float32), axis=1)
        edges = np.sqrt(gx ** 2 + gy ** 2)
        density = np.mean(edges > 20).astype(np.float32)
        return np.array([density])

    def _compute_keypoint_count(self, rgb: np.ndarray) -> np.ndarray:
        gray = np.mean(rgb, axis=2).astype(np.uint8)
        if HAS_CV2 and self._orb is not None:
            try:
                kp = self._orb.detect(gray, None)
                return np.array([len(kp) / 500.0], dtype=np.float32)
            except Exception as e:
                logger.warning("_compute_keypoint_count 执行失败: %s", e)
        corner = np.zeros_like(gray, dtype=np.float32)
        corner[1:-1, 1:-1] = np.abs(
            gray[2:, 2:].astype(np.float32) - gray[:-2, :-2].astype(np.float32))
        return np.array([np.sum(corner > 30) / 500.0], dtype=np.float32)

    def _compute_texture(self, rgb: np.ndarray) -> np.ndarray:
        gray = np.mean(rgb, axis=2).astype(np.float32)
        return np.array([
            np.std(gray) / 255.0,
            np.mean(gray) / 255.0,
            (np.max(gray) - np.min(gray)) / 255.0,
        ], dtype=np.float32)

    def _compute_channel_stats(self, rgb: np.ndarray) -> np.ndarray:
        stats = []
        for c in range(3):
            ch = rgb[:, :, c].astype(np.float32)
            stats.extend([
                np.mean(ch) / 255.0,
                np.std(ch) / 255.0,
                np.percentile(ch, 25) / 255.0,
                np.percentile(ch, 75) / 255.0,
            ])
        return np.array(stats, dtype=np.float32)


class SimpleOpticalFlowPredictor(BaseModule):
    def __init__(self):
        self.prev_gray: Optional[np.ndarray] = None
        self._flow = None

    def compute(self, frame: np.ndarray) -> Optional[np.ndarray]:
        if len(frame.shape) == 3:
            gray = np.mean(frame, axis=2).astype(np.uint8)
        else:
            gray = frame.astype(np.uint8)

        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.prev_gray = gray.copy()
            return None

        if HAS_CV2:
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            self._flow = flow
        else:
            flow = np.zeros((gray.shape[0], gray.shape[1], 2), dtype=np.float32)
            self._flow = flow

        self.prev_gray = gray.copy()
        return flow

    def predict_center_motion(self,
                                center: Tuple[float, float],
                                bbox: Tuple[int, int, int, int]
                                ) -> Optional[Tuple[float, float]]:
        if self._flow is None:
            return None

        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(self._flow.shape[1], x2), min(self._flow.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return None

        region_flow = self._flow[y1:y2, x1:x2]
        median_dx = float(np.median(region_flow[:, :, 0]))
        median_dy = float(np.median(region_flow[:, :, 1]))

        return (center[0] + median_dx, center[1] + median_dy)

    def reset(self) -> None:
        self.prev_gray = None
        self._flow = None


class SimpleKalmanTracker(BaseModule):
    def __init__(self):
        self._state = np.zeros(6, dtype=np.float32)
        self._cov = np.eye(6, dtype=np.float32) * 100.0
        self._dt = 1.0
        self._Q = np.eye(6, dtype=np.float32) * 0.1
        self._R = np.eye(3, dtype=np.float32) * 0.5
        self._initialized = False

    def init(self, x: float, y: float, w: float, h: float) -> None:
        self._state[0] = x
        self._state[1] = y
        self._state[2] = w * h
        self._state[3:] = 0.0
        self._initialized = True

    def predict(self) -> Tuple[float, float, float]:
        F = np.array([
            [1, 0, 0, self._dt, 0, 0],
            [0, 1, 0, 0, self._dt, 0],
            [0, 0, 1, 0, 0, self._dt],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ], dtype=np.float32)
        self._state = F @ self._state
        self._cov = F @ self._cov @ F.T + self._Q
        return (float(self._state[0]), float(self._state[1]),
                float(self._state[2]))

    def update(self, x: float, y: float, area: float) -> None:
        H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
        ], dtype=np.float32)
        z = np.array([x, y, area], dtype=np.float32)
        y_res = z - H @ self._state
        S = H @ self._cov @ H.T + self._R
        K = self._cov @ H.T @ np.linalg.inv(S + 1e-8 * np.eye(3))
        self._state = self._state + K @ y_res
        self._cov = (np.eye(6) - K @ H) @ self._cov

    @property
    def position(self) -> Tuple[float, float]:
        return (float(self._state[0]), float(self._state[1]))

    @property
    def velocity(self) -> Tuple[float, float]:
        return (float(self._state[3]), float(self._state[4]))


class TargetMatrixTrackerCore(BaseModule):
    def __init__(self,
                 tracking_dim: int = 8):
        self.extractor = NoPretrainFeatureExtractor()
        self.flow = SimpleOpticalFlowPredictor()
        self.tracking_dim = tracking_dim

        self._targets: Dict[str, TargetState] = {}
        self._kalmans: Dict[str, SimpleKalmanTracker] = {}
        self._tracking_matrices: Dict[str, np.ndarray] = {}

        self._template_alpha: float = 0.85
        self._confidence_threshold: float = 0.45
        self._lost_max_frames: int = 10
        self._search_scale: float = 2.0

        self._step_count = 0
        self._total_updates = 0

        self._cognitive_energy: float = 0.5
        self._cognitive_attention: Dict[str, float] = {}

    def set_template_alpha(self, alpha: float) -> None:
        self._template_alpha = max(0.5, min(0.99, alpha))

    def set_confidence_threshold(self, threshold: float) -> None:
        self._confidence_threshold = max(0.1, min(0.95, threshold))

    def init_target(self, target_id: str, frame: np.ndarray,
                     bbox: Tuple[int, int, int, int]) -> TargetState:
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        center = (float(x1 + w / 2), float(y1 + h / 2))
        feature = self.extractor.extract_region(frame, bbox)

        state = TargetState(
            target_id=target_id,
            bbox=bbox,
            center=center,
            velocity=(0.0, 0.0),
            confidence=1.0,
            feature_template=feature,
        )
        self._targets[target_id] = state

        kf = SimpleKalmanTracker()
        kf.init(center[0], center[1], float(w), float(h))
        self._kalmans[target_id] = kf

        self._tracking_matrices[target_id] = np.eye(self.tracking_dim)

        self._cognitive_attention[target_id] = 1.0

        logger.info("target initialized: '%s' bbox=%s center=(%.1f,%.1f) feat_dim=%d",
                     target_id, bbox, center[0], center[1],
                     len(feature) if feature is not None else 0)
        return state

    def track_frame(self, frame: np.ndarray,
                     cognitive_signal: Optional[Dict[str, float]] = None
                     ) -> Dict[str, Any]:
        signal = cognitive_signal or {"energy": 0.7, "entropy": 0.3, "attention": 0.5}

        self.flow.compute(frame)
        self._step_count += 1

        all_results: Dict[str, Any] = {}
        for tid, state in list(self._targets.items()):
            result = self._track_single(frame, state, signal)
            all_results[tid] = result

        self._adapt_from_cognitive(signal, all_results)

        return {
            "step": self._step_count,
            "targets": {tid: r.get("state", {}).to_dict()
                         for tid, r in all_results.items()},
            "summary": self.get_tracking_summary(),
        }

    def _track_single(self, frame: np.ndarray, state: TargetState,
                       signal: Dict[str, float]) -> Dict[str, Any]:
        kf = self._kalmans.get(state.target_id)
        prev_bbox = state.bbox
        prev_center = state.center

        kf_pos_x, kf_pos_y, _ = kf.predict() if kf else (prev_center[0], prev_center[1], 0)
        flow_motion = self.flow.predict_center_motion(prev_center, prev_bbox)

        if flow_motion is not None:
            pred_x = 0.7 * kf_pos_x + 0.3 * flow_motion[0]
            pred_y = 0.7 * kf_pos_y + 0.3 * flow_motion[1]
        else:
            pred_x = kf_pos_x
            pred_y = kf_pos_y

        x1_old, y1_old, x2_old, y2_old = prev_bbox
        w_old, h_old = x2_old - x1_old, y2_old - y1_old
        pred_x1 = int(pred_x - w_old / 2)
        pred_y1 = int(pred_y - h_old / 2)
        pred_x2 = int(pred_x + w_old / 2)
        pred_y2 = int(pred_y + h_old / 2)
        pred_bbox = (pred_x1, pred_y1, pred_x2, pred_y2)

        candidate_feat = self.extractor.extract_region(frame, pred_bbox)

        if candidate_feat is not None and state.feature_template is not None:
            sim = self._cosine_similarity(state.feature_template, candidate_feat)
        else:
            sim = 0.5

        confidence = 0.7 * sim + 0.2 * signal.get("attention", 0.5) + 0.1 * self._cognitive_energy

        if confidence >= self._confidence_threshold:
            if state.feature_template is not None and candidate_feat is not None:
                alpha = self._template_alpha
                if signal.get("entropy", 0.3) > 0.6:
                    alpha = min(0.95, alpha + 0.05)
                state.feature_template = (
                    alpha * state.feature_template +
                    (1.0 - alpha) * candidate_feat)
                norm = np.linalg.norm(state.feature_template)
                if norm > 0:
                    state.feature_template = state.feature_template / norm

            state.bbox = pred_bbox
            state.center = (pred_x, pred_y)
            state.confidence = confidence
            state.lost_frames = 0

            if flow_motion is not None:
                state.velocity = flow_motion

            if kf:
                kf.update(pred_x, pred_y, float(w_old * h_old))

            self._update_tracking_matrix(state.target_id, pred_x, pred_y, confidence)
            self._cognitive_attention[state.target_id] = confidence

            status = "tracked"
        else:
            state.lost_frames += 1
            state.confidence = confidence
            self._cognitive_attention[state.target_id] = confidence * 0.5

            if state.lost_frames <= self._lost_max_frames:
                self._recover_target(frame, state, signal)
                status = "searching"
            else:
                self._remove_target(state.target_id)
                status = "lost"

        self._total_updates += 1
        state.history.append({
            "step": self._step_count,
            "center": state.center,
            "confidence": state.confidence,
            "status": status,
        })
        if len(state.history) > 200:
            state.history = state.history[-100:]

        return {
            "state": state,
            "status": status,
            "similarity": sim,
        }

    def _recover_target(self, frame: np.ndarray, state: TargetState,
                          signal: Dict[str, float]) -> None:
        x1, y1, x2, y2 = state.bbox
        w, h = x2 - x1, y2 - y1
        scale = self._search_scale * (1.0 + state.lost_frames * 0.2)

        search_x1 = max(0, int(state.center[0] - w * scale / 2))
        search_y1 = max(0, int(state.center[1] - h * scale / 2))
        search_x2 = min(frame.shape[1], int(state.center[0] + w * scale / 2))
        search_y2 = min(frame.shape[0], int(state.center[1] + h * scale / 2))

        if search_x2 <= search_x1 or search_y2 <= search_y1:
            return

        best_sim = 0.0
        best_pos = state.center
        strides = [(0, 0), (-int(w * 0.3), 0), (int(w * 0.3), 0),
                    (0, -int(h * 0.3)), (0, int(h * 0.3)),
                    (-int(w * 0.3), -int(h * 0.3)),
                    (int(w * 0.3), int(h * 0.3))]
        for dx, dy in strides:
            cx, cy = int(state.center[0] + dx), int(state.center[1] + dy)
            sx1 = max(0, cx - w // 2)
            sy1 = max(0, cy - h // 2)
            sx2 = min(frame.shape[1], cx + w // 2)
            sy2 = min(frame.shape[0], cy + h // 2)
            if sx2 <= sx1 or sy2 <= sy1:
                continue
            feat = self.extractor.extract_region(frame, (sx1, sy1, sx2, sy2))
            if feat is not None and state.feature_template is not None:
                sim = self._cosine_similarity(state.feature_template, feat)
                if sim > best_sim:
                    best_sim = sim
                    best_pos = (float(cx), float(cy))

        if best_sim > self._confidence_threshold * 0.8:
            state.center = best_pos
            state.bbox = (int(best_pos[0] - w / 2), int(best_pos[1] - h / 2),
                           int(best_pos[0] + w / 2), int(best_pos[1] + h / 2))
            state.lost_frames = 0
            state.confidence = best_sim

            kf = self._kalmans.get(state.target_id)
            if kf:
                kf.update(best_pos[0], best_pos[1], float(w * h))

    def _remove_target(self, target_id: str) -> None:
        self._targets.pop(target_id, None)
        self._kalmans.pop(target_id, None)
        self._tracking_matrices.pop(target_id, None)
        self._cognitive_attention.pop(target_id, None)
        logger.info("target lost and removed: '%s'", target_id)

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        min_len = min(len(a.ravel()), len(b.ravel()))
        if min_len == 0:
            return 0.0
        dot = float(np.dot(a.ravel()[:min_len], b.ravel()[:min_len]))
        return max(0.0, dot)

    def _update_tracking_matrix(self, target_id: str, x: float, y: float,
                                  confidence: float) -> None:
        matrix = self._tracking_matrices.get(target_id)
        if matrix is None:
            matrix = np.eye(self.tracking_dim)
            self._tracking_matrices[target_id] = matrix

        decay = 0.7
        scale = 0.3 * confidence
        matrix[0, 3] = decay * matrix[0, 3] + scale * (x / 1000.0)
        matrix[1, 3] = decay * matrix[1, 3] + scale * (y / 1000.0)

    def _adapt_from_cognitive(self, signal: Dict[str, float],
                                results: Dict[str, Any]) -> None:
        energy = signal.get("energy", 0.7)
        entropy = signal.get("entropy", 0.3)

        self._cognitive_energy = 0.9 * self._cognitive_energy + 0.1 * energy

        tracked_count = sum(
            1 for r in results.values() if r.get("status") == "tracked")
        total = max(len(results), 1)

        if tracked_count / total < 0.5 and entropy > 0.5:
            self._confidence_threshold = max(0.3, self._confidence_threshold - 0.02)
        elif tracked_count / total > 0.9:
            self._confidence_threshold = min(0.7, self._confidence_threshold + 0.01)

        if entropy > 0.7:
            self._template_alpha = min(0.95, self._template_alpha + 0.02)
        elif energy > 0.8:
            self._template_alpha = max(0.7, self._template_alpha - 0.01)

    def get_tracking_summary(self) -> Dict[str, Any]:
        targets = [s.to_dict() for s in self._targets.values()]
        confidences = [s.confidence for s in self._targets.values()]

        return {
            "target_count": len(self._targets),
            "targets": targets,
            "avg_confidence": round(np.mean(confidences).item(), 4) if confidences else 0,
            "cognitive_energy": round(self._cognitive_energy, 4),
            "attention_map": {tid: round(v, 4)
                               for tid, v in self._cognitive_attention.items()},
            "step_count": self._step_count,
            "total_updates": self._total_updates,
            "current_template_alpha": round(self._template_alpha, 4),
            "current_confidence_threshold": round(self._confidence_threshold, 4),
        }

    def to_genetics(self) -> Dict[str, Any]:
        return {
            "type": "dna",
            "architecture_type": "target_matrix_tracker",
            "generation_rules": {
                "template_alpha": self._template_alpha,
                "confidence_threshold": self._confidence_threshold,
                "lost_max_frames": self._lost_max_frames,
                "search_scale": self._search_scale,
                "tracking_dim": self.tracking_dim,
            },
            "id": f"tmt_{hashlib.md5(str(self._template_alpha).encode()).hexdigest()[:8]}",
            "metadata": {"source": "target_matrix_tracker_core"},
        }

    def inherit_state(self, parent_dna: Dict[str, Any]) -> None:
        rules = parent_dna.get("generation_rules", {})
        self._template_alpha = rules.get("template_alpha", self._template_alpha)
        self._confidence_threshold = rules.get(
            "confidence_threshold", self._confidence_threshold)
        self._lost_max_frames = rules.get("lost_max_frames", self._lost_max_frames)
        self._search_scale = rules.get("search_scale", self._search_scale)
        logger.info("tracker state inherited: α=%.3f threshold=%.3f",
                     self._template_alpha, self._confidence_threshold)

    def reset(self) -> None:
        self._targets.clear()
        self._kalmans.clear()
        self._tracking_matrices.clear()
        self.flow.reset()
        self._step_count = 0
        self._cognitive_attention.clear()
        logger.info("tracker reset")

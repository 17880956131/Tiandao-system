# -*- coding: utf-8 -*-
"""

人脸分析器 — 468 关键点检测 + 表情识别 + 头部姿态
=================================================

参考 Duix.Avatar 的人脸分析管线，但完全本地化实现。
优先使用 mediapipe (离线免费 468 点)，回退 opencv dnn。

与 SelfGeneratedAvatar 的关系：
  face_analyzer 检测物理世界的人脸(摄像头输入)
  SelfGeneratedAvatar 生成认知矩阵自身的内在形象
  → 两者通过 perception_bridge 汇聚到同一认知空间
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import math
import time
from typing import Any, Dict, Tuple

import numpy as np

from ._types import FaceResult

logger = logging.getLogger(__name__)


class FaceAnalyzer(BaseModule):
    """人脸分析器 — 本地离线

    使用方式:
      fa = FaceAnalyzer()
      result = fa.analyze(frame)  # frame: numpy BGR image
      if result.found:
          print(f"表情: {result.expression}, 姿态: {result.head_pose}")
    """

    # mediapipe face mesh 关键索引
    _LIP_UPPER = 13
    _LIP_LOWER = 14
    _MOUTH_LEFT = 61
    _MOUTH_RIGHT = 291
    _EYE_LEFT_TOP = 159
    _EYE_LEFT_BOTTOM = 145
    _EYE_LEFT_LEFT = 33
    _EYE_LEFT_RIGHT = 133
    _EYE_RIGHT_TOP = 386
    _EYE_RIGHT_BOTTOM = 374
    _EYE_RIGHT_LEFT = 362
    _EYE_RIGHT_RIGHT = 263
    _NOSE_TIP = 1
    _CHIN = 152
    _FOREHEAD = 10

    def __init__(self, backend: str = "auto"):
        self._backend = None
        self._face_mesh = None
        self._mp_drawing = None
        self._mp_face_mesh = None
        self._init_time = time.time()
        self._frame_count = 0
        self._total_ms = 0.0

        if backend in ("auto", "mediapipe"):
            self._init_mediapipe()

    def _init_mediapipe(self):
        try:
            import mediapipe as mp
            self._mp_face_mesh = mp.solutions.face_mesh
            self._mp_drawing = mp.solutions.drawing_utils
            self._face_mesh = self._mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._backend = "mediapipe"
            logger.debug("FaceAnalyzer: mediapipe 已加载 (468 landmarks)")
        except ImportError as e:
            logger.debug("_init_mediapipe 执行失败: %s", e)
            logger.debug("FaceAnalyzer: mediapipe 未安装, 回退 fallback")
            self._backend = "fallback"
        except Exception as e:
            logger.warning("FaceAnalyzer: mediapipe 加载失败: %s", e)
            self._backend = "fallback"

    def analyze(self, frame: np.ndarray) -> FaceResult:
        """分析单帧图像中的人脸

        Args:
            frame: numpy BGR image (H, W, 3)

        Returns:
            FaceResult 包含所有检测信息
        """
        self._frame_count += 1
        t0 = time.time()
        result = FaceResult()

        if self._backend == "mediapipe" and self._face_mesh:
            result = self._analyze_mediapipe(frame)
        else:
            result = self._analyze_fallback(frame)

        result.duration_ms = (time.time() - t0) * 1000
        self._total_ms += result.duration_ms
        return result

    def _analyze_mediapipe(self, frame: np.ndarray) -> FaceResult:
        result = FaceResult()
        try:
            rgb = frame[..., ::-1] if frame.shape[-1] == 3 else frame
            rgb = np.ascontiguousarray(rgb[:480, :640]) if rgb.shape[0] > 480 else rgb
            h, w = rgb.shape[:2]

            mp_result = self._face_mesh.process(rgb)
            if not mp_result.multi_face_landmarks:
                return result

            result.found = True
            landmarks = mp_result.multi_face_landmarks[0]
            pts = np.array([(lm.x * w, lm.y * h, lm.z * w) for lm in landmarks.landmark],
                           dtype=np.float32)
            result.landmarks = pts

            x_min, y_min = np.min(pts[:, :2], axis=0).astype(int)
            x_max, y_max = np.max(pts[:, :2], axis=0).astype(int)
            result.bbox = (x_min, y_min, x_max - x_min, y_max - y_min)

            result.head_pose = self._estimate_head_pose(pts, w, h)
            result.ear_left = self._eye_aspect_ratio(pts, self._EYE_LEFT_TOP,
                                                      self._EYE_LEFT_BOTTOM,
                                                      self._EYE_LEFT_LEFT,
                                                      self._EYE_LEFT_RIGHT)
            result.ear_right = self._eye_aspect_ratio(pts, self._EYE_RIGHT_TOP,
                                                       self._EYE_RIGHT_BOTTOM,
                                                       self._EYE_RIGHT_LEFT,
                                                       self._EYE_RIGHT_RIGHT)
            result.mar = self._mouth_aspect_ratio(pts)

            result.expression, result.expression_probs = self._classify_expression(
                result.ear_left, result.ear_right, result.mar,
                result.head_pose, pts,
            )

        except Exception as e:
            logger.debug("mediapipe 分析异常: %s", e)

        return result

    def _analyze_fallback(self, frame: np.ndarray) -> FaceResult:
        result = FaceResult()
        try:
            import cv2
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            if len(faces) > 0:
                x, y, w, h = faces[0]
                result.found = True
                result.bbox = (int(x), int(y), int(w), int(h))
        except Exception as e:
            logger.debug("_analyze_fallback 执行失败: %s", e)
        return result

    # ── 几何计算 ──

    def _eye_aspect_ratio(self, pts, top_idx, bottom_idx, left_idx, right_idx) -> float:
        """EAR: 眼睛长宽比"""
        try:
            vert = np.linalg.norm(pts[top_idx] - pts[bottom_idx])
            horz = np.linalg.norm(pts[left_idx] - pts[right_idx])
            return float(vert / max(horz, 1e-6))
        except Exception as e:
            logger.warning("_eye_aspect_ratio 执行失败: %s", e)
            return 0.3

    def _mouth_aspect_ratio(self, pts) -> float:
        """MAR: 嘴巴长宽比"""
        try:
            vert = np.linalg.norm(pts[self._LIP_UPPER] - pts[self._LIP_LOWER])
            horz = np.linalg.norm(pts[self._MOUTH_LEFT] - pts[self._MOUTH_RIGHT])
            return float(vert / max(horz, 1e-6))
        except Exception as e:
            logger.warning("_mouth_aspect_ratio 执行失败: %s", e)
            return 0.3

    def _estimate_head_pose(self, pts, img_w, img_h) -> Tuple[float, float, float]:
        """估算头部姿态 (pitch, yaw, roll)"""
        try:
            model_pts = np.array([
                (0.0, 0.0, 0.0),
                (0.0, -330.0, -65.0),
                (-225.0, 170.0, -135.0),
                (225.0, 170.0, -135.0),
                (-150.0, -150.0, -125.0),
                (150.0, -150.0, -125.0),
            ], dtype=np.float64)

            img_pts = np.array([
                pts[self._NOSE_TIP][:2],
                pts[self._CHIN][:2],
                pts[234][:2],
                pts[454][:2],
                pts[127][:2],
                pts[356][:2],
            ], dtype=np.float64)

            focal = img_w
            center = (img_w / 2, img_h / 2)
            cam = np.array([[focal, 0, center[0]],
                           [0, focal, center[1]],
                           [0, 0, 1]], dtype=np.float64)
            dist = np.zeros((4, 1))

            _, rvec, _ = cv2_solve_pnp(model_pts, img_pts, cam, dist)
            rot, _ = cv2_rodrigues(rvec)
            sy = math_sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
            pitch = math_atan2(-rot[2, 0], sy)
            yaw = math_atan2(rot[1, 0], rot[0, 0])
            roll = math_atan2(rot[2, 1], rot[2, 2])
            return (float(np.degrees(pitch)), float(np.degrees(yaw)), float(np.degrees(roll)))
        except Exception as e:
            logger.warning("_estimate_head_pose 执行失败: %s", e)
            return (0.0, 0.0, 0.0)

    def _classify_expression(self, ear_l, ear_r, mar, head_pose, pts) -> Tuple[str, Dict]:
        probs = {"neutral": 0.5, "happy": 0.0, "surprised": 0.0,
                 "angry": 0.0, "sad": 0.0}

        if mar > 0.6:
            if ear_l > 0.25 or ear_r > 0.25:
                probs["surprised"] = 0.8
                probs["neutral"] *= 0.2
            else:
                probs["happy"] = 0.7
                probs["neutral"] *= 0.3

        if ear_l < 0.15 and ear_r < 0.15:
            probs["angry"] += 0.3
            probs["sad"] += 0.3

        pitch, yaw, _ = head_pose
        if abs(pitch) > 15:
            probs["sad"] += 0.3

        best = max(probs, key=probs.get)
        return best, probs

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "backend": self._backend,
            "frames": self._frame_count,
            "avg_ms": round(self._total_ms / max(self._frame_count, 1), 1),
            "uptime": round(time.time() - self._init_time, 1),
        }


# ── cv2 包装 (避免硬依赖) ──

def cv2_solve_pnp(model, image, camera, dist):
    try:
        import cv2
        return cv2.solvePnP(model, image, camera, dist,
                           flags=cv2.SOLVEPNP_ITERATIVE)
    except ImportError as e:
        logger.debug("cv2_solve_pnp 执行失败: %s", e)
        return (False, None, None)

def cv2_rodrigues(rvec):
    try:
        import cv2
        return cv2.Rodrigues(rvec)
    except ImportError as e:
        logger.debug("cv2_rodrigues 执行失败: %s", e)
        return (np.eye(3), None)

def math_sqrt(x):
    return 1.0 if x <= 0 else math.sqrt(x)
def math_atan2(y, x):
    return math.atan2(float(y), float(x)) if x != 0 else 0.0


__all__ = ["FaceAnalyzer", "FaceResult"]

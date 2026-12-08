# -*- coding: utf-8 -*-
"""
持续视频理解管道

组成结构（按语义边界）：
  video_understanding_config.py   — 纯数据类型（ProcessingMode, VideoUnderstandingConfig）
  video_understanding_encoder.py  — CNNEncoderMixin（CNN特征提取 + 光流计算）
  video_understanding_temporal.py — TemporalConsciousnessMixin（LSTM/Transformer + 意识空间）
  continuous_video_understanding.py ← 主类 + 管线编排 + 生命周期
"""

from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from common.L1_0_definitions.types.vision.video.understanding.config import (
    ProcessingMode,
    VideoUnderstandingConfig
)
from common.L3_0_base.vision_core.video.understanding.encoder import CNNEncoderMixin

try:
    from common.L4_0_engines.cognitive.perception.video.understanding.temporal import TemporalConsciousnessMixin
except ImportError:
    TemporalConsciousnessMixin = object

_logger = get_logger("video")


class ContinuousVideoUnderstanding(CNNEncoderMixin, TemporalConsciousnessMixin):
    """
    持续视频理解管道

    数据流：
      视频帧 → CNN特征提取 → 光流编码 → 时序建模 → 意识空间排列 → 核心反馈

    按照语义边界，底层编码逻辑通过 Mixin 组合：
      - CNNEncoderMixin：_init_cnn_encoder / _create_simple_cnn / _extract_cnn_features
                       _init_optical_flow / _compute_optical_flow
      - TemporalConsciousnessMixin：_init_temporal_model / _process_temporal
                                     _init_consciousness_space / _update_consciousness
    """

    def __init__(self, config: Optional[VideoUnderstandingConfig] = None):
        self._config = config or VideoUnderstandingConfig()

        self._cnn_encoder = None
        self._optical_flow = None
        self._temporal_model = None
        self._consciousness_space = None

        self._frame_buffer = deque(maxlen=self._config.sequence_length)
        self._flow_buffer = deque(maxlen=self._config.flow_history_size)
        self._depth_buffer = deque(maxlen=self._config.depth_history_size)  # [P509] 与光流对称
        self._feature_buffer = deque(maxlen=self._config.sequence_length)
        # [P579] 检测语义通道缓冲（与深度缓冲同构；仅 use_detection_semantics 时被消费）
        self._detection_buffer = deque(maxlen=self._config.sequence_length)
        # [P579] 无状态检测语义编码器（numpy only，零 torch；懒加载防 import 失败）
        self._detection_encoder = None
        if getattr(self._config, 'use_detection_semantics', False):
            try:
                from common.L3_0_base.vision_core.continuous.detection.detection_semantic import (
                    DetectionSemanticEncoder,
                )
                self._detection_encoder = DetectionSemanticEncoder()
            except Exception as e:  # noqa: BLE001 — L8
                _logger.warning("检测语义编码器加载失败(降级为无检测通道): %s", e)

        self._running = False
        self._processing_thread: Optional[threading.Thread] = None
        self._frame_counter = 0
        self._start_time = 0.0

        self._on_feature_update = None
        self._on_consciousness_update = None

        self._initialize()

    def _initialize(self):
        _logger.info("初始化持续视频理解管道...")

        self._init_cnn_encoder()
        self._init_optical_flow()
        self._init_depth()  # [P509] 深度通道（与光流对称统一）
        self._init_temporal_model()
        self._init_consciousness_space()

        _logger.info("持续视频理解管道初始化完成")

    def process_frame(self, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        处理单帧

        流水线：跳帧 → CNN特征 → 光流 → 时序建模 → 意识空间 → 回调
        """
        self._frame_counter += 1

        if self._frame_counter % (self._config.frame_skip + 1) != 0:
            return None

        cnn_features = self._extract_cnn_features(frame)

        if self._optical_flow:
            prev_gray = self._optical_flow["last_gray"]
            flow, current_gray = self._compute_optical_flow(frame, prev_gray)
            self._optical_flow["last_gray"] = current_gray
        else:
            flow = np.zeros((self._config.resize_height // 4,
                             self._config.resize_width // 4, 2))

        # [P509] 深度通道（与光流对称统一）：use_depth 时估计深度标量进时序建模
        depth = None
        if getattr(self, "_depth", None) is not None:
            depth = self._compute_depth(frame)

        temporal_features = self._process_temporal(cnn_features, flow, depth)
        consciousness_state = self._update_consciousness(temporal_features)

        if self._on_feature_update:
            self._on_feature_update(temporal_features)
        if self._on_consciousness_update and consciousness_state:
            self._on_consciousness_update(consciousness_state)

        return {
            "frame_id": self._frame_counter,
            "cnn_features": cnn_features,
            "temporal_features": temporal_features,
            "flow_magnitude": float(np.linalg.norm(flow)),
            "consciousness": consciousness_state,
            "fps": self._frame_counter / (time.time() - self._start_time + 1e-6),
        }

    def process_frame_with_detections(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """[P579] 与 process_frame 同一流水线，但额外接入检测语义通道。

        流水线：跳帧 → CNN特征 → 光流 → (深度) → 检测语义向量 → 时序建模 → 意识空间。

        Args:
            frame: 单帧 BGR 图像 (H,W,3)。
            detections: YOLO 检测结果 dict 列表（键 label/class_id/confidence/bbox，
                        兼容 YOLODetection.to_dict()）；空列表/None 视为无检测。

        Returns:
            与 process_frame 同构的 result dict，额外增加：
              detection_vec: np.ndarray (88,) 检测语义向量（未启用时为 None）
              detections:    原样传入的检测 dict 列表
        """
        self._frame_counter += 1

        if self._frame_counter % (self._config.frame_skip + 1) != 0:
            return None

        cnn_features = self._extract_cnn_features(frame)

        if self._optical_flow:
            prev_gray = self._optical_flow["last_gray"]
            flow, current_gray = self._compute_optical_flow(frame, prev_gray)
            self._optical_flow["last_gray"] = current_gray
        else:
            flow = np.zeros((self._config.resize_height // 4,
                             self._config.resize_width // 4, 2))

        # [P509] 深度通道（与光流对称统一）
        depth = None
        if getattr(self, "_depth", None) is not None:
            depth = self._compute_depth(frame)

        # [P579] 检测语义向量（无状态逐帧特征化；时序记忆由下方 _process_temporal 缓冲提供）
        detection_vec = None
        if (getattr(self._config, 'use_detection_semantics', False)
                and self._detection_encoder is not None):
            try:
                h, w = frame.shape[0], frame.shape[1]
                detection_vec = self._detection_encoder.encode(
                    detections or [], frame_size=(h, w))
            except Exception as e:  # noqa: BLE001 — L8
                _logger.warning("检测语义编码失败(本帧检测通道置 None): %s", e)
                detection_vec = None

        temporal_features = self._process_temporal(
            cnn_features, flow, depth, detection_vec)
        consciousness_state = self._update_consciousness(temporal_features)

        if self._on_feature_update:
            self._on_feature_update(temporal_features)
        if self._on_consciousness_update and consciousness_state:
            self._on_consciousness_update(consciousness_state)

        return {
            "frame_id": self._frame_counter,
            "cnn_features": cnn_features,
            "temporal_features": temporal_features,
            "flow_magnitude": float(np.linalg.norm(flow)),
            "consciousness": consciousness_state,
            "fps": self._frame_counter / (time.time() - self._start_time + 1e-6),
            # [P579] 检测流式化新增字段
            "detection_vec": detection_vec,
            "detections": list(detections or []),
        }

    def process_frame_batch(self, frames: List[np.ndarray]) -> List[Dict[str, Any]]:
        results = []
        for frame in frames:
            result = self.process_frame(frame)
            if result:
                results.append(result)
        return results

    def start_continuous_processing(self, frame_source: Callable, callback: Optional[Callable] = None):
        self._running = True
        self._start_time = time.time()

        target_interval = 1.0 / self._config.target_fps

        def process_loop():
            while self._running:
                try:
                    frame = frame_source()
                    if frame is None:
                        break

                    result = self.process_frame(frame)
                    if result and callback:
                        callback(result)

                    elapsed = time.time() - self._start_time
                    expected_time = self._frame_counter * target_interval
                    if elapsed < expected_time:
                        time.sleep(expected_time - elapsed)

                except Exception as e:
                    _logger.error("处理帧失败: %s", e)

        self._processing_thread = threading.Thread(target=process_loop, daemon=True)
        self._processing_thread.start()
        _logger.info("持续视频理解已启动")

    def stop(self):
        self._running = False
        if self._processing_thread:
            self._processing_thread.join(timeout=2)
        _logger.info("持续视频理解已停止")

    def get_stats(self) -> Dict[str, Any]:
        elapsed = time.time() - self._start_time
        return {
            "frames_processed": self._frame_counter,
            "elapsed_time": elapsed,
            "average_fps": self._frame_counter / max(elapsed, 1e-6),
            "buffer_sizes": {
                "frames": len(self._frame_buffer),
                "flows": len(self._flow_buffer),
                "features": len(self._feature_buffer),
            },
            "device": self._device,
        }

    def set_callback(self, on_feature_update=None, on_consciousness_update=None):
        self._on_feature_update = on_feature_update
        self._on_consciousness_update = on_consciousness_update


__all__ = [
    "ProcessingMode",
    "VideoUnderstandingConfig",
    "ContinuousVideoUnderstanding",
]

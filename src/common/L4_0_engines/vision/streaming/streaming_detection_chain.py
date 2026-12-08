# -*- coding: utf-8 -*-
"""
流式检测链 — 视觉语义检测接入时序建模/意识空间（P579 检测流式化核心）

语义边界：
  把"YOLO 检测结果（类别+框+置信度序列）"从一次性感知升级为【真流式语义分析】：
    帧 → YOLOVisionChain.detect() → DetectionSemanticEncoder.encode()（无状态 88 维）
       → ContinuousVideoUnderstanding.process_frame_with_detections()（时序缓冲/对齐）
       → 时序特征 + 意识空间状态
  与光流通道、深度通道（P509）在同一时序输入中拼列对齐。

第三方权重立场（P211 + 冻结决策）：
  - 第三方 .pt 权重【只当数据】加载，走推理/感知路径，【不进训练循环】；
  - 第三方源码【只参考不集成】；
  - 无权重 / ultralytics 缺失时，YOLOVisionChain 自身降级 cv_fallback（结果带
    source='cv_fallback' 诚实标注，不伪装模型输出）。本链沿用其标注，不另造检测。

活性链消费（P577）：
  本组件为【实时适配器消费】路径——由 PerceptionAdapter 每帧驱动（或 start_continuous
  自驱），pipeline 引擎的 serial_stages 托管方式不适配实时帧循环；真实消费证据见
  get_state()/process() 返回的 detection_count、weight_name、temporal_norm 等可复核字段。

L8 降级：
  torch / ultralytics / cv2 任一缺失 → 不 crash，降级路径照常返回（检测为空或 cv_fallback，
  时序特征退化为检测向量本身或零向量）。所有开关从配置读取（config_router，P327）。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

_logger = logging.getLogger("streaming.detection")


class StreamingDetectionChain:
    """流式检测链：检测 → 检测语义向量 → 时序对齐 → 意识空间。

    所有开关从 streaming_vision_detection 配置读取（默认 enabled=false 零回归）。
    """

    CONFIG_NAME = "model_cognitive_streaming_vision_detection"

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        # ── 1. 读配置（config_router，P327；失败用空配置=全降级）──
        self._cfg = self._load_config(config)
        seg = self._cfg.get("streaming_vision_detection", self._cfg) or {}

        self._enabled = bool(seg.get("enabled", False))
        self._detector_weights = str(seg.get("detector_weights", "yolo11n.pt") or "yolo11n.pt")
        self._conf_thresh = float(seg.get("confidence_thresh", 0.4))
        self._use_det_sem = bool(seg.get("use_detection_semantics", True))
        self._detection_dim = int(seg.get("detection_dim", 88))
        self._source_tag = bool(seg.get("source_tag", True))

        ta = seg.get("temporal_alignment", {}) or {}
        self._ta_enabled = bool(ta.get("enabled", True))
        self._ta_seq_len = int(ta.get("sequence_length", 16))
        self._ta_feature_dim = int(ta.get("feature_dim", 64))
        self._ta_use_flow = bool(ta.get("use_optical_flow", False))
        self._ta_use_depth = bool(ta.get("use_depth", False))

        # ── 2. 状态 ──
        self._frame_id = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._last: Dict[str, Any] = {}

        # ── 3. 检测器（YOLOVisionChain，懒加载；第三方权重当数据）──
        self._detector: Any = None
        self._weight_name: str = "uninitialized"
        self._source_marker: str = "none"
        self._init_detector()

        # ── 4. 无状态检测语义编码器（numpy only，零 torch）──
        self._encoder: Any = None
        try:
            from common.L3_0_base.vision_core.continuous.detection.detection_semantic import (
                DetectionSemanticEncoder,
            )
            self._encoder = DetectionSemanticEncoder()
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("[StreamingDetectionChain] 检测语义编码器不可用: %s", e)
            self._encoder = None

        # ── 5. 可选 ContinuousVideoUnderstanding（use_detection_semantics 时创建，时序对齐）──
        self._cvu: Any = None
        if self._use_det_sem and self._ta_enabled:
            self._init_cvu()

    # ── 配置 ──────────────────────────────────────────────────
    def _load_config(self, supplied: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if supplied is not None:
            return supplied
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config(self.CONFIG_NAME, required=False)
            if cfg:
                return cfg
        except Exception as e:  # noqa: BLE001 — L8
            _logger.debug("[StreamingDetectionChain] 配置读取失败: %s", e)
        return {}

    def _resolve_weight_path(self) -> str:
        """按 P382 用 path_canon 解析权重文件路径，并验证存在；缺失返回空串（诚实降级）。"""
        try:
            from common.L5_0_core.path_canon import path_canon
            weight_dir = str(path_canon.resolve_path("data/models/yolo/weights"))
            import os
            path = os.path.join(weight_dir, self._detector_weights)
            if os.path.exists(path):
                return path
            _logger.warning(
                "[StreamingDetectionChain] 权重文件缺失: %s（走诚实降级 cv_fallback）", path)
        except Exception as e:  # noqa: BLE001 — L8
            _logger.debug("[StreamingDetectionChain] 权重路径解析失败: %s", e)
        return ""

    def _init_detector(self):
        try:
            from common.L4_0_engines.vision.yolo.vision.chain import YOLOVisionChain
            weight_path = self._resolve_weight_path()
            # auto_weights=True：即便指定权重缺失，权重管理器也会自动发现可用权重；
            # 指定了真实存在的权重则优先用 model_path 精确加载。
            self._detector = YOLOVisionChain(
                model_path=weight_path,
                confidence_thresh=self._conf_thresh,
                auto_weights=True,
                render=False,
            )
            # 暴露 weight_name（YOLOVisionChain 私有属性，L8 兜底）
            self._weight_name = getattr(self._detector, "_weight_name", "") or "auto"
            if weight_path:
                self._weight_name = self._detector_weights
            self._refresh_source_marker()
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("[StreamingDetectionChain] YOLOVisionChain 初始化失败(降级无检测): %s", e)
            self._detector = None
            self._weight_name = "unavailable"
            self._source_marker = "detector_unavailable"

    def _refresh_source_marker(self):
        """依据检测器真实状态标注来源（yolo:<weight> | cv_fallback | unavailable）。"""
        if self._detector is None:
            self._source_marker = "detector_unavailable"
            return
        try:
            if getattr(self._detector, "_yolo_model", None) is not None:
                self._source_marker = f"yolo:{self._weight_name}"
            else:
                model_type = getattr(self._detector.detector, "_model_type", "none")
                if model_type == "fallback_cv":
                    self._source_marker = "cv_fallback"
                else:
                    self._source_marker = f"detector:{model_type}"
        except Exception as e:  # noqa: BLE001
            _logger.warning("_refresh_source_marker 执行失败: %s", e)
            self._source_marker = "unknown"

    def _init_cvu(self):
        try:
            from common.L3_0_base.vision_core.continuous.video.understanding import (
                ContinuousVideoUnderstanding,
            )
            from common.L1_0_definitions.types.vision.video.understanding.config import (
                VideoUnderstandingConfig,
            )
            cfg = VideoUnderstandingConfig(
                resize_width=224, resize_height=224,
                feature_dim=self._ta_feature_dim,
                use_optical_flow=self._ta_use_flow,
                use_depth=self._ta_use_depth,
                sequence_length=self._ta_seq_len,
                use_detection_semantics=True,   # [P579] 检测通道启用
                detection_dim=self._detection_dim,
                frame_skip=0,                   # 流式：逐帧喂入，不跳帧
            )
            self._cvu = ContinuousVideoUnderstanding(cfg)
            _logger.info("[StreamingDetectionChain] CVU 就绪 (use_detection_semantics=True, "
                         "feature_dim=%d seq=%d)", self._ta_feature_dim, self._ta_seq_len)
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("[StreamingDetectionChain] CVU 初始化失败(降级无时序对齐): %s", e)
            self._cvu = None

    # ── 主处理 ────────────────────────────────────────────────
    def process(self, frame: np.ndarray) -> Dict[str, Any]:
        """处理单帧：检测 → 检测语义向量 → 时序对齐 → 意识空间。

        Returns:
            dict: detections / detection_vec / temporal_features / consciousness /
                  source_marker / weight_name / frame_id / timestamp
        """
        self._frame_id += 1
        ts = time.time()

        # 1. 检测
        det_dicts: List[Dict[str, Any]] = []
        if self._detector is not None and frame is not None:
            try:
                dets = self._detector.detect(frame)
                det_dicts = [d.to_dict() for d in dets] if dets else []
            except Exception as e:  # noqa: BLE001 — L8
                _logger.debug("[StreamingDetectionChain] detect 失败: %s", e)
                det_dicts = []
        self._refresh_source_marker()

        h, w = (frame.shape[0], frame.shape[1]) if frame is not None and hasattr(frame, "shape") else (640, 640)

        # 2. 检测语义向量（无状态逐帧）
        detection_vec: Optional[np.ndarray] = None
        if self._encoder is not None:
            try:
                detection_vec = self._encoder.encode(det_dicts, frame_size=(h, w))
            except Exception as e:  # noqa: BLE001 — L8
                _logger.debug("[StreamingDetectionChain] encode 失败: %s", e)
                detection_vec = None

        # 3. 时序对齐 + 意识空间（经 CVU；失败/无 CVU 时退化为检测向量本身）
        temporal_features: Optional[np.ndarray] = None
        consciousness: Dict[str, Any] = {}
        if self._cvu is not None:
            try:
                cvu_result = self._cvu.process_frame_with_detections(frame, det_dicts)
                if cvu_result:
                    temporal_features = cvu_result.get("temporal_features")
                    consciousness = cvu_result.get("consciousness") or {}
            except Exception as e:  # noqa: BLE001 — L8
                _logger.debug("[StreamingDetectionChain] CVU 处理失败: %s", e)
        if temporal_features is None:
            temporal_features = detection_vec  # 降级：时序特征=当前帧检测向量（无时间记忆）

        result = {
            "frame_id": self._frame_id,
            "timestamp": ts,
            "detections": det_dicts,
            "detection_vec": detection_vec,
            "temporal_features": temporal_features,
            "consciousness": consciousness,
            "source_marker": self._source_marker,
            "weight_name": self._weight_name,
        }
        with self._lock:
            self._last = result
        return result

    # ── HUD 状态 ──────────────────────────────────────────────
    def get_state(self) -> Dict[str, Any]:
        """供 HUD/适配器轮询的可复核状态（真实消费证据）。"""
        with self._lock:
            r = self._last
        temporal_norm = 0.0
        tf = r.get("temporal_features") if r else None
        if tf is not None and hasattr(tf, "shape"):
            try:
                temporal_norm = float(np.linalg.norm(np.asarray(tf, dtype=np.float32)))
            except Exception as e:  # noqa: BLE001
                _logger.warning("get_state 执行失败: %s", e)
                temporal_norm = 0.0
        dv = r.get("detection_vec") if r else None
        return {
            "enabled": self._enabled,
            "frame_id": self._frame_id,
            "running": self._running,
            "detection_count": len(r.get("detections", [])) if r else 0,
            "weight_name": self._weight_name,
            "source_marker": r.get("source_marker", self._source_marker),
            "detection_vec_norm": (
                float(np.linalg.norm(np.asarray(dv, dtype=np.float32)))
                if dv is not None and hasattr(dv, "shape") else 0.0
            ),
            "temporal_features_norm": round(temporal_norm, 4),
            "consciousness": r.get("consciousness", {}) if r else {},
            "cvu_ready": self._cvu is not None,
            "encoder_ready": self._encoder is not None,
            "detector_ready": self._detector is not None,
        }

    # ── 持续循环（daemon 线程）──
    def start_continuous(self, frame_source: Callable[[], Optional[np.ndarray]],
                          callback: Optional[Callable[[Dict[str, Any]], None]] = None):
        if self._running:
            return
        self._running = True

        def loop():
            while self._running:
                try:
                    frame = frame_source()
                    if frame is None:
                        break
                    result = self.process(frame)
                    if callback:
                        callback(result)
                except Exception as e:  # noqa: BLE001 — L8
                    _logger.error("[StreamingDetectionChain] 持续循环异常: %s", e)
                    time.sleep(0.1)

        self._thread = threading.Thread(target=loop, daemon=True,
                                        name="streaming-detection")
        self._thread.start()
        _logger.info("[StreamingDetectionChain] 持续检测已启动 (weight=%s)", self._weight_name)

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        _logger.info("[StreamingDetectionChain] 持续检测已停止")

    @property
    def weight_name(self) -> str:
        return self._weight_name


__all__ = ["StreamingDetectionChain"]

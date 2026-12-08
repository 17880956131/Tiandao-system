
from __future__ import annotations

# 提升归位记录（2026-07-07，P4-3a）：
#   原位置: common.L2_0_tools.plugins.strip.rcnn.plugin
#   新位置: common.L4_0_engines.plugins.strip.rcnn.plugin  (本文件)
#   原因:   BaseModule 子类是行为类（完整生命周期: initialize/execute/health_check/shutdown），应在 L4 引擎层
#   原 L2 路径已替换为薄壳重导出，向后兼容旧 import。

from common.L3_0_base import BaseModule

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from common.L3_0_base.base.plugin.plugin import AlgorithmPlugin, PluginContext
from common.L3_0_base.base.plugin.wrappers import (
    RemotePluginWrapper,
    SubprocessPluginWrapper,
    _LazyPluginStub,
)

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class StripDetectionResult:
    detection_id: str = ""
    source: str = "strip_rcnn"
    timestamp: float = 0.0
    n_objects: int = 0
    n_elongated: int = 0
    classes_detected: List[str] = field(default_factory=list)
    boxes: List[Dict[str, Any]] = field(default_factory=list)
    fps: float = 0.0
    inference_ms: float = 0.0
    aspect_ratios: List[float] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.detection_id[:12],
            "source": self.source,
            "objects": self.n_objects,
            "elongated": self.n_elongated,
            "classes": self.classes_detected[:5],
            "fps": round(self.fps, 1),
            "ms": round(self.inference_ms, 1),
            "boxes": self.boxes[:5],
        }


@dataclass
class StripRCNNPluginState:
    loaded: bool = False
    initialized: bool = False
    backbone: str = "StripNet-S"
    capabilities: List[str] = field(
        default_factory=lambda: ["vision.detect.elongated"],
    )
    weight_path: str = ""
    config_path: str = ""
    total_inferences: int = 0
    total_elongated_detected: int = 0
    avg_inference_ms: float = 0.0
    last_health_check: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "loaded": self.loaded, "initialized": self.initialized,
            "backbone": self.backbone,
            "capabilities": self.capabilities,
            "inferences": self.total_inferences,
            "elongated": self.total_elongated_detected,
            "avg_ms": round(self.avg_inference_ms, 1),
        }


class StripRCNNPlugin(BaseModule):
    PLUGIN_ID = "vision.strip_rcnn"
    PLUGIN_VERSION = "1.0.0"

    def __init__(self, detector_adapter: Any = None,
                   backend: str = "strip_rcnn_detector",
                   default_backbone: str = "StripNet-S",
                   confidence_threshold: float = 0.3,
                   auto_initialize: bool = True):
        self._detector = detector_adapter
        self.backend = backend
        self.default_backbone = default_backbone
        self.confidence_threshold = confidence_threshold

        self._state = StripRCNNPluginState(
            backbone=default_backbone,
            capabilities=["vision.detect.elongated"],
        )
        self._detection_history: List[StripDetectionResult] = []
        self._plugin_id = self.PLUGIN_ID

        if self._detector is None:
            try:
                from common.L4_0_engines.vision.core_modules.strip_rcnn_detector_adapter import (
                    StripRCNDetectorAdapter,
                )
                self._detector = StripRCNDetectorAdapter(
                    backbone=default_backbone,
                    confidence_threshold=confidence_threshold,
                )
            except ImportError as e:
                logger.debug("__init__ 执行失败: %s", e)
                self._detector = None

        if auto_initialize and self._detector:
            self.initialize({})

    @property
    def plugin_id(self) -> str:
        return self._plugin_id

    @property
    def capabilities(self) -> List[str]:
        return self._state.capabilities

    def initialize(self, config: Dict[str, Any]) -> bool:
        cfg_backbone = config.get("backbone", self.default_backbone)
        cfg_conf = config.get("confidence_threshold", self.confidence_threshold)
        cfg_weight = config.get("weight_path", "")

        if cfg_backbone != self._state.backbone:
            self._state.backbone = cfg_backbone

        self.confidence_threshold = cfg_conf

        if cfg_weight and self._detector:
            try:
                setattr(self._detector, "backbone", cfg_backbone)
            except Exception as e:
                logger.warning("initialize 执行失败: %s", e)
            self._state.weight_path = cfg_weight

        if self._detector:
            self._state.loaded = True
            self._state.initialized = True
            self._state.last_health_check = time.time()
            logger.info("StripRCNNPlugin 初始化完成: backbone=%s", cfg_backbone)
            return True

        logger.warning("StripRCNNPlugin: detector_adapter 不可用")
        return False

    def detect_elongated_objects(self, image: np.ndarray,
                                   metadata: Dict = None) -> StripDetectionResult:
        if not self._state.loaded or not self._detector:
            return StripDetectionResult(
                detection_id="plugin_unavailable",
                metadata={"error": "plugin_not_loaded"},
            )

        self._state.total_inferences += 1
        meta = metadata or {}
        did = hashlib.md5(
            f"{self._state.total_inferences}_{time.time_ns()}".encode(),
        ).hexdigest()[:16]

        result = self._detector.detect(image, result_id=did)

        elapsed = result.detection_ms
        total = self._state.total_inferences
        self._state.avg_inference_ms = (
            (self._state.avg_inference_ms * (total - 1) + elapsed) / total
        )

        elongated_count = sum(1 for b in result.boxes if b.is_elongated)
        self._state.total_elongated_detected += elongated_count

        det_result = StripDetectionResult(
            detection_id=did,
            source="strip_rcnn",
            timestamp=time.time(),
            n_objects=result.total_objects,
            n_elongated=elongated_count,
            classes_detected=list(set(b.class_name for b in result.boxes)),
            boxes=[b.to_dict() for b in result.boxes],
            fps=result.fps,
            inference_ms=result.detection_ms,
            aspect_ratios=result.aspect_ratios,
            metadata={
                "backbone": result.backbone_name,
                "image_size": f"{result.image_width}×{result.image_height}",
                **meta,
            },
        )

        self._detection_history.append(det_result)
        return det_result

    def health_check(self) -> Dict[str, Any]:
        now = time.time()
        self._state.last_health_check = now

        status = {
            "plugin_id": self.plugin_id,
            "version": self.PLUGIN_VERSION,
            "loaded": self._state.loaded,
            "initialized": self._state.initialized,
            "backbone": self._state.backbone,
            "detector_available": self._detector is not None,
            "avg_inference_ms": round(self._state.avg_inference_ms, 1),
            "total_detections": self._state.total_inferences,
            "checked_at": now,
        }

        if not self._detector:
            status["status"] = "unavailable"
            status["error"] = "no_detector_adapter"
        elif not self._state.loaded:
            status["status"] = "not_loaded"
        else:
            status["status"] = "healthy"

        return status

    def execute(self, input_data: Dict[str, Any],
                  context: Dict[str, Any] = None) -> Dict[str, Any]:
        ctx = context or {}
        image = input_data.get("image")
        if image is None:
            img_array = input_data.get("image_array")
            if img_array is not None:
                image = img_array
            else:
                return {"error": "no_image_provided", "plugin_id": self.plugin_id}

        metadata = {
            "context_tick": ctx.get("tick", 0),
            **input_data.get("metadata", {}),
        }

        result = self.detect_elongated_objects(image, metadata)
        return {
            "plugin_id": self.plugin_id,
            "detection": result.to_dict(),
            "status": "completed",
        }

    def shutdown(self):
        self._state.loaded = False
        self._state.initialized = False
        logger.info("StripRCNNPlugin 已关闭")

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "state": self._state.to_dict(),
            "history_size": len(self._detection_history),
            "health": self.health_check(),
            "capabilities": self.capabilities,
        }


__all__ = [
    "StripRCNNPlugin",
    "StripDetectionResult",
    "StripRCNNPluginState",
    "PluginContext",
    "AlgorithmPlugin",
    "SubprocessPluginWrapper",
    "RemotePluginWrapper",
]


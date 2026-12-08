# -*- coding: utf-8 -*-
"""标注引擎核心 — AnnotationStore 与 AnnotationEngine"""
from __future__ import annotations

import os
import json
import time
import logging
import threading
from collections import defaultdict
from typing import Dict, Optional, Any, List

from common.L1_0_definitions.types.annotation.engine_types import (
    AnnotationStatus, AnnotationPoint, AnnotationLine, AnnotationNet,
)

logger = logging.getLogger("AnnotationEngine")
_l = logging.getLogger(__name__)

ANNOTATION_ROOT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "data", "annotations",
))


def _ensure_annotation_root() -> None:
    """懒加载创建标注根目录（首次实例化 AnnotationStore 时调用）"""
    os.makedirs(ANNOTATION_ROOT, exist_ok=True)


class AnnotationStore:
    """JSON分级存储 — raw/verified/review/lines/nets/archive"""

    def __init__(self, root_dir: Optional[str] = None):
        self.root = root_dir or ANNOTATION_ROOT
        if root_dir is None:
            _ensure_annotation_root()
        self._dirs = {
            "raw": os.path.join(self.root, "raw"),
            "review": os.path.join(self.root, "review"),
            "verified": os.path.join(self.root, "verified"),
            "lines": os.path.join(self.root, "lines"),
            "nets": os.path.join(self.root, "nets"),
            "archive": os.path.join(self.root, "archive"),
        }
        for d in self._dirs.values():
            os.makedirs(d, exist_ok=True)
        self._locks: Dict[str, threading.RLock] = defaultdict(threading.RLock)

    def _path_for(self, category: str, item_id: str) -> str:
        return os.path.join(self._dirs[category], f"{item_id}.json")

    def save_point(self, point: AnnotationPoint) -> bool:
        category = point.status.value
        path = self._path_for(category, point.point_id)
        try:
            with self._locks[category]:
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(point.to_dict(), f, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            logger.error("保存标注点失败: %s", e)
            return False

    def save_line(self, line: AnnotationLine) -> bool:
        path = self._path_for("lines", line.line_id)
        try:
            with self._locks["lines"]:
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(line.to_dict(), f, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            logger.error("保存标注线失败: %s", e)
            return False

    def save_net(self, net: AnnotationNet) -> bool:
        path = self._path_for("nets", net.net_id)
        try:
            with self._locks["nets"]:
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(net.to_dict(), f, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            logger.error("保存标注网络失败: %s", e)
            return False

    def load_point(self, point_id: str) -> Optional[AnnotationPoint]:
        for cat in ["raw", "review", "verified"]:
            path = self._path_for(cat, point_id)
            if os.path.exists(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        return AnnotationPoint.from_dict(json.load(f))
                except Exception as e:
                    _l.debug("annot-1: %s", e)
        return None

    def list_points(self, category: str = "review", limit: int = 100) -> List[str]:
        d = self._dirs.get(category)
        if d is None or not os.path.exists(d):
            return []
        files = sorted(
            [f for f in os.listdir(d) if f.endswith(".json")],
            key=lambda x: os.path.getmtime(os.path.join(d, x)),
        )
        return [os.path.splitext(f)[0] for f in files[:limit]]

    def move_point(self, point_id: str, target_category: str) -> bool:
        for src_cat in ["raw", "review", "verified"]:
            src = self._path_for(src_cat, point_id)
            if os.path.exists(src):
                dst = self._path_for(target_category, point_id)
                try:
                    os.replace(src, dst)
                    return True
                except Exception as e:
                    logger.error("移动标注点失败: %s", e)
                    return False
        return False

    def get_queue_size(self) -> Dict[str, int]:
        sizes = {}
        for cat in ["raw", "review", "verified", "lines", "nets", "archive"]:
            d = self._dirs.get(cat)
            sizes[cat] = len([f for f in os.listdir(d) if f.endswith(".json")]) if d and os.path.exists(d) else 0
        return sizes

    def get_statistics(self) -> Dict[str, Any]:
        q = self.get_queue_size()
        return {
            "total": sum(q.values()),
            **{f"{k}_count": v for k, v in q.items()},
        }


class AnnotationEngine:
    """(P37 审计：项目共约100个Engine类。AnnotationEngine是标注引擎(L5核心)，自动标注+置信度分层+人工校正+主动学习。)

    标注引擎 — 自动标注 + 置信度分层 + 人工校正 + 主动学习

    置信度分层 (三层闸门):
      conf >= 0.90 → auto_accept → verified/
      0.50 <= conf < 0.90 → push_to_review → review/
      conf < 0.50 → active_learning → review/ (带 uncertainty 标记)

    主动学习采样:
      不确定性最大 → 优先送审 (entropy-based)
      代表性采样 → 聚类中心 (避免冗余)
    """

    def __init__(self, store: Optional[AnnotationStore] = None):
        self.store = store or AnnotationStore()
        self._kg_instance: Any = None
        self._yolo_chain: Any = None
        self._hilbert_bridge: Any = None
        self._stats: Dict[str, Any] = {
            "auto_accepts": 0,
            "reviews_queued": 0,
            "human_corrections": 0,
            "active_requests": 0,
        }
        self._id_counter: int = 0

    def _next_id(self, prefix: str = "ap") -> str:
        self._id_counter += 1
        ts = int(time.time())
        return f"{prefix}_{ts}_{self._id_counter:06d}"

    def _ensure_kg(self):
        if self._kg_instance is None:
            try:
                from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
                self._kg_instance = KnowledgeGraph()
                if hasattr(self._kg_instance, "initialize"):
                    self._kg_instance.initialize()
            except Exception as e:
                _l.debug("annot-2: %s", e)
        return self._kg_instance

    def auto_annotate(
        self,
        sample: Any,
        detections: Optional[List[Dict[str, Any]]] = None,
        sample_type: str = "image",
        meta: Optional[Dict] = None,
    ) -> List[AnnotationPoint]:
        points = []

        if detections is None:
            detections = self._detect_from_sample(sample)

        for det in detections:
            label = det.get("label", "unknown")
            conf = det.get("confidence", 0.5)
            bbox = det.get("bbox")
            attrs = {
                "detected_color": det.get("attributes", {}).get("detected_color", "unknown"),
                **(meta or {}),
            }

            point = AnnotationPoint(
                point_id=self._next_id("ap"),
                sample_type=sample_type,
                label=label,
                confidence=conf,
                attributes=attrs,
                bbox=bbox,
                source="auto",
                timestamp=time.time(),
            )

            if conf >= 0.90:
                point.status = AnnotationStatus.VERIFIED
                self._stats["auto_accepts"] += 1
            elif conf >= 0.50:
                point.status = AnnotationStatus.REVIEW
                self._stats["reviews_queued"] += 1
            else:
                point.status = AnnotationStatus.REVIEW
                point.attributes["uncertainty"] = "high"
                point.attributes["active_learning"] = True
                self._stats["active_requests"] += 1

            self.store.save_point(point)
            points.append(point)

        return points

    def _detect_from_sample(self, sample: Any) -> List[Dict[str, Any]]:
        if isinstance(sample, dict) and "detections" in sample:
            return sample["detections"]
        if self._yolo_chain is None:
            try:
                from common.L4_0_engines.vision.yolo.vision.chain import YOLOVisionChain
                self._yolo_chain = YOLOVisionChain()
            except Exception as e:
                _l.debug("annot-3: %s", e)
        if self._yolo_chain is not None:
            import numpy as np
            if isinstance(sample, np.ndarray):
                dets = self._yolo_chain.detect(sample)
                return [d.to_dict() for d in dets]
        return []

    def human_correct(
        self,
        point_id: str,
        corrected_label: str,
        corrected_attributes: Optional[Dict[str, Any]] = None,
        reviewer: str = "human",
    ) -> Optional[AnnotationPoint]:
        point = self.store.load_point(point_id)
        if point is None:
            logger.warning("标注点 %s 不存在", point_id)
            return None

        correction = {
            "original_label": point.label,
            "original_confidence": point.confidence,
            "corrected_label": corrected_label,
            "corrector": reviewer,
            "timestamp": time.time(),
        }
        point.corrections.append(correction)
        point.label = corrected_label
        point.confidence = 1.0
        point.source = "human"
        point.status = AnnotationStatus.VERIFIED
        point.reviewed_by = reviewer
        if corrected_attributes:
            point.attributes.update(corrected_attributes)

        self.store.move_point(point_id, "verified")
        self.store.save_point(point)
        self._stats["human_corrections"] += 1

        self._inject_to_cognitive(point)
        self._update_kg_from_correction(point)

        return point

    def _inject_to_cognitive(self, point: AnnotationPoint):
        if self._hilbert_bridge is None:
            try:
                from common.L4_1_models.hilbert.consciousness_space import CognitiveHilbertBridge
                self._hilbert_bridge = CognitiveHilbertBridge(hilbert_dim=32)
            except Exception as e:
                _l.debug("annot-4: %s", e)
        if self._hilbert_bridge is not None:
            try:
                self._hilbert_bridge.inject_detection(
                    point.label,
                    point.confidence,
                    visual_color=point.attributes.get("detected_color"),
                )
            except Exception as e:
                _l.debug("annot-5: %s", e)

    def _update_kg_from_correction(self, point: AnnotationPoint):
        kg = self._ensure_kg()
        if kg is None:
            return
        try:
            kg.add_entity(point.label, point.attributes)
        except Exception as e:
            _l.debug("annot-6: %s", e)

    def get_review_queue(self, limit: int = 50) -> List[AnnotationPoint]:
        ids = self.store.list_points("review", limit=limit)
        points = []
        for pid in ids:
            p = self.store.load_point(pid)
            if p and p.status == AnnotationStatus.REVIEW:
                points.append(p)
        points.sort(key=lambda p: (
            0 if p.attributes.get("active_learning") else 1,
            -p.confidence,
        ))
        return points

    def accept_all_high_confidence(self, threshold: float = 0.85) -> int:
        ids = self.store.list_points("review", limit=500)
        count = 0
        for pid in ids:
            p = self.store.load_point(pid)
            if p and p.confidence >= threshold:
                p.status = AnnotationStatus.VERIFIED
                self.store.move_point(pid, "verified")
                self.store.save_point(p)
                count += 1
        return count

    def get_statistics(self) -> Dict[str, Any]:
        return {
            **self._stats,
            "storage": self.store.get_statistics(),
        }

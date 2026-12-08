# -*- coding: utf-8 -*-
"""
视觉→认知闭环感知模块

TriSourceAligner — 三源对齐器
  视觉检测→KG实体链接→Web查询+颜色直方图提取

功能:
  - extract_color_from_roi: 从检测框提取主色调
  - link_to_kg: 实体名→KG属性查询
  - query_web: 实体名→联网属性查询
  - align: 三源对齐融合
  - fused_embedding: 加权融合嵌入
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from typing import Dict, Optional, Any, List, Tuple

import numpy as np

from common.L4_0_engines.vision.cognitive.closed_loop import AlignedSource

logger = logging.getLogger("ClosedLoop")

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class TriSourceAligner(BaseModule):
    """
    三源对齐器 — 视觉检测→KG实体链接→Web查询

    实体链接策略:
      label("person") → KG.get_entity("person")
      → 返回已有属性 {color:[], category:"living_being", ...}

    Web查询策略:
      label → RealWebFetcher.fetch(f"{label} 属性 特征")
      → 提取 structured_attributes {color:["red","green"], taste:["sweet"]}

    特征提取 (颜色检测):
      从YOLO检测框区域提取主色调直方图
      - 转换为HSV → 聚类3个主色调 → 映射为颜色词
    """

    COLOR_NAMES = {
        "red": ((0, 10), (160, 180)),
        "orange": ((10, 25),),
        "yellow": ((25, 40),),
        "green": ((40, 80),),
        "cyan": ((80, 100),),
        "blue": ((100, 130),),
        "purple": ((130, 160),),
        "pink": ((160, 175),),
        "brown": ((10, 25),),
        "white": ((0, 180),),
        "black": ((0, 180),),
        "gray": ((0, 180),),
    }

    def __init__(self, feature_dim: int = 128):
        self.feature_dim = feature_dim
        self._kg: Any = None
        self._web_fetcher: Any = None
        self._color_cache: Dict[str, str] = {}

    def _ensure_kg(self):
        if self._kg is not None:
            return self._kg
        try:
            from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
            self._kg = KnowledgeGraph()
            if hasattr(self._kg, 'initialize'):
                self._kg.initialize()
        except Exception:
            self._kg = None
        return self._kg

    def _ensure_web(self):
        if self._web_fetcher is not None:
            return
        try:
            from common.L3_0_base.models_cognitive.web_fetcher.real import RealWebFetcher
            self._web_fetcher = RealWebFetcher(max_results=3, timeout=5.0)
        except Exception:
            self._web_fetcher = None

    def extract_color_from_roi(self, image: np.ndarray,
                               bbox: Tuple[float, ...]) -> str:
        if not HAS_CV2 or image.size == 0:
            return "unknown"

        x1, y1, x2, y2 = map(int, bbox[:4])
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return "unknown"

        roi = image[y1:y2, x1:x2]
        if roi.size == 0:
            return "unknown"

        roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        roi_hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)

        h_channel = roi_hsv[:,:,0].ravel()
        hist = np.bincount(
            np.clip((h_channel * 16 / 180).astype(int), 0, 15),
            minlength=16,
        )
        top_bins = np.argsort(hist)[-2:]

        for bin_idx in reversed(top_bins):
            hue_center = bin_idx * 11.25
            for name, ranges in self.COLOR_NAMES.items():
                for lo, hi in ranges:
                    if lo <= hue_center <= hi:
                        return name
        return "gray"

    def link_to_kg(self, entity_name: str) -> Dict[str, Any]:
        self._ensure_kg()
        if self._kg is None:
            return {"entity": entity_name, "found": False, "attributes": {}}

        try:
            node = self._kg.get_node(entity_name)
            if node:
                if isinstance(node, dict) and "attributes" not in node:
                    attrs = node
                else:
                    attrs = node.get("attributes", {}) if isinstance(node, dict) else {}
                return {
                    "entity": entity_name, "found": True,
                    "attributes": attrs,
                    "confidence": attrs.get("confidence", 0.5) if isinstance(attrs, dict) else 0.5,
                }
            return {"entity": entity_name, "found": False, "attributes": {}}
        except Exception:
            return {"entity": entity_name, "found": False, "attributes": {}}

    def query_web(self, entity_name: str) -> Dict[str, Any]:
        self._ensure_web()
        if self._web_fetcher is None:
            return {"entity": entity_name, "found": False, "summary": "", "attributes": {}}

        try:
            result = self._web_fetcher.fetch(f"{entity_name} 属性 颜色 特征 类别")
            attrs = self._parse_web_attributes(result, entity_name)
            return {
                "entity": entity_name, "found": True,
                "summary": result.get("summary", ""),
                "attributes": attrs,
                "source": result.get("source", "unknown"),
            }
        except Exception:
            return {"entity": entity_name, "found": False, "attributes": {}}

    def _parse_web_attributes(self, web_result: Dict, entity: str) -> Dict[str, Any]:
        attrs: Dict[str, List[Any]] = {}
        summary = web_result.get("summary", "")
        snippets = web_result.get("snippets", [])

        all_text = summary + " " + " ".join(snippets)

        for color_name in self.COLOR_NAMES:
            if color_name in all_text.lower():
                attrs.setdefault("color", []).append(color_name)

        return {k: list(set(v)) for k, v in attrs.items()}

    def align(
        self, detections: List[Dict[str, Any]],
        image: Optional[np.ndarray] = None,
        use_web: bool = True,
    ) -> List[AlignedSource]:
        sources = []

        for det in detections:
            label = det.get("label", "unknown")
            conf = det.get("confidence", 0.5)
            bbox = det.get("bbox", (0, 0, 1, 1))

            # 源1: 视觉检测
            detected_color = "unknown"
            if image is not None:
                detected_color = self.extract_color_from_roi(image, bbox)

            visual_attrs = {"detected_color": detected_color}
            visual_emb = np.zeros(self.feature_dim, dtype=np.float32)
            visual_emb[0] = conf
            if detected_color != "unknown":
                color_hash = abs(hash(detected_color)) % 1000 / 1000.0
                visual_emb[1] = color_hash

            visual_source = AlignedSource(
                source_type="visual", entity_name=label,
                attributes=visual_attrs, confidence=conf,
                embedding=visual_emb, raw_data=det,
            )
            sources.append(visual_source)

            # 源2: 知识图谱
            kg_result = self.link_to_kg(label)
            kg_emb = np.zeros(self.feature_dim, dtype=np.float32)
            kg_emb[2] = 0.5 if kg_result["found"] else 0.0

            kg_source = AlignedSource(
                source_type="kg", entity_name=label,
                attributes=kg_result.get("attributes", {}),
                confidence=kg_result.get("confidence", 0.5),
                embedding=kg_emb, raw_data=kg_result,
            )
            sources.append(kg_source)

            # 源3: 联网数据
            if use_web:
                web_result = self.query_web(label)
                web_emb = np.zeros(self.feature_dim, dtype=np.float32)
                web_emb[3] = 0.5 if web_result.get("found") else 0.0

                web_source = AlignedSource(
                    source_type="web", entity_name=label,
                    attributes=web_result.get("attributes", {}),
                    confidence=0.7 if web_result.get("found") else 0.3,
                    embedding=web_emb, raw_data=web_result,
                )
                sources.append(web_source)

        return sources

    def fused_embedding(
        self, sources: List[AlignedSource],
        weights: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        if weights is None:
            weights = {"visual": 0.5, "kg": 0.3, "web": 0.2}

        fused = np.zeros(self.feature_dim, dtype=np.float32)
        w_sum = 0.0

        for src in sources:
            w = weights.get(src.source_type, 0.2) * src.confidence
            fused += w * src.embedding
            w_sum += w

        if w_sum > 0:
            fused = fused / w_sum
        return fused


__all__ = ["TriSourceAligner"]

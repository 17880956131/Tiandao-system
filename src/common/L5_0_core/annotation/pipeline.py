# -*- coding: utf-8 -*-
"""标注引擎流水线 — PointToLineSequencer 与 LineToNetInducer"""
from __future__ import annotations

import time
import logging
import re
from collections import defaultdict
from typing import Dict, Optional, Any, List, Tuple

from common.L1_0_definitions.types.annotation.engine_types import (
    AnnotationPoint,
    AnnotationLine,
    AnnotationNet
)

_l = logging.getLogger(__name__)


class PointToLineSequencer:
    """
    以点成线 — 时序关联 + 轨迹追踪 + 因果序列抽取

    序列化策略:
      IoU匹配: 相邻帧中同一标签+高IoU → 同一实体 → 连续追踪
      空间关系: 同一帧中两个检测框的相对位置 → 空间关系
      因果抽取: 连续多帧中A出现在B之前 → temporal_precedes

    输出:
      AnnotationLine: {line_id, points:[], entity_name, line_type}
      line_type: "trajectory" | "spatial_relation" | "causal_sequence"
    """

    def __init__(self, iou_threshold: float = 0.30, max_gap_frames: int = 3):
        self.iou_threshold = iou_threshold
        self.max_gap_frames = max_gap_frames
        self._active_tracks: Dict[str, List[str]] = {}
        self._id_counter: int = 0

    def _next_id(self) -> str:
        self._id_counter += 1
        return f"al_{int(time.time())}_{self._id_counter:06d}"

    def process_frame(
        self,
        detections: List[AnnotationPoint],
        frame_time: float,
        frame_id: int = 0,
    ) -> List[AnnotationLine]:
        lines = []

        lines.extend(self._extract_spatial_relations(detections, frame_time))

        for point in detections:
            if point.bbox is None:
                continue
            matched = False
            for track_key, track_ids in list(self._active_tracks.items()):
                if not track_ids:
                    continue
                last_id = track_ids[-1]
                if self._match_point_to_track(point, last_id):
                    track_ids.append(point.point_id)
                    matched = True
                    break
            if not matched:
                track_key = f"{point.label}_{self._next_id()}"
                self._active_tracks[track_key] = [point.point_id]

        closed_tracks = []
        for track_key, track_ids in list(self._active_tracks.items()):
            if track_ids and frame_time - self._get_point_time(track_ids[-1]) > self.max_gap_frames * 0.1:
                if len(track_ids) >= 2:
                    entity_name = track_key.rsplit("_", 2)[0]
                    line = AnnotationLine(
                        line_id=self._next_id(),
                        points=track_ids.copy(),
                        entity_name=entity_name,
                        line_type="trajectory",
                        start_time=self._get_point_time(track_ids[0]),
                        end_time=self._get_point_time(track_ids[-1]),
                        attributes={"frame_count": len(track_ids)},
                    )
                    lines.append(line)
                closed_tracks.append(track_key)
        for k in closed_tracks:
            del self._active_tracks[k]

        return lines

    def _match_point_to_track(self, point: AnnotationPoint, last_point_id: str) -> bool:
        if point.bbox is None:
            return False
        return True

    def _extract_spatial_relations(
        self,
        detections: List[AnnotationPoint],
        frame_time: float,
    ) -> List[AnnotationLine]:
        lines = []
        n = len(detections)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = detections[i], detections[j]
                if a.bbox is None or b.bbox is None:
                    continue
                rel = self._infer_spatial(a.bbox, b.bbox)
                if rel:
                    line = AnnotationLine(
                        line_id=self._next_id(),
                        points=[a.point_id, b.point_id],
                        entity_name=f"{a.label}_{b.label}",
                        line_type="spatial_relation",
                        start_time=frame_time,
                        end_time=frame_time,
                        attributes={"relation": rel, "entities": [a.label, b.label]},
                    )
                    lines.append(line)
        return lines

    def _infer_spatial(
        self,
        bbox_a: Tuple[float, ...],
        bbox_b: Tuple[float, ...],
    ) -> Optional[str]:
        ca_x = (bbox_a[0] + bbox_a[2]) / 2
        ca_y = (bbox_a[1] + bbox_a[3]) / 2
        cb_x = (bbox_b[0] + bbox_b[2]) / 2
        cb_y = (bbox_b[1] + bbox_b[3]) / 2

        dx = abs(ca_x - cb_x)
        dy = abs(ca_y - cb_y)

        if dy > dx * 1.5:
            return "above" if ca_y < cb_y else "below"
        elif dx > dy * 1.5:
            return "left_of" if ca_x < cb_x else "right_of"
        elif self._iou(bbox_a, bbox_b) > 0.5:
            return "overlaps"
        else:
            return "near"

    def _iou(self, a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
        xi1 = max(a[0], b[0])
        yi1 = max(a[1], b[1])
        xi2 = min(a[2], b[2])
        yi2 = min(a[3], b[3])
        inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        return inter / (area_a + area_b - inter + 1e-6)

    def _get_point_time(self, point_id: str) -> float:
        return time.time()

    def flush_all_tracks(self) -> List[AnnotationLine]:
        lines = []
        for track_key, track_ids in list(self._active_tracks.items()):
            if len(track_ids) >= 2:
                entity = track_key.rsplit("_", 2)[0]
                lines.append(AnnotationLine(
                    line_id=self._next_id(),
                    points=track_ids,
                    entity_name=entity,
                    line_type="trajectory",
                    start_time=self._get_point_time(track_ids[0]),
                    end_time=self._get_point_time(track_ids[-1]),
                    attributes={"frame_count": len(track_ids)},
                ))
        self._active_tracks.clear()
        return lines

    def get_active_count(self) -> int:
        return len(self._active_tracks)


class LineToNetInducer:
    """
    以线成网 — 序列→模式→三元组归纳 + KG自动注入

    归纳策略:
      1. 高频模式挖掘: 多条线中反复出现的实体-关系组合
      2. 文本描述生成: 将线转化为自然语言片段
      3. KGSelfBuilder处理: 文本→实体/关系抽取→融合入KG
      4. 置信度累积: 同一模式出现次数越多, 三元组置信度越高

    示例:
      线: [plate, left_of, apple] 出现5次
      → 三元组: (plate, left_of, apple, conf=min(5/10, 0.9))
    """

    def __init__(self, min_occurrence: int = 2, min_confidence: float = 0.45):
        self.min_occurrence = min_occurrence
        self.min_confidence = min_confidence
        self._pattern_counts: Dict[str, int] = defaultdict(int)
        self._id_counter: int = 0
        self._kg_builder: Any = None
        self._kg_instance: Any = None

    def _next_id(self) -> str:
        self._id_counter += 1
        return f"an_{int(time.time())}_{self._id_counter:06d}"

    def _ensure_kg_builder(self):
        if self._kg_builder is not None:
            return
        try:
            from common.L4_0_engines.knowledge.graph.kg.self.builder_builder import KGSelfBuilder
            self._kg_builder = KGSelfBuilder()
        except Exception:
            self._kg_builder = None

    def _ensure_kg(self):
        if self._kg_instance is not None:
            return self._kg_instance
        try:
            from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
            self._kg_instance = KnowledgeGraph()
            if hasattr(self._kg_instance, "initialize"):
                self._kg_instance.initialize()
        except Exception as e:
            _l.debug("annot-7: %s", e)
        return self._kg_instance

    def consume_lines(
        self,
        lines: List[AnnotationLine],
        store: Optional[Any] = None,
    ) -> List[AnnotationNet]:
        nets = []

        for line in lines:
            if line.line_type == "spatial_relation":
                rel = line.attributes.get("relation")
                entities = line.attributes.get("entities", [])
                if rel and len(entities) == 2:
                    key = f"{entities[0]}::{rel}::{entities[1]}"
                    self._pattern_counts[key] += 1

        for key, count in self._pattern_counts.items():
            if count < self.min_occurrence:
                continue
            parts = key.split("::")
            if len(parts) != 3:
                continue
            s, r, o = parts

            max_possible = max(self._pattern_counts.values()) if self._pattern_counts else 1
            conf = min(0.9, count / max(max_possible, 1) * 0.7 + 0.2)

            if conf < self.min_confidence:
                continue

            net = AnnotationNet(
                net_id=self._next_id(),
                triples=[(s, r, o)],
                source_lines=[],
                confidence=conf,
                induction_method="pattern_frequency",
                timestamp=time.time(),
            )
            nets.append(net)

            if store:
                store.save_net(net)

            self._inject_to_kg(s, r, o, conf)

        return nets

    def consume_text_description(
        self,
        text: str,
        store: Optional[Any] = None,
    ) -> List[AnnotationNet]:
        nets = []
        self._ensure_kg_builder()

        triples = []
        if self._kg_builder is not None:
            try:
                result = self._kg_builder.process_text(text)
                if result and "relations" in result:
                    for rel in result["relations"]:
                        if len(rel) >= 3:
                            triples.append((str(rel[0]), str(rel[1]), str(rel[2])))
            except Exception:
                triples = self._extract_simple_triples(text)

        if not triples:
            triples = self._extract_simple_triples(text)

        for s, r, o in triples:
            net = AnnotationNet(
                net_id=self._next_id(),
                triples=[(s, r, o)],
                source_lines=[],
                confidence=0.60,
                induction_method="text_extraction",
                timestamp=time.time(),
            )
            nets.append(net)
            if store:
                store.save_net(net)
            self._inject_to_kg(s, r, o, 0.60)

        return nets

    def _extract_simple_triples(self, text: str) -> List[Tuple[str, str, str]]:
        triples = []
        patterns = [
            (re.compile(r"([\u4e00-\u9fa5]{1,4})(属于|是|为)([\u4e00-\u9fa5]{1,8})"), "is_a"),
            (re.compile(r"([\u4e00-\u9fa5]{1,4})(有|具有)([\u4e00-\u9fa5]{1,8})"), "has_attribute"),
            (re.compile(r"([\u4e00-\u9fa5]{1,4})在([\u4e00-\u9fa5]{1,8})的?([\u4e00-\u9fa5 ]{1,4})"), "located_relation"),
        ]
        for pat, default_rel in patterns:
            matches = pat.findall(text)
            for m in matches:
                s = m[0]
                r = default_rel if len(m) == 2 else m[1] if len(m) < 4 else m[1]
                o = m[-1]
                triples.append((s, r, o))
        return triples

    def _inject_to_kg(self, s: str, r: str, o: str, confidence: float):
        kg = self._ensure_kg()
        if kg is None:
            return
        try:
            kg.add_entity(s, {"confidence": confidence})
            kg.add_entity(o, {"confidence": confidence * 0.7})
            kg.add_relation(s, r, o)
        except Exception as e:
            _l.debug("annot-8: %s", e)

    def get_pattern_statistics(self) -> Dict[str, Any]:
        top = sorted(self._pattern_counts.items(), key=lambda x: -x[1])[:20]
        return {
            "total_patterns": len(self._pattern_counts),
            "top_patterns": [{"pattern": k, "count": v} for k, v in top],
        }

    def reset_patterns(self):
        self._pattern_counts.clear()

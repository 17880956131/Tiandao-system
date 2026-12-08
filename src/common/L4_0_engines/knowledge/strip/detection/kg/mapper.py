
from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SpatialEntity:
    entity_id: str = ""
    class_name: str = ""
    subclass: str = ""
    geometry_type: str = "oriented_bbox"
    cx: float = 0.0
    cy: float = 0.0
    w: float = 0.0
    h: float = 0.0
    angle_deg: float = 0.0
    aspect_ratio: float = 1.0
    is_elongated: bool = False
    is_impassable: bool = False
    confidence: float = 0.0
    strip_response: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.entity_id[:12],
            "class": self.class_name,
            "subclass": self.subclass,
            "center": [round(self.cx, 1), round(self.cy, 1)],
            "size": [round(self.w, 1), round(self.h, 1)],
            "angle": round(self.angle_deg, 1),
            "aspect": round(self.aspect_ratio, 2),
            "elongated": self.is_elongated,
            "impassable": self.is_impassable,
            "conf": round(self.confidence, 3),
        }


@dataclass
class SpatialRelation:
    relation_id: str = ""
    subject: str = ""
    predicate: str = ""
    object: str = ""
    distance: float = 0.0
    angle_between: float = 0.0
    confidence: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_kb_triple(self) -> Tuple[str, str, str]:
        return (self.subject, self.predicate, self.object)

    def to_dict(self) -> Dict:
        return {
            "triple": [self.subject[:12], self.predicate, self.object[:12]],
            "distance": round(self.distance, 1),
            "angle": round(self.angle_between, 1),
        }


@dataclass
class SpatialGridUpdate:
    grid_id: str = ""
    x: int = 0
    y: int = 0
    cell_state: str = "unknown"
    impassable: bool = False
    traversable: bool = True
    occupancy_confidence: float = 0.0
    source_entities: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "xy": [self.x, self.y],
            "state": self.cell_state,
            "impassable": self.impassable,
            "occupancy": round(self.occupancy_confidence, 3),
            "entities": len(self.source_entities),
        }


_ELONGATED_IMPASSABLE_CLASSES: Set[str] = {
    "bridge", "road", "harbor", "ship",
}

_ELONGATED_CLASS_SUBCLASSES: Dict[str, str] = {
    "bridge": "infrastructure",
    "road": "infrastructure",
    "harbor": "water_structure",
    "ship": "water_vehicle",
    "airplane": "air_vehicle",
    "helicopter": "air_vehicle",
    "vehicle": "ground_vehicle",
    "container_crane": "industrial",
    "swimming_pool": "recreational",
}

_SPATIAL_RELATIONS: List[str] = [
    "north_of", "south_of", "east_of", "west_of",
    "near", "far_from", "alongside", "crosses",
    "adjacent_to", "parallel_to", "perpendicular_to",
]


class StripDetectionKGMapper:

    def __init__(self, knowledge_graph: Any = None,
                   cognitive_matrix: Any = None,
                   grid_resolution: int = 32,
                   image_width: int = 800,
                   image_height: int = 800,
                   elongate_threshold: float = 2.5,
                   impassable_classes: Set[str] = None):
        self._kg = knowledge_graph
        self._cognitive_matrix = cognitive_matrix
        self.grid_resolution = grid_resolution
        self.image_width = image_width
        self.image_height = image_height
        self.elongate_threshold = elongate_threshold
        self._impassable_classes = impassable_classes or _ELONGATED_IMPASSABLE_CLASSES

        self._entity_count = 0
        self._relation_count = 0
        self._map_history: List[Dict[str, Any]] = []

    def map_boxes_to_entities(self, boxes: List[Dict[str, Any]],
                                strip_result: Any = None
                                ) -> List[SpatialEntity]:
        entities: List[SpatialEntity] = []

        for box in boxes:
            class_name = box.get("class_name", box.get("class", "unknown"))
            self._entity_count += 1

            eid = hashlib.md5(
                f"{self._entity_count}_{class_name}_{box.get('x', 0)}_{box.get('y', 0)}".encode(),
            ).hexdigest()[:12]

            w = box.get("w", box.get("width", 1))
            h = box.get("h", box.get("height", 1))
            ar = max(w, h) / max(min(w, h), 1)
            elongated = ar > self.elongate_threshold
            impassable = class_name in self._impassable_classes

            strip_resp = box.get("strip_response_h", 0)
            if strip_result and hasattr(strip_result, "boxes"):
                for det_box in strip_result.boxes:
                    if abs(getattr(det_box, "x", 0) - box.get("x", 0)) < 5 and \
                       abs(getattr(det_box, "y", 0) - box.get("y", 0)) < 5:
                        strip_resp = max(
                            getattr(det_box, "strip_response_h", 0),
                            getattr(det_box, "strip_response_v", 0),
                        )
                        break

            entity = SpatialEntity(
                entity_id=eid,
                class_name=class_name,
                subclass=_ELONGATED_CLASS_SUBCLASSES.get(class_name, "general"),
                geometry_type="oriented_bbox",
                cx=box.get("cx", box.get("x", 0) + w / 2),
                cy=box.get("cy", box.get("y", 0) + h / 2),
                w=w, h=h,
                angle_deg=box.get("angle", box.get("angle_deg", 0)),
                aspect_ratio=ar,
                is_elongated=elongated,
                is_impassable=impassable,
                confidence=box.get("conf", box.get("confidence", 0.5)),
                strip_response=strip_resp,
                metadata={
                    "strip_size_used": box.get("metadata", {}).get("strip_size_used", 0),
                },
            )
            entities.append(entity)

        if self._kg:
            for e in entities[:10]:
                try:
                    self._kg.add_entity(
                        f"detection:{e.entity_id}",
                        {
                            "type": "oriented_object",
                            "class": e.class_name,
                            "subclass": e.subclass,
                            "position": (e.cx, e.cy),
                            "size": (e.w, e.h),
                            "angle": e.angle_deg,
                            "aspect_ratio": e.aspect_ratio,
                            "elongated": e.is_elongated,
                            "impassable": e.is_impassable,
                        },
                    )
                except Exception as e:
                    logger.warning("map_boxes_to_entities 执行失败: %s", e)

        return entities

    def derive_spatial_relations(self, entities: List[SpatialEntity]
                                    ) -> List[SpatialRelation]:
        relations: List[SpatialRelation] = []

        for i, a in enumerate(entities):
            for j, b in enumerate(entities):
                if i >= j:
                    continue

                dx = b.cx - a.cx
                dy = b.cy - a.cy
                distance = np.sqrt(dx * dx + dy * dy)

                self._relation_count += 1
                rid = hashlib.md5(
                    f"{self._relation_count}_{a.entity_id}_{b.entity_id}".encode(),
                ).hexdigest()[:12]

                predicate = self._determine_spatial_predicate(dx, dy, distance)

                angle = np.arctan2(dy, dx) * 180.0 / np.pi
                conf = 0.5 + (1.0 - min(distance / 500.0, 0.5))

                rel = SpatialRelation(
                    relation_id=rid,
                    subject=a.entity_id,
                    predicate=predicate,
                    object=b.entity_id,
                    distance=distance,
                    angle_between=angle,
                    confidence=conf,
                    metadata={
                        "subject_class": a.class_name,
                        "object_class": b.class_name,
                    },
                )
                relations.append(rel)

        if self._kg and relations:
            for rel in relations[:20]:
                try:
                    subject_eid = f"detection:{rel.subject}"
                    object_eid = f"detection:{rel.object}"
                    self._kg.add_entity(subject_eid, {"type": "detection"})
                    self._kg.add_entity(object_eid, {"type": "detection"})
                except Exception as e:
                    logger.warning("derive_spatial_relations 执行失败: %s", e)

        return relations

    def _determine_spatial_predicate(self, dx: float, dy: float,
                                        distance: float) -> str:
        if distance < 30:
            return "adjacent_to"
        if distance < 80:
            return "near"

        angle = np.arctan2(dy, dx) * 180.0 / np.pi
        if -45 <= angle <= 45:
            return "east_of"
        if 45 < angle <= 135:
            return "south_of"
        if angle > 135 or angle < -135:
            return "west_of"
        return "north_of"

    def update_spatial_grid(self, entities: List[SpatialEntity]
                               ) -> List[SpatialGridUpdate]:
        updates: List[SpatialGridUpdate] = []

        grid_w = self.image_width / self.grid_resolution
        grid_h = self.image_height / self.grid_resolution

        for entity in entities:
            gx = int(entity.cx / grid_w)
            gy = int(entity.cy / grid_h)
            gx = max(0, min(gx, self.grid_resolution - 1))
            gy = max(0, min(gy, self.grid_resolution - 1))

            extended = self._compute_extended_grid_cells(
                entity, gx, gy, grid_w, grid_h,
            )

            for gx2, gy2, occupancy in extended:
                cell_state = "occupied"
                impassable = entity.is_impassable
                traversable = not impassable

                if entity.is_elongated and entity.class_name == "road":
                    cell_state = "road"
                    impassable = False
                    traversable = True
                elif entity.is_elongated and entity.class_name == "bridge":
                    cell_state = "bridge"
                elif entity.class_name == "harbor":
                    cell_state = "water"

                update = SpatialGridUpdate(
                    grid_id=f"grid_{gx2}_{gy2}",
                    x=gx2, y=gy2,
                    cell_state=cell_state,
                    impassable=impassable,
                    traversable=traversable,
                    occupancy_confidence=entity.confidence,
                    source_entities=[entity.entity_id],
                    metadata={
                        "class": entity.class_name,
                        "elongated": entity.is_elongated,
                    },
                )
                updates.append(update)

        return updates

    def _compute_extended_grid_cells(self, entity: SpatialEntity,
                                        cx: int, cy: int,
                                        gw: float, gh: float
                                        ) -> List[Tuple[int, int, float]]:
        cells: List[Tuple[int, int, float]] = [(cx, cy, 1.0)]

        if entity.is_elongated:
            w_cells = int(entity.w / gw) + 1
            h_cells = int(entity.h / gh) + 1

            if entity.w > entity.h:
                for dx in range(-w_cells // 2, w_cells // 2 + 1):
                    nx, ny = cx + dx, cy
                    if 0 <= nx < self.grid_resolution and 0 <= ny < self.grid_resolution:
                        cells.append((nx, ny, 0.5))
            else:
                for dy in range(-h_cells // 2, h_cells // 2 + 1):
                    nx, ny = cx, cy + dy
                    if 0 <= nx < self.grid_resolution and 0 <= ny < self.grid_resolution:
                        cells.append((nx, ny, 0.5))

        return cells

    def process_detection(self, strip_detection_result: Any = None,
                            yolo_result: Any = None,
                            image_shape: Optional[Tuple[int, int]] = None
                            ) -> Dict[str, Any]:
        if image_shape:
            self.image_width = image_shape[1] or image_shape[0] or self.image_width
            self.image_height = image_shape[0]

        boxes: List[Dict] = []

        if strip_detection_result:
            if hasattr(strip_detection_result, "boxes"):
                boxes.extend(b.to_dict() for b in strip_detection_result.boxes)
            elif isinstance(strip_detection_result, dict):
                boxes.extend(strip_detection_result.get("boxes", []))

        entities = self.map_boxes_to_entities(boxes, strip_detection_result)
        relations = self.derive_spatial_relations(entities)
        grid_updates = self.update_spatial_grid(entities)

        elongated_entities = [e for e in entities if e.is_elongated]
        impassable_entities = [e for e in entities if e.is_impassable]

        map_summary = {
            "total_entities": len(entities),
            "elongated_entities": len(elongated_entities),
            "impassable_entities": len(impassable_entities),
            "spatial_relations": len(relations),
            "grid_cells_updated": len(grid_updates),
            "elongated_classes": list(set(
                e.class_name for e in elongated_entities
            )),
            "top_relations": [
                r.to_dict() for r in sorted(
                    relations, key=lambda r: r.confidence, reverse=True,
                )[:5]
            ],
            "impassable_cells": sum(
                1 for u in grid_updates if u.impassable
            ),
            "road_cells": sum(
                1 for u in grid_updates if u.cell_state == "road"
            ),
        }

        self._map_history.append(map_summary)
        return map_summary

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_entities_mapped": self._entity_count,
            "total_relations_derived": self._relation_count,
            "grid_resolution": self.grid_resolution,
            "impassable_classes": list(self._impassable_classes),
            "elongate_threshold": self.elongate_threshold,
            "map_history_size": len(self._map_history),
            "last_map": self._map_history[-1] if self._map_history else {},
        }


__all__ = [
    "StripDetectionKGMapper",
    "SpatialEntity",
    "SpatialRelation",
    "SpatialGridUpdate",
]

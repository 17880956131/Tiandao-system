# -*- coding: utf-8 -*-
"""历史认知轴 — 时空索引

由 engines.modeling.models.cognitive.event_system_optimizer 在
_create_optimized_index() 中调用，替换 axis.spatio_temporal_index。

接口：
    idx = SpatialTemporalIndex()
    idx.add_event(event, event.get_coordinates())
    idx.add_relationship(relationship)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import math
from collections import defaultdict
from typing import Any, Dict, List, Tuple

logger = logging.getLogger("SpatialTemporalIndex")


def _coord_tuple(coord: Any) -> Tuple[float, float, float]:
    """从坐标对象提取 (x, y, z)。兼容有 xyz 属性或可迭代的对象。"""
    if coord is None:
        return (0.0, 0.0, 0.0)
    if hasattr(coord, "x") and hasattr(coord, "y"):
        return (float(coord.x), float(coord.y),
                float(getattr(coord, "z", 0.0)))
    try:
        vals = list(coord)
        vals = vals + [0.0] * (3 - len(vals))
        return (float(vals[0]), float(vals[1]), float(vals[2]))
    except TypeError as e:
        logger.warning("_coord_tuple 执行失败: %s", e)
        return (0.0, 0.0, 0.0)


def _region_of(x: float, y: float, grid_size: float) -> str:
    """将 (x, y) 映射到网格区域名。"""
    if grid_size <= 0:
        return "default"
    return f"{int(x // grid_size)}_{int(y // grid_size)}"


class SpatialTemporalIndex(BaseModule):
    """时空索引 — 按年份和空间网格分区索引事件与关系"""

    def __init__(self, grid_size: float = 50.0) -> None:
        self.grid_size = grid_size
        # year -> [event_id, ...]
        self.temporal: Dict[int, List[str]] = defaultdict(list)
        # region -> [event_id, ...]
        self.spatial: Dict[str, List[str]] = defaultdict(list)
        # event_id -> (x, y, z)
        self.coordinates: Dict[str, Tuple[float, float, float]] = {}
        # source_event_id -> [relationship, ...]
        self.relationships: Dict[str, List[Any]] = defaultdict(list)
        # 全部事件 ID 顺序（保留插入顺序，便于 batch 回放）
        self._event_order: List[str] = []

    def add_event(self, event: Any, coordinates: Any = None) -> None:
        """索引一个事件。coordinates 来自 event.get_coordinates()。"""
        event_id = getattr(event, "event_id", None) or repr(event)
        year = getattr(event, "year", None)

        if year is not None:
            self.temporal[int(year)].append(event_id)

        x, y, z = _coord_tuple(coordinates)
        region = _region_of(x, y, self.grid_size)
        self.spatial[region].append(event_id)
        self.coordinates[event_id] = (x, y, z)
        self._event_order.append(event_id)

    def add_relationship(self, relationship: Any) -> None:
        """索引一个关系。"""
        source = getattr(relationship, "source_event_id", None) or repr(relationship)
        self.relationships[source].append(relationship)

    def search_by_time(self, year: int) -> List[str]:
        """按年份搜索事件 ID。"""
        return list(self.temporal.get(int(year), []))

    def search_by_period(self, start_year: int, end_year: int) -> List[str]:
        """按时期搜索事件 ID。"""
        result: List[str] = []
        for y in range(int(start_year), int(end_year) + 1):
            result.extend(self.temporal.get(y, []))
        return result

    def search_by_region(self, region: str) -> List[str]:
        """按空间区域搜索事件 ID。"""
        return list(self.spatial.get(region, []))

    def search_by_spatiotemporal(
        self,
        start_year: int,
        end_year: int,
        x_min: float,
        y_min: float,
        z_min: float,
        radius: float,
    ) -> List[str]:
        """时空范围搜索：年份区间内且与给定点距离 ≤ radius 的事件 ID。

        注意：参数顺序与 event_system_optimizer 中
        axis.get_events_by_spatiotemporal_range(1000, 2000, 0.0, 0.0, 0.0, 1000.0)
        保持一致：start_year, end_year, x_min, y_min, z_min, radius。
        """
        candidates = self.search_by_period(start_year, end_year)
        result: List[str] = []
        r2 = float(radius) * float(radius)
        for eid in candidates:
            cx, cy, cz = self.coordinates.get(eid, (0.0, 0.0, 0.0))
            dx = cx - x_min
            dy = cy - y_min
            dz = cz - z_min
            if dx * dx + dy * dy + dz * dz <= r2:
                result.append(eid)
        return result

    def get_relationships(self, event_id: str) -> List[Any]:
        """获取指定事件作为源的所有关系。"""
        return list(self.relationships.get(event_id, []))

    def __len__(self) -> int:
        return len(self._event_order)

    def stats(self) -> Dict[str, int]:
        """返回索引统计信息。"""
        return {
            "events": len(self._event_order),
            "years": len(self.temporal),
            "regions": len(self.spatial),
            "relationship_sources": len(self.relationships),
        }


__all__ = ["SpatialTemporalIndex"]

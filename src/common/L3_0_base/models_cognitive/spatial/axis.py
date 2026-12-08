#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
空间轴系统（兼容桥接层）

DEPRECATED: 请使用 spatiotemporal_axis.py 中的新版 SpatialGrid
本文件保留以向后兼容，内部委托给新版实现。

新版优势：线程安全、注意力缓存、语义标签、维度对齐、情景记忆集成
"""

import numpy as np
from typing import Dict, Tuple, Optional, List, Any

from common.L3_0_base import BaseCognitiveAxis, BaseCognitiveAxisManager
from .spatiotemporal_axis import SpatialGridAxis as _NewSpatialGrid


class SpatialGridAxis(BaseCognitiveAxis):
    """空间网格系统（兼容层 — 委托给新版实现）

    .. deprecated::
        请使用 ``common.L3_0_base.models_cognitive.spatial.spatiotemporal_axis.SpatialGrid``
    """

    def __init__(self, cell_size: float = 1.0, grid_size: int = 100, name: str = "spatial"):
        super().__init__(name=name)
        self._grid = _NewSpatialGrid(
            cell_size=cell_size, grid_size=grid_size, embed_dim=64
        )
        self.cell_size = cell_size
        self.grid_size = grid_size

    def get_cell(self, x: float, y: float) -> Optional[np.ndarray]:
        return self._grid.get_cell(x, y)

    def set_cell_embedding(self, x: float, y: float, embedding: np.ndarray):
        self._grid.set_cell(x, y, embedding)

    def add_object(self, x: float, y: float, object_id: str):
        self._grid.set_cell(x, y, np.zeros(self._grid._embed_dim, dtype=np.float32),
                            object_id=object_id)

    def remove_object(self, x: float, y: float):
        key = self._grid._cell_key(x, y)
        with self._grid._lock:
            if key in self._grid._objects:
                del self._grid._objects[key]

    def get_objects_in_area(self, x: float, y: float, radius: float) -> List[Tuple[Tuple[float, float], str]]:
        cx, cy = self._grid._cell_key(x, y)
        cell_radius = max(1, int(radius / self.cell_size))
        result = []
        with self._grid._lock:
            for (ox, oy), oid in self._grid._objects.items():
                dist_cells = np.sqrt((ox - cx) ** 2 + (oy - cy) ** 2)
                if dist_cells <= cell_radius:
                    result.append(((ox * self.cell_size, oy * self.cell_size), oid))
        return result

    def spatial_attention(self, x: float, y: float, radius: int = 3) -> Optional[np.ndarray]:
        return self._grid.spatial_attention(x, y, radius=radius)

    def _analyze_patterns_core(self, x: float = 0.0, y: float = 0.0, radius: int = 5) -> Dict[str, Any]:
        entropy = self._grid.spatial_entropy(x, y, radius=radius)
        if entropy == 0.0:
            return {
                'pattern_detected': False,
                'pattern_type': 'none',
                'confidence': 0.0
            }
        pattern_type = 'uniform' if entropy < 0.3 else ('clustered' if entropy < 0.7 else 'diverse')
        confidence = min(1.0, entropy)
        return {
            'pattern_detected': True,
            'pattern_type': pattern_type,
            'confidence': confidence,
            'spatial_entropy': entropy,
        }

    def get_spatial_relations(self, x: float, y: float, radius: float = 5.0) -> Dict[str, Any]:
        objects = self.get_objects_in_area(x, y, radius)
        relations = {}
        for (obj_x, obj_y), obj_id in objects:
            distance = np.sqrt((obj_x - x) ** 2 + (obj_y - y) ** 2)
            angle = np.arctan2(obj_y - y, obj_x - x) * 180 / np.pi
            if angle >= -45 and angle < 45:
                direction = 'right'
            elif angle >= 45 and angle < 135:
                direction = 'up'
            elif angle >= 135 or angle < -135:
                direction = 'left'
            else:
                direction = 'down'
            relations[obj_id] = {
                'position': (obj_x, obj_y),
                'distance': distance,
                'direction': direction,
                'angle': angle
            }
        return {
            'object_count': len(objects),
            'relations': relations
        }

    def get_closest_objects(self, x: float, y: float, max_count: int = 5) -> List[Tuple[Tuple[float, float], str, float]]:
        objects = []
        with self._grid._lock:
            for (cx, cy), oid in self._grid._objects.items():
                ox, oy = cx * self.cell_size, cy * self.cell_size
                dist = np.sqrt((ox - x) ** 2 + (oy - y) ** 2)
                objects.append(((ox, oy), oid, dist))
        objects.sort(key=lambda item: item[2])
        return objects[:max_count]

    def get_status(self) -> Dict[str, Any]:
        stats = self._grid.get_stats()
        return {
            'cell_size': stats['cell_size'],
            'grid_size': self.grid_size,
            'cell_count': stats['total_cells'],
            'object_count': stats['objects'],
        }

    def reset(self) -> None:
        with self._grid._lock:
            self._grid._grid.clear()
            self._grid._objects.clear()
            self._grid._semantic_labels.clear()
            self._grid._access_counts.clear()
            self._grid._total_sets = 0
            self._grid._attention_cache_key = None
            self._grid._last_attention = None


class SpatialAxisManager(BaseCognitiveAxisManager):
    """空间轴管理器（兼容层）"""

    def _create_instance(self, name: str, **kwargs) -> SpatialGridAxis:
        cell_size = kwargs.get('cell_size', 1.0)
        grid_size = kwargs.get('grid_size', 100)
        return SpatialGridAxis(cell_size=cell_size, grid_size=grid_size, name=name)

    def _get_axis_type_name(self) -> str:
        return "spatial_grid"

    def create_spatial_grid(self, name: str, cell_size: float = 1.0, grid_size: int = 100) -> SpatialGridAxis:
        return self.create(name, cell_size=cell_size, grid_size=grid_size)

    def get_spatial_grid(self, name: str) -> Optional[SpatialGridAxis]:
        return self.get(name)

    def remove_spatial_grid(self, name: str) -> bool:
        return self.remove(name)

    def get_all_spatial_grids(self) -> Dict[str, SpatialGridAxis]:
        return self.get_all()


spatial_axis_manager = SpatialAxisManager()


def get_spatial_grid(name: str = "default", cell_size: float = 1.0, grid_size: int = 100) -> SpatialGridAxis:
    return spatial_axis_manager.get_or_create(name, cell_size=cell_size, grid_size=grid_size)


def create_spatial_grid(name: str, cell_size: float = 1.0, grid_size: int = 100) -> SpatialGridAxis:
    return spatial_axis_manager.create_spatial_grid(name, cell_size, grid_size)


if __name__ == "__main__":
    print("=== 测试空间轴系统（兼容层） ===")

    spatial_grid = get_spatial_grid("test", cell_size=1.0, grid_size=10)

    for i in range(5):
        for j in range(5):
            embedding = np.array([i, j, i + j, 0.0, 0.0, 0.0, 0.0, 0.0,
                                  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                                 dtype=np.float32)
            spatial_grid.set_cell_embedding(i * 1.5, j * 1.5, embedding)

    spatial_grid.add_object(1.0, 1.0, "apple")
    spatial_grid.add_object(3.0, 3.0, "book")
    spatial_grid.add_object(4.0, 4.0, "cup")
    print("\n添加物体: apple at (1,1), book at (3,3), cup at (4,4)")

    embedding = spatial_grid.get_cell(1.0, 1.0)
    print(f"\n单元格 (1,1) 的嵌入形状: {embedding.shape if embedding is not None else None}")

    attention = spatial_grid.spatial_attention(2.0, 2.0, radius=2)
    print(f"\n位置 (2,2) 的空间注意力形状: {attention.shape if attention is not None else None}")

    objects = spatial_grid.get_objects_in_area(2.0, 2.0, radius=2.0)
    print("\n位置 (2,2) 周围2.0范围内的物体:")
    for (x, y), obj_id in objects:
        print(f"  {obj_id} at ({x}, {y})")

    pattern = spatial_grid.analyze_patterns(x=2.0, y=2.0, radius=3)
    print(f"\n空间模式分析: pattern_type={pattern.get('pattern_type')}, confidence={pattern.get('confidence'):.2f}")

    status = spatial_grid.get_status()
    print(f"\n空间网格状态: {status}")

    spatial_grid.reset()
    print(f"\n重置后空间网格状态: {spatial_grid.get_status()}")

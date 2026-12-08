"""SpatialPerceptionBridge — 感知→构建认知地图

论文 §2: Construction of Cognitive Maps
- Metric Representation: 显式几何 / 参数化坐标
- Relational Representation: 结构化图 / 序列化图
- Hybrid Representation: 分层架构 / 特征融合

管道: RGB/深度/光流/检测 → 抽象实体 → 网格映射 → 关系发现 → 认知地图

天道对接:
  - FlowCognitiveBridge → 光流→网格编码→认知矩阵
  - VisualToCognitiveBridge → YOLO检测→脉冲编码→突触滤波→注入
  - SLAMEngine → ORB特征+光流追踪+位姿估计
  - PointCloudProcessor → 体素下采样+分割+配准
  - SceneKnowledgeGraph → 实体+空间关系
"""
from common.L3_0_base import BaseModule
from common.L3_0_base import BaseModule
import time
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field

from .cognitive_map import (
    SpatialCognitiveMap, SpatialMapState)
from common.L1_0_definitions.types.pipelines.spatial_perception_types import PerceptionResult


class SpatialPerceptionBridge(BaseModule):
    def __init__(self):
        self._cognitive_map: Optional[SpatialCognitiveMap] = None
        self._flow_bridge = None
        self._visual_bridge = None
        self._slam_engine = None
        self._point_cloud = None
        self._scene_graph = None
        self._spatial_grid = None

        self._last_perception: Optional[PerceptionResult] = None
        self._perception_history: List[PerceptionResult] = []
        self._history_max = 100

    def bind_map(self, cognitive_map: SpatialCognitiveMap):
        self._cognitive_map = cognitive_map

    def bind_subsystems(self, flow_bridge=None, visual_bridge=None,
                     slam_engine=None, point_cloud=None,
                     scene_graph=None, spatial_grid=None):
        if flow_bridge is not None:
            self._flow_bridge = flow_bridge
        if visual_bridge is not None:
            self._visual_bridge = visual_bridge
        if slam_engine is not None:
            self._slam_engine = slam_engine
        if point_cloud is not None:
            self._point_cloud = point_cloud
        if scene_graph is not None:
            self._scene_graph = scene_graph
        if spatial_grid is not None:
            self._spatial_grid = spatial_grid

    def perceive_visual(self, image: np.ndarray, modality: str = "rgb",
                        detections: Optional[List[Dict]] = None,
                        flow_field: Optional[np.ndarray] = None,
                        depth_map: Optional[np.ndarray] = None) -> PerceptionResult:
        observations = []

        if detections:
            for det in detections:
                obs = {
                    "object_id": det.get("id", f"det_{np.random.randint(0, 10000)}"),
                    "label": det.get("label", det.get("class", "object")),
                    "position": det.get("position", det.get("center", (0, 0, 0))),
                    "bbox": det.get("bbox", None),
                    "embedding": det.get("embedding",
                                        np.random.randn(64).astype(np.float32) * 0.01 + 
                                        np.eye(64)[np.random.randint(0, 64)]),
                    "confidence": det.get("confidence", 0.5),
                }
                observations.append(obs)

        if flow_field is not None and self._flow_bridge is not None:
            try:
                h, w = image.shape[:2] if image is not None else (480, 640)
                self._flow_bridge.inject_flow(flow_field, h, w)
            except Exception as e:
                track(module="SpatialPerception", method="inject_flow", e=e, heal_hint="flow_bridge")

        if not observations:
            observations.append({
                "object_id": f"fallback_frame_{self._last_perception.observation_count if self._last_perception else 0}",
                "label": "scene_frame",
                "position": (0, 0, 0),
                "embedding": np.mean(image.astype(np.float32), axis=(0, 1)).flatten()[:64]
                if image is not None and len(image.shape) >= 2
                else np.random.randn(64).astype(np.float32) * 0.01,
            })

        if self._cognitive_map is not None:
            map_state = self._cognitive_map.abstract_observation(observations)

            partial_views = [obs.get("embedding", np.zeros(64)) for obs in observations]
            self._cognitive_map.integrate_global(partial_views)
            self._cognitive_map.persist(map_state, region_name="visual")

        result = PerceptionResult(
            observation_count=len(observations),
            entities_created=len(observations),
            relations_discovered=len(observations),
            grid_cells_updated=len(observations),
            global_consistency=0.5,
            map_state=map_state if self._cognitive_map else None,
        )

        self._last_perception = result
        self._perception_history.append(result)
        if len(self._perception_history) > self._history_max:
            self._perception_history = self._perception_history[-self._history_max:]

        return result

    def perceive_slam(self, frame: np.ndarray) -> PerceptionResult:
        observations = []
        if self._slam_engine is not None:
            try:
                slam_result = self._slam_engine.process_frame(frame)
                if slam_result is not None:
                    if hasattr(slam_result, 'map_points') and slam_result.map_points:
                        for i, pt in enumerate(slam_result.map_points[:50]):
                            observations.append({
                                "object_id": f"slam_pt_{i}",
                                "label": "3d_landmark",
                                "position": tuple(pt) if hasattr(pt, '__iter__') else (0, 0, 0),
                                "embedding": np.array(pt[:64]).astype(np.float32) if hasattr(pt, '__iter__') else np.zeros(64),
                            })
            except Exception as e:
                track(module="SpatialPerception", method="slam_process_frame", e=e, heal_hint="slam_engine")

        if not observations:
            observations.append({
                "object_id": "slam_frame",
                "label": "camera_pose",
                "position": (0, 0, 0),
                "embedding": np.mean(frame.astype(np.float32)).reshape(1).repeat(64).astype(np.float32)
                if frame is not None else np.zeros(64),
            })

        if self._cognitive_map is not None:
            map_state = self._cognitive_map.abstract_observation(observations)
            views = [o["embedding"] for o in observations]
            self._cognitive_map.integrate_global(views)
            self._cognitive_map.persist(map_state, region_name="slam")

        return PerceptionResult(
            observation_count=len(observations),
            entities_created=len(observations),
        )

    def perceive_lidar(self, point_cloud_data: np.ndarray) -> PerceptionResult:
        observations = []
        pts = np.asarray(point_cloud_data)

        if pts.ndim == 2 and pts.shape[1] >= 3:
            stride = max(1, len(pts) // 200)
            for i in range(0, len(pts), stride):
                pt = pts[i]
                observations.append({
                    "object_id": f"lidar_pt_{i}",
                    "label": "spatial_point",
                    "position": tuple(pt[:3].astype(float)),
                    "embedding": pt[:64].astype(np.float32) if len(pt) >= 64
                    else np.pad(pt.astype(np.float32), (0, 64 - len(pt))),
                })

        if not observations:
            observations.append({
                "object_id": "lidar_frame",
                "label": "point_cloud",
                "position": (0, 0, 0),
                "embedding": np.zeros(64, dtype=np.float32),
            })

        if self._cognitive_map is not None:
            map_state = self._cognitive_map.abstract_observation(observations)
            views = [o["embedding"] for o in observations]
            self._cognitive_map.integrate_global(views)
            self._cognitive_map.persist(map_state, region_name="lidar")

        return PerceptionResult(
            observation_count=len(observations),
            entities_created=len(observations),
        )

    def perceive_multimodal(self, rgb: np.ndarray,
                            detections: Optional[List[Dict]] = None,
                            depth: Optional[np.ndarray] = None,
                            lidar: Optional[np.ndarray] = None,
                            flow: Optional[np.ndarray] = None) -> PerceptionResult:
        vis = self.perceive_visual(rgb, detections=detections, flow_field=flow)
        slam = self.perceive_slam(rgb)
        lid = self.perceive_lidar(lidar) if lidar is not None else None

        if self._cognitive_map is not None:
            all_views = []
            if vis.map_state:
                all_views.append(vis.map_state.global_embedding)
            if slam.map_state:
                all_views.append(slam.map_state.global_embedding)
            if lidar is not None:
                all_views.append(np.zeros(128))
            if all_views:
                self._cognitive_map.integrate_global(all_views)

        return PerceptionResult(
            observation_count=vis.observation_count + slam.observation_count +
            (lid.observation_count if lid else 0),
            entities_created=vis.entities_created + slam.entities_created +
            (lid.entities_created if lid else 0),
            global_consistency=vis.global_consistency,
        )

    @property
    def cognitive_map(self) -> Optional[SpatialCognitiveMap]:
        return self._cognitive_map

    @property
    def last_perception(self) -> Optional[PerceptionResult]:
        return self._last_perception

    def get_state_dict(self) -> Dict[str, Any]:
        cm = self._cognitive_map
        return {
            "perception_count": len(self._perception_history),
            "last_observations": self._last_perception.observation_count if self._last_perception else 0,
            "map_entities": cm.entity_count if cm else 0,
            "map_grid_cells": cm.grid_cell_count if cm else 0,
            "map_tick": cm.tick if cm else 0,
        }

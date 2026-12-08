"""SpatialGenerationBridge — 地图→场景合成/世界模拟

论文 §4: Realization of Cognitive Maps
- Static Scene Synthesis: 地图检索 + 地图→场景生成
- Dynamic World Simulation: 持久空间记忆 + 时序一致世界模拟

天道对接:
  - LocalDiffusionEngine (DDIM) / DiffusionModelBridge → 图像生成
  - WorldModel.predict() → 未来状态轨迹
  - MeshReconstructor (MarchingCubes/Poisson) → 3D重建
  - LightweightImageGenerator → 低维想象生成
"""
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.pipelines.spatial_generation_types import GenerationResult
import time
import numpy as np
from typing import Optional, Dict, Any, List, Tuple

from common.L3_0_base.base.health.tracker import track
from .cognitive_map import SpatialCognitiveMap


class SpatialGenerationBridge(BaseModule):
    def __init__(self):
        self._cognitive_map: Optional[SpatialCognitiveMap] = None
        self._diffusion_engine = None
        self._diffusion_bridge = None
        self._world_model = None
        self._mesh_reconstructor = None
        self._image_generator = None

        self._last_generation: Optional[GenerationResult] = None
        self._generation_history: List[GenerationResult] = []
        self._history_max = 50

    def bind_map(self, cognitive_map: SpatialCognitiveMap):
        self._cognitive_map = cognitive_map

    def bind_subsystems(self, diffusion_engine=None, diffusion_bridge=None,
                     world_model=None, mesh_reconstructor=None,
                     image_generator=None):
        if diffusion_engine is not None:
            self._diffusion_engine = diffusion_engine
        if diffusion_bridge is not None:
            self._diffusion_bridge = diffusion_bridge
        if world_model is not None:
            self._world_model = world_model
        if mesh_reconstructor is not None:
            self._mesh_reconstructor = mesh_reconstructor
        if image_generator is not None:
            self._image_generator = image_generator

    # ── Static Scene Synthesis ──
    def generate_scene_from_map(self, map_embedding: Optional[np.ndarray] = None,
                                layout_constraints: Optional[Dict] = None) -> GenerationResult:
        cm = self._cognitive_map
        if map_embedding is None and cm is not None:
            map_embedding = cm.to_embedding("full")

        emb = np.asarray(map_embedding, dtype=np.float32).flatten() if map_embedding is not None else np.zeros(128)

        generated = None
        if self._diffusion_bridge is not None:
            try:
                generated = self._diffusion_bridge.generate(emb)
            except Exception as e:
                track(module="SpatialGeneration", method="diffusion_generate", e=e, heal_hint="diffusion_bridge")
        elif self._image_generator is not None:
            try:
                generated = self._image_generator.generate(emb)
            except Exception as e:
                track(module="SpatialGeneration", method="image_generate", e=e, heal_hint="image_generator")
        else:
            generated = emb[:128]

        layout = {}
        if cm is not None:
            layout = {
                "entities": list(cm._relational.entities.keys())[:20],
                "grid_cells": len(set(cm._metric.grid_cells)),
                "relations": sum(len(v) for v in cm._relational.relations.values()),
            }

        return GenerationResult(
            scene_type="static_synthesis",
            generated_embedding=generated,
            spatial_layout=layout,
            consistency_score=0.5,
        )

    # ── Dynamic World Simulation ──
    def simulate_world(self, steps: int = 10,
                       initial_state: Optional[np.ndarray] = None) -> GenerationResult:
        cm = self._cognitive_map
        if initial_state is None and cm is not None:
            initial_state = cm.to_embedding("full")

        state = np.asarray(initial_state, dtype=np.float32).flatten()[:128] if initial_state is not None else np.zeros(128)

        trajectory = None
        if self._world_model is not None:
            try:
                if hasattr(self._world_model, 'predict_future'):
                    trajectory = self._world_model.predict_future(state, horizon=steps)
                elif hasattr(self._world_model, 'predict'):
                    pred = self._world_model.predict(state=state, horizon=steps)
                    if hasattr(pred, 'state_trajectory'):
                        trajectory = pred.state_trajectory
            except Exception as e:
                track(module="SpatialGeneration", method="world_simulate", e=e, heal_hint="world_model_predict")

        if trajectory is None:
            trajectory = np.zeros((steps, len(state)))
            s = state.copy()
            for i in range(steps):
                s = s * 0.95 + np.random.randn(len(s)) * 0.05
                trajectory[i] = s

        consistency = 0.5
        if cm is not None and len(trajectory) > 0:
            final_state = trajectory[-1][:128]
            current_state = cm.to_embedding("full")[:128]
            min_len = min(len(final_state), len(current_state))
            if min_len > 0:
                dot = np.dot(final_state[:min_len], current_state[:min_len])
                norm_a = np.linalg.norm(final_state[:min_len]) + 1e-9
                norm_b = np.linalg.norm(current_state[:min_len]) + 1e-9
                consistency = float(np.clip(dot / (norm_a * norm_b), 0, 1))

        result = GenerationResult(
            scene_type="dynamic_simulation",
            world_trajectory=trajectory,
            consistency_score=consistency,
        )

        self._last_generation = result
        self._generation_history.append(result)
        if len(self._generation_history) > self._history_max:
            self._generation_history = self._generation_history[-self._history_max:]

        return result

    # ── 3D Reconstruction ──
    def reconstruct_3d(self, point_cloud: Optional[np.ndarray] = None,
                       voxel_size: float = 0.1) -> GenerationResult:
        mesh_data = {}

        if point_cloud is not None and self._mesh_reconstructor is not None:
            try:
                pts = np.asarray(point_cloud, dtype=np.float32)
                if hasattr(self._mesh_reconstructor, 'reconstruct'):
                    from common.L4_1_models.cognitive.mesh_reconstructor import MarchingCubesReconstructor
                    if isinstance(self._mesh_reconstructor, MarchingCubesReconstructor):
                        vertices, faces = self._mesh_reconstructor.reconstruct(pts, voxel_size)
                        mesh_data = {
                            "vertices": vertices.shape if vertices is not None else 0,
                            "faces": faces.shape if faces is not None else 0,
                            "voxel_size": voxel_size,
                        }
            except Exception as e:
                track(module="SpatialGeneration", method="mesh_reconstruct", e=e, heal_hint="mesh_reconstructor")
                mesh_data = {"error": "reconstruction_failed"}

        return GenerationResult(
            scene_type="3d_reconstruction",
            mesh_data=mesh_data,
            consistency_score=0.5,
        )

    # ── Map-based Retrieval ──
    def retrieve_from_map(self, query_region: Tuple[float, float],
                          radius: float = 5.0) -> Dict[str, Any]:
        cm = self._cognitive_map
        if cm is None:
            return {"objects": [], "embedding": np.zeros(64)}

        x, y = query_region
        spatial = cm.query_spatial(x, y, radius=int(radius))
        relational_list = []
        for obj_id in spatial.get("objects", []):
            rel = cm.query_relational(obj_id)
            relational_list.append(rel)

        layout = {
            "center": query_region,
            "radius": radius,
            "objects": spatial.get("objects", []),
            "label": spatial.get("label", "unknown"),
            "embedding": spatial.get("spatial_embedding", np.zeros(64)),
            "relations": relational_list[:10],
        }

        return layout

    @property
    def last_generation(self) -> Optional[GenerationResult]:
        return self._last_generation

    def get_state_dict(self) -> Dict[str, Any]:
        return {
            "generation_count": len(self._generation_history),
            "last_type": self._last_generation.scene_type if self._last_generation else "none",
            "last_consistency": self._last_generation.consistency_score if self._last_generation else 0.5,
            "has_diffusion": self._diffusion_engine is not None or self._diffusion_bridge is not None,
            "has_world_model": self._world_model is not None,
        }

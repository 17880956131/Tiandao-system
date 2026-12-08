"""SpatialCognitiveMap — 空间认知地图核心类

论文: Spatial Intelligence from a Cognitive Map Perspective (Tian et al., 2026)
中国科学院自动化研究所 · 多模态人工智能系统全国重点实验室

认知地图三要素:
  Abstraction (抽象性): 原始感知 → 结构化实体/属性/关系/拓扑
  Globality   (全局性): 局部观测 → 跨视角一致的空间布局
  Persistency (持久性): 记忆维护更新，不从头重建

表示范式: Metric + Relational + Hybrid (混合分层)
推理范式: Map-as-Embedding / Map-as-Prompt / Map-as-API
生成范式: Static Scene Synthesis / Dynamic World Simulation

天道对接:
  - SpatialGrid (空间网格) → Metric层
  - SceneKnowledgeGraph / KnowledgeGraph → Relational层
  - SpatiotemporalCognitiveAxis → Hybrid层 (时间+空间+情景记忆)
  - WorldModel → Dynamic World Simulation
  - CausalDiscovery → Map-as-API因果推理
"""

from common.L3_0_base import BaseModule
from common.L3_0_base import BaseModule
import time
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
from collections import deque


@dataclass
class MetricLayer:
    grid_cells: List[Tuple[int, int]] = field(default_factory=list)
    embeddings: Dict[Tuple[int, int], np.ndarray] = field(default_factory=dict)
    labels: Dict[Tuple[int, int], str] = field(default_factory=dict)
    object_ids: Dict[Tuple[int, int], List[str]] = field(default_factory=dict)
    access_counts: Dict[Tuple[int, int], int] = field(default_factory=dict)
    cell_size: float = 1.0
    grid_dim: int = 32

    def get_spatial_embedding(self) -> np.ndarray:
        if not self.embeddings:
            return np.zeros(64, dtype=np.float32)
        embeds = list(self.embeddings.values())
        return np.mean(embeds, axis=0)

    def to_dict(self) -> Dict:
        return {
            "cell_count": len(self.grid_cells),
            "cell_size": self.cell_size,
            "active_region": list(self.embeddings.keys())[:5] if self.embeddings else [],
            "embedding_dim": next(iter(self.embeddings.values())).shape[0] if self.embeddings else 0,
        }


@dataclass
class RelationalLayer:
    entities: Dict[str, np.ndarray] = field(default_factory=dict)
    relations: Dict[str, List[Tuple[str, str, float]]] = field(default_factory=dict)
    relation_types: List[str] = field(default_factory=lambda: [
        "on", "under", "left_of", "right_of", "in_front_of", "behind", "inside", "near", "connected_to", "contains"
    ])
    graph_embedding: np.ndarray = field(default_factory=lambda: np.zeros(32, dtype=np.float32))

    def add_entity(self, name: str, embedding: np.ndarray) -> None:
        if name in self.entities:
            alpha = 0.8
            self.entities[name] = alpha * self.entities[name] + (1 - alpha) * embedding
        else:
            self.entities[name] = embedding

    def add_relation(self, head: str, relation: str, tail: str, confidence: float = 0.5) -> None:
        if head not in self.relations:
            self.relations[head] = []
        self.relations[head].append((tail, relation, confidence))

    def get_graph_embedding(self) -> np.ndarray:
        if not self.entities:
            return self.graph_embedding
        embeds = list(self.entities.values())
        self.graph_embedding = np.mean(embeds, axis=0)
        return self.graph_embedding

    def to_dict(self) -> Dict:
        return {
            "entity_count": len(self.entities),
            "relation_count": sum(len(v) for v in self.relations.values()),
            "top_entities": list(self.entities.keys())[:5],
        }


@dataclass
class SpatialMapState:
    metric: MetricLayer = field(default_factory=MetricLayer)
    relational: RelationalLayer = field(default_factory=RelationalLayer)
    global_embedding: np.ndarray = field(default_factory=lambda: np.zeros(128, dtype=np.float32))
    timestamp: float = field(default_factory=time.time)
    tick: int = 0
    coherence: float = 0.5
    entropy: float = 0.5
    purity: float = 0.5

    def get_full_state_vector(self) -> np.ndarray:
        met = self.metric.get_spatial_embedding()
        rel = self.relational.get_graph_embedding()
        return np.concatenate([met[:64], rel[:32], self.global_embedding[-32:]])


class SpatialCognitiveMap(BaseModule):
    def __init__(self, cell_size: float = 1.0, grid_dim: int = 32,
                 history_size: int = 50):
        self.cell_size = cell_size
        self.grid_dim = grid_dim

        self._metric = MetricLayer(cell_size=cell_size, grid_dim=grid_dim)
        self._relational = RelationalLayer()
        self._global_embedding = np.zeros(128, dtype=np.float32)

        self._history: deque[SpatialMapState] = deque(maxlen=history_size)
        self._tick: int = 0
        self._memorized_regions: Dict[str, np.ndarray] = {}
        self._persistent_objects: Dict[str, Dict[str, Any]] = {}

        self._spatial_grid = None
        self._scene_graph = None
        self._knowledge_graph = None

    def bind_subsystems(self, spatial_grid=None, scene_graph=None, knowledge_graph=None):
        if spatial_grid is not None:
            self._spatial_grid = spatial_grid
        if scene_graph is not None:
            self._scene_graph = scene_graph
        if knowledge_graph is not None:
            self._knowledge_graph = knowledge_graph

    # ── Abstraction (抽象性) ──
    def abstract_observation(self, observations: List[Dict[str, Any]]) -> SpatialMapState:
        for obs in observations:
            obj_id = obs.get("object_id", f"obj_{self._tick}")
            label = obs.get("label", "unknown")
            position = obs.get("position", (0.0, 0.0, 0.0))
            embedding = obs.get("embedding", np.zeros(64, dtype=np.float32))
            bbox = obs.get("bbox", None)

            gx = int(position[0] / self.cell_size)
            gy = int(position[1] / self.cell_size)
            cell = (gx, gy)

            self._metric.grid_cells.append(cell)
            self._metric.embeddings[cell] = self._metric.embeddings.get(
                cell, np.zeros(64)) * 0.7 + embedding * 0.3
            self._metric.labels[cell] = label
            if cell not in self._metric.object_ids:
                self._metric.object_ids[cell] = []
            self._metric.object_ids[cell].append(obj_id)
            self._metric.access_counts[cell] = self._metric.access_counts.get(cell, 0) + 1

            self._relational.add_entity(obj_id, embedding)
            self._relational.add_relation(obj_id, "has_label", label, 0.9)
            self._relational.add_relation(obj_id, "located_at", f"cell_{gx}_{gy}", 0.8)

            if bbox is not None and len(bbox) >= 4:
                cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
                for existing_id, existing_bbox in self._persistent_objects.items():
                    eb = existing_bbox.get("last_bbox")
                    if eb and len(eb) >= 4:
                        ex, ey = (eb[0] + eb[2]) / 2, (eb[1] + eb[3]) / 2
                        dist = np.sqrt((cx - ex) ** 2 + (cy - ey) ** 2)
                        if dist < 0.3:
                            self._relational.add_relation(obj_id, "near", existing_id, 1.0 - dist)
                self._persistent_objects[obj_id] = {
                    "label": label, "last_bbox": bbox,
                    "last_seen": self._tick, "embedding": embedding,
                }

            self._relational.get_graph_embedding()

        return self._snapshot()

    # ── Globality (全局性) ──
    def integrate_global(self, partial_views: List[np.ndarray]) -> np.ndarray:
        if not partial_views:
            return self._global_embedding

        stacked = np.stack(partial_views, axis=0)
        aligned = stacked - np.mean(stacked, axis=0)
        covariance = aligned.T @ aligned / (len(partial_views) - 1 + 1e-9)

        eigvals, eigvecs = np.linalg.eigh(covariance)
        dominant_dim = min(len(eigvals), 128)
        top_indices = np.argsort(eigvals)[-dominant_dim:]

        weighted = aligned @ eigvecs[:, top_indices]
        global_vec = np.mean(weighted, axis=0)

        self._global_embedding[:len(global_vec)] = (
            0.8 * self._global_embedding[:len(global_vec)] + 0.2 * global_vec)
        return self._global_embedding

    def align_views(self, view_a: np.ndarray, view_b: np.ndarray) -> float:
        a = np.asarray(view_a).flatten()
        b = np.asarray(view_b).flatten()
        min_len = min(len(a), len(b))
        if min_len == 0:
            return 0.0
        norm_a = np.linalg.norm(a[:min_len]) + 1e-9
        norm_b = np.linalg.norm(b[:min_len]) + 1e-9
        cosine = np.dot(a[:min_len], b[:min_len]) / (norm_a * norm_b)
        return float(cosine)

    # ── Persistency (持久性) ──
    def persist(self, state: SpatialMapState, region_name: str = "default") -> None:
        self._tick += 1
        state.tick = self._tick
        self._history.append(state)

        state_vec = state.get_full_state_vector()
        self._memorized_regions[region_name] = state_vec

    def recall(self, region_name: str = "default",
               tick_offset: int = 0) -> Optional[SpatialMapState]:
        if region_name in self._memorized_regions:
            return self._history[-1] if self._history else None
        if self._history:
            idx = max(0, len(self._history) - 1 - tick_offset)
            return self._history[idx]
        return None

    def get_memory_decay(self, region_name: str) -> float:
        if region_name not in self._persistent_objects:
            return 1.0
        last_seen = max(
            (obj.get("last_seen", 0) for obj in self._persistent_objects.values()),
            default=self._tick)
        decay = np.exp(-0.01 * (self._tick - last_seen))
        return float(decay)

    # ── 查询接口 ──
    def query_spatial(self, x: float, y: float,
                      radius: int = 1) -> Dict[str, Any]:
        gx = int(x / self.cell_size)
        gy = int(y / self.cell_size)
        objects_nearby = []
        embeddings_nearby = []

        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                cell = (gx + dx, gy + dy)
                dist = np.sqrt(dx ** 2 + dy ** 2)
                weight = np.exp(-dist ** 2 / (2.0 * max(1, radius ** 2)))
                if cell in self._metric.embeddings:
                    embeddings_nearby.append(self._metric.embeddings[cell] * weight)
                if cell in self._metric.object_ids:
                    objects_nearby.extend(self._metric.object_ids[cell])
                if cell in self._metric.labels:
                    label = self._metric.labels[cell]

        return {
            "objects": objects_nearby,
            "spatial_embedding": (np.sum(embeddings_nearby, axis=0)
                                   if embeddings_nearby else np.zeros(64)),
            "label": self._metric.labels.get((gx, gy), "unknown"),
        }

    def query_relational(self, entity_name: str) -> Dict[str, Any]:
        relations = self._relational.relations.get(entity_name, [])
        return {
            "entity": entity_name,
            "embedding": self._relational.entities.get(entity_name, np.zeros(64)),
            "relations": relations,
        }

    def to_embedding(self, mode: str = "full") -> np.ndarray:
        state = self._snapshot()
        if mode == "metric":
            return state.metric.get_spatial_embedding()
        elif mode == "relational":
            return state.relational.get_graph_embedding()
        elif mode == "global":
            return self._global_embedding
        else:
            return state.get_full_state_vector()

    def to_prompt(self, max_entities: int = 20) -> str:
        entities = list(self._relational.entities.keys())[:max_entities]
        lines = ["[空间认知地图状态]"]
        lines.append(f"区域数: {len(self._memorized_regions)}")
        lines.append(f"实体数: {len(entities)}")
        if entities:
            lines.append(f"实体: {', '.join(entities[:10])}")
        lines.append(f"全局一致性: 记忆衰减因子={self.get_memory_decay('default'):.3f}")
        return "\n".join(lines)

    def to_api_state(self) -> Dict[str, Any]:
        state = self._snapshot()
        return {
            "tick": self._tick,
            "metric": state.metric.to_dict(),
            "relational": state.relational.to_dict(),
            "coherence": state.coherence,
            "entropy": state.entropy,
            "purity": state.purity,
            "memory_regions": list(self._memorized_regions.keys()),
            "persistent_objects": len(self._persistent_objects),
            "history_size": len(self._history),
        }

    def _snapshot(self) -> SpatialMapState:
        state = SpatialMapState(
            metric=self._metric,
            relational=self._relational,
            global_embedding=self._global_embedding.copy(),
            tick=self._tick,
            coherence=0.5,
            entropy=0.5,
            purity=0.5,
        )
        return state

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def entity_count(self) -> int:
        return len(self._relational.entities)

    @property
    def grid_cell_count(self) -> int:
        return len(set(self._metric.grid_cells))

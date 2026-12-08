"""SpatialReasoningBridge — 地图推理 (Inference with Cognitive Maps)

论文 §3: Inference with Cognitive Maps — 三种推理范式:
  Map-as-Embedding:  紧凑潜在态 → 状态传播/特征匹配
  Map-as-Prompt:     文本/视觉/多模态提示 → LLM/VLM推理
  Map-as-API:        实时状态快照 + 持久空间记忆 → 闭环决策

天道对接:
  - CausalDiscoveryEngine + CausalInference → 因果链路查询
  - KnowledgeGraph + SceneKnowledgeGraph → 图查询+分析
  - WorldModel.predict() → 从地图状态预测未来
  - IIT (Integrated Information Theory) → Φ值推理
  - TripleLineVerification → 空间一致性验证
"""
from common.L3_0_base import BaseModule
from common.L3_0_base import BaseModule
import time
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
from common.L3_0_base.base.health.tracker import track

from .cognitive_map import SpatialCognitiveMap
from common.L1_0_definitions.types.pipelines.spatial_reasoning_types import ReasoningResult


class SpatialReasoningBridge(BaseModule):
    def __init__(self):
        self._cognitive_map: Optional[SpatialCognitiveMap] = None
        self._causal_engine = None
        self._causal_inference = None
        self._knowledge_graph = None
        self._world_model = None
        self._iit = None
        self._triple_verify = None

        self._last_reasoning: Optional[ReasoningResult] = None
        self._reasoning_history: List[ReasoningResult] = []
        self._history_max = 100

    def bind_map(self, cognitive_map: SpatialCognitiveMap):
        self._cognitive_map = cognitive_map

    def bind_subsystems(self, causal_engine=None, causal_inference=None,
                     knowledge_graph=None, world_model=None,
                     iit=None, triple_verify=None):
        if causal_engine is not None:
            self._causal_engine = causal_engine
        if causal_inference is not None:
            self._causal_inference = causal_inference
        if knowledge_graph is not None:
            self._knowledge_graph = knowledge_graph
        if world_model is not None:
            self._world_model = world_model
        if iit is not None:
            self._iit = iit
        if triple_verify is not None:
            self._triple_verify = triple_verify

    # ── Map-as-Embedding ──
    def reason_by_embedding(self, query_vector: np.ndarray,
                             top_k: int = 5) -> Dict[str, Any]:
        cm = self._cognitive_map
        if cm is None:
            return {"matches": []}

        q = np.asarray(query_vector, dtype=np.float32).flatten()[:64]
        matches = []

        for entity, emb in cm._relational.entities.items():
            e = emb.flatten()[:64]
            norm_q, norm_e = np.linalg.norm(q) + 1e-9, np.linalg.norm(e) + 1e-9
            sim = float(np.dot(q, e) / (norm_q * norm_e))
            matches.append((entity, sim))

        matches.sort(key=lambda x: -x[1])
        top = matches[:top_k]

        return {
            "matches": [{"entity": m[0], "similarity": m[1]} for m in top],
            "top_k": top_k,
            "embedding_dim": len(q),
        }

    def reason_by_state_propagation(self, initial_state: np.ndarray,
                                    steps: int = 5) -> np.ndarray:
        if self._world_model is not None:
            try:
                state_vec = initial_state.flatten()[:128].astype(np.float32)
                if hasattr(self._world_model, 'predict_future'):
                    return self._world_model.predict_future(state_vec, horizon=steps)
                if hasattr(self._world_model, 'predict'):
                    pred = self._world_model.predict(state=state_vec, horizon=steps)
                    if hasattr(pred, 'state_trajectory'):
                        return pred.state_trajectory
            except Exception as e:

                track(module='SpatialReasoning', method='state_propagation', e=e, heal_hint='auto_fix')


        trajectory = [initial_state.copy()]
        state = initial_state.copy()
        for _ in range(steps - 1):
            state = state * 0.95 + np.random.randn(*state.shape) * 0.05
            trajectory.append(state)
        return np.stack(trajectory)

    # ── Map-as-Prompt ──
    def reason_by_prompt(self, query: str = "",
                          include_causal: bool = True) -> ReasoningResult:
        cm = self._cognitive_map

        map_prompt = cm.to_prompt(max_entities=20) if cm else "[无地图数据]"

        causal_text = ""
        if include_causal:
            causal_text = self._build_causal_text()

        full_prompt = f"{map_prompt}\n{causal_text}\n查询: {query}" if query else f"{map_prompt}\n{causal_text}"

        causal_relations = []
        if self._causal_inference is not None:
            try:
                relations = self._causal_inference.get_relations()
                causal_relations = [
                    {"cause": r.cause, "effect": r.effect, "strength": r.strength}
                    for r in relations[:20] if hasattr(r, 'cause')
                ]
            except Exception as e:

                track(module='SpatialReasoning', method='get_causal_relations', e=e, heal_hint='auto_fix')


        return ReasoningResult(
            query=query,
            prompt_text=full_prompt,
            causal_relations=causal_relations,
        )

    def _build_causal_text(self) -> str:
        parts = ["[因果知识]"]
        if self._causal_inference is not None:
            try:
                rels = self._causal_inference.get_relations()
                for r in rels[:10]:
                    if hasattr(r, 'cause') and hasattr(r, 'effect'):
                        parts.append(f"  {r.cause} → {r.effect} (强度={getattr(r, 'strength', 0.5):.2f})")
            except Exception as e:

                track(module='SpatialReasoning', method='causal_inference', e=e, heal_hint='auto_fix')

        if self._causal_engine is not None:
            try:
                graph = self._causal_engine.discover_causal_relations()
                if hasattr(graph, 'edge_list'):
                    for edge in graph.edge_list[:10]:
                        parts.append(f"  {edge.source} → {edge.target}")
            except Exception as e:

                track(module='SpatialReasoning', method='causal_engine', e=e, heal_hint='auto_fix')

        return "\n".join(parts) if len(parts) > 1 else ""

    # ── Map-as-API ──
    def reason_by_api(self, query_location: Optional[Tuple[float, float]] = None,
                      query_entity: Optional[str] = None,
                      predict_next: bool = True) -> ReasoningResult:
        cm = self._cognitive_map
        api_state = cm.to_api_state() if cm else {}

        spatial_embed = None
        if cm and query_location:
            spatial = cm.query_spatial(*query_location)
            spatial_embed = spatial.get("spatial_embedding")

        causal_relations = []
        if self._causal_engine is not None:
            try:
                self._causal_engine.add_observation({
                    "map_tick": cm.tick if cm else 0,
                    "entity_count": cm.entity_count if cm else 0,
                })
                graph = self._causal_engine.discover_causal_relations()
                if hasattr(graph, 'edge_list'):
                    for e in graph.edge_list[:10]:
                        causal_relations.append({
                            "source": e.source, "target": e.target,
                            "strength": getattr(e, 'strength', 0.5),
                        })
            except Exception as e:

                track(module='SpatialReasoning', method='causal_discover', e=e, heal_hint='auto_fix')


        predicted = None
        if predict_next and cm:
            state_vec = cm.to_embedding("full")
            predicted = self.reason_by_state_propagation(state_vec, steps=3)

        phi_value = 0.0
        if self._iit is not None and cm:
            try:
                state_vec = cm.to_embedding("full")
                phi = self._iit.compute_phi(explicit_state=state_vec.reshape(-1, 1))
                phi_value = phi.get("phi_max", 0.0) if isinstance(phi, dict) else 0.0
            except Exception as e:

                track(module='SpatialReasoning', method='compute_phi', e=e, heal_hint='auto_fix')


        consistency = 0.5
        if self._triple_verify is not None:
            try:
                from common.L1_0_definitions.types.verification_types import (
                    VerificationLineType, create_verification_result,
                    VerificationScenario,
                )
                vec = cm.to_embedding("full")[:128] if cm else np.zeros(128)
                result = create_verification_result(
                    VerificationLineType.COGNITIVE_FREQUENCY, vec, confidence=0.5)
                check = self._triple_verify.verify(
                    result, scenario=VerificationScenario.DEFAULT)
                consistency = 0.8 if (
                    hasattr(check, 'is_consistent') and check.is_consistent
                ) else 0.3
            except Exception as e:

                track(module='SpatialReasoning', method='triple_verify', e=e, heal_hint='auto_fix')


        result = ReasoningResult(
            query=f"location={query_location}, entity={query_entity}",
            embedding_result=spatial_embed,
            api_state=api_state,
            causal_relations=causal_relations,
            predicted_next=predicted,
            spatial_consistency=consistency,
            phi_value=phi_value,
        )

        self._last_reasoning = result
        self._reasoning_history.append(result)
        if len(self._reasoning_history) > self._history_max:
            self._reasoning_history = self._reasoning_history[-self._history_max:]

        return result

    # ── 完整推理周期 ──
    def reason_full(self, query_location: Optional[Tuple[float, float]] = None,
                    query_entity: Optional[str] = None,
                    query_text: str = "") -> ReasoningResult:
        api_result = self.reason_by_api(
            query_location=query_location,
            query_entity=query_entity,
            predict_next=True,
        )

        prompt_result = self.reason_by_prompt(
            query=query_text or f"分析位置 {query_location} 的空间关系",
            include_causal=True,
        )

        if self._cognitive_map:
            state_vec = self._cognitive_map.to_embedding("full")
            embedding_result = self.reason_by_embedding(state_vec, top_k=5)
        else:
            embedding_result = {"matches": []}

        return ReasoningResult(
            query=query_text or f"loc={query_location}, entity={query_entity}",
            embedding_result=api_result.embedding_result,
            prompt_text=prompt_result.prompt_text,
            api_state=api_result.api_state,
            causal_relations=api_result.causal_relations,
            predicted_next=api_result.predicted_next,
            spatial_consistency=api_result.spatial_consistency,
            phi_value=api_result.phi_value,
        )

    @property
    def last_reasoning(self) -> Optional[ReasoningResult]:
        return self._last_reasoning

    def get_state_dict(self) -> Dict[str, Any]:
        return {
            "reasoning_count": len(self._reasoning_history),
            "last_consistency": self._last_reasoning.spatial_consistency if self._last_reasoning else 0.5,
            "last_phi": self._last_reasoning.phi_value if self._last_reasoning else 0.0,
            "has_causal_engine": self._causal_engine is not None,
            "has_world_model": self._world_model is not None,
        }

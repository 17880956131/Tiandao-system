# -*- coding: utf-8 -*-
"""CodeGraph 模式集成 — 混合薄壳（可配置接线数据化 + 自定义算法逻辑保留）

按双轨方案，本文件的接线拆成两部分：

  【可配置化 → 已提取到配置】
    工具注册(analyze_code/build_graph/...) + 意图路由
    → configs/model/wiring/wiring_integrations.yaml 的 tool_integrations.codegraph
    → 由 common.L2_0_tools.connectors.ToolIntegrationLoader 驱动

  【不可配置化 → 保留在本文件】
    upgrade_triple_kg: KG线评估升级（monkey-patch TripleEvaluator）
    upgrade_nl_router: 意图路由升级（含图搜索增强逻辑）
    upgrade_semantic_bridge: 语义桥接升级（概念图嵌入 + 图传播）
    upgrade_mcts_action_space: MCTS动作空间升级（图结构动作采样）

详见 docs/design/WIRING_AB_DUAL_TRACK_OPTIMIZATION.md
"""
from __future__ import annotations

import sys, os, numpy as np
from typing import Any, Dict, List, Optional, Tuple

from common.L2_0_tools.connectors import get_tool_integration_loader
from common.L3_0_base.models_cognitive.thinking.engine import DeepThinkingEngine
from common.L4_1_models.cognitive.engine.graph import GraphEngine
from common.L4_1_models.cognitive.retrieval.semantic_bridge import SemanticBridge
from common.L4_1_models.cognitive.triple.evaluator import TripleLinePaintingEvaluator
from common.L4_1_models.cognitive.engine.graph import GraphEngine, get_default_graph
from common.L4_1_models.cognitive.codegraph.context import (
    GraphSearcher, GraphContextBuilder,
    build_world_knowledge_graph, get_world_kg
)
import logging
_logger = logging.getLogger(__name__)

_NAME = "codegraph"


def register_codegraph_tools():
    """兼容旧接口 — 工具注册委托配置驱动加载器"""
    return get_tool_integration_loader().activate(_NAME)


def get_codegraph_engine():
    """兼容旧接口 — 返回图引擎实例"""
    return get_default_graph()


# ═══════════════════════════════════════════════════════
# 保留的自定义算法逻辑（不可配置化部分）
# ═══════════════════════════════════════════════════════

def upgrade_triple_kg():
    """KG线评估升级 — 自定义算法逻辑（monkey-patch + 图查询算法）"""
    kg = get_world_kg()
    searcher = GraphSearcher(kg)
    orig_evaluate_kg = TripleLinePaintingEvaluator._evaluate_kg_line

    def graph_evaluate_kg(self, canvas):
        objects_by_color = {}
        try:
            h, w = canvas.shape[:2]
            samples = min(64, h * w // 10)
            indices = np.random.choice(h * w, samples, replace=False)
            pixels = canvas.reshape(-1, 3)[indices]
            color_names = {"red": [0.8, 0.2, 0.2], "yellow": [0.8, 0.8, 0.2],
                           "orange": [0.9, 0.5, 0.1], "green": [0.2, 0.8, 0.2],
                           "blue": [0.2, 0.3, 0.8], "white": [0.9, 0.9, 0.9],
                           "gray": [0.5, 0.5, 0.5], "black": [0.1, 0.1, 0.1]}
            for cname, cref in color_names.items():
                sim = np.mean(np.sqrt(((pixels - np.array(cref))**2).sum(axis=1)) < 0.5)
                if sim > 0.05:
                    objects_by_color[cname] = sim * 100
        except Exception as e:
            _logger.warning("graph_evaluate_kg 执行失败: %s", e)
            objects_by_color = {"red": 30, "yellow": 20}

        detected_objects = []
        for color, score in sorted(objects_by_color.items(), key=lambda x: -x[1])[:5]:
            color_nid = f"color_{color}"
            if kg.has_node(color_nid):
                for edge in kg._adj_in.get(color_nid, []):
                    if edge.kind == "has_color" and edge.source in kg.nodes:
                        obj = kg.nodes[edge.source]
                        if obj.kind == "object":
                            bfs = kg.bfs(edge.source, max_depth=1, max_nodes=5)
                            parts_found = sum(1 for nid, _, _ in bfs
                                            if nid in kg.nodes and kg.nodes[nid].kind == "part")
                            detected_objects.append({
                                "name": obj.name,
                                "color": color,
                                "confidence": min(0.95, score / 100),
                                "parts_found": parts_found,
                                "parts_expected": len(obj.attributes.get("parts", [])) or 1,
                            })

        if not detected_objects:
            target_words = [w for w in str(getattr(self, 'target_description', '')).split()]
            search = searcher.search(" ".join(target_words), max_results=3)
            if search:
                return 0.50 if search[0].confidence == "high" else 0.30, [{
                    "state": "no_objects_detected",
                    "search_hints": [(r.name, r.confidence) for r in search[:3]]
                }]
            return 0.70, [{"state": "no_objects_no_hints"}]

        expected = max(len(detected_objects), 3)
        object_score = min(1.0, sum(o["confidence"] for o in detected_objects) / expected)
        part_score = np.mean([min(1.0, o["parts_found"] / max(o["parts_expected"], 1))
                             for o in detected_objects]) if detected_objects else 0
        kg_gap = 1.0 - (object_score * 0.7 + part_score * 0.3)

        return kg_gap, [{
            "state": "graph_based",
            "detected": [{"name": o["name"], "color": o["color"],
                          "confidence": round(o["confidence"], 2)}
                         for o in detected_objects],
            "object_score": round(object_score, 2),
            "part_score": round(part_score, 2),
        }]

    TripleLinePaintingEvaluator._evaluate_kg_line = graph_evaluate_kg
    return TripleLinePaintingEvaluator


def upgrade_nl_router():
    """意图路由升级 — 自定义算法逻辑（图感知意图路由 + 低置信度增强）"""
    router = IntentRouterContext(get_world_kg())
    searcher = GraphSearcher(get_world_kg())

    def route_with_graph(text: str) -> Tuple[str, float, Dict[str, Any]]:
        intent, confidence, context = router.route(text)
        if confidence < 0.70:
            search_results = searcher.search(text, max_results=5)
            context["low_confidence_search"] = [
                (r.name, r.kind, r.confidence) for r in search_results[:5]
            ]
        return intent, confidence, context

    return route_with_graph, router, searcher


def upgrade_semantic_bridge():
    """语义桥接升级 — 自定义算法逻辑（概念图嵌入 + 图传播 + 语义调制）"""
    kg = get_world_kg()
    concept_nodes = [(nid, node) for nid, node in kg.nodes.items()
                     if node.kind in ("concept", "object", "action")]
    vocab_size = len(concept_nodes)
    if vocab_size == 0:
        return SemanticBridge

    dim = 128
    concept_embeddings = np.random.randn(vocab_size, dim).astype(np.float32) * 0.1
    concept_index = {nid: i for i, (nid, _) in enumerate(concept_nodes)}

    relation_matrix = np.eye(vocab_size, dtype=np.float32)
    for (s, t, _), edge in kg.edges.items():
        if s in concept_index and t in concept_index:
            i, j = concept_index[s], concept_index[t]
            relation_matrix[i, j] = edge.weight
            relation_matrix[j, i] = edge.weight * 0.5

    propagated = relation_matrix @ concept_embeddings
    propagated = propagated / (np.linalg.norm(propagated, axis=1, keepdims=True) + 1e-8)

    orig_encode = SemanticBridge.encode_state_to_semantic

    def graph_encode_state_to_semantic(self, state):
        result = orig_encode(self, state)
        if hasattr(result, 'semantic_vector'):
            vec = result.semantic_vector
            similarities = np.dot(propagated, vec[:dim] / (np.linalg.norm(vec[:dim]) + 1e-8))
            top_k = min(5, len(concept_nodes))
            top_indices = np.argsort(similarities)[-top_k:][::-1]
            concept_boost = np.zeros(dim, dtype=np.float32)
            for rank, idx in enumerate(top_indices):
                weight = 1.0 / (rank + 1) * similarities[idx]
                concept_boost += propagated[idx] * float(weight)
            result.semantic_vector = 0.7 * vec + 0.3 * concept_boost
            result.semantic_vector = result.semantic_vector / (np.linalg.norm(result.semantic_vector) + 1e-8)
            result.top_concepts = [(concept_nodes[idx][1].name, float(similarities[idx]))
                                   for idx in top_indices]
        return result

    SemanticBridge.encode_state_to_semantic = graph_encode_state_to_semantic
    return SemanticBridge


def upgrade_mcts_action_space():
    """MCTS动作空间升级 — 自定义算法逻辑（图结构动作采样 + 概念映射）"""
    kg = get_world_kg()
    action_nodes = [(nid, node) for nid, node in kg.nodes.items()
                    if node.kind in ("object", "action")]
    num_actions = len(action_nodes)
    if num_actions == 0:
        return DeepThinkingEngine

    action_embeddings = np.array([
        np.random.randn(64).astype(np.float32) * 0.1
        for _ in range(num_actions)
    ])

    orig_expand = DeepThinkingEngine._expand_node

    def graph_expand_node(self, node, priors=None):
        children = orig_expand(self, node, priors)
        if hasattr(self, 'concept_action_map') and self.concept_action_map:
            for child in children:
                action_vec = getattr(child, 'action', node.state[:64])
                similarities = np.dot(action_embeddings, action_vec[:64])
                best = int(np.argmax(similarities))
                child.concept = action_nodes[best][1].name
                child.concept_kind = action_nodes[best][1].kind
        return children

    DeepThinkingEngine._expand_node = graph_expand_node
    return DeepThinkingEngine


# ═══════════════════════════════════════════════════════
# 一键集成
# ═══════════════════════════════════════════════════════
def apply_all_codegraph_integrations():
    """一键集成 — 配置驱动工具/意图 + 保留的自定义集成逻辑"""
    results = {}

    activation = register_codegraph_tools()
    results["codegraph_tools"] = activation.get("ok", False)
    results["codegraph_intent"] = activation.get("intent", False)

    try:
        upgrade_triple_kg()
        results["triple_kg_graph"] = True
    except Exception as e:
        results["triple_kg_graph"] = str(e)[:60]

    try:
        upgrade_nl_router()
        results["nl_router"] = True
    except Exception as e:
        results["nl_router"] = str(e)[:60]

    try:
        upgrade_semantic_bridge()
        results["semantic_bridge"] = True
    except Exception as e:
        results["semantic_bridge"] = str(e)[:60]

    try:
        upgrade_mcts_action_space()
        results["mcts_action_space"] = True
    except Exception as e:
        results["mcts_action_space"] = str(e)[:60]

    return results


if __name__ == "__main__":
    print("CodeGraph 模式集成（配置驱动 + 自定义集成逻辑）")
    print("=" * 60)
    res = apply_all_codegraph_integrations()
    for k, v in res.items():
        print(f"  {k:<25s} {'OK' if v is True else 'FAIL: ' + str(v)[:40]}")

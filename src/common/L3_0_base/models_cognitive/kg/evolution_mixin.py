# -*- coding: utf-8 -*-
"""KnowledgeGraph 自演化 Mixin

职责：知识验证、文本演化、低置信度修剪、演化统计与参数设置。
依赖：KnowledgeGraph 主类的 nodes/edges/_source_counts 状态、add_node/add_edge/get_edges 等方法。
创建日期：2026-11-09
"""
from typing import Dict, Any


class KnowledgeGraphEvolutionMixin:
    """KG 自演化能力 Mixin：验证/演化/修剪/统计。"""

    def validate_knowledge(self, concept: str = None, relation: Dict = None) -> float:
        """验证知识的置信度"""
        self._validation_count += 1
        if concept:
            related_edges = len(self.get_edges(concept))
            exists = concept in self.nodes
            base_conf = 0.5 if exists else 0.2
            bonus = min(0.4, related_edges * 0.05)
            return min(0.95, base_conf + bonus)
        if relation:
            source = relation.get("source", "")
            target = relation.get("target", "")
            rel_type = relation.get("relation", "")
            source_exists = source in self.nodes
            target_exists = target in self.nodes
            edge_key = (source, target, rel_type)
            edge_exists = edge_key in self.edges
            base_conf = 0.3
            if source_exists:
                base_conf += 0.15
            if target_exists:
                base_conf += 0.15
            if edge_exists:
                existing_conf = self.get_edge_confidence(source, rel_type, target)
                base_conf = max(base_conf, existing_conf)
            return min(0.95, base_conf)
        return 0.0

    def evolve_from_text(self, text: str) -> Dict[str, Any]:
        """从文本触发一次知识演化"""
        if not self._evolution_enabled or not text:
            return {"status": "skipped", "reason": "evolution_disabled"}
        self._evolution_step += 1
        result = {
            "step": self._evolution_step, "nodes_added": 0, "edges_added": 0,
            "nodes_validated": 0, "candidates_found": 0, "status": "success",
        }
        try:
            concepts = self.extract_concepts_from_text(text, self._max_nodes_per_step)
            result["candidates_found"] = len(concepts)
            for cand in concepts:
                concept_name = cand["concept"]
                conf = self.validate_knowledge(concept=concept_name)
                final_conf = max(conf, cand.get("confidence", 0.3))
                if concept_name not in self.nodes:
                    self.add_node(concept_name, {
                        "label": concept_name, "type": "extracted_concept",
                        "confidence": round(final_conf, 4),
                        "extracted_at": self._evolution_step, "source": "text_evolution",
                    })
                    result["nodes_added"] += 1
                else:
                    existing_conf = self.nodes[concept_name].get("confidence", 0.5)
                    new_conf = min(0.95, max(existing_conf, final_conf * 0.9 + existing_conf * 0.1))
                    self.nodes[concept_name]["confidence"] = round(new_conf, 4)
                    result["nodes_validated"] += 1
            relations = self.extract_relations_from_text(text, self._max_edges_per_step)
            for rel in relations:
                source = rel["source"]
                target = rel["target"]
                rel_type = rel["relation"]
                if source not in self.nodes:
                    self.add_node(source, {"label": source, "type": "auto_created", "confidence": 0.3})
                if target not in self.nodes:
                    self.add_node(target, {"label": target, "type": "auto_created", "confidence": 0.3})
                conf = self.validate_knowledge(relation=rel)
                self._count_source(source, rel_type, target)
                final_conf = max(conf, self.get_edge_confidence(source, rel_type, target))
                tier = self._source_tier(self._source_counts.get((source, rel_type, target), 1))
                self.add_edge(source, target, rel_type, {
                    "confidence": round(final_conf, 4), "tier": tier,
                    "source_count": self._source_counts.get((source, rel_type, target), 1),
                    "extracted_at": self._evolution_step,
                    "source_method": rel.get("source_method", "pattern"),
                })
                result["edges_added"] += 1
        except Exception as e:
            self.logger.error("知识演化失败: %s", e)
            result["status"] = f"error: {e}"
        return result

    def prune_low_confidence(self, threshold: float = None) -> Dict[str, Any]:
        """修剪低置信度知识"""
        if threshold is None:
            threshold = self._pruning_threshold
        result = {"nodes_removed": 0, "edges_removed": 0, "threshold": threshold, "status": "success"}
        try:
            edges_to_remove = []
            for (source, target, rel), attrs in self.edges.items():
                conf = attrs.get("confidence", 0.5) if isinstance(attrs, dict) else 0.5
                if conf < threshold:
                    edges_to_remove.append((source, target, rel))
            for edge_key in edges_to_remove:
                del self.edges[edge_key]
                result["edges_removed"] += 1
                self._pruning_count += 1
            nodes_with_edges = set()
            for (source, target, _) in self.edges.keys():
                nodes_with_edges.add(source)
                nodes_with_edges.add(target)
            nodes_to_remove = []
            for node_id, attrs in self.nodes.items():
                if node_id not in nodes_with_edges:
                    conf = attrs.get("confidence", 0.5) if isinstance(attrs, dict) else 0.5
                    if conf < threshold:
                        nodes_to_remove.append(node_id)
            for node_id in nodes_to_remove:
                del self.nodes[node_id]
                result["nodes_removed"] += 1
                self._pruning_count += 1
        except Exception as e:
            self.logger.error("知识修剪失败: %s", e)
            result["status"] = f"error: {e}"
        return result

    def get_evolution_stats(self) -> Dict[str, Any]:
        """获取自演化统计信息"""
        conf_buckets = {"low(<0.3)": 0, "medium(0.3-0.7)": 0, "high(>0.7)": 0}
        for node_id, attrs in self.nodes.items():
            conf = attrs.get("confidence", 0.5) if isinstance(attrs, dict) else 0.5
            if conf < 0.3:
                conf_buckets["low(<0.3)"] += 1
            elif conf < 0.7:
                conf_buckets["medium(0.3-0.7)"] += 1
            else:
                conf_buckets["high(>0.7)"] += 1
        return {
            "evolution_enabled": self._evolution_enabled,
            "evolution_step": self._evolution_step,
            "extraction_count": self._extraction_count,
            "validation_count": self._validation_count,
            "pruning_count": self._pruning_count,
            "total_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "confidence_distribution": conf_buckets,
            "max_nodes_per_step": self._max_nodes_per_step,
            "max_edges_per_step": self._max_edges_per_step,
        }

    def set_evolution_params(self, **kwargs) -> None:
        """设置自演化参数"""
        if "max_nodes_per_step" in kwargs:
            self._max_nodes_per_step = int(kwargs["max_nodes_per_step"])
        if "max_edges_per_step" in kwargs:
            self._max_edges_per_step = int(kwargs["max_edges_per_step"])
        if "min_confidence_for_solid" in kwargs:
            self._min_confidence_for_solid = float(kwargs["min_confidence_for_solid"])
        if "pruning_threshold" in kwargs:
            self._pruning_threshold = float(kwargs["pruning_threshold"])
        if "evolution_enabled" in kwargs:
            self._evolution_enabled = bool(kwargs["evolution_enabled"])

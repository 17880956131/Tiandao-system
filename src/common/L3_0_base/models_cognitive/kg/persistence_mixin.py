# -*- coding: utf-8 -*-
"""KnowledgeGraph 持久化 Mixin

职责：KG 序列化/反序列化（save_to_file / load_from_file）。
依赖：KnowledgeGraph 主类的 nodes/edges 状态、path_canon 路径规范化。
创建日期：2026-11-09
"""
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化


import logging
_logger = logging.getLogger(__name__)
class KnowledgeGraphPersistenceMixin:
    """KG 持久化能力 Mixin：JSON 落盘与加载。"""

    def save_to_file(self, filepath: str = None) -> bool:
        """将当前知识图谱持久化到JSON文件"""
        import json
        import os
        import time as _time

        if filepath is None:
            filepath = path_canon.canonicalize("data/knowledge/knowledge_graph.json")

        def _jsonable(v):
            """递归把 Tensor / ndarray / set 等转为 JSON 可序列化类型。"""
            try:
                import torch
                if isinstance(v, torch.Tensor):
                    return v.detach().cpu().tolist()
            except Exception as e:
                _logger.warning("_jsonable 操作失败: %s", e)
            try:
                import numpy as np
                if isinstance(v, np.ndarray):
                    return v.tolist()
                if isinstance(v, (np.integer,)):
                    return int(v)
                if isinstance(v, (np.floating,)):
                    return float(v)
            except Exception as e:
                _logger.warning("_jsonable 操作失败: %s", e)
            if isinstance(v, set):
                return sorted(_jsonable(x) for x in v)
            if isinstance(v, dict):
                return {k: _jsonable(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [_jsonable(x) for x in v]
            return v

        try:
            nodes_list = []
            for node_id, attrs in self.nodes.items():
                node_data = {"id": node_id}
                if isinstance(attrs, dict):
                    node_data["label"] = attrs.get("label", node_id)
                    node_data["type"] = attrs.get("type", attrs.get("entity_type", "concept"))
                    extra = {k: _jsonable(v) for k, v in attrs.items()
                             if k not in ("label", "type", "entity_type")}
                    if extra:
                        node_data["attributes"] = extra
                nodes_list.append(node_data)

            edges_list = []
            for (source, target, relation), attrs in self.edges.items():
                edge_data = {"source": source, "target": target, "relation": relation}
                if isinstance(attrs, dict) and attrs:
                    edge_data.update({k: _jsonable(v) for k, v in attrs.items()})
                edges_list.append(edge_data)

            data = {
                "nodes": nodes_list,
                "edges": edges_list,
                "node_count": len(nodes_list),
                "edge_count": len(edges_list),
                "backend": "KnowledgeGraph",
                "update_source": "runtime_save",
                "version": "2.0",
                "updated_at": _time.time(),
            }

            os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            self.logger.info("知识图谱已保存: %d节点, %d边 → %s",
                             len(nodes_list), len(edges_list), filepath)
            return True
        except Exception as e:
            self.logger.error("知识图谱保存失败: %s", e)
            return False

    def load_from_file(self, filepath: str = None) -> bool:
        """从JSON文件加载知识图谱（合并模式，不清除已有数据）"""
        import json
        import os

        if filepath is None:
            filepath = path_canon.canonicalize("data/knowledge/knowledge_graph.json")

        if not os.path.exists(filepath):
            self.logger.warning("知识图谱文件不存在: %s", filepath)
            return False

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)

            nodes = data.get("nodes", [])
            edges = data.get("edges", [])

            for node in nodes:
                if isinstance(node, dict):
                    node_id = node.get("id", "")
                    if not node_id:
                        continue
                    attrs = dict(node.get("attributes", {}))
                    attrs["label"] = node.get("label", node_id)
                    attrs["type"] = node.get("type", "concept")
                    if node_id not in self.nodes:
                        self.nodes[node_id] = attrs
                    else:
                        self.nodes[node_id].update(attrs)

            for edge in edges:
                if isinstance(edge, dict):
                    source = edge.get("source", "")
                    target = edge.get("target", "")
                    relation = edge.get("relation", edge.get("label", ""))
                    if source and target and relation:
                        edge_key = (source, target, relation)
                        if edge_key not in self.edges:
                            self.edges[edge_key] = {
                                k: v for k, v in edge.items()
                                if k not in ("source", "target", "relation", "label")
                            }

            self.logger.info("知识图谱已加载: %d节点, %d边 ← %s",
                             len(nodes), len(edges), filepath)
            return True
        except Exception as e:
            self.logger.error("知识图谱加载失败: %s", e)
            return False

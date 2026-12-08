"""知识图谱批量加载器"""
import json, os, logging, time
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from pathlib import Path
from common.L1_0_definitions.brand import get_logger

from common.L3_0_base.base.module.system_registry import get_system

try:
    from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
except ImportError:
    PROJECT_ROOT = Path(__file__).resolve().parents[6]

_logger = get_logger("kg_loader")

KG_FILES = [
    "data/knowledge/knowledge_graph.json",
    "data/knowledge/ownthink_kg_large.json",
    "data/knowledge/ownthink_kg.json",
    "data/knowledge_integration/knowledge_graph/knowledge_graph.json",
]


def _resolve_path(filepath: str) -> str:
    """将相对路径解析为基于 PROJECT_ROOT 的绝对路径。"""
    if os.path.isabs(filepath) and os.path.exists(filepath):
        return filepath
    # 相对路径 → 基于 PROJECT_ROOT
    abs_path = str(Path(PROJECT_ROOT) / filepath)
    return abs_path


def load_from_file(filepath: str) -> list:
    """从文件加载三元组列表。

    支持两种格式:
      1. {"triples": [...]} — 旧的三元组格式
      2. {"nodes": [...], "edges": [...]} — 新的图结构格式
    """
    # 解析为基于 PROJECT_ROOT 的绝对路径
    resolved = _resolve_path(filepath)
    if not os.path.exists(resolved):
        _logger.debug("KG 文件不存在: %s (resolved: %s)", filepath, resolved)
        return []
    filepath = resolved
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 格式1: 直接的三元组列表
    triples = data.get("triples", [])
    if triples:
        _logger.info("加载KG(triples): %s → %d triples", os.path.basename(filepath), len(triples))
        return triples

    # 格式2: nodes + edges 图结构 → 转换为三元组
    nodes = data.get("nodes", [])
    edges = data.get("edges", [])
    if nodes and edges:
        triples = []
        for edge in edges:
            s = edge.get("source", "")
            p = edge.get("relation", edge.get("label", ""))
            o = edge.get("target", "")
            if s and p and o:
                # 查找节点 label 作为显示名
                triples.append({
                    "subject": s,
                    "predicate": p,
                    "object": o,
                    "source": "graph_file",
                })
        _logger.info("加载KG(graph): %s → %d nodes, %d edges → %d triples",
                     os.path.basename(filepath), len(nodes), len(edges), len(triples))
        return triples

    _logger.debug("KG 文件格式无法识别: %s (keys=%s)", filepath, list(data.keys()))
    return []


def import_to_kg(kg, triples: list) -> int:
    count = 0
    for t in triples:
        s = t.get("subject", "")
        p = t.get("predicate", "")
        o = t.get("object", "")
        if not s or not p or not o:
            continue
        src = t.get("source", "import")
        # 兼容两种 KG 接口: add_entity 和 add_node
        if hasattr(kg, 'add_entity'):
            kg.add_entity(s, {"label": s, "source": src})
            kg.add_entity(o, {"label": o, "source": src})
            kg.add_relation(s, p, o)
        elif hasattr(kg, 'add_node'):
            kg.add_node(s, {"label": s, "source": src})
            kg.add_node(o, {"label": o, "source": src})
            kg.add_edge(s, o, p, {"source": src})
        else:
            _logger.warning("KG 实例缺少 add_entity/add_node 方法")
            return count
        count += 1
        if count % 1000 == 0:
            _logger.info("KG导入进度: %d/%d triples", count, len(triples))
    return count


def load_all(kg=None) -> dict:
    if kg is None:
        sys = get_system()
        kg = getattr(sys, "knowledge_graph", None) if sys else None
    if kg is None:
        _logger.warning("load_all: 无可用知识图谱实例, 跳过KG加载")
        return {"total_triples": 0, "files": [], "entities": 0}
    total = 0
    files_loaded = []
    for f in KG_FILES:
        triples = load_from_file(f)
        if triples:
            n = import_to_kg(kg, triples)
            total += n
            files_loaded.append({"file": f, "triples": n})
    entity_count = 0
    if hasattr(kg, 'get_entity_count'):
        entity_count = kg.get_entity_count()
    elif hasattr(kg, 'get_all_nodes'):
        entity_count = len(kg.get_all_nodes())
    elif hasattr(kg, 'nodes'):
        entity_count = len(kg.nodes)
    _logger.info("KG加载完成: %d triples, %d entities", total, entity_count)
    return {"total_triples": total, "files": files_loaded, "entities": entity_count}


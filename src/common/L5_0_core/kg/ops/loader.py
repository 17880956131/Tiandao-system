"""知识图谱批量加载器 — 已降解为薄壳（重导出L2实现）

正本已下沉到 common.L2_0_tools.knowledge.graph.kg_loader。
本文件保留兼容入口，L5版本增加了系统获取的容错。

整改记录：
  - 2026-07-XX: 标记为薄壳重导出（与L2版本88.9%相似）
"""

from common.L2_0_tools.knowledge.graph.kg_loader import (
    load_from_file,
    import_to_kg,
    KG_FILES,
)
import logging
from common.L1_0_definitions.brand import get_logger

_logger = get_logger("kg_loader")


def load_all(kg=None) -> dict:
    if kg is None:
        try:
            from common.L5_1_system.registry import get_system
            sys = get_system()
            kg = getattr(sys, "knowledge_graph", None) if sys else None
        except Exception as e:
            _logger.warning("load_all 操作失败: %s", e)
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
    return {"total_triples": total, "files": files_loaded, "entities": kg.get_entity_count()}


__all__ = ["load_from_file", "import_to_kg", "load_all", "KG_FILES"]

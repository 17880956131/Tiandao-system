# -*- coding: utf-8 -*-
# DEPRECATED: 使用 common.L4_0_engines.knowledge.graph.kg.active.explorer.KGActiveExplorer 替代
# 重复原因: KGActiveExplorer 在 L4_0_engines/knowledge/graph/kg/active/explorer.py 已存在，本文件为 L5 重复定义
# 优化决策: 见 configs/model/wiring/concepts/optimization_knowledge_graph.yaml
"""薄壳重导出 — 原 L5 重复实现已下沉至 L4_0_engines。

保留文件以维持向后兼容导入路径，所有符号转发至：
    common.L4_0_engines.knowledge.graph.kg.active.explorer
"""
from common.L4_0_engines.knowledge.graph.kg.active.explorer import (
    KGActiveExplorer,
    SearchAction,
    SearchResult,
    ExplorationTrace,
    TripleExtractor,
)

__all__ = [
    "KGActiveExplorer",
    "SearchAction",
    "SearchResult",
    "ExplorationTrace",
    "TripleExtractor",
]

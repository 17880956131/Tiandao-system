# -*- coding: utf-8 -*-
# DEPRECATED: 使用 common.L4_0_engines.knowledge.graph.kg.open.generator.KGOpenGenerator 替代
# 重复原因: KGOpenGenerator 在 L4_0_engines/knowledge/graph/kg/open/generator.py 已存在
#           同时与同目录 generator.py 完全重复（8 个方法一致），本文件为 L5 重复定义
# 优化决策: 见 configs/model/wiring/concepts/optimization_knowledge_graph.yaml
"""薄壳重导出 — 原 L5 重复实现已下沉至 L4_0_engines。

保留文件以维持向后兼容导入路径，所有符号转发至：
    common.L4_0_engines.knowledge.graph.kg.open.generator
"""
from common.L4_0_engines.knowledge.graph.kg.open.generator import (
    OpenExtractor,
    FragmentDefiner,
    TripleCanonicalizer,
    KGOpenGenerator,
)

__all__ = [
    "OpenExtractor",
    "FragmentDefiner",
    "TripleCanonicalizer",
    "KGOpenGenerator",
]

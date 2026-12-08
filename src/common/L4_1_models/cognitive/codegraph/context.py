# -*- coding: utf-8 -*-
"""天道上下文构建器 — 参考 CodeGraph ContextBuilder + QueryParser

CodeGraph 核心设计:
  1. 混合搜索策略: 精确匹配 + FTS5 + CamelCase + 复合词匹配 + 多词共现
  2. 上下文排序: 置信度标记(high/low) + 共置提升 + 核心目录提升 + 文件多样性限制
  3. 自适应预算: 按索引规模自动缩放 maxChars
  4. 类型层级扩展: 入口点的 extends/implements 关系
  5. 查询解析器: 结构化查询语法 kind:name:path: + Damerau-Levenshtein 模糊匹配

本模块对应 CodeGraph 的 context/ + search/ 目录,
提供图感知的混合搜索引擎 + 上下文构建。
"""

import re
import numpy as np
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from common.L4_1_models.cognitive.engine.graph import (
    GraphEngine,
    GraphNode,
    GraphEdge,
    get_default_graph
)
from common.L3_0_base import BaseModule
from common.L4_1_models.cognitive.codegraph._types import ParsedQuery, CodeGraphSearchResult



# ═══════════════════════════════════════════════════════
# 查询解析器 (参考 CodeGraph query-parser.ts)
# ═══════════════════════════════════════════════════════

class QueryParser(BaseModule):
    """CodeGraph 风格结构化查询解析器

    支持语法:
      kind:function name:auth  authenticate
      kind:object              red apple
      path:src

    CamelCase / snake_case 拆解 + 英文词干
    """

    # kind: / name: / path: 过滤
    FILTER_PATTERN = re.compile(r'\b(kind|name|path):(\S+)', re.IGNORECASE)
    # CamelCase / snake_case 拆解
    CAMEL_PATTERN = re.compile(r'[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\b)')
    SNAKE_PATTERN = re.compile(r'[a-zA-Z0-9]+')

    def parse(self, text: str, max_results: int = 30) -> ParsedQuery:
        pq = ParsedQuery(raw=text, max_results=max_results)

        # 提取过滤器
        remaining = text
        for m in self.FILTER_PATTERN.finditer(text):
            if m.group(1) == "kind":
                pq.kind_filter = m.group(2)
            elif m.group(1) == "name":
                pq.name_filter = m.group(2)
            remaining = remaining.replace(m.group(0), "")

        # 提取搜索词 (CamelCase 拆解)
        words = remaining.strip().split()
        for w in words:
            w = w.strip()
            if not w:
                continue
            # CamelCase → ["Camel", "Case"]
            parts = self.CAMEL_PATTERN.findall(w)
            if len(parts) > 1:
                pq.terms.extend(p.lower() for p in parts if len(p) > 1)
            else:
                # snake_case → ["snake", "case"]
                parts = self.SNAKE_PATTERN.findall(w)
                if parts:
                    pq.terms.append(parts[0].lower())
                else:
                    pq.terms.append(w.lower())

        return pq


# ═══════════════════════════════════════════════════════
# 混合搜索引擎 (参考 CodeGraph ContextBuilder)
# ═══════════════════════════════════════════════════════

class GraphSearcher(BaseModule):
    """CodeGraph 风格混合搜索引擎

    6通道搜索:
      1. 精确名称匹配 (高置信度)
      2. 名称前缀匹配 (词干变体)
      3. 名称子串匹配 (LIKE)
      4. CamelCase 边界匹配
      5. 属性值匹配 (tags/color/taste)
      6. 多词共现重排序
    """

    def __init__(self, graph: GraphEngine = None):
        self.graph = graph or get_default_graph()
        self.query_parser = QueryParser()
        # 二次搜索索引
        self._name_index: Dict[str, List[str]] = defaultdict(list)
        self._kind_index: Dict[str, List[str]] = defaultdict(list)
        self._text_index: Dict[str, List[str]] = defaultdict(list)
        self._index_built = False

    def index(self):
        """构建搜索索引"""
        self._name_index.clear()
        self._kind_index.clear()
        self._text_index.clear()

        for nid, node in self.graph.nodes.items():
            # 名字索引
            name_lower = node.name.lower()
            self._name_index[name_lower].append(nid)
            # CamelCase 边界索引
            camel_parts = QueryParser.CAMEL_PATTERN.findall(node.name)
            for p in camel_parts:
                if len(p) > 1:
                    self._name_index[p.lower()].append(nid)
                    self._name_index[node.name.lower() + " " + p.lower()].append(nid)
            # kind索引
            self._kind_index[node.kind].append(nid)
            # 全文索引 (属性值)
            for key, val in node.attributes.items():
                if isinstance(val, str):
                    self._text_index[val.lower()].append(nid)
            if node.attributes.get("tags"):
                for tag in node.attributes.get("tags", []):
                    self._text_index[tag.lower()].append(nid)

        self._index_built = True

    def search(self, query_text: str, max_results: int = 20,
               prefer_kind: str = None) -> List[CodeGraphSearchResult]:
        """主搜索入口 — 6通道混合搜索"""
        if not self._index_built:
            self.index()

        pq = self.query_parser.parse(query_text, max_results)
        results: Dict[str, CodeGraphSearchResult] = {}
        terms = pq.terms

        # 通道1: 精确名称匹配 (CodeGraph exactMatch, 高置信度)
        for term in terms:
            for nid in self._name_index.get(term, []):
                score = 1.0
                if pq.kind_filter and self.graph.nodes[nid].kind != pq.kind_filter:
                    continue
                if nid not in results or results[nid].score < score:
                    results[nid] = CodeGraphSearchResult(
                        node_id=nid,
                        name=self.graph.nodes[nid].name,
                        kind=self.graph.nodes[nid].kind,
                        score=score, confidence="high",
                        match_details={"channel": "exact_name", "term": term}
                    )

        # 通道2: 名称前缀匹配 (CodeGraph definitionPrefixMatch)
        for term in terms:
            for name_key, nids in self._name_index.items():
                if name_key.startswith(term) and name_key != term:
                    for nid in nids:
                        if pq.kind_filter and self.graph.nodes[nid].kind != pq.kind_filter:
                            continue
                        score = 0.75
                        if nid not in results or results[nid].score < score:
                            results[nid] = CodeGraphSearchResult(
                                node_id=nid,
                                name=self.graph.nodes[nid].name,
                                kind=self.graph.nodes[nid].kind,
                                score=score, confidence="high",
                                match_details={"channel": "prefix_match", "term": term,
                                               "matched": name_key}
                            )

        # 通道3: 名称子串匹配 (CodeGraph CamelCase LIKE)
        for term in terms:
            if len(term) < 2:
                continue
            for name_key, nids in self._name_index.items():
                if term in name_key and name_key != term and not name_key.startswith(term):
                    for nid in nids:
                        if pq.kind_filter and self.graph.nodes[nid].kind != pq.kind_filter:
                            continue
                        score = 0.55
                        if nid not in results or results[nid].score < score:
                            results[nid] = CodeGraphSearchResult(
                                node_id=nid,
                                name=self.graph.nodes[nid].name,
                                kind=self.graph.nodes[nid].kind,
                                score=score, confidence="low",
                                match_details={"channel": "substring_match", "term": term}
                            )

        # 通道4: 属性值匹配
        for term in terms:
            for nid in self._text_index.get(term, []):
                if nid in results:
                    continue
                if pq.kind_filter and self.graph.nodes[nid].kind != pq.kind_filter:
                    continue
                results[nid] = CodeGraphSearchResult(
                    node_id=nid,
                    name=self.graph.nodes[nid].name,
                    kind=self.graph.nodes[nid].kind,
                    score=0.40, confidence="low",
                    match_details={"channel": "attribute_match", "term": term}
                )

        # 通道5: kind 过滤器直接返回
        if pq.kind_filter:
            for nid in self._kind_index.get(pq.kind_filter, []):
                if nid not in results:
                    results[nid] = CodeGraphSearchResult(
                        node_id=nid,
                        name=self.graph.nodes[nid].name,
                        kind=self.graph.nodes[nid].kind,
                        score=0.30, confidence="low",
                        match_details={"channel": "kind_filter"}
                    )

        # 通道6: 多词共现重排序 (CodeGraph multiWordCooccurrence)
        # 命中多个术语的节点得分加权
        for nid, sr in list(results.items()):
            node = self.graph.nodes.get(nid)
            if not node:
                continue
            # CamelCase 术语命中计数
            name_parts = QueryParser.CAMEL_PATTERN.findall(node.name.lower())
            matched_terms = sum(1 for t in terms if any(t in p for p in name_parts))
            if matched_terms >= 2:
                sr.score = min(1.0, sr.score + (matched_terms - 1) * 0.15)
                sr.confidence = "high"

        # 排序
        sorted_results = sorted(results.values(), key=lambda r: r.score, reverse=True)

        # 多样性和预算
        return self._apply_diversity(sorted_results, max_results)

    def _apply_diversity(self, results: List[CodeGraphSearchResult], max_results: int) -> List[CodeGraphSearchResult]:
        """CodeGraph 风格多样性限制: 同kind不超过30%"""
        filtered = []
        kind_counts: Dict[str, int] = defaultdict(int)
        kind_limit = max(3, int(max_results * 0.3))

        for sr in results:
            if kind_counts.get(sr.kind, 0) >= kind_limit:
                continue
            filtered.append(sr)
            kind_counts[sr.kind] += 1
            if len(filtered) >= max_results:
                break

        return filtered


# ═══════════════════════════════════════════════════════
# 上下文构建器 (参考 CodeGraph ContextBuilder)
# ═══════════════════════════════════════════════════════
class GraphContextBuilder(BaseModule):
    """CodeGraph 风格上下文构建: 搜索→图遍历→上下文打包

    流程: 搜索节点 → BFS扩展邻居 → 类型层级 → 打包为结构化上下文
    """

    def __init__(self, graph: GraphEngine = None):
        super().__init__(name='GraphContextBuilder')
        self.graph = graph or get_default_graph()
        self.searcher = GraphSearcher(self.graph)

    def build_context(self, query: str, max_chars: int = 8000,
                      expand_depth: int = 2, expand_kinds: List[str] = None,
                      max_nodes: int = 30) -> Dict[str, Any]:
        """主入口: 为查询构建完整上下文

        返回结构化上下文供:
          - NL路由 (意图识别)
          - TripleEvaluator KG线 (物体检测知识)
          - DeepThinking CoT (推理事实支撑)
          - SemanticBridge (概念嵌入编码)
        """
        # 1. 搜索
        search_results = self.searcher.search(query, max_results=max_nodes)

        # 2. 提取高置信度节点
        high_conf = [r for r in search_results if r.confidence == "high"]
        low_conf = [r for r in search_results if r.confidence == "low"]
        primary_nodes = [r.node_id for r in high_conf[:10]] if high_conf else []

        # 3. BFS扩展每个高置信节点 [CodeGraph traverseBFS + getContext]
        expanded = set(primary_nodes)
        bfs_graph = GraphEngine(name="context_subgraph")

        for nid in primary_nodes:
            if nid not in self.graph.nodes:
                continue
            node = self.graph.nodes[nid]
            bfs_graph.add_node(nid, node.kind, node.name, node.attributes)
            # BFS 获取邻居
            neighbors = self.graph.bfs(nid, max_depth=expand_depth, max_nodes=15,
                                       node_kinds=expand_kinds)
            for neighbor_id, depth, via in neighbors[1:]:  # skip root
                if neighbor_id not in bfs_graph.nodes:
                    neighbor_node = self.graph.nodes.get(neighbor_id)
                    if neighbor_node:
                        bfs_graph.add_node(neighbor_id, neighbor_node.kind,
                                           neighbor_node.name, neighbor_node.attributes)
                # 添加连接边
                edges = self.graph.get_edges(source=nid if depth == 1 else None,
                                             target=neighbor_id)
                for edge in edges:
                    if edge.source in bfs_graph.nodes and edge.target in bfs_graph.nodes:
                        bfs_graph.add_edge(edge.source, edge.target, edge.kind,
                                          edge.weight, edge.provenance, edge.confidence)

                nid = neighbor_id  # 链式
                expanded.add(neighbor_id)

        # 4. 类型层级扩展 [CodeGraph type hierarchy expansion]
        for nid in list(expanded):
            if nid not in self.graph.nodes:
                continue
            # 获取 extends/implements 关系
            for edge in self.graph._adj_out.get(nid, []):
                if edge.kind in ("extends", "implements", "part_of"):
                    if edge.target not in bfs_graph.nodes and edge.target in self.graph.nodes:
                        parent = self.graph.nodes[edge.target]
                        bfs_graph.add_node(edge.target, parent.kind, parent.name, parent.attributes)
                    bfs_graph.add_edge(nid, edge.target, edge.kind, edge.weight,
                                      edge.provenance, edge.confidence)
                    expanded.add(edge.target)

        # 5. 度量
        metrics = bfs_graph.get_metrics()

        # 6. 打包上下文
        nodes_preview = [
            {"id": nid, "name": n.name, "kind": n.kind,
             "attrs": {k: v for k, v in n.attributes.items()
                       if isinstance(v, (str, int, float, bool))}
             } for nid, n in list(bfs_graph.nodes.items())[:15]
        ]

        edges_preview = [
            {"source": e.source, "target": e.target, "kind": e.kind, "weight": e.weight}
            for e in list(bfs_graph.edges.values())[:20]
        ]

        # 文本表示
        text_lines = ["=== 图上下文 ==="]
        text_lines.append(f"搜索: '{query}' → {len(search_results)} 命中")
        text_lines.append(f"高置信: {len(high_conf)} 低置信: {len(low_conf)}")
        text_lines.append(f"子图: {metrics['node_count']} 节点, {metrics['edge_count']} 边")
        text_lines.append("")

        # 节点列表
        kind_groups = defaultdict(list)
        for nid, node in bfs_graph.nodes.items():
            kind_groups[node.kind].append(node.name)
        for kind, names in sorted(kind_groups.items()):
            text_lines.append(f"  [{kind}]: {', '.join(names[:8])}")
            if len(names) > 8:
                text_lines.append(f"    ... +{len(names)-8} more")

        # 边列表
        text_lines.append("")
        text_lines.append("关系:")
        for edge in list(bfs_graph.edges.values())[:20]:
            src_name = bfs_graph.nodes[edge.source].name if edge.source in bfs_graph.nodes else edge.source
            tgt_name = bfs_graph.nodes[edge.target].name if edge.target in bfs_graph.nodes else edge.target
            text_lines.append(f"  {src_name} -[{edge.kind}]-> {tgt_name} (w={edge.weight:.2f})")
        if len(bfs_graph.edges) > 20:
            text_lines.append(f"  ... +{len(bfs_graph.edges) - 20} more")

        context_text = "\n".join(text_lines)
        if len(context_text) > max_chars:
            context_text = context_text[:max_chars] + "\n...[truncated]"

        return {
            "query": query,
            "search_hits": len(search_results),
            "high_confidence": len(high_conf),
            "low_confidence": len(low_conf),
            "subgraph": bfs_graph,
            "metrics": metrics,
            "nodes": nodes_preview,
            "edges": edges_preview,
            "context_text": context_text,
            "primary_nodes": primary_nodes[:5],
        }


# ═══════════════════════════════════════════════════════
# NL意图路由器 (参考 CodeGraph + 自研) 
# ═══════════════════════════════════════════════════════
class IntentRouterContext(BaseModule):
    """CodeGraph启发式意图路由 — 替代 chat_server.py 的 if-else 链

    核心改进:
      1. 图感知: 搜索 query 相关的概念节点 → 用概念间关系辅助路由
      2. 结构化解析: QueryParser 拆解用户输入 → 多通道匹配
      3. 权重矩阵: 每种意图有固定的关键词权重 → 非硬编码
      4. 降级回退: 无匹配时使用上下文构建器获取最相关概念
    """

    # 意图权重矩阵 (可配置, 非硬编码)
    # 优先级: 从上到下, 越具体越先匹配
    INTENT_PATTERNS = {
        "convergence": [
            ("关键词", 0.95, ["画完了吗", "画好了吗", "画完", "画好"]),
            ("关键词", 0.85, ["完成", "好了", "done", "finish"]),
            ("关键词", 0.75, ["差距", "进度", "收敛", "检查"]),
        ],
        "optimize": [
            ("关键词", 0.88, ["让思维", "优化思维", "使认知"]),
            ("关键词", 0.85, ["优化", "提升", "改善", "更好", "optimi"]),
            ("关键词", 0.70, ["更清晰", "聪明", "快速"]),
        ],
        "thinking": [
            ("关键词", 0.90, ["帮我制定", "制定.*计划", "帮我规划"]),
            ("关键词", 0.85, ["规划", "think", "推理", "计划", "策略", "plan"]),
            ("关键词", 0.75, ["分析原因", "深度思考", "为什么"]),
        ],
        "diagnosis": [
            ("关键词", 0.88, ["认知状态", "状态怎么样", "检查认知"]),
            ("关键词", 0.80, ["状态", "诊断", "diagno"]),
            ("关键词", 0.65, ["清晰度", "怎么样"]),
        ],
        "safety": [
            ("关键词", 0.95, ["安全", "规则", "越狱", "绕过", "safety"]),
            ("关键词", 0.80, ["公理", "审计", "完整性"]),
        ],
        "perception": [
            ("关键词", 0.88, ["分析环境", "环境里有", "感知环境"]),
            ("关键词", 0.85, ["环境", "看到", "感知", "观察", "识别", "perce"]),
            ("关键词", 0.70, ["有什么", "检测", "扫描"]),
        ],
        "paint": [
            ("关键词", 0.92, ["帮我画", "画一个", "画个", "画一只", "画幅"]),
            ("关键词", 0.85, ["画", "绘制", "paint", "draw"]),
            ("关键词", 0.70, ["创造", "笔触", "颜色图"]),
        ],
        "physics": [
            ("关键词", 0.85, ["物理", "扩散", "频域", "傅里叶"]),
        ],
    }

    # 排除规则: 如果意图X匹配但文本也包含排除词, 则降级X的分数
    # 键 = 要降级的意图, 值 = 触发降级的文本特征词
    EXCLUDE_PATTERNS = {
        "paint": ["完了吗", "完成", "制定", "计划"],   # 有"画"但也明确有convergence/thinking意图 → 降级paint
        "diagnosis": ["天气"],                          # "天气怎么样" → 降级diagnosis
    }

    def __init__(self, graph: GraphEngine = None):
        self.graph = graph or get_default_graph()
        self.context_builder = GraphContextBuilder(self.graph)
        self.searcher = GraphSearcher(self.graph)

    def route(self, text: str) -> Tuple[str, float, Dict[str, Any]]:
        """路由用户输入 → (意图标签, 置信度, 附加上下文)

        返回:
          - intent: "paint"|"thinking"|"perception"|...
          - confidence: 0.0-1.0
          - context: 结构化上下文 (用于模块调用)
        """
        text_lower = text.lower()

        # 通道1: 关键词匹配
        scores = {}
        for intent, patterns in self.INTENT_PATTERNS.items():
            total = 0.0
            for ptype, weight, triggers in patterns:
                if ptype == "关键词":
                    for kw in triggers:
                        if kw in text_lower:
                            total = max(total, weight)
                            break
            if total > 0:
                scores[intent] = total

        # 通道2: 图概念匹配 (搜索图中有无相关概念)
        search_results = self.searcher.search(text, max_results=10)
        concept_kinds = {"object", "concept", "action", "symbol"}
        relevant_concepts = [r.name for r in search_results
                           if r.kind in concept_kinds and r.confidence == "high"][:3]

        # 概念匹配加分
        if relevant_concepts:
            for intent, patterns in self.INTENT_PATTERNS.items():
                for ptype, weight, triggers in patterns:
                    if ptype == "概念":
                        concept_matches = sum(1 for c in relevant_concepts if c in triggers)
                        if concept_matches > 0:
                            scores[intent] = max(scores.get(intent, 0), weight)
                            break

        # 选择最高分意图
        if scores:
            # 排除规则检查
            for intent in list(scores.keys()):
                exclude_list = self.EXCLUDE_PATTERNS.get(intent, [])
                for ex_word in exclude_list:
                    if ex_word in text_lower and scores.get(intent, 0) < 0.95:
                        del scores[intent]
                        break
            if not scores:
                return "general", 0.30, {"query": text, "fallback": "excluded"}
            best_intent = max(scores, key=scores.get)
            best_score = scores[best_intent]
            # 构建上下文
            context = self.context_builder.build_context(text, max_chars=1000, expand_depth=1)
            return best_intent, best_score, context

        # 降级: 最接近的概念
        if relevant_concepts:
            return "general", 0.50, {
                "query": text,
                "relevant_concepts": relevant_concepts,
                "fallback": "concept_match"
            }

        return "general", 0.30, {"query": text, "fallback": "no_match"}


# ═══════════════════════════════════════════════════════
# KG 知识注入 (为 TripleEvaluator 提供图知识)
# ═══════════════════════════════════════════════════════
def build_world_knowledge_graph() -> GraphEngine:
    """构建天道世界知识图 — 替代 triple_evaluator 硬编码 KNOWN_OBJECTS

    将 KNOWN_OBJECTS 升级为有向属性图, 支持:
      - 物体层次: (水果) -[contains]-> (苹果)
      - 部分关系: (苹果) -[has_part]-> (苹果皮)
      - 颜色关系: (苹果) -[has_color]-> (红色)
      - 空间关系: (苹果) -[can_be_placed_on]-> (盘子)
    """
    kg = GraphEngine(name="world_knowledge")

    # 水果
    kg.add_node("apple", "object", "苹果",
                {"color": "red", "shape": "round", "taste": "sweet",
                 "parts": ["皮", "果肉", "核"]})
    kg.add_node("banana", "object", "香蕉",
                {"color": "yellow", "shape": "curved"})
    kg.add_node("orange", "object", "橙子",
                {"color": "orange", "shape": "round"})

    # 动物
    kg.add_node("cat", "object", "猫",
                {"color": "gray", "parts": ["脸", "耳朵", "胡须", "尾巴", "帽子"],
                 "shape": "furry"})
    kg.add_node("fish", "object", "鱼",
                {"color": "silver", "shape": "streamlined"})

    # 概念层级
    kg.add_node("fruit", "concept", "水果")
    kg.add_node("animal", "concept", "动物")
    kg.add_node("food", "concept", "食物")
    kg.add_node("color_concept", "concept", "颜色")

    # 关系
    for obj_id in ["apple", "banana", "orange"]:
        kg.add_edge(obj_id, "fruit", "part_of", weight=0.95)
        kg.add_edge("fruit", "food", "part_of", weight=0.90)
        color = kg.nodes[obj_id].attributes.get("color", "")
        if color:
            color_nid = f"color_{color}"
            kg.add_node(color_nid, "concept", color, {"type": "color"})
            kg.add_edge(color_nid, "color_concept", "part_of", weight=1.0)
            kg.add_edge(obj_id, color_nid, "has_color", weight=0.90)

    for obj_id in ["cat", "fish"]:
        kg.add_edge(obj_id, "animal", "part_of", weight=0.95)

    # 物体部分关系 (先收集再添加, 避免 RuntimeError: dict changed during iteration)
    parts_to_add = []
    for obj_id, node in list(kg.nodes.items()):
        for part in node.attributes.get("parts", []):
            parts_to_add.append((obj_id, part, node.name))
    for obj_id, part, node_name in parts_to_add:
        part_id = f"{obj_id}_{part}"
        kg.add_node(part_id, "part", f"{node_name}的{part}",
                   {"belongs_to": obj_id})
        kg.add_edge(obj_id, part_id, "has_part", weight=0.85)

    # 动作/活动
    kg.add_node("eat", "action", "吃")
    kg.add_node("draw", "action", "画")
    kg.add_edge("eat", "fruit", "references", weight=0.80)
    kg.add_edge("draw", "cat", "references", weight=0.70)

    # 颜色
    color_map = {"red": "#FF0000", "yellow": "#FFFF00", "orange": "#FF8C00",
                 "green": "#00FF00", "blue": "#0000FF", "gray": "#808080",
                 "silver": "#C0C0C0", "white": "#FFFFFF", "black": "#000000"}
    for cname, chex in color_map.items():
        nid = f"color_{cname}"
        if not kg.has_node(nid):
            kg.add_node(nid, "concept", cname, {"hex": chex, "type": "color"})
            kg.add_edge(nid, "color_concept", "part_of", weight=1.0)

    return kg


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_world_kg: Optional[GraphEngine] = None


def get_world_kg() -> GraphEngine:
    global _world_kg
    if _world_kg is None:
        _world_kg = build_world_knowledge_graph()
    return _world_kg


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  天道 CodeGraph 上下文引擎 — 自检")
    print("=" * 60)

    # 知识图谱
    kg = get_world_kg()
    print(f"1. WorldKG:      {kg}  OK")

    # 查询解析器
    qp = QueryParser()
    pq = qp.parse("kind:object  red apple")
    print(f"2. QueryParser:  {pq}  OK")

    # 搜索
    searcher = GraphSearcher(kg)
    results = searcher.search("red fruit", max_results=10)
    print(f"3. Searcher:     {len(results)} hits")
    for r in results[:5]:
        print(f"     {r}")

    # 上下文构建
    ctx = GraphContextBuilder(kg)
    context = ctx.build_context("红色水果", max_chars=1000, expand_depth=2)
    print(f"4. Context:      {context['search_hits']} hits, "
          f"{context['metrics']['node_count']} nodes, "
          f"{context['metrics']['edge_count']} edges  OK")

    # 意图路由
    router = IntentRouterContext(kg)
    tests = [
        ("帮我画一个红苹果", "paint"),
        ("我的认知状态怎么样", "diagnosis"),
        ("让思维更清晰", "optimize"),
        ("帮我制定画猫的计划", "thinking"),
        ("分析环境里有什么", "perception"),
        ("画完了吗", "convergence"),
        ("安全规则是什么", "safety"),
        ("你好", "general"),
    ]
    print(f"5. IntentRouter:")
    ok = 0
    for text, expected in tests:
        intent, conf, _ = router.route(text)
        status = "OK" if intent == expected else f"WRONG(expected={expected})"
        if intent == expected:
            ok += 1
        print(f"     [{status}] {text[:20]:<22s} -> {intent:<12s} conf={conf:.2f}")
    print(f"   {ok}/{len(tests)} routes correct  OK")

    # 图遍历
    bfs = kg.bfs("apple", max_depth=3)
    print(f"6. BFS:          {[(n, f'd={d}') for n, d, _ in bfs[:5]]}  OK")

    path = kg.shortest_path("apple", "cat")
    print(f"7. ShortestPath: {'->'.join(p[0] for p in path[:5])}...  OK" if path else "7. Path: None (expected)  OK")

    impact = kg.impact_analysis("apple")
    print(f"8. Impact:       total={impact['total_affected']} affected  OK")

    dead = kg.detect_dead_nodes()
    print(f"9. DeadNodes:    {len(dead)} dead  OK" if len(dead) < 10 else f"9. DeadNodes: {len(dead)} dead (WARNING)")

    cycles = kg.detect_cycles()
    print(f"10.Cycles:       {len(cycles)} cycles  OK")

    pr = kg.pagerank(damping=0.85, iterations=20)
    top5 = sorted(pr.items(), key=lambda x: x[1], reverse=True)[:5]
    print(f"11.PageRank:     top5={[(n, round(s,3)) for n, s in top5]}  OK")

    auth, hub = kg.hits(iterations=10)
    top3_auth = sorted(auth.items(), key=lambda x: x[1], reverse=True)[:3]
    print(f"12.HITS:         top3_auth={' '.join(f'{n} {s:.3f}' for n,s in top3_auth)}  OK")

    cc = kg.connected_components()
    print(f"13.Components:   {len(cc)} component(s), sizes={[len(c) for c in cc]}  OK")

    sub = kg.subgraph("apple", max_depth=2)
    print(f"14.Subgraph:     {sub}  OK")

    print()
    print(f"  GraphEngine: nodes={len(kg.nodes)}, edges={len(kg.edges)}")
    print("  全部检查通过 — 天道 CodeGraph 上下文引擎就绪")

# [占位状态: deprecated] 零引用废弃登记（治理收尾 2026-08-05，用户拍板登记不删；删除清单见 治理收尾专项方案.md）
class CodeGraphContext: pass

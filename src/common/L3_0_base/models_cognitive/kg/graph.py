# -*- coding: utf-8 -*-
from typing import Dict, List, Tuple, Any
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
import logging
from common.L3_0_base import IKnowledgeGraph
from common.L3_0_base import BaseModule
from common.L3_0_base.models_cognitive.kg.extraction_mixin import KnowledgeGraphExtractionMixin
from common.L3_0_base.models_cognitive.kg.evolution_mixin import KnowledgeGraphEvolutionMixin
from common.L3_0_base.models_cognitive.kg.persistence_mixin import KnowledgeGraphPersistenceMixin


class KnowledgeGraph(BaseModule, IKnowledgeGraph, KnowledgeGraphExtractionMixin, KnowledgeGraphEvolutionMixin, KnowledgeGraphPersistenceMixin):
    def __init__(self, name: str = "knowledge_graph"):
        super().__init__(name='KnowledgeGraph')
        self.nodes = {}
        self.edges = {}
        self._source_counts: Dict[Tuple, int] = {}
        self._initialized = True
        self._learned_concepts = set()

        # [P2-2] 自演化机制状态
        self._evolution_enabled = True
        self._extraction_count = 0
        self._validation_count = 0
        self._pruning_count = 0
        self._evolution_step = 0

        # [P2-2] 知识增长控制参数
        self._max_nodes_per_step = 5  # 每步最多新增节点数
        self._max_edges_per_step = 10  # 每步最多新增边数
        self._min_confidence_for_solid = 0.7  # 固化置信度阈值
        self._pruning_threshold = 0.1  # 修剪置信度阈值

    def add_node(self, node_id: str, attributes: Dict[str, Any] = None) -> None:
        if attributes is None:
            attributes = {}
        self.nodes[node_id] = attributes

    def add_edge(self, source: str, target: str, relation: str, attributes: Dict[str, Any] = None) -> None:
        if attributes is None:
            attributes = {}
        edge_key = (source, target, relation)
        self.edges[edge_key] = attributes

    def _count_source(self, source: str, relation: str, target: str) -> int:
        key = (source, relation, target)
        self._source_counts[key] = self._source_counts.get(key, 0) + 1
        return self._source_counts[key]

    def _source_tier(self, count: int) -> str:
        if count >= 3:
            return "solidified"
        elif count >= 2:
            return "semi_solid"
        return "transient"

    def get_edge_confidence(self, source: str, relation: str, target: str) -> float:
        cnt = self._source_counts.get((source, relation, target), 0)
        max_cnt = max(self._source_counts.values()) if self._source_counts else 1
        return min(0.95, cnt / max(max_cnt, 1) * 0.7 + 0.15)

    def get_node(self, node_id: str) -> Dict[str, Any]:
        return self.nodes.get(node_id, {})

    def get_edges(self, node_id: str) -> List[Tuple[str, str, str, Dict[str, Any]]]:
        result = []
        for (source, target, relation), attributes in self.edges.items():
            if source == node_id or target == node_id:
                result.append((source, target, relation, attributes))
        return result

    def clear(self) -> None:
        self.nodes.clear()
        self.edges.clear()
        self._source_counts.clear()

    def get_all_nodes(self) -> List[str]:
        return list(self.nodes.keys())

    def get_all_edges(self) -> List[Tuple[str, str, str, Dict[str, Any]]]:
        """获取所有边"""
        result = []
        for (source, target, relation), attributes in self.edges.items():
            result.append((source, target, relation, attributes))
        return result

    def initialize(self, config: Dict[str, Any] = None) -> bool:
        """初始化知识图谱"""
        try:
            self.logger.info("初始化知识图谱")

            if config:
                # 可以根据配置初始化知识图谱
                pass

            self._initialized = True
            return True

        except Exception as e:
            self.logger.error("知识图谱初始化失败: %s", e)
            return False

    def process(self, input_data: Any) -> Any:
        """处理输入数据"""
        if not self._initialized:
            self.logger.error("知识图谱未初始化")
            return None

        try:
            if isinstance(input_data, dict):
                if 'query' in input_data:
                    return self.query(input_data['query'])
                elif 'add_entity' in input_data:
                    return self.add_entity(input_data['add_entity']['name'], input_data['add_entity']['attributes'])
                elif 'add_relation' in input_data:
                    return self.add_relation(input_data['add_relation']['source'], input_data['add_relation']['relation'], input_data['add_relation']['target'])
            return {"status": "success"}

        except Exception as e:
            self.logger.error("处理数据失败: %s", e)
            return {"status": "error", "error": str(e)}

    def get_status(self) -> Dict[str, Any]:
        """获取模型状态"""
        return {
            "initialized": self._initialized,
            "component": "knowledge_graph",
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "status": "ready" if self._initialized else "not_ready"
        }

    def shutdown(self) -> bool:
        """关闭模型"""
        try:
            self.logger.info("关闭知识图谱")
            self.clear()
            self._initialized = False
            return True
        except Exception as e:
            self.logger.error("关闭知识图谱失败: %s", e)
            return False

    def add_entity(self, entity: str, attributes: Dict[str, Any]) -> bool:
        """添加实体"""
        if not self._initialized:
            self.logger.error("知识图谱未初始化")
            return False

        try:
            self.add_node(entity, attributes)
            return True

        except Exception as e:
            self.logger.error("添加实体失败: %s", e)
            return False

    def add_relation(self, source: str, relation: str, target: str) -> bool:
        if not self._initialized:
            self.logger.error("知识图谱未初始化")
            return False

        try:
            cnt = self._count_source(source, relation, target)
            tier = self._source_tier(cnt)
            conf = self.get_edge_confidence(source, relation, target)
            self.add_edge(source, target, relation, {
                "source_count": cnt,
                "tier": tier,
                "confidence": round(conf, 4),
            })
            return True

        except Exception as e:
            self.logger.error("添加关系失败: %s", e)
            return False

    def update_from_learned(self, concept_name: str = None, **kwargs) -> Dict[str, Any]:
        """
        从学习结果更新知识图谱
        
        Args:
            concept_name: 概念名称 (配置中的 concept_name 参数)
            **kwargs: 额外参数 (attributes, source, relation, target 等)
        
        Returns:
            更新结果
        """
        result = {
            "concept": concept_name,
            "added": False,
            "status": "no_op"
        }

        if concept_name is None:
            return result

        if not self._initialized:
            self.logger.error("知识图谱未初始化")
            result["status"] = "error_not_initialized"
            return result

        try:
            attributes = kwargs.get('attributes', {"source": "learning", "timestamp": 0})
            if concept_name not in self.nodes:
                self.add_node(concept_name, attributes)
                result["added"] = True
                result["status"] = "new_node_added"
                self.logger.debug("学习更新: 新增节点 '%s'", concept_name)
            else:
                self.nodes[concept_name].update(attributes)
                result["status"] = "node_updated"
                self.logger.debug("学习更新: 更新节点 '%s'", concept_name)

            self._learned_concepts.add(concept_name)

            # 自动建立关联边 (如果提供了相关参数)
            source = kwargs.get('source')
            target = kwargs.get('target')
            relation = kwargs.get('relation', 'learned_relation')
            if source and target:
                self.add_relation(source, relation, target)
                result["edge_added"] = True

        except Exception as e:
            self.logger.error("update_from_learned 失败: %s", e)
            result["status"] = f"error: {e}"

        return result

    # 自然语言查询同义词映射表（用户常用语 → KG 节点 label 关键词）
    _QUERY_SYNONYMS = {
        "你是谁": ["天道", "系统", "root"],
        "你叫什么": ["天道", "系统"],
        "自我介绍": ["天道", "系统", "root"],
        "认知": ["认知", "cognitive"],
        "意识": ["意识", "consciousness"],
        "感知": ["感知", "perception"],
        "知识图谱": ["知识图谱", "knowledge"],
        "世界模型": ["世界模型", "world"],
        "snn": ["snn", "脉冲", "spiking"],
        "transformer": ["transformer"],
        "动作": ["动作", "action"],
        "记忆": ["记忆", "memory"],
        "学习": ["学习", "learning"],
        "情感": ["情感", "emotion"],
        "语言": ["语言", "language"],
        "推理": ["推理", "reasoning"],
        "多模态": ["多模态", "multimodal"],
        "视觉": ["视觉", "vision"],
        "听觉": ["听觉", "audio"],
        "触觉": ["触觉", "touch"],
        "人工智能": ["人工智能", "AI"],
        # 2026-08-11: 图谱节点 id/label 多为英文（tiandao_root 等），
        # 补充中文 → 英文映射，让中文查询能模糊命中英文节点
        "天道": ["tiandao", "tiandao_root", "system", "root", "天道"],
        "系统": ["system", "tiandao", "sys"],
        "世界": ["world", "world_model", "世界"],
        "模型": ["model", "世界", "world"],
        "核心": ["core", "tiandao"],
        "概念": ["concept", "tiandao"],
        "图谱": ["graph", "knowledge", "图谱"],
        "引擎": ["engine", "cognitive"],
        "神经": ["snn", "neural", "spiking"],
        "脉冲": ["snn", "spiking", "脉冲"],
        "网络": ["network", "transformer"],
    }

    def _expand_query_keywords(self, query: str) -> list:
        """扩展查询关键词：同义词 + 中文分词 + 原始词"""
        q = query.strip()
        q_lower = q.lower()
        keywords = set()

        # 1. 原始查询
        keywords.add(q_lower)

        # 2. 同义词扩展
        for trigger, syns in self._QUERY_SYNONYMS.items():
            if trigger in q:
                for s in syns:
                    keywords.add(s.lower())

        # 3. 简单分词（按标点和空格切分，保留长度≥2的词）
        import re
        tokens = re.split(r'[，。？！\s,?.!\s]+', q)
        for tok in tokens:
            tok = tok.strip()
            if len(tok) >= 2:
                keywords.add(tok.lower())

        # 4. 单字符滑窗（对中文，提取2-gram）
        if len(q) >= 2:
            for i in range(len(q) - 1):
                bigram = q[i:i+2].lower()
                if not bigram.isspace():
                    keywords.add(bigram)

        return [k for k in keywords if k]

    def query(self, query: str) -> Any:
        """查询知识图谱 — 支持同义词扩展 + 模糊关键词匹配"""
        # P2-5: 防御性处理 — 如果传入 Tensor，转为字符串
        if hasattr(query, 'tolist') or hasattr(query, 'detach'):
            try:
                from common.L4_0_engines.language.tokenizer.tokenizer import get_tokenizer
                tokenizer = get_tokenizer()
                if hasattr(query, 'detach'):
                    query = query.detach()
                ids = query.cpu().tolist() if hasattr(query, 'cpu') else query.tolist()
                if isinstance(ids, list) and ids and isinstance(ids[0], list):
                    ids = ids[0]
                query = tokenizer.decode(ids) if ids else ""
                query = query.strip()
            except Exception:
                query = str(query).strip()
        if not query or not isinstance(query, str):
            return {"nodes": [], "edges": []}
        if not self._initialized:
            self.logger.error("知识图谱未初始化")
            return None

        try:
            results = []
            q = query.strip()

            # 1. 精确节点ID匹配
            if q in self.nodes:
                results.append({
                    "type": "node",
                    "id": q,
                    "attributes": self.nodes[q],
                    "edges": self.get_edges(q),
                    "match_type": "exact_node",
                })

            # 2. 精确关系类型匹配
            for (source, target, relation), attributes in self.edges.items():
                if relation == q:
                    results.append({
                        "type": "edge",
                        "source": source,
                        "target": target,
                        "relation": relation,
                        "attributes": attributes,
                        "match_type": "exact_relation",
                    })

            # 3. 关键词扩展 + 模糊匹配
            if len(results) < 5:
                keywords = self._expand_query_keywords(q)
                matched_nodes = set()
                for node_id, attrs in self.nodes.items():
                    if node_id in matched_nodes:
                        continue
                    # P2-5: 防御性转换 — node_id 和 attrs 可能是 Tensor
                    _nid = str(node_id) if hasattr(node_id, 'lower') else str(node_id.item() if hasattr(node_id, 'item') else node_id)
                    _label = attrs.get('label', '') if isinstance(attrs, dict) else None
                    _label_str = str(_label) if _label is not None else str(attrs)
                    node_label = _label_str.lower()
                    nid_lower = _nid.lower()
                    for kw in keywords:
                        if kw in nid_lower or kw in node_label:
                            matched_nodes.add(node_id)
                            results.append({
                                "type": "node",
                                "id": node_id,
                                "attributes": attrs,
                                "edges": self.get_edges(node_id),
                                "match_type": "fuzzy_node",
                            })
                            break
                    if len(results) >= 20:
                        break

            # 4. 模糊关系匹配
            if len(results) < 5:
                keywords = self._expand_query_keywords(q)
                edge_count = 0
                for (source, target, relation), attributes in self.edges.items():
                    # P2-5: 防御性转换 relation
                    _rel = str(relation) if hasattr(relation, 'lower') else str(relation.item() if hasattr(relation, 'item') else relation)
                    rel_lower = _rel.lower()
                    for kw in keywords:
                        if kw in rel_lower:
                            results.append({
                                "type": "edge",
                                "source": source,
                                "target": target,
                                "relation": relation,
                                "attributes": attributes,
                                "match_type": "fuzzy_relation",
                            })
                            edge_count += 1
                            break
                    if edge_count >= 15:
                        break

            return {
                "status": "success",
                "results": results,
                "count": len(results)
            }

        except Exception as e:
            self.logger.error("查询失败: %s", e)
            return {"status": "error", "error": str(e)}

    def get_entity_count(self) -> int:
        """获取实体数量"""
        return len(self.nodes)

    def get_edge_count(self) -> int:
        """获取边数量"""
        return len(self.edges)

    def forward(self, x):
        """前向传播（知识图谱为非神经网络组件，直接透传）"""
        return x

    # ============================================================
    # [P2-2] 知识图谱自演化机制
    # ============================================================

    # [P2-2] 中文停用词/虚词表 — 用于过滤无意义片段
    _STOPWORDS = frozenset({
        # 单字虚词
        "的", "了", "是", "在", "和", "也", "都", "就", "你", "我", "他",
        "她", "它", "们", "这", "那", "有", "无", "为", "以", "及", "或",
        "但", "而", "与", "被", "把", "让", "使", "给", "到", "从", "向",
        # 常见动词/介词（2字）
        "就是", "但是", "因为", "所以", "如果", "虽然", "可以", "能够",
        "一个", "一种", "这个", "那个", "什么", "怎么", "为什么",
        "它们", "我们", "你们", "他们", "她们", "自己", "所有",
        "已经", "正在", "将要", "曾经", "马上", "一直", "总是",
        "非常", "十分", "比较", "更加", "最", "很", "太",
        "的话", "以后", "以前", "起来", "下去", "出来", "过来",
        "不是", "不会", "不能", "不要", "没有", "无法",
        "这个", "这些", "那些", "其中", "其他", "另外",
        "一切", "一般", "一样", "一直", "一定", "只是",
        # 高频无意义片段
        "的话", "的事", "的人", "的地", "得",
    })

    # [P2-2] 常见有效概念词性后缀（用于质量筛选）
    _CONCEPT_SUFFIXES = (
        "学", "法", "器", "机", "形", "体", "性", "化", "度", "量",
        "系", "统", "论", "理", "力", "能", "元", "素", "点", "层",
        "区", "域", "场", "流", "波", "网", "络", "模", "型", "构",
        "术", "艺", "工", "具", "方", "式", "路", "径", "关", "键",
        "智", "慧", "意", "识", "知", "觉", "感", "知", "认", "知",
    )


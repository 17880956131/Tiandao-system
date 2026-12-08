# -*- coding: utf-8 -*-
"""天书系统 — 知识推理引擎

支持: 传递性推理(isa链) + 逆关系 + 属性继承 + 路径查找
与天规对接检查合规性
"""

import logging
import threading
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("tianshu.reasoning")


from common.L3_0_base import BaseModule
class ReasoningEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。ReasoningEngine(天书)是知识推理引擎，图查询+符号推理+合规检查。与L4_0_engines/cognitive/reasoning中的ReasoningEngine同名但功能不同，属于天书子系统。)

    知识推理引擎 — 图查询 + 符号推理 + 合规检查"""

    _tiandao_meta = {
        "name": "knowledge_reasoning",
        "brain_region": "prefrontal_horn",
        "brain_function": "前额叶角回 — 知识推理引擎",
        "role": "processor",
        "trainable": False,
        "call_method": "answer_query",
        "description": "传递性推理+逆关系+属性继承+路径查找",
    }

    def __init__(self, depth_limit: int = 5):
        self._depth_limit = depth_limit
        self._lock = threading.RLock()
        self._query_count: int = 0
        self._constraint_checker: Optional[Callable] = None

    def bind_constraint_checker(self, checker: Callable[[str], bool]) -> None:
        self._constraint_checker = checker

    def transitive_closure(self, entity_id: str, relation: str,
                            graph_getter: Callable,
                            max_results: int = 200) -> List[str]:
        visited: Set[str] = {entity_id}
        queue: deque[Tuple[str, int]] = deque([(entity_id, 0)])
        results: List[str] = []
        while queue:
            current, depth = queue.popleft()
            if depth > self._depth_limit:
                continue
            edges = graph_getter(current, relation)
            for target in edges:
                if target not in visited:
                    visited.add(target)
                    results.append(target)
                    queue.append((target, depth + 1))
                if len(results) >= max_results:
                    break
            if len(results) >= max_results:
                break
        return results

    def attribute_inheritance(self, entity_id: str, attribute: str,
                                graph_getter: Callable) -> Optional[Any]:
        isa_chain = self.transitive_closure(
            entity_id, "is_a", graph_getter, max_results=50)
        for parent in [entity_id] + isa_chain:
            attrs = graph_getter(parent, attribute)
            if attrs:
                return attrs[0] if isinstance(attrs, list) else attrs
        return None

    def find_path(self, start: str, end: str,
                   graph_neighbors: Callable,
                   max_depth: int = 3) -> Optional[List[str]]:
        visited: Set[str] = {start}
        queue: deque[Tuple[str, List[str]]] = deque([(start, [start])])
        while queue:
            current, path = queue.popleft()
            if len(path) > max_depth + 1:
                continue
            if current == end:
                return path
            neighbors = graph_neighbors(current)
            for neighbor in neighbors:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
        return None

    def answer_query(self, query: str,
                      entity_getter: Callable,
                      relation_getter: Callable) -> Dict[str, Any]:
        self._query_count += 1

        if self._constraint_checker:
            if not self._constraint_checker(query):
                return {"query": query, "status": "blocked",
                        "reason": "tian_gui_constraint"}

        result: Dict[str, Any] = {"query": query, "status": "answered", "results": []}

        parts = query.strip().split()
        if len(parts) >= 3 and parts[1] in ("是", "的", "有"):
            entity = parts[0]
            attr = parts[2].rstrip("？?吗")
            ent = entity_getter(entity)
            if ent:
                val = self.attribute_inheritance(entity, attr,
                                                   lambda e, r: relation_getter(e, r))
                result["results"] = [{"entity": entity, "attribute": attr,
                                       "value": val}]

        elif len(parts) >= 4 and parts[1] == "和" and parts[3] == "关系":
            start, end = parts[0], parts[2]
            path = self.find_path(start, end,
                                    lambda n: [e[0] for e in relation_getter(n)] if isinstance(relation_getter(n), list) else [])
            result["results"] = [{"path": path}] if path else []

        return result

    def get_stats(self) -> Dict[str, Any]:
        return {
            "query_count": self._query_count,
            "depth_limit": self._depth_limit,
        }

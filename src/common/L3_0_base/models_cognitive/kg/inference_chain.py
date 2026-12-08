# -*- coding: utf-8 -*-
from typing import Dict, Optional, Any, List
from dataclasses import dataclass, field
from enum import Enum
import logging

from common.L3_0_base import BaseModule


class InferenceType(Enum):
    COMPARE = "compare"
    PATH = "path"
    ATTRIBUTION = "attribution"
    REVERSE = "reverse"


@dataclass
class InferenceStep:
    step_id: int
    description: str
    query_result: Any = None
    intermediate: Dict[str, Any] = field(default_factory=dict)


from common.L2_0_tools.inference._types import InferenceResult


class KGInferenceChain(BaseModule):
    """
    知识图谱推理链 — 多步推理引擎

    四种推理模式：
    1. COMPARE    — 比较两个实体的属性，求交集、并集、差异
    2. PATH       — 查找两个实体之间的可达路径
    3. ATTRIBUTION — 推理"为什么 X 有属性 P？"
    4. REVERSE    — 反查"哪些实体有属性 P？"
    """

    def __init__(self, kg: Any, max_path_length: int = 4):
        super().__init__(name='KGInferenceChain')
        self.kg = kg
        self.max_path_length = max_path_length

    def infer(self, question: str) -> Optional[InferenceResult]:
        parsed = self._parse_question(question)
        if parsed is None:
            return None

        infer_type, entity_a, entity_b, property_hint = parsed

        if infer_type == InferenceType.COMPARE:
            return self._compare_entities(entity_a, entity_b or property_hint, question)
        elif infer_type == InferenceType.PATH:
            return self._find_path(entity_a, entity_b, question)
        elif infer_type == InferenceType.ATTRIBUTION:
            return self._attribute_reason(entity_a, property_hint, question)
        elif infer_type == InferenceType.REVERSE:
            return self._reverse_lookup(property_hint, question)

        return None

    def _parse_question(self, question: str) -> Optional[tuple]:
        q = question.strip()

        compare_keywords = ["比较", "对比", "区别", "共同点", "相同", "不同", "和", "与", "跟"]
        path_keywords = ["关系", "关联", "连接", "联系", "路径", "之间"]
        why_keywords = ["为什么", "原因", "理由", "怎么会"]
        reverse_keywords = ["哪些", "什么", "谁", "哪个"]

        has_compare = any(kw in q for kw in compare_keywords)
        has_path = any(kw in q for kw in path_keywords)
        has_why = any(kw in q for kw in why_keywords)
        has_reverse = any(kw in q for kw in reverse_keywords) and not has_compare

        entities = self._extract_entities(q)

        if has_compare and len(entities) >= 2:
            prop = self._extract_property_hint(q)
            return (InferenceType.COMPARE, entities[0], entities[1], prop)

        if has_path and len(entities) >= 2:
            return (InferenceType.PATH, entities[0], entities[1], None)

        if has_why and len(entities) >= 1:
            prop = self._extract_property_hint(q)
            return (InferenceType.ATTRIBUTION, entities[0], None, prop)

        if has_reverse or (len(entities) == 1 and self._looks_like_reverse(q)):
            prop = self._extract_property_hint(q)
            return (InferenceType.REVERSE, None, None, prop or entities[0] if entities else None)

        if len(entities) >= 2:
            prop = self._extract_property_hint(q)
            return (InferenceType.COMPARE, entities[0], entities[1], prop)

        return None

    def _extract_entities(self, question: str) -> List[str]:
        if not self.kg or not hasattr(self.kg, 'get_all_nodes'):
            return []

        all_nodes = self.kg.get_all_nodes()
        found = []
        for node in all_nodes:
            if node in question:
                found.append(node)

        found.sort(key=lambda n: -len(n))
        return found[:5]

    def _extract_property_hint(self, question: str) -> Optional[str]:
        prop_keywords = ["颜色", "味道", "形状", "大小", "重量", "速度", "温度",
                        "价格", "年龄", "人口", "首都", "面积", "高度", "深度",
                        "首都", "语言", "货币", "首都", "功能", "用途", "类型",
                        "属性", "特点", "特征", "性质", "定义"]
        for kw in prop_keywords:
            if kw in question:
                return kw
        return None

    def _looks_like_reverse(self, question: str) -> bool:
        return any(kw in question for kw in ["哪些", "什么", "谁"])

    def _compare_entities(
        self, a: str, b: Optional[str], question: str
    ) -> InferenceResult:
        steps = []
        step1 = InferenceStep(step_id=1, description=f"获取 {a} 的所有属性")
        step1.query_result = self._get_all_attributes(a)
        steps.append(step1)

        step2 = InferenceStep(step_id=2, description=f"获取 {b} 的所有属性" if b else "获取对比目标")
        step2.query_result = self._get_all_attributes(b) if b else {}
        steps.append(step2)

        attrs_a = step1.query_result or {}
        attrs_b = step2.query_result or {}

        shared = {}
        only_a = {}
        only_b = {}

        all_keys = set(attrs_a.keys()) | set(attrs_b.keys())
        for key in all_keys:
            val_a = attrs_a.get(key)
            val_b = attrs_b.get(key)
            if val_a is not None and val_b is not None:
                if str(val_a).lower() == str(val_b).lower():
                    shared[key] = val_a
                else:
                    only_a[key] = val_a
                    only_b[key] = val_b
            elif val_a is not None:
                only_a[key] = val_a
            else:
                only_b[key] = val_b

        if shared and only_a and only_b:
            conclusion = (
                f"{a}和{b}的相同点: {self._format_shared(shared)}。"
                f"{a}独有的: {self._format_diff(only_a)}。"
                f"{b}独有的: {self._format_diff(only_b)}。"
            )
            conf = 0.85
        elif shared and not only_a and not only_b:
            conclusion = f"{a}和{b}完全相同: {self._format_shared(shared)}。"
            conf = 0.9
        elif not shared and (only_a or only_b):
            conclusion = f"{a}和{b}没有共同属性。{a}: {self._format_diff(only_a)}；{b}: {self._format_diff(only_b)}。"
            conf = 0.7
        else:
            conclusion = f"无法比较{a}和{b}——至少一个实体在知识图谱中无属性记录。"
            conf = 0.2

        return InferenceResult(
            question=question,
            inference_type=InferenceType.COMPARE,
            conclusion=conclusion,
            steps=steps,
            supporting_facts=[
                {"entity": a, "attributes": attrs_a},
                {"entity": b, "attributes": attrs_b} if b else {},
            ],
            confidence=conf,
        )

    def _find_path(self, a: str, b: str, question: str) -> InferenceResult:
        steps = []
        path = self._bfs_path(a, b)

        step1 = InferenceStep(step_id=1, description=f"BFS 搜索 {a} → {b} 路径")
        step1.intermediate = {"path": path or []}
        steps.append(step1)

        if path and len(path) > 1:
            path_desc = " → ".join(path)
            conclusion = f"{a}和{b}之间可达: {path_desc}"
            conf = 0.85
        elif self._has_direct_connection(a, b):
            conclusion = f"{a}和{b}有直接关联"
            conf = 0.8
        else:
            conclusion = f"在当前知识图谱中，{a}和{b}之间没有可达路径（最大搜索深度={self.max_path_length}）"
            conf = 0.4

        return InferenceResult(
            question=question,
            inference_type=InferenceType.PATH,
            conclusion=conclusion,
            steps=steps,
            confidence=conf,
        )

    def _attribute_reason(self, entity: str, prop: Optional[str], question: str) -> InferenceResult:
        steps = []
        attrs = self._get_all_attributes(entity)

        step1 = InferenceStep(step_id=1, description=f"查询 {entity} 的所有属性")
        step1.query_result = attrs
        steps.append(step1)

        if prop and prop in attrs:
            parent_info = self._get_parent_chain(entity)
            step2 = InferenceStep(step_id=2, description=f"追溯 {entity} 的上层分类")
            step2.intermediate = {"parent_chain": parent_info}
            steps.append(step2)

            parent_text = f"（因为{entity}属于{' → '.join(parent_info)}）" if parent_info else ""
            conclusion = f"{entity}的{prop}是{attrs[prop]}。{parent_text}"
            conf = 0.7
        elif attrs:
            attr_list = ", ".join(f"{k}为{v}" for k, v in list(attrs.items())[:5])
            conclusion = f"{entity}具有以下属性: {attr_list}"
            conf = 0.5
        else:
            conclusion = f"知识图谱中没有关于{entity}的属性记录"
            conf = 0.2

        return InferenceResult(
            question=question,
            inference_type=InferenceType.ATTRIBUTION,
            conclusion=conclusion,
            steps=steps,
            confidence=conf,
        )

    def _reverse_lookup(self, prop: Optional[str], question: str) -> InferenceResult:
        steps = []
        found = []

        if prop and self.kg and hasattr(self.kg, 'get_all_nodes'):
            all_nodes = self.kg.get_all_nodes()
            for nid in all_nodes:
                node = self.kg.get_node(nid)
                if isinstance(node, dict) and prop in node:
                    found.append((nid, node[prop]))
                edges = self.kg.get_edges(nid)
                for s, t, r, a in edges:
                    if r == prop:
                        found.append((s, t))

        step1 = InferenceStep(step_id=1, description=f"反向搜索: 谁具有属性 '{prop}'")
        step1.intermediate = {"found": found[:10]}
        steps.append(step1)

        if found:
            items = "; ".join(f"{s}({v})" if len(x) == 2 else f"{x[0]}" for s, *v in [x for x in found[:10]])
            conclusion = f"具有属性'{prop}'的实体: {items}"
            conf = 0.8
        else:
            conclusion = f"知识图谱中未找到具有属性'{prop}'的实体"
            conf = 0.3

        return InferenceResult(
            question=question,
            inference_type=InferenceType.REVERSE,
            conclusion=conclusion,
            steps=steps,
            confidence=conf,
        )

    def _get_all_attributes(self, entity: str) -> Dict[str, Any]:
        if not entity or not self.kg:
            return {}

        attrs = {}
        node = self.kg.get_node(entity) if hasattr(self.kg, 'get_node') else {}
        if isinstance(node, dict):
            for k, v in node.items():
                if k not in ("confidence", "_initialized", "metadata"):
                    attrs[k] = v

        if hasattr(self.kg, 'get_edges'):
            edges = self.kg.get_edges(entity)
            for s, t, r, a in edges:
                target = t
                attrs[r] = target

        return attrs

    def _get_parent_chain(self, entity: str) -> List[str]:
        chain = []
        if not self.kg or not hasattr(self.kg, 'get_edges'):
            return chain
        edges = self.kg.get_edges(entity)
        for s, t, r, a in edges:
            if r in ("is", "属于", "IsA", "是一种", "类"):
                chain.append(t)
        return chain

    def _bfs_path(self, start: str, end: str) -> Optional[List[str]]:
        if not self.kg or not hasattr(self.kg, 'get_edges'):
            return None

        from collections import deque
        visited = {start}
        queue = deque([(start, [start])])

        while queue:
            current, path = queue.popleft()
            if len(path) > self.max_path_length:
                continue

            edges = self.kg.get_edges(current)
            for s, t, r, a in edges:
                if t == end:
                    return path + [t]
                if t not in visited:
                    visited.add(t)
                    queue.append((t, path + [t]))

        return None

    def _has_direct_connection(self, a: str, b: str) -> bool:
        if not self.kg or not hasattr(self.kg, 'get_edges'):
            return False
        edges_a = self.kg.get_edges(a)
        for s, t, r, a2 in edges_a:
            if t == b:
                return True
        return False

    def _format_shared(self, d: Dict[str, Any]) -> str:
        return "、".join(f"{k}={v}" for k, v in list(d.items())[:5])

    def _format_diff(self, d: Dict[str, Any]) -> str:
        return "、".join(f"{k}={v}" for k, v in list(d.items())[:5])


__all__ = [
    "InferenceType",
    "InferenceStep",
    "InferenceResult",
    "KGInferenceChain",
]

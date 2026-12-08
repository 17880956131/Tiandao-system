# -*- coding: utf-8 -*-
"""
初始化自动排序引擎

从 YAML 步骤声明中自动推导依赖关系, 构建 DAG, 拓扑排序,
消除人工维护阶段顺序的负担。

核心规则:
  1. 每个 step 声明 provides (产出哪些 self 属性) 和 depends_on (需要哪些 self 属性)
  2. depends_on 可从 init.args 中的 $self.xxx 引用自动推断
  3. provides 可从 attr / target / sub 映射自动推断
  4. 也可显式声明 provides / depends_on 覆盖推断结果
  5. 环形依赖被检测并报告
  6. steps 按拓扑序执行: 被依赖的先初始化

用法:
  from .init_sorter import auto_sort_steps

  sorted_steps, issues = auto_sort_steps(all_steps, existing_attributes)
  for step in sorted_steps:
      execute(step)
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from typing import Any, Dict, List, Set, Tuple, Optional

_log = logging.getLogger(__name__)


def auto_sort_steps(
    steps: List[Dict[str, Any]],
    system_attrs: Set[str],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    对初始化步骤进行拓扑排序。

    Args:
        steps: 所有步骤列表 (扁平, 不分组)
        system_attrs: TiandaoSystem 上已有的属性名集合 (如 pre_init 设置的)

    Returns:
        (sorted_steps, warnings) — 按依赖顺序排列的步骤 + 诊断信息
    """
    # ── 1. 为每个 step 推断 provides 和 depends_on ──
    step_nodes: List[_StepNode] = []
    for i, step in enumerate(steps):
        node = _StepNode(
            index=i,
            method=step.get("method", ""),
            provides=_infer_provides(step),
            depends_on=_infer_depends_on(step),
            step=step,
        )
        step_nodes.append(node)

    # ── 2. 建立 provides → node 索引 ──
    provider_map: Dict[str, int] = {}
    for node in step_nodes:
        for attr in node.provides:
            if attr in provider_map:
                _log.warning("属性 '%s' 被多个步骤提供: %s 和 %s",
                             attr, step_nodes[provider_map[attr]].method, node.method)
            else:
                provider_map[attr] = node.index

    # ── 3. 解析依赖 → 构建邻接表 ──
    adj: Dict[int, Set[int]] = defaultdict(set)
    in_degree: Dict[int, int] = {i: 0 for i in range(len(step_nodes))}
    warnings: List[str] = []

    for node in step_nodes:
        for dep_attr in node.depends_on:
            dep_attr = dep_attr.strip()
            if dep_attr in system_attrs:
                continue
            if dep_attr in provider_map:
                provider_idx = provider_map[dep_attr]
                if provider_idx != node.index:
                    adj[provider_idx].add(node.index)
            else:
                msg = (f"步骤 '{node.method}' 依赖 '{dep_attr}', "
                       f"但没有任何步骤提供且 system_attrs 中不存在")
                _log.warning(msg)
                warnings.append(msg)

    for u, neighbors in adj.items():
        for v in neighbors:
            if v not in in_degree:
                in_degree[v] = 0
            in_degree[v] += 1

    # ── 4. Kahn 拓扑排序 ──
    queue = deque([i for i in range(len(step_nodes)) if in_degree.get(i, 0) == 0])
    sorted_indices: List[int] = []

    while queue:
        u = queue.popleft()
        sorted_indices.append(u)
        for v in adj.get(u, set()):
            in_degree[v] -= 1
            if in_degree[v] == 0:
                queue.append(v)

    if len(sorted_indices) != len(step_nodes):
        unprocessed = set(range(len(step_nodes))) - set(sorted_indices)
        cycle_nodes = [step_nodes[i].method for i in unprocessed]
        msg = f"环形依赖检测到: {cycle_nodes}"
        warnings.append(msg)
        _log.warning(msg)
        for idx in unprocessed:
            sorted_indices.append(idx)

    # ── 5. 返回排序后的步骤 ──
    sorted_steps = [step_nodes[i].step for i in sorted_indices]
    return sorted_steps, warnings


class _StepNode:
    __slots__ = ("index", "method", "provides", "depends_on", "step")

    def __init__(self, index: int, method: str, provides: Set[str],
                 depends_on: Set[str], step: Dict[str, Any]):
        self.index = index
        self.method = method
        self.provides = provides
        self.depends_on = depends_on
        self.step = step


def _infer_provides(step: Dict[str, Any]) -> Set[str]:
    provides = set()
    if step.get("provides"):
        provides.update(step["provides"])
    attr = step.get("attr")
    if attr:
        provides.add(attr)
    target = step.get("target")
    if target:
        provides.add(target)
    sub = step.get("sub", {})
    if sub:
        provides.update(sub.values())
    return provides


def _infer_depends_on(step: Dict[str, Any]) -> Set[str]:
    depends = set()
    if step.get("depends_on"):
        depends.update(step["depends_on"])
    init_args = (step.get("init") or {}).get("args", {})
    for val in init_args.values():
        if isinstance(val, str) and val.startswith("$self."):
            depends.add(val[len("$self."):])
    return depends

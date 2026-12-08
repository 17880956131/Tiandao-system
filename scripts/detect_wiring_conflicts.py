# -*- coding: utf-8 -*-
"""
进程逻辑冲突检测引擎 — 分析 wiring_groups.yaml 中的隐藏冲突

检测维度：
  1. 循环依赖检测 — 接线规则形成的有向图是否有环
  2. 路径分叉检测 — 同一 source→target 是否有多条路径
  3. 算子冲突检测 — 同算子不同 method_convention 冲突
  4. 资源竞争检测 — 共享组件的并发访问冲突
  5. 优先级冲突检测 — 多规则同时激活的执行顺序冲突
  6. 懒加载冲突检测 — __getattr__ 动态导入的模块路径冲突
"""

from __future__ import annotations

import os
import sys
import yaml
from typing import Dict, List, Set, Tuple, Any
from collections import defaultdict
from dataclasses import dataclass, field

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


import logging
_logger = logging.getLogger(__name__)
def _resolve_config_path(name: str, fallback: str) -> str:
    """P327/P2' 路由优先：配置路径优先经配置路由解析，失败回退 L8 旧路径"""
    try:
        from common.L2_0_tools.config.config_router import get_config_path
        routed = get_config_path(name, required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        _logger.debug("_resolve_config_path 操作失败: %s", e)
    return fallback


_CONFIG_PATH = _resolve_config_path(
    "model_wiring_wiring_groups",
    os.path.join(_PROJECT_ROOT, "configs", "model", "wiring", "wiring_groups.yaml"),
)

SRC_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "src",
)


@dataclass
class Conflict:
    type: str
    severity: str
    rule_id: str
    source: str
    target: str
    detail: str
    suggestion: str
    affected_components: List[str] = field(default_factory=list)


@dataclass
class ConflictReport:
    total_conflicts: int
    critical: int
    warning: int
    info: int
    conflicts: List[Conflict]
    wiring_graph: Dict[str, Set[str]]
    group_overlaps: Dict[str, List[str]]


class WiringConflictDetector:

    # 九维分组类型
    _GROUP_TYPE_KEYS = [
        "functional_groups", "service_groups", "module_groups",
        "algorithm_groups", "component_groups", "business_groups",
        "system_groups", "definition_groups", "tool_groups", "class_groups",
    ]

    def __init__(self, config_path: str = _CONFIG_PATH):
        self._config_path = config_path
        self._config = {}
        self._functional_groups: Dict[str, Any] = {}
        self._wiring_rules: List[Dict[str, Any]] = []
        self._operator_map: Dict[str, Any] = {}
        self._module_groups: Dict[str, Any] = {}
        self._tool_integrations: Dict[str, Any] = {}
        self._conflicts: List[Conflict] = []
        self._groups: Dict[str, Dict[str, Any]] = {}

    def load(self) -> bool:
        if not os.path.exists(self._config_path):
            print(f"[ERROR] 配置文件不存在: {self._config_path}")
            return False

        with open(self._config_path, "r", encoding="utf-8") as f:
            self._config = yaml.safe_load(f) or {}

        self._functional_groups = self._config.get("functional_groups", {})
        self._wiring_rules = self._config.get("wiring_rules", [])
        self._operator_map = self._config.get("operator_map", {})
        self._module_groups = self._config.get("module_groups", {})
        self._tool_integrations = self._config.get("tool_integrations", {})

        # 加载七维分组
        self._groups = {}
        for key in self._GROUP_TYPE_KEYS:
            if key in self._config:
                self._groups[key] = self._config[key]

        return True

    def _build_wiring_graph(self) -> Dict[str, Set[str]]:
        graph = defaultdict(set)
        for rule in self._wiring_rules:
            source = rule["source"]
            target = rule["target"]
            if isinstance(target, list):
                for t in target:
                    graph[source].add(t)
            else:
                graph[source].add(target)
        return graph

    def _detect_cycles(self, graph: Dict[str, Set[str]]) -> List[Conflict]:
        conflicts = []
        visited = set()
        in_stack = set()

        def dfs(node: str, path: List[str]):
            if node in in_stack:
                cycle_start = path.index(node)
                cycle = path[cycle_start:] + [node]
                conflicts.append(Conflict(
                    type="循环依赖",
                    severity="CRITICAL",
                    rule_id=f"cycle_{'-'.join(cycle)}",
                    source=cycle[0],
                    target=cycle[-2],
                    detail=f"检测到循环路径: {' → '.join(cycle)}",
                    suggestion="打破循环：拆分自引用规则，或引入中介组件",
                    affected_components=cycle,
                ))
                return
            if node in visited:
                return

            visited.add(node)
            in_stack.add(node)
            path.append(node)

            for neighbor in graph.get(node, []):
                dfs(neighbor, path)

            path.pop()
            in_stack.remove(node)

        for node in graph:
            dfs(node, [])

        return conflicts

    def _detect_path_forks(self, graph: Dict[str, Set[str]]) -> List[Conflict]:
        conflicts = []
        path_count: Dict[Tuple[str, str], List[str]] = defaultdict(list)

        for rule in self._wiring_rules:
            source = rule["source"]
            targets = rule["target"] if isinstance(rule["target"], list) else [rule["target"]]
            rule_id = rule["id"]

            for target in targets:
                path_count[(source, target)].append(rule_id)

        for (source, target), rule_ids in path_count.items():
            if len(rule_ids) > 1:
                conflicts.append(Conflict(
                    type="路径分叉",
                    severity="WARNING",
                    rule_id=",".join(rule_ids),
                    source=source,
                    target=target,
                    detail=f"同一 source→target 存在 {len(rule_ids)} 条路径: {rule_ids}",
                    suggestion="合并为单一路径，或明确优先级顺序",
                    affected_components=[source, target],
                ))

        return conflicts

    def _detect_operator_conflicts(self) -> List[Conflict]:
        conflicts = []
        operator_to_rules: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for rule in self._wiring_rules:
            via = rule["via"]
            operator_to_rules[via].append(rule)

        for via, rules in operator_to_rules.items():
            if len(rules) <= 1:
                continue

            intents = {r.get("intent", "") for r in rules}
            if len(intents) > 1:
                rule_ids = [r["id"] for r in rules]
                conflicts.append(Conflict(
                    type="算子歧义",
                    severity="INFO",
                    rule_id=",".join(rule_ids),
                    source="operator_map",
                    target=via,
                    detail=f"算子组 '{via}' 用于多种意图: {intents}",
                    suggestion="评估是否需要拆分算子组，或统一意图描述",
                    affected_components=[r["source"] for r in rules],
                ))

        module_groups_by_operator: Dict[str, List[str]] = defaultdict(list)
        for name, mg in self._module_groups.items():
            op = mg.get("operator", "")
            module_groups_by_operator[op].append(name)

        for op, groups in module_groups_by_operator.items():
            if len(groups) <= 1:
                continue

            conventions = set()
            for group_name in groups:
                mg = self._module_groups[group_name]
                conventions.update(mg.get("method_convention", []))

            if len(conventions) > 3:
                conflicts.append(Conflict(
                    type="方法约定冲突",
                    severity="WARNING",
                    rule_id=f"module_groups_{op}",
                    source=op,
                    target=", ".join(groups),
                    detail=f"算子 '{op}' 关联 {len(groups)} 个模块组，方法约定多样: {conventions}",
                    suggestion="统一方法约定，或拆分算子类型",
                    affected_components=groups,
                ))

        return conflicts

    def _detect_resource_competition(self) -> List[Conflict]:
        conflicts = []

        # 检测所有分组类型的资源共享（七维分组体系）
        member_to_groups: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for group_type, groups in self._groups.items():
            for group_name, group_cfg in groups.items():
                for member in group_cfg.get("members", []):
                    member_to_groups[member].append((group_type, group_name))

        shared_members = {m: gs for m, gs in member_to_groups.items() if len(gs) > 1}

        for member, groups in shared_members.items():
            group_labels = [f"{gt}/{gn}" for gt, gn in groups]
            conflicts.append(Conflict(
                type="资源竞争",
                severity="INFO",
                rule_id=f"shared_{member}",
                source=", ".join(group_labels[:-1]),
                target=group_labels[-1],
                detail=f"组件 '{member}' 被 {len(groups)} 个分组共享: {group_labels}",
                suggestion="评估是否需要创建独立的共享层，或添加访问锁",
                affected_components=group_labels,
            ))

        # 跨分组类型共享检测
        cross_type_members: Dict[str, Set[str]] = defaultdict(set)
        for member, groups in shared_members.items():
            types = {gt for gt, _ in groups}
            if len(types) > 1:
                cross_type_members[member] = types

        for member, types in cross_type_members.items():
            severity = "WARNING" if len(types) > 3 else "INFO"
            conflicts.append(Conflict(
                type="跨组共享",
                severity=severity,
                rule_id=f"cross_type_{member}",
                source=", ".join(sorted(types)[:-1]),
                target=sorted(types)[-1],
                detail=f"组件 '{member}' 跨 {len(types)} 种分组类型共享: {sorted(types)}",
                suggestion="跨>3种分组类型时考虑按层级隔离，≤3种为多维度视图设计意图",
                affected_components=list(types),
            ))

        registry_factories: Dict[str, List[str]] = defaultdict(list)
        for name, cfg in self._tool_integrations.items():
            rf = cfg.get("registry_factory", "")
            if rf:
                registry_factories[rf].append(name)

        for rf, tools in registry_factories.items():
            if len(tools) > 1:
                conflicts.append(Conflict(
                    type="注册表冲突",
                    severity="WARNING",
                    rule_id=f"registry_{rf}",
                    source=", ".join(tools[:-1]),
                    target=tools[-1],
                    detail=f"同一 registry_factory '{rf}' 被 {len(tools)} 个工具集成使用",
                    suggestion="使用独立的注册表实例，或实现序列化访问",
                    affected_components=tools,
                ))

        return conflicts

    def _detect_lazy_import_conflicts(self) -> List[Conflict]:
        conflicts = []
        importlib_matches: List[Tuple[str, int]] = []

        import ast
        for root, dirs, files in os.walk(SRC_PATH):
            for f in files:
                if not f.endswith(".py"):
                    continue
                fp = os.path.join(root, f)
                try:
                    with open(fp, "r", encoding="utf-8") as fh:
                        tree = ast.parse(fh.read())
                    for node in ast.walk(tree):
                        if isinstance(node, ast.FunctionDef) and node.name == "__getattr__":
                            for sub in ast.walk(node):
                                if isinstance(sub, ast.Call):
                                    if isinstance(sub.func, ast.Attribute):
                                        if isinstance(sub.func.value, ast.Name):
                                            if sub.func.value.id == "importlib":
                                                rel_path = os.path.relpath(fp, SRC_PATH)
                                                importlib_matches.append((rel_path, node.lineno))
                except Exception as e:
                    _logger.debug("_detect_lazy_import_conflicts 操作失败: %s", e)

        if len(importlib_matches) > 5:
            conflicts.append(Conflict(
                type="懒加载膨胀",
                severity="INFO",
                rule_id="lazy_imports",
                source="common",
                target="多个模块",
                detail=f"发现 {len(importlib_matches)} 处 __getattr__ 懒加载模式",
                suggestion="评估是否需要统一懒加载框架，或限制使用范围",
                affected_components=[f[0] for f in importlib_matches],
            ))

        return conflicts

    def _detect_priority_conflicts(self) -> List[Conflict]:
        conflicts = []
        target_rules: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for rule in self._wiring_rules:
            targets = rule["target"] if isinstance(rule["target"], list) else [rule["target"]]
            for target in targets:
                target_rules[target].append(rule)

        for target, rules in target_rules.items():
            if len(rules) > 2:
                has_priority = all("priority" in r for r in rules)
                if has_priority:
                    priorities = [r.get("priority", 50) for r in rules]
                    if len(set(priorities)) == len(priorities):
                        continue

                rule_ids = [r["id"] for r in rules]
                conflicts.append(Conflict(
                    type="优先级冲突",
                    severity="WARNING",
                    rule_id=",".join(rule_ids),
                    source=", ".join(rule_ids),
                    target=target,
                    detail=f"目标 '{target}' 同时接收 {len(rules)} 条规则的输入，执行顺序不明确",
                    suggestion="明确优先级顺序，或合并为单一入口",
                    affected_components=rule_ids,
                ))

        return conflicts

    def _detect_pyramid_conflicts(self) -> List[Conflict]:
        conflicts = []

        # 1. 未声明层级的分组
        for group_type, groups in self._groups.items():
            for group_name, group_cfg in groups.items():
                if "pyramid_layer" not in group_cfg:
                    conflicts.append(Conflict(
                        type="未声明层级",
                        severity="WARNING",
                        rule_id=f"pyramid_undefined_{group_type}_{group_name}",
                        source=group_type,
                        target=group_name,
                        detail=f"分组 '{group_type}/{group_name}' 未声明 pyramid_layer",
                        suggestion="添加 pyramid_layer 字段（1-6）",
                        affected_components=[f"{group_type}/{group_name}"],
                    ))

        # 2. 成员越界检测（成员层级超过分组层级超过1层）
        for group_type, groups in self._groups.items():
            for group_name, group_cfg in groups.items():
                group_layer = group_cfg.get("pyramid_layer", 0)
                if group_layer == 0:
                    continue

                members = group_cfg.get("members", [])
                for member in members:
                    member_layer = self._get_member_layer(member)
                    if member_layer > group_layer + 1:
                        conflicts.append(Conflict(
                            type="成员越界",
                            severity="WARNING",
                            rule_id=f"pyramid_member_{member}",
                            source=f"{group_type}/{group_name}(L{group_layer})",
                            target=f"{member}(L{member_layer})",
                            detail=f"成员 '{member}'(L{member_layer}) 超过分组层级 L{group_layer} 超过1层以上",
                            suggestion="将成员移至更高层级的分组，或调整分组层级",
                            affected_components=[member],
                        ))
                    elif member_layer > group_layer:
                        conflicts.append(Conflict(
                            type="成员越界",
                            severity="INFO",
                            rule_id=f"pyramid_member_{member}",
                            source=f"{group_type}/{group_name}(L{group_layer})",
                            target=f"{member}(L{member_layer})",
                            detail=f"成员 '{member}'(L{member_layer}) 超过分组层级 L{group_layer}（1层，编排层承上启下为正常设计）",
                            suggestion="如为编排层设计可保持，超过1层以上需调整",
                            affected_components=[member],
                        ))

        # 3. 跨层分组检测（成员层级跨度 > 3 才 WARNING，跨度2-3为INFO）
        for group_type, groups in self._groups.items():
            for group_name, group_cfg in groups.items():
                members = group_cfg.get("members", [])
                if len(members) < 2:
                    continue

                layers = [self._get_member_layer(m) for m in members]
                if layers:
                    min_layer = min(layers)
                    max_layer = max(layers)
                    span = max_layer - min_layer
                    if span > 3:
                        conflicts.append(Conflict(
                            type="跨层分组",
                            severity="WARNING",
                            rule_id=f"pyramid_span_{group_type}_{group_name}",
                            source=group_type,
                            target=group_name,
                            detail=f"分组 '{group_name}' 成员层级跨度 {span}（L{min_layer}-L{max_layer}）",
                            suggestion="拆分分组，减少层级跨度（建议≤3）",
                            affected_components=[group_name],
                        ))
                    elif span > 2:
                        conflicts.append(Conflict(
                            type="跨层分组",
                            severity="INFO",
                            rule_id=f"pyramid_span_{group_type}_{group_name}",
                            source=group_type,
                            target=group_name,
                            detail=f"分组 '{group_name}' 成员层级跨度 {span}（L{min_layer}-L{max_layer}）",
                            suggestion="编排层跨2-3层为正常设计，超过3层需评估",
                            affected_components=[group_name],
                        ))

        # 4. 纵向反向依赖（wiring_rules 中 source 层级 < target 层级）
        for rule in self._wiring_rules:
            source_layer = self._get_rule_layer(rule["source"])
            targets = rule["target"] if isinstance(rule["target"], list) else [rule["target"]]

            for target in targets:
                target_layer = self._get_rule_layer(target)

                if source_layer == 0 or target_layer == 0:
                    continue

                if source_layer < target_layer:
                    conflicts.append(Conflict(
                        type="纵向反向依赖",
                        severity="CRITICAL",
                        rule_id=f"pyramid_up_{rule['id']}",
                        source=f"{rule['source']}(L{source_layer})",
                        target=f"{target}(L{target_layer})",
                        detail=f"规则 {rule['id']} 违反金字塔方向: {rule['source']}(L{source_layer}) → {target}(L{target_layer})",
                        suggestion="调整 source 和 target，确保上层→下层的单向依赖",
                        affected_components=[rule["source"], target],
                    ))

        return conflicts

    def _get_member_layer(self, member_path: str) -> int:
        """根据成员路径推断金字塔层级"""
        if member_path.startswith("common.L1_"):
            return 1
        elif member_path.startswith("common.L2_"):
            return 2
        elif member_path.startswith("common.L3_"):
            return 3
        elif member_path.startswith("common.L4_"):
            return 4
        elif member_path.startswith("common.L5_"):
            return 5
        elif member_path.startswith("systems."):
            return 6
        return 0

    def _get_rule_layer(self, group_name: str) -> int:
        """根据分组名查找金字塔层级"""
        for group_type, groups in self._groups.items():
            if group_name in groups:
                return groups[group_name].get("pyramid_layer", 0)
        return 0

    def detect(self) -> ConflictReport:
        self._conflicts = []

        graph = self._build_wiring_graph()

        self._conflicts.extend(self._detect_cycles(graph))
        self._conflicts.extend(self._detect_path_forks(graph))
        self._conflicts.extend(self._detect_operator_conflicts())
        self._conflicts.extend(self._detect_resource_competition())
        self._conflicts.extend(self._detect_lazy_import_conflicts())
        self._conflicts.extend(self._detect_priority_conflicts())
        self._conflicts.extend(self._detect_pyramid_conflicts())

        critical = sum(1 for c in self._conflicts if c.severity == "CRITICAL")
        warning = sum(1 for c in self._conflicts if c.severity == "WARNING")
        info = sum(1 for c in self._conflicts if c.severity == "INFO")

        member_to_groups = defaultdict(list)
        for group_name, group_cfg in self._functional_groups.items():
            for member in group_cfg.get("members", []):
                member_to_groups[member].append(group_name)
        group_overlaps = {m: gs for m, gs in member_to_groups.items() if len(gs) > 1}

        return ConflictReport(
            total_conflicts=len(self._conflicts),
            critical=critical,
            warning=warning,
            info=info,
            conflicts=self._conflicts,
            wiring_graph=dict(graph),
            group_overlaps=group_overlaps,
        )

    def print_report(self, report: ConflictReport):
        print("=" * 80)
        print("  进程逻辑冲突检测报告")
        print("=" * 80)
        print(f"\n[摘要]")
        print(f"  总冲突数: {report.total_conflicts}")
        print(f"  CRITICAL: {report.critical}")
        print(f"  WARNING:  {report.warning}")
        print(f"  INFO:     {report.info}")

        # 七维分组统计
        print(f"\n[七维分组统计]")
        for key in self._GROUP_TYPE_KEYS:
            groups = self._groups.get(key, {})
            if groups:
                print(f"  {key}: {len(groups)} 个分组")

        print(f"\n[接线图]")
        for source, targets in report.wiring_graph.items():
            print(f"  {source} → {', '.join(sorted(targets))}")

        if report.group_overlaps:
            print(f"\n[组件共享分析]")
            for member, groups in sorted(report.group_overlaps.items()):
                print(f"  {member}: {', '.join(groups)}")

        if report.conflicts:
            print(f"\n[冲突详情]")
            for i, conflict in enumerate(report.conflicts, 1):
                print(f"\n  [{i}] [{conflict.severity}] {conflict.type}")
                print(f"     规则: {conflict.rule_id}")
                print(f"     源:   {conflict.source}")
                print(f"     目标: {conflict.target}")
                print(f"     详情: {conflict.detail}")
                print(f"     建议: {conflict.suggestion}")
                if conflict.affected_components:
                    print(f"     影响: {', '.join(conflict.affected_components)}")

        print("\n" + "=" * 80)


def _print_graph(report: ConflictReport):
    print("接线图拓扑（DOT 格式）:")
    print("digraph WiringGraph {")
    for source, targets in report.wiring_graph.items():
        for target in targets:
            print(f'    "{source}" -> "{target}";')
    print("}")


def _filter_conflicts(report: ConflictReport, conflict_type: str) -> List[Conflict]:
    return [c for c in report.conflicts if c.type.lower() == conflict_type.lower()]


def _print_auto_fix_suggestions(report: ConflictReport):
    critical_conflicts = [c for c in report.conflicts if c.severity == "CRITICAL"]
    warning_conflicts = [c for c in report.conflicts if c.severity == "WARNING"]
    
    print("\n[自动修复建议]")
    
    if not critical_conflicts and not warning_conflicts:
        print("  无冲突，配置已符合规范。")
        return

    if critical_conflicts:
        print(f"\n  🚨 CRITICAL 级冲突 ({len(critical_conflicts)} 个)")
        for i, conflict in enumerate(critical_conflicts, 1):
            print(f"\n  [{i}] 冲突类型: {conflict.type}")
            print(f"     规则: {conflict.rule_id}")
            print(f"     详情: {conflict.detail}")
            
            if conflict.type == "循环依赖":
                print(f"\n     🔧 建议修复方案:")
                print(f"        1. 打开 configs/model/wiring/wiring_groups.yaml")
                print(f"        2. 找到规则 '{conflict.rule_id}'")
                print(f"        3. 修改 target 为中介组件（如 'execution'）")
                print(f"        4. 添加 priority 字段声明执行顺序")
                print(f"\n     示例:")
                print(f"        - id: {conflict.rule_id}")
                print(f"          source: {conflict.source}")
                print(f"          target: execution  # 改为中介组件")
                print(f"          via: invoke")
                print(f"          priority: 50")
                
            elif conflict.type == "纵向反向依赖":
                print(f"\n     🔧 建议修复方案:")
                print(f"        1. 打开 configs/model/wiring/wiring_groups.yaml")
                print(f"        2. 找到规则 '{conflict.rule_id}'")
                print(f"        3. 调整 source 和 target，确保上层→下层的单向依赖")
                print(f"        4. 添加 pyramid_direction: down 字段")
                print(f"\n     示例:")
                print(f"        - id: {conflict.rule_id}")
                print(f"          source: knowledge_service  # L5 服务层")
                print(f"          target: cognition_core     # L4 模块层")
                print(f"          via: fuse")
                print(f"          priority: 30")
                print(f"          pyramid_direction: down")
                
            else:
                print(f"\n     🔧 建议修复方案:")
                print(f"        {conflict.suggestion}")

    if warning_conflicts:
        print(f"\n  ⚠️ WARNING 级冲突 ({len(warning_conflicts)} 个)")
        for i, conflict in enumerate(warning_conflicts, 1):
            print(f"\n  [{i}] 冲突类型: {conflict.type}")
            print(f"     规则: {conflict.rule_id}")
            print(f"     详情: {conflict.detail}")
            
            if conflict.type == "成员越界":
                source_info = conflict.source
                target_info = conflict.target
                print(f"\n     🔧 建议修复方案:")
                print(f"        选项 A: 提升分组层级")
                print(f"           打开 configs/model/wiring/wiring_groups.yaml")
                print(f"           找到分组 '{source_info.split('(')[0]}'")
                print(f"           将 pyramid_layer 从 L{source_info[-1]} 提升到 L{target_info[-1]}")
                print(f"\n        选项 B: 移除成员")
                print(f"           从分组中移除成员 '{target_info.split('(')[0]}'")
                print(f"           将其移至对应层级的分组")
                
            elif conflict.type == "未声明层级":
                group_info = conflict.source.split("/")
                print(f"\n     🔧 建议修复方案:")
                print(f"        1. 打开 configs/model/wiring/wiring_groups.yaml")
                print(f"        2. 找到分组 '{group_info[1]}'")
                print(f"        3. 添加 pyramid_layer 字段（根据分组类型：L1-L6）")
                print(f"\n     示例:")
                print(f"        {group_info[1]}:")
                print(f"          name: {group_info[1].replace('_', ' ').title()}")
                print(f"          pyramid_layer: 4  # 模块层")
                
            elif conflict.type == "跨层分组":
                print(f"\n     🔧 建议修复方案:")
                print(f"        1. 打开 configs/model/wiring/wiring_groups.yaml")
                print(f"        2. 找到分组 '{conflict.target}'")
                print(f"        3. 按层级拆分成员到不同分组")
                
            elif conflict.type == "跨组共享":
                print(f"\n     🔧 建议修复方案:")
                print(f"        1. 评估是否为设计意图（多维度视图）")
                print(f"        2. 如果是设计意图，保持现状")
                print(f"        3. 如果不是，创建独立共享层或添加访问锁")
                
            elif conflict.type == "注册表冲突":
                print(f"\n     🔧 建议修复方案:")
                print(f"        1. 使用独立的注册表实例")
                print(f"        2. 或实现序列化访问")
                
            else:
                print(f"\n     🔧 建议修复方案:")
                print(f"        {conflict.suggestion}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="接线逻辑冲突检测引擎")
    parser.add_argument("--strict", action="store_true",
                        help="CI 模式：CRITICAL > 0 则退出 1")
    parser.add_argument("--graph", action="store_true",
                        help="输出接线图拓扑（DOT 格式）")
    parser.add_argument("--type", type=str, default="",
                        help="仅检测指定类型冲突（cycle/fork/operator/resource/priority/lazy/pyramid）")
    parser.add_argument("--fix", action="store_true",
                        help="生成自动修复建议")
    parser.add_argument("--config", type=str, default=_CONFIG_PATH,
                        help="配置文件路径")
    args = parser.parse_args()

    detector = WiringConflictDetector(config_path=args.config)
    if not detector.load():
        sys.exit(1)

    report = detector.detect()

    if args.graph:
        _print_graph(report)
        sys.exit(0)

    if args.fix:
        _print_auto_fix_suggestions(report)
        if report.critical > 0:
            sys.exit(1)
        sys.exit(0)

    if args.type:
        type_map = {
            "cycle": "循环依赖",
            "fork": "路径分叉",
            "operator": "算子歧义",
            "resource": "资源竞争",
            "priority": "优先级冲突",
            "lazy": "懒加载膨胀",
            "pyramid": "纵向反向依赖",
            "pyramid_undefined": "未声明层级",
            "pyramid_member": "成员越界",
            "pyramid_span": "跨层分组",
        }
        target_type = type_map.get(args.type.lower(), args.type)
        filtered = _filter_conflicts(report, target_type)
        if filtered:
            print(f"检测到 {len(filtered)} 个 '{target_type}' 冲突:")
            for c in filtered:
                print(f"  - {c.rule_id}: {c.detail}")
            if any(c.severity == "CRITICAL" for c in filtered):
                sys.exit(1)
        else:
            print(f"未检测到 '{target_type}' 冲突")
        sys.exit(0)

    detector.print_report(report)

    if report.critical > 0:
        print(f"\n⚠️  存在 {report.critical} 个 CRITICAL 级冲突，请优先修复")
        sys.exit(1 if args.strict else 0)
    elif report.warning > 0:
        print(f"\nℹ️  存在 {report.warning} 个 WARNING 级冲突，建议评估")
        sys.exit(0 if not args.strict else 0)
    else:
        print(f"\n✅  未检测到严重冲突")
        sys.exit(0)


if __name__ == "__main__":
    main()

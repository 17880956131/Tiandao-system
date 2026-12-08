# -*- coding: utf-8 -*-
"""
接线组加载器 — 配置驱动接线，替代硬编码连接文件

消费 configs/model/wiring/wiring_groups.yaml，把「功能组 + 模块组 + 接线规则」
解析为可执行的接线动作，全部委托给 connectors 的通用算子（encode/fuse/invoke）。

核心保证（对齐连接治理规则）：
  - 接线图(WHO→WHO) 来自 YAML，不在 Python 硬编码
  - 变换逻辑(HOW) 复用 connectors 已登记算子，不新造
  - 新增连接 = 改 YAML 加一条 wiring_rule，不新建 bridge.py/adapter.py

用法：
    loader = WiringGroupLoader()
    loader.load()
    # 按规则接线：把 source 组实例连到 target 组
    result = loader.wire("perception_to_cognition",
                         source_instances={...}, state={...})
"""

from __future__ import annotations

import os
import logging
from typing import Dict, Any, List, Optional, Callable, Tuple
from dataclasses import dataclass, field
from copy import deepcopy

from .ops.encode import encode_instances
from .ops.fuse import fuse_mean, fuse_weighted
from .ops.invoke import invoke_component, invoke_chain

_logger = logging.getLogger("wiring_group_loader")

def _resolve_config_path(config_name: str, fallback_rel: str) -> str:
    """P327: 配置路径优先走智能配置路由，路由不可用时降级为项目内相对路径（L8 不崩）"""
    try:
        from common.L2_0_tools.config.config_router import get_config_path
        routed = get_config_path(config_name, required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        _logger.warning("_resolve_config_path 操作失败: %s", e)
    _project_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
    )
    return os.path.join(_project_root, *fallback_rel.split("/"))


_CONFIG_PATH = _resolve_config_path(
    "model_wiring_wiring_groups",
    "configs/model/wiring/wiring_groups.yaml",
)

# 算子名 → 可调用（唯一登记处，与 YAML operator_map 对应）
_OPERATOR_REGISTRY: Dict[str, Callable] = {
    "encode_instances": encode_instances,
    "fuse_mean": fuse_mean,
    "fuse_weighted": fuse_weighted,
    "invoke_component": invoke_component,
    "invoke_chain": invoke_chain,
}

# operator_map 的组名 → 默认算子可调用
_GROUP_OPERATOR: Dict[str, Callable] = {
    "transform": encode_instances,
    "fuse": fuse_mean,
    "invoke": invoke_component,
    "invoke_chain": invoke_chain,
    "registry": invoke_component,
}


@dataclass
class WiringRule:
    """单条接线规则"""
    id: str
    source: str
    target: Any            # str 或 List[str]
    via: str               # 算子组名（transform/fuse/invoke/...）
    intent: str = ""
    priority: int = 50     # 优先级，数值越小越先执行
    pyramid_direction: str = "down"  # down / same / up / any（v1.1 声明式方向）
    pyramid_rationale: str = ""       # pyramid_direction=up 时必填

    def targets(self) -> List[str]:
        if isinstance(self.target, list):
            return self.target
        return [self.target]


@dataclass
class FunctionalGroup:
    name: str
    chinese: str = ""
    brain_analogy: str = ""
    domains: List[str] = field(default_factory=list)
    members: List[str] = field(default_factory=list)
    default_operator: str = "invoke"


# 九维分组类型注册表
_GROUP_TYPE_KEYS = [
    "functional_groups",
    "service_groups",
    "module_groups",
    "algorithm_groups",
    "component_groups",
    "business_groups",
    "system_groups",
    "definition_groups",
    "tool_groups",
    "class_groups",
]


class WiringGroupLoader:
    """接线组加载器（配置驱动，单例可选）

    支持九维分组体系：
      functional_groups, module_groups, algorithm_groups,
      component_groups, business_groups, system_groups,
      definition_groups, tool_groups, class_groups
    """

    def __init__(self, config_path: Optional[str] = None):
        self._path = os.path.abspath(config_path or _CONFIG_PATH)
        self._functional_groups: Dict[str, FunctionalGroup] = {}
        self._module_groups: Dict[str, Dict[str, Any]] = {}
        self._wiring_rules: Dict[str, WiringRule] = {}
        self._operator_map: Dict[str, Dict[str, Any]] = {}
        self._loaded = False
        # 七维分组存储
        self._groups: Dict[str, Dict[str, Dict[str, Any]]] = {
            key: {} for key in _GROUP_TYPE_KEYS
        }

    def _deep_merge(self, base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
        """深度合并两个字典"""
        result = deepcopy(base)
        for key, value in overlay.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            elif key in result and isinstance(result[key], list) and isinstance(value, list):
                result[key] = result[key] + value
            else:
                result[key] = value
        return result

    def load(self) -> int:
        """从 YAML 加载接线组配置（支持多文件索引驱动加载）

        Returns:
            加载的接线规则数量
        """
        import yaml

        if not os.path.exists(self._path):
            _logger.error("接线组配置不存在: %s", self._path)
            return 0

        with open(self._path, "r", encoding="utf-8") as f:
            master_cfg = yaml.safe_load(f) or {}

        self._operator_map = master_cfg.get("operator_map", {})

        config_dir = os.path.dirname(self._path)

        groups_index = master_cfg.get("groups_index", [])
        if groups_index:
            _logger.info("检测到多文件配置模式，从 %d 个子文件加载", len(groups_index))
            merged_cfg = {}
            for entry in groups_index:
                sub_path = entry.get("path", "")
                if not sub_path:
                    continue
                full_path = os.path.join(config_dir, sub_path)
                if not os.path.exists(full_path):
                    _logger.warning("子配置文件不存在，跳过: %s", full_path)
                    continue
                with open(full_path, "r", encoding="utf-8") as f:
                    sub_cfg = yaml.safe_load(f) or {}
                # 若子配置是列表，包装为 {wiring_rules: [...]}
                if isinstance(sub_cfg, list):
                    sub_cfg = {"wiring_rules": sub_cfg}
                merged_cfg = self._deep_merge(merged_cfg, sub_cfg)
                _logger.debug("加载子配置: %s", sub_path)
        else:
            _logger.info("单文件配置模式")
            merged_cfg = master_cfg

        for name, gcfg in (merged_cfg.get("functional_groups") or {}).items():
            self._functional_groups[name] = FunctionalGroup(
                name=name,
                chinese=gcfg.get("chinese", ""),
                brain_analogy=gcfg.get("brain_analogy", ""),
                domains=gcfg.get("domains", []),
                members=gcfg.get("members", []),
                default_operator=gcfg.get("default_operator", "invoke"),
            )

        self._module_groups = merged_cfg.get("module_groups", {})

        for group_key in _GROUP_TYPE_KEYS:
            if group_key in merged_cfg:
                self._groups[group_key] = merged_cfg[group_key]

        for rule_cfg in (merged_cfg.get("wiring_rules") or []):
            rule = WiringRule(
                id=rule_cfg["id"],
                source=rule_cfg["source"],
                target=rule_cfg["target"],
                via=rule_cfg["via"],
                intent=rule_cfg.get("intent", ""),
                priority=rule_cfg.get("priority", 50),
                pyramid_direction=rule_cfg.get("pyramid_direction", "down"),
                pyramid_rationale=rule_cfg.get("pyramid_rationale", ""),
            )
            self._wiring_rules[rule.id] = rule

        self._composition_groups = merged_cfg.get("composition_groups", {})
        self._sinking_declarations = merged_cfg.get("sinking_declarations", [])
        self._tool_integrations = merged_cfg.get("tool_integrations", {})

        self._loaded = True
        total_groups = sum(len(g) for g in self._groups.values())
        _logger.info(
            "接线组加载完成: %d 功能组, %d 模块组, %d 接线规则, "
            "%d 其他分组(算法/组件/业务/系统/定义/工具/类)",
            len(self._functional_groups),
            len(self._module_groups),
            len(self._wiring_rules),
            total_groups - len(self._functional_groups) - len(self._module_groups),
        )
        return len(self._wiring_rules)

    def resolve_operator(self, via: str) -> Optional[Callable]:
        """把算子组名解析为可调用（唯一解析入口）"""
        return _GROUP_OPERATOR.get(via)

    def wire(self, rule_id: str,
             source_instances: Optional[Dict[str, Any]] = None,
             state: Optional[Dict[str, Any]] = None,
             **kwargs) -> Dict[str, Any]:
        """按接线规则执行一次接线（委托给通用算子）

        Args:
            rule_id: wiring_rules 中的规则 id
            source_instances: 源功能组的组件实例字典
            state: 运行时状态字典
            **kwargs: 透传给算子的额外参数

        Returns:
            {"rule": id, "via": 算子组, "ok": bool, "result": ..., "error": ...}
        """
        if not self._loaded:
            self.load()

        rule = self._wiring_rules.get(rule_id)
        if rule is None:
            return {"rule": rule_id, "ok": False, "error": "未知接线规则"}

        op = self.resolve_operator(rule.via)
        if op is None:
            return {"rule": rule_id, "via": rule.via, "ok": False,
                    "error": "算子组 %s 未登记" % rule.via}

        src = source_instances or {}
        st = state if state is not None else {}

        try:
            if rule.via == "transform":
                result = op(instances=src, state=st, **kwargs)
            elif rule.via == "fuse":
                vectors = kwargs.pop("vectors", list(st.get("encoded", {}).values()))
                result = op(vectors=vectors, **kwargs)
            elif rule.via in ("invoke", "registry"):
                method = kwargs.pop("method", "run")
                name = kwargs.pop("name", next(iter(src), ""))
                result = op(src, name, method, state=st, **kwargs)
            elif rule.via == "invoke_chain":
                chain = kwargs.pop("chain", [])
                result = op(src, chain, state=st)
            else:
                return {"rule": rule_id, "via": rule.via, "ok": False,
                        "error": "不支持的算子组"}

            return {"rule": rule_id, "via": rule.via, "ok": True,
                    "result": result, "targets": rule.targets()}
        except Exception as e:
            _logger.debug("接线 %s 执行失败: %s", rule_id, e)
            return {"rule": rule_id, "via": rule.via, "ok": False, "error": str(e)}

    # ── 查询接口 ──

    def list_functional_groups(self) -> Dict[str, FunctionalGroup]:
        if not self._loaded:
            self.load()
        return dict(self._functional_groups)

    def list_module_groups(self) -> Dict[str, Dict[str, Any]]:
        if not self._loaded:
            self.load()
        return dict(self._module_groups)

    def list_wiring_rules(self) -> Dict[str, WiringRule]:
        if not self._loaded:
            self.load()
        return dict(self._wiring_rules)

    def validate(self) -> Dict[str, Any]:
        """校验配置自洽性：规则引用的功能组/服务组/组合组存在、算子组已登记"""
        if not self._loaded:
            self.load()

        errors: List[str] = []
        # 合法组名 = 功能组 + 服务组 + 其他分组 + 组合组
        group_names = set(self._functional_groups.keys())
        for key in _GROUP_TYPE_KEYS:
            group_names.update(self._groups.get(key, {}).keys())
        if hasattr(self, '_composition_groups'):
            group_names.update(self._composition_groups.keys())
        else:
            self.load_composition_groups()
            group_names.update(self._composition_groups.keys())

        for rid, rule in self._wiring_rules.items():
            sources = [rule.source] if isinstance(rule.source, str) else rule.source
            for s in sources:
                if s not in group_names:
                    errors.append("规则 %s 的 source '%s' 不是已知组" % (rid, s))
            for t in rule.targets():
                if t not in group_names:
                    errors.append("规则 %s 的 target '%s' 不是已知组" % (rid, t))
            if self.resolve_operator(rule.via) is None:
                errors.append("规则 %s 的算子组 '%s' 未登记" % (rid, rule.via))

        return {
            "ok": len(errors) == 0,
            "functional_groups": len(self._functional_groups),
            "module_groups": len(self._module_groups),
            "wiring_rules": len(self._wiring_rules),
            "composition_groups": len(self._composition_groups),
            "other_groups": {
                key: len(self._groups.get(key, {}))
                for key in _GROUP_TYPE_KEYS
                if key not in ("functional_groups", "module_groups")
            },
            "errors": errors,
        }

    # ──────────────────────────────────────────
    #  智能路由查询 — 七维分组体系
    # ──────────────────────────────────────────

    def get_group(self, group_type: str, name: str) -> Optional[Dict[str, Any]]:
        """按分组类型和名称查询分组配置"""
        if not self._loaded:
            self.load()
        return self._groups.get(group_type, {}).get(name)

    def list_groups(self, group_type: Optional[str] = None) -> Dict[str, List[str]]:
        """列出所有分组（或指定类型的分组）"""
        if not self._loaded:
            self.load()
        if group_type:
            return {group_type: list(self._groups.get(group_type, {}).keys())}
        return {
            key: list(groups.keys())
            for key, groups in self._groups.items()
            if groups
        }

    def find_group_by_member(self, member_path: str) -> List[Tuple[str, str]]:
        """反向查找：给定成员路径，返回所属的所有分组 (type, name)"""
        if not self._loaded:
            self.load()
        results = []
        for group_type, groups in self._groups.items():
            for group_name, group_cfg in groups.items():
                members = group_cfg.get("members", [])
                if member_path in members:
                    results.append((group_type, group_name))
        return results

    def smart_route(
        self,
        source: str,
        target_group_type: str,
        target_group_name: str,
        intent: str = "",
    ) -> Optional[WiringRule]:
        """智能路由：从源到目标分组生成最优接线规则"""
        if not self._loaded:
            self.load()

        target_group = self.get_group(target_group_type, target_group_name)
        if not target_group:
            return None

        # 使用目标分组的默认算子
        default_op = target_group.get("default_operator", "invoke")

        # 生成路由规则
        rule_id = f"route_{source}_to_{target_group_name}"

        # [v1.1] 智能推断方向：根据目标分组的金字塔层级声明式设置
        source_layer = self.get_layer_by_member(source) if source else 0
        target_layer = target_group.get("pyramid_layer", 0)

        if source_layer > target_layer:
            direction = "down"
        elif source_layer == target_layer:
            direction = "same"
        else:
            direction = "up"

        return WiringRule(
            id=rule_id,
            source=source,
            target=target_group_name,
            via=default_op,
            intent=intent or f"智能路由: {source} → {target_group_type}/{target_group_name}",
            priority=50,
            pyramid_direction=direction,
            pyramid_rationale=(
                f"智能路由自动推断: {source}(L{source_layer}) → "
                f"{target_group_name}(L{target_layer})"
            ) if direction == "up" else "",
        )

    # ──────────────────────────────────────────
    #  金字塔层级查询与方向校验
    # ──────────────────────────────────────────

    def get_pyramid_layer(self, group_type: str, group_name: str) -> int:
        """获取分组的金字塔层级"""
        if not self._loaded:
            self.load()
        group = self.get_group(group_type, group_name)
        return group.get("pyramid_layer", 0)

    def get_layer_by_member(self, member_path: str) -> int:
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

    def infer_pyramid_direction(
        self, source_group_type: str, source_group_name: str,
        target_group_type: str, target_group_name: str
    ) -> str:
        """推断接线方向：down=上层→下层, same=同层, up=下层→上层"""
        source_layer = self.get_pyramid_layer(source_group_type, source_group_name)
        target_layer = self.get_pyramid_layer(target_group_type, target_group_name)

        if source_layer > target_layer:
            return "down"
        elif source_layer == target_layer:
            return "same"
        else:
            return "up"

    def validate_pyramid_direction(self) -> Dict[str, Any]:
        """校验接线规则的金字塔方向"""
        if not self._loaded:
            self.load()

        errors = []
        warnings = []

        for rule in self._wiring_rules.values():
            source_layer = 0
            target_layer = 0

            for group_type in _GROUP_TYPE_KEYS:
                if self._groups.get(group_type, {}).get(rule.source):
                    source_layer = self.get_pyramid_layer(group_type, rule.source)
                    break

            if isinstance(rule.target, list):
                for tgt in rule.target:
                    for group_type in _GROUP_TYPE_KEYS:
                        if self._groups.get(group_type, {}).get(tgt):
                            target_layer = self.get_pyramid_layer(group_type, tgt)
                            break
                    if source_layer < target_layer:
                        errors.append(
                            f"规则 {rule.id} 违反金字塔方向: "
                            f"{rule.source}(L{source_layer}) → {tgt}(L{target_layer})"
                        )
            else:
                for group_type in _GROUP_TYPE_KEYS:
                    if self._groups.get(group_type, {}).get(rule.target):
                        target_layer = self.get_pyramid_layer(group_type, rule.target)
                        break

                if source_layer < target_layer:
                    errors.append(
                        f"规则 {rule.id} 违反金字塔方向: "
                        f"{rule.source}(L{source_layer}) → {rule.target}(L{target_layer})"
                    )

        return {
            "ok": not errors,
            "errors": errors,
            "warnings": warnings,
        }

    def validate_pyramid_direction_v2(self) -> Dict[str, Any]:
        """[v1.1] 基于 wiring_rule 显式声明的 pyramid_direction 校验接线方向。

        校验规则：
          - pyramid_direction=up 时必须提供 pyramid_rationale 说明为何向上调用合理
          - pyramid_direction=up 且有 rationale 时产生 warning（提示需审核）
          - pyramid_direction 不在 [down, same, up, any] 中时报错

        与旧版 v1.0 的区别：
          - 旧版从分组的 pyramid_layer 字段自动推断（不生效，全返回 0）
          - 新版从规则自身显式声明的 pyramid_direction 字段校验

        Returns:
            {"ok": bool, "errors": [str], "warnings": [str], "stats": {...}}
        """
        if not self._loaded:
            self.load()

        errors: List[str] = []
        warnings: List[str] = []
        _valid_directions = {"down", "same", "up", "any"}

        for rule in self._wiring_rules.values():
            direction = rule.pyramid_direction  # 默认 "down"
            rationale = rule.pyramid_rationale

            if direction not in _valid_directions:
                errors.append(
                    f"规则 {rule.id} 的 pyramid_direction='{direction}' 无效，"
                    f"必须是 {_valid_directions} 之一"
                )
                continue

            if direction == "up" and not rationale:
                errors.append(
                    f"规则 {rule.id} 声明了 pyramid_direction: up "
                    f"但未提供 pyramid_rationale（必须说明为何向上调用是合理的）"
                )
            elif direction == "up":
                warnings.append(
                    f"规则 {rule.id} 从下层流向上层 "
                    f"({rule.source} → {rule.target})。理由: {rationale}"
                )

        return {
            "ok": not errors,
            "errors": errors,
            "warnings": warnings,
            "stats": {
                "total_rules": len(self._wiring_rules),
                "direction_down": sum(1 for r in self._wiring_rules.values() if r.pyramid_direction == "down"),
                "direction_same": sum(1 for r in self._wiring_rules.values() if r.pyramid_direction == "same"),
                "direction_up": sum(1 for r in self._wiring_rules.values() if r.pyramid_direction == "up"),
                "direction_any": sum(1 for r in self._wiring_rules.values() if r.pyramid_direction == "any"),
            },
        }

    # ──────────────────────────────────────────
    #  组合组（composition_groups）
    # ──────────────────────────────────────────

    def load_composition_groups(self) -> Dict[str, Dict[str, Any]]:
        """加载 composition_groups 段（如果还没加载）"""
        if not self._loaded:
            self.load()
        if not hasattr(self, '_composition_groups'):
            self._composition_groups = {}
        return self._composition_groups

    def list_composition_groups(self) -> Dict[str, Dict[str, Any]]:
        """列出所有组合组"""
        if not hasattr(self, '_composition_groups'):
            self.load_composition_groups()
        return dict(self._composition_groups)

    def get_composition(self, name: str) -> Optional[Dict[str, Any]]:
        """获取单个组合组定义"""
        if not hasattr(self, '_composition_groups'):
            self.load_composition_groups()
        return self._composition_groups.get(name)

    def expand_composition(self, name: str, _depth: int = 0) -> List[Dict[str, str]]:
        """递归展开组合组为原子成员列表（group / integration）

        返回: [{"type": "group"|"integration", "name": "..."} ...]
        """
        if _depth > 10:
            _logger.warning("组合组 %s 展开深度超过 10，可能存在循环", name)
            return []

        comp = self.get_composition(name)
        if not comp:
            return []

        result: List[Dict[str, str]] = []
        for item in comp.get("combines", []):
            if "group" in item:
                result.append({"type": "group", "name": item["group"]})
            elif "integration" in item:
                result.append({"type": "integration", "name": item["integration"]})
            elif "composition" in item:
                result.extend(self.expand_composition(
                    item["composition"], _depth + 1))
        return result

    def activate_composition(self, name: str) -> Dict[str, Any]:
        """激活组合组 = 按顺序激活其包含的所有组+集成

        返回: {成员名: 激活结果}
        """
        members = self.expand_composition(name)
        results: Dict[str, Any] = {}

        for member in members:
            mtype = member["type"]
            mname = member["name"]

            if mtype == "integration":
                try:
                    from .tool_integration import get_tool_integration_loader
                    results[mname] = get_tool_integration_loader().activate(mname)
                except Exception as e:
                    results[mname] = {"ok": False, "error": str(e)[:120]}
            elif mtype == "group":
                results[mname] = {
                    "ok": True,
                    "type": "group",
                    "note": "功能组/服务组为静态配置，无需激活"
                }

        return results

    def get_composition_routes(self, name: str) -> Dict[str, str]:
        """获取组合组内所有集成的意图路由聚合

        把组合组内每个集成的 intent.routes 聚合为一个字典，
        可用于能力域级别的意图路由注册。

        返回: {intent_name: tool_name}
        """
        members = self.expand_composition(name)
        routes: Dict[str, str] = {}

        for member in members:
            if member["type"] != "integration":
                continue
            mname = member["name"]
            try:
                from .tool_integration import get_tool_integration_loader
                loader = get_tool_integration_loader()
                if not loader._loaded:
                    loader.load()
                spec = loader._integrations.get(mname, {})
                intent = spec.get("intent", {})
                r = intent.get("routes", {})
                routes.update(r)
            except Exception as e:
                _logger.warning("get_composition_routes 操作失败: %s", e)

        return routes

    def register_composition_routes(self, name: str) -> Dict[str, Any]:
        """注册组合组级意图路由

        把组合组内所有集成的意图路由聚合后，
        统一注册到 AgentOrchestrator 的 _config_intent_routes 中。
        """
        routes = self.get_composition_routes(name)
        if not routes:
            return {"ok": True, "routes": 0, "note": "无可聚合的路由"}

        try:
            from .tool_integration import get_tool_integration_loader
            loader = get_tool_integration_loader()
            # 使用 register_intent 注册聚合路由
            comp = self.get_composition(name)
            intent_name = name  # 组合组名作为意图名
            keywords = comp.get("description", "").split() if comp else []
            loader.register_intent(intent_name, keywords, routes)
            return {"ok": True, "routes": len(routes), "intent": intent_name}
        except Exception as e:
            return {"ok": False, "error": str(e)[:120]}

    # ──────────────────────────────────────────
    #  下沉声明（sinking_declarations）
    # ──────────────────────────────────────────

    def list_sinking_declarations(self) -> List[Dict[str, Any]]:
        """列出所有下沉声明"""
        if not hasattr(self, '_sinking_declarations'):
            self.load_composition_groups()
        return list(self._sinking_declarations)

    def get_sinking_by_status(self, status: str) -> List[Dict[str, Any]]:
        """按状态过滤下沉声明（done/pending/skip）"""
        return [
            d for d in self.list_sinking_declarations()
            if any(
                c.get("status") == status
                for c in d.get("candidates", [])
            )
        ]

    def get_sinking_stats(self) -> Dict[str, int]:
        """下沉声明统计"""
        done = pending = skip = 0
        for decl in self.list_sinking_declarations():
            for c in decl.get("candidates", []):
                s = c.get("status", "")
                if s == "done":
                    done += 1
                elif s == "pending":
                    pending += 1
                elif s == "skip":
                    skip += 1
        return {"done": done, "pending": pending, "skip": skip}


_loader_singleton: Optional[WiringGroupLoader] = None


def get_wiring_group_loader() -> WiringGroupLoader:
    """获取接线组加载器单例（自动加载配置）"""
    global _loader_singleton
    if _loader_singleton is None:
        _loader_singleton = WiringGroupLoader()
        _loader_singleton.load()
    return _loader_singleton


__all__ = [
    "WiringGroupLoader",
    "WiringRule",
    "FunctionalGroup",
    "get_wiring_group_loader",
    "_GROUP_TYPE_KEYS",
]

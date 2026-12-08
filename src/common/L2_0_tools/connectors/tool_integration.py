# -*- coding: utf-8 -*-
"""
工具集成加载器 — 配置驱动，替代 research/*/integration.py 硬编码

消费 configs/model/wiring/wiring_groups.yaml 的 tool_integrations 段：
  把「某算法工具集的方法 → 注册为 ToolSpec + 更新意图路由」这类接线，
  从散落的同构 integration.py 文件，收敛为一份配置 + 一个加载器。

设计（对齐连接治理）：
  - 接线图(WHO→WHO/注册哪些工具) 来自 YAML，不在 Python 硬编码
  - 变换逻辑(target 取值) 用统一 DSL 解析，复用 invoke 精神
  - 新增工具集成 = 改 YAML 加一个 tool_integrations 条目，不新建 integration.py

安全性：
  - load() 只读配置，绝不 import 算法源（永远安全）
  - activate() 才真正 import + 注册，全程 try/except 容错（缺依赖跳过）
"""

from __future__ import annotations

import os
import logging
import importlib
from typing import Any, Dict, List, Optional, Callable

from common.L1_0_definitions.strict_init import handle_init_error
_logger = logging.getLogger("tool_integration_loader")

def _resolve_config_path(config_name: str, fallback_rel: str) -> str:
    """P327: 配置路径优先走智能配置路由，路由不可用时降级为项目内相对路径（L8 不崩）"""
    try:
        from common.L2_0_tools.config.config_router import get_config_path
        routed = get_config_path(config_name, required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:  # noqa: BLE001
        handle_init_error("tool_integration", e, logger=_logger)
        _logger.debug("_resolve_config_path 操作失败: %s", e)
    _project_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
    )
    return os.path.join(_project_root, *fallback_rel.split("/"))


_CONFIG_PATH = _resolve_config_path(
    "model_wiring_wiring_groups",
    "configs/model/wiring/wiring_groups.yaml",
)


def _load_symbol(dotted: str) -> Any:
    """解析 'pkg.mod:func' 或 'pkg.mod.attr' 为可调用/对象"""
    if ":" in dotted:
        mod_path, attr = dotted.split(":", 1)
    else:
        mod_path, attr = dotted.rsplit(".", 1)
    mod = importlib.import_module(mod_path)
    return getattr(mod, attr)


def _resolve_target(context: Dict[str, Any], target: str) -> Any:
    """按取值 DSL 从 context 求值。

    支持：
      "orchestrator.get_progress()"   → 属性链 + 末段无参调用
      "registry.stats"                → 属性链取值
      "orchestrator._checkpoints.stats" → 多级属性链
    """
    call = target.endswith("()")
    path = target[:-2] if call else target
    parts = path.split(".")

    obj = context.get(parts[0])
    if obj is None:
        raise KeyError("context 无绑定名: %s" % parts[0])

    for seg in parts[1:]:
        obj = getattr(obj, seg)

    if call and callable(obj):
        obj = obj()
    return obj


def _make_handler(context: Dict[str, Any], target: str) -> Callable:
    """把 target 包装为 ToolSpec.handler（延迟求值）"""
    def handler(**kwargs):
        return _resolve_target(context, target)
    return handler


class ToolIntegrationLoader:
    """工具集成加载器（配置驱动，单例可选）"""

    def __init__(self, config_path: Optional[str] = None):
        self._path = os.path.abspath(config_path or _CONFIG_PATH)
        self._integrations: Dict[str, Dict[str, Any]] = {}
        self._loaded = False

    def load(self) -> int:
        """只读加载配置（不 import 任何算法源）"""
        import yaml
        if not os.path.exists(self._path):
            _logger.error("接线配置不存在: %s", self._path)
            return 0
        with open(self._path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        self._integrations = cfg.get("tool_integrations", {}) or {}
        self._loaded = True
        _logger.info("工具集成配置加载: %d 个集成", len(self._integrations))
        return len(self._integrations)

    def list_integrations(self) -> List[str]:
        if not self._loaded:
            self.load()
        return list(self._integrations.keys())

    def activate(self, name: str) -> Dict[str, Any]:
        """激活一个工具集成：import 源 → 调 factory → 注册工具（容错）"""
        if not self._loaded:
            self.load()

        spec = self._integrations.get(name)
        if spec is None:
            return {"name": name, "ok": False, "error": "未知集成"}

        # 1. 注册目标（ToolRegistry）
        try:
            reg = _load_symbol(spec["registry_factory"])()
        except Exception as e:  # noqa: BLE001
            handle_init_error("tool_integration", e, logger=_logger)
            return {"name": name, "ok": False, "error": "registry_factory 失败: %s" % e}

        # 2. 算法源工厂（返回实例，绑定到 context）
        context: Dict[str, Any] = {}
        try:
            produced = _load_symbol(spec["source_factory"])()
        except Exception as e:  # noqa: BLE001
            handle_init_error("tool_integration", e, logger=_logger)
            return {"name": name, "ok": False, "error": "source_factory 失败: %s" % e}

        names = spec.get("factory_returns", [])
        if len(names) == 1:
            context[names[0]] = produced
        else:
            try:
                for n, v in zip(names, produced):
                    context[n] = v
            except Exception as e:  # noqa: BLE001
                handle_init_error("tool_integration", e, logger=_logger)
                context[names[0]] = produced

        # 2b. 额外算法源（可选，多源集成用）
        for extra in spec.get("extra_sources", []) or []:
            try:
                context[extra["bind"]] = _load_symbol(extra["factory"])()
            except Exception as e:  # noqa: BLE001
                handle_init_error("tool_integration", e, logger=_logger)
                _logger.debug("额外源 %s 加载失败: %s", extra.get("bind"), e)

        # registry 也可作为 target 上下文
        context.setdefault("registry", reg)

        # 3. 逐个注册工具
        from common.L4_0_engines.research.claw.tool.system import ToolSpec, PermissionLevel

        registered, skipped = [], []
        for tool in spec.get("tools", []):
            if tool.get("requires_params"):
                skipped.append(tool["name"])   # 含入参/自定义逻辑，保留算法侧
                continue
            try:
                handler = _make_handler(context, tool["target"])
                reg.register(ToolSpec(
                    name=tool["name"],
                    description=tool.get("description", ""),
                    permission=getattr(PermissionLevel, tool.get("permission", "READ_ONLY")),
                    category=spec.get("category", name),
                    parameters=tool.get("parameters", {}),
                    handler=handler,
                ))
                registered.append(tool["name"])
            except Exception as e:  # noqa: BLE001
                handle_init_error("tool_integration", e, logger=_logger)
                _logger.debug("注册工具 %s 失败: %s", tool.get("name"), e)
                skipped.append(tool.get("name"))

        # 4. 意图路由（可选，容错）
        intent_ok = self._apply_intent(spec.get("intent"))

        return {
            "name": name, "ok": True,
            "registered": registered,
            "skipped_requires_params": skipped,
            "intent": intent_ok,
        }

    def _apply_intent(self, intent: Optional[Dict[str, Any]]) -> bool:
        if not intent:
            return False
        try:
            from common.L4_1_models.cognitive.codegraph.context import IntentRouter
            IntentRouter.INTENT_PATTERNS.update({
                intent["name"]: [("关键词", 0.88, intent.get("keywords", []))],
            })

            # 意图→工具路由（幂等 monkey-patch，多集成共存安全）
            routes = intent.get("routes")
            if routes:
                from common.L4_0_engines.research.claw.tool.system import AgentOrchestrator
                if not hasattr(AgentOrchestrator, '_config_intent_routes'):
                    AgentOrchestrator._config_intent_routes = {}
                AgentOrchestrator._config_intent_routes.update(routes)

                if not hasattr(AgentOrchestrator, '_orig_intent_map'):
                    AgentOrchestrator._orig_intent_map = AgentOrchestrator._intent_to_tool
                    _orig = AgentOrchestrator._orig_intent_map

                    def _routed_intent_to_tool(self, intent_name: str):
                        cfg_routes = getattr(type(self), '_config_intent_routes', {})
                        if intent_name in cfg_routes:
                            return cfg_routes[intent_name]
                        return _orig(self, intent_name)

                    AgentOrchestrator._intent_to_tool = _routed_intent_to_tool

            return True
        except Exception as e:  # noqa: BLE001
            handle_init_error("tool_integration", e, logger=_logger)
            _logger.debug("意图路由更新失败: %s", e)
            return False

    def activate_all(self) -> Dict[str, Any]:
        """激活全部集成（容错，返回汇总）"""
        if not self._loaded:
            self.load()
        return {n: self.activate(n) for n in self._integrations}

    def register_intent(self, name: str, keywords: List[str],
                        routes: Optional[Dict[str, str]] = None) -> bool:
        """只注册意图路由（不注册工具），用于混合集成场景。

        混合集成 = monkey-patch + 工具注册 + 意图路由。
        工具注册和 monkey-patch 保留在 Python 中，
        但意图路由可以统一到配置框架管理。
        """
        return self._apply_intent({
            "name": name,
            "keywords": keywords,
            "routes": routes or {},
        })

    def validate(self) -> Dict[str, Any]:
        """只读校验配置自洽性（不激活）"""
        if not self._loaded:
            self.load()
        errors: List[str] = []
        for name, spec in self._integrations.items():
            for key in ("registry_factory", "source_factory", "tools"):
                if key not in spec:
                    errors.append("集成 %s 缺字段 %s" % (name, key))
        return {
            "ok": len(errors) == 0,
            "integrations": len(self._integrations),
            "errors": errors,
        }


_singleton: Optional[ToolIntegrationLoader] = None


def get_tool_integration_loader() -> ToolIntegrationLoader:
    """获取工具集成加载器单例（自动加载配置）"""
    global _singleton
    if _singleton is None:
        _singleton = ToolIntegrationLoader()
        _singleton.load()
    return _singleton


__all__ = [
    "ToolIntegrationLoader",
    "get_tool_integration_loader",
]

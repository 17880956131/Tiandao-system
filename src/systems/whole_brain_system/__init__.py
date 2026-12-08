# -*- coding: utf-8 -*-
"""全脑认知系统主包 (WholeBrainSystem) — 中性规范入口

[架构-品牌分离] 本目录是规范入口（arch_name: WholeBrainSystem）。
品牌层 systems.tiandao（天道）仅作向后兼容再导出薄壳。

提供稳定的对外接口，内部模块可任意重构而不影响调用方。

核心机制：
  1. 版本代理 — 环境变量 MODEL_VERSION 控制实际加载的模块版本
  2. 稳定入口 — 外部代码永远使用 from systems.whole_brain_system import xxx，不依赖内部路径
  3. 延迟加载 — 只在首次访问时导入，避免启动时加载全部模块

使用方式：
  from systems.whole_brain_system import loop       # → UnifiedPerceptionLoop 单例
  from systems.whole_brain_system import kg_builder # → KGSelfBuilder
  from systems.whole_brain_system import code_verify  # → CodeVerifier

版本切换：
  $env:MODEL_VERSION="v2"  # PowerShell
  或 python switch_version.py v2
"""
import logging
import importlib
import os
from common.L1_0_definitions.brand import get_env_var
from common.L1_0_definitions.version import get_version_info

logger = logging.getLogger(__name__)

from common.L1_0_definitions.version import VERSION as __version__, SHORT_VERSION as __short_version__, CODENAME as __codename__
__author__ = "WholeBrain System"


# ═══════════════════════════════════════════════════════════════
# 版本管理 — 环境变量驱动，内部路径可任意重构
# ═══════════════════════════════════════════════════════════════

ACTIVE_VERSION = get_env_var("MODEL_VERSION", "").strip()

_STABLE_MAP = {
    "kg_builder":               "common.L4_0_engines.knowledge.graph.kg.self.builder_builder",
    "kg_learner":               "common.L4_0_engines.knowledge.graph.kg.learner",
    "kg_explorer":              "common.L4_0_engines.knowledge.graph.kg.active.explorer",
    "kg_generator":             "common.L4_0_engines.knowledge.graph.kg.open.generator",
    "adaptive_attention":       "common.L4_0_engines.cognitive.attention.adaptive.frequency.attention",
    "code_verifier":            "common.L4_0_engines.infra.code.verifier",
    "knowledge_graph":          "common.L3_0_base.models_cognitive.kg.graph",
    "api_registry":             "common.L4_0_engines.knowledge.api.endpoint.registry",
    "weight_registry":          "common.L2_0_tools.modeling.weights.weight_registry",
    "reflection_engine":        "common.L3_0_base.models_cognitive.reflection_engine",
    "self_improver":            "common.L4_0_engines.evolution.self_improve.self.improve",
    "execution_guard":          "common.L4_0_engines.pipelines.execution.guard",
}

_STABLE_CLASS_MAP = {
    "kg_builder":               "KGSelfBuilder",
    "kg_learner":               "KGLearner",
    "kg_explorer":              "KGActiveExplorer",
    "kg_generator":             "KGOpenGenerator",
    "adaptive_attention":       "AdaptiveFrequencyAttention",
    "code_verifier":            "CodeVerifier",
    "plugin_manager":           "PluginManager",
    "knowledge_graph":          "KnowledgeGraph",
    "api_registry":             "APIRegistry",
    "weight_registry":          "WeightRegistry",
    "reflection_engine":        "ReflectionEngine",
    "self_improver":            "AutoVerifier",
    "execution_guard":          "ExecutionGuard",
}

_CACHE: dict = {}


def _resolve_module(stable_name: str) -> str:
    if ACTIVE_VERSION:
        versioned = "whole_brain_system.versions.%s.%s" % (ACTIVE_VERSION, stable_name)
        try:
            importlib.import_module(versioned)
            return versioned
        except ImportError:
            logger.debug("版本 %s 不存在模块 %s，使用默认路径", ACTIVE_VERSION, stable_name)
    return _STABLE_MAP.get(stable_name, "")


def _get_class(stable_name: str):
    if stable_name in _CACHE:
        return _CACHE[stable_name]

    mod_path = _resolve_module(stable_name)
    cls_name = _STABLE_CLASS_MAP.get(stable_name, "")
    if not mod_path or not cls_name:
        return None

    try:
        mod = importlib.import_module(mod_path)
        cls = getattr(mod, cls_name)
        _CACHE[stable_name] = cls
        return cls
    except Exception as e:
        logger.warning("加载 %s 失败: %s", stable_name, e)
        return None


# ═══════════════════════════════════════════════════════════════
# 稳定入口 (外部代码永远使用这些名称)
# ═══════════════════════════════════════════════════════════════

__all__ = [
    "kg_builder",
    "kg_learner",
    "kg_explorer",
    "kg_generator",
    "adaptive_attention",
    "code_verifier",
    "plugin_manager",
    "knowledge_graph",
    "api_registry",
    "weight_registry",
    "reflection_engine",
    "self_improver",
    "execution_guard",
    "get_version",
    "get_manifest",
    "MID",
]


def __getattr__(name: str):
    if name in ("get_version", "get_manifest"):
        if name == "version":
            return _get_version
        return _get_manifest

    if name == "MID":
        return _MID()

    if name in _STABLE_CLASS_MAP:
        cls = _get_class(name)
        if cls is not None:
            return cls
        raise AttributeError(
            "whole_brain_system.%s 不可用 (版本=%s, 路径=%s)" % (
                name, ACTIVE_VERSION or "default",
                _STABLE_MAP.get(name, "?")))

    raise AttributeError("whole_brain_system 没有属性 '%s'" % name)


# ═══════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════

def _get_version() -> dict:
    return get_version_info()


def _get_manifest() -> dict:
    return {
        "version": __version__,
        "version": ACTIVE_VERSION or "default",
        "stable_entries": list(_STABLE_CLASS_MAP.keys()),
        "module_count": len(_STABLE_MAP),
        "cached": len(_CACHE),
    }


class _MID:
    CORE = "common.L5_0_core"
    CORE_SECURITY = "common.L5_0_core.security"
    MODELS = "common.L4_1_models"
    MODELS_COGNITIVE = "common.L4_1_models.cognitive"

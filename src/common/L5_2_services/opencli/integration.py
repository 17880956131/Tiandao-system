from __future__ import annotations
# -*- coding: utf-8 -*-
"""OpenCLI 模式集成 — 已降解为薄壳（接线数据化）

原本这里硬编码了 OpenCLI 工具集的注册接线。该接线属 A 类（连接型），
已按双轨方案提取到配置：

  接线元数据 → configs/model/wiring/wiring_integrations.yaml 的 tool_integrations.opencli
  执行逻辑   → common.L2_0_tools.connectors.ToolIntegrationLoader

本文件仅保留向后兼容的函数入口，全部委托给中央接线加载器。
详见 docs/design/WIRING_AB_DUAL_TRACK_OPTIMIZATION.md
"""

from common.L2_0_tools.connectors import get_tool_integration_loader

from .runtime.runtime import (
    TypedError, ExitCode, ErrorSeverity,
    ModuleDef, ModuleMode, DualModeAdapter,
    ManifestCache, LifecycleHookBus, HookEvent,
    OutputFormatter, OutputFormat,
    OpenCLIPatternsEngine, get_opencli_engine,
    ModuleConnectError, ModuleAuthError,
    EmptyOutputError, TimeoutError, AdapterLoadError,
)

_NAME = "opencli"


def apply_all_opencli_integrations():
    """兼容旧接口 — 委托配置驱动加载器激活 opencli 工具集成"""
    return get_tool_integration_loader().activate(_NAME)


def register_opencli_tools():
    """兼容旧接口 — 委托加载器（等价于 activate 的注册部分）"""
    return get_tool_integration_loader().activate(_NAME)


def upgrade_intent_router_for_opencli():
    """兼容旧接口 — 委托加载器（intent 路由由配置自动注册）"""
    return get_tool_integration_loader().activate(_NAME)


def register_agent_tools():
    """兼容旧接口 — 转发到 agents 集成模块"""
    from common.L4_0_engines.agents.integration import register_agent_tools as _register
    return _register()


if __name__ == "__main__":
    print("OpenCLI 集成（配置驱动）")
    for k, v in apply_all_opencli_integrations().items():
        print(f"  {k}: {v}")

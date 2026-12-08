# -*- coding: utf-8 -*-
"""public-apis API知识库集成 — 已降解为薄壳（接线数据化）

原本这里硬编码了 API知识库工具集的注册接线（ToolSpec handler=lambda +
IntentRouter monkey-patch）。该接线属 A 类（连接型），已按双轨方案提取到配置：

  接线元数据 → configs/model/wiring/wiring_groups.yaml 的 tool_integrations.api_kb
  执行逻辑   → common.L2_0_tools.connectors.ToolIntegrationLoader

本文件仅保留向后兼容的函数入口，全部委托给中央接线加载器。
详见 docs/design/WIRING_AB_DUAL_TRACK_OPTIMIZATION.md
"""

from __future__ import annotations

from common.L2_0_tools.connectors import get_tool_integration_loader

_NAME = "api_kb"


def apply_all_api_kb_integrations():
    """兼容旧接口 — 委托配置驱动加载器激活 api_kb 工具集成"""
    return get_tool_integration_loader().activate(_NAME)


def register_api_kb_tools():
    """兼容旧接口 — 委托加载器（等价于 activate 的注册部分）"""
    return get_tool_integration_loader().activate(_NAME)


def upgrade_intent_router_for_api():
    """兼容旧接口 — 委托加载器（intent 路由由配置自动注册）"""
    return get_tool_integration_loader().activate(_NAME)


if __name__ == "__main__":
    print("public-apis 知识库集成（配置驱动）")
    for k, v in apply_all_api_kb_integrations().items():
        print(f"  {k}: {v}")

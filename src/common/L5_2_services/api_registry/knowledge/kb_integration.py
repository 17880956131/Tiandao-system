# -*- coding: utf-8 -*-
"""public-apis API知识库集成 — 已降解为薄壳（接线数据化）

原本这里硬编码了 API知识库工具集的注册接线（ToolSpec handler=lambda +
IntentRouter monkey-patch）。该接线属 A 类（连接型），已按双轨方案提取到配置：

  接线元数据 → configs/model/wiring/wiring_groups.yaml 的 tool_integrations.api_kb
  执行逻辑   → common.L2_0_tools.connectors.ToolIntegrationLoader
  正本入口   → common.L5_2_services.api.kb.integration

本文件仅保留向后兼容的桩函数入口。
详见 docs/design/WIRING_AB_DUAL_TRACK_OPTIMIZATION.md
"""
from __future__ import annotations


def register_kb_integrations(): pass

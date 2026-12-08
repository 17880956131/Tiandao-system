# -*- coding: utf-8 -*-
"""Shannon 健壮编排引擎集成 — 已降解为薄壳（接线数据化）

原本这里硬编码了 Shannon 工具集的注册接线（继承 BaseToolIntegrator + 手写
register + 意图路由）。该接线属 A 类（连接型），已按双轨方案提取到配置：

  接线元数据 → configs/model/wiring/wiring_groups.yaml 的 tool_integrations.shannon
  执行逻辑   → common.L2_0_tools.connectors.ToolIntegrationLoader

本文件仅保留向后兼容的函数入口，全部委托给中央接线加载器。
详见 docs/design/WIRING_AB_DUAL_TRACK_OPTIMIZATION.md
"""

from __future__ import annotations

from common.L2_0_tools.connectors import get_tool_integration_loader

_NAME = "shannon"


def apply_all_shannon_integrations():
    """兼容旧接口 — 委托配置驱动加载器激活 shannon 工具集成"""
    return get_tool_integration_loader().activate(_NAME)


def register_shannon_tools():
    """兼容旧接口 — 委托加载器（等价于 activate 的注册部分）"""
    return get_tool_integration_loader().activate(_NAME)


if __name__ == "__main__":
    print("Shannon 集成（配置驱动）")
    for k, v in apply_all_shannon_integrations().items():
        print(f"  {k}: {v}")

# -*- coding: utf-8 -*-
"""Claw-Code 模式集成 — 混合薄壳（可配置接线数据化 + 自定义算法逻辑保留）

按双轨方案，本文件的接线拆成两部分：

  【可配置化 → 已提取到配置】
    工具注册(agent_status/permission_check/...) + 意图路由
    → configs/model/wiring/wiring_integrations.yaml 的 tool_integrations.claw
    → 由 common.L2_0_tools.connectors.ToolIntegrationLoader 驱动

  【不可配置化 → 保留在本文件】
    upgrade_nl_router_with_agent: NL路由集成（含自定义格式化逻辑）
    upgrade_safety_base: SafetyBase + PermissionPipeline 集成（monkey-patch）
    build_agent_system_prompt: 系统提示词构建（含自定义规则注入）

详见 docs/design/WIRING_AB_DUAL_TRACK_OPTIMIZATION.md
"""
from __future__ import annotations

import sys, os, time, json
from typing import Any, Dict, List, Optional, Tuple

from common.L2_0_tools.connectors import get_tool_integration_loader
from common.L4_0_engines.research.claw.tool.system import (
    ToolRegistry, ToolSpec, PermissionPipelineTool, PermissionLevel,
    AgentOrchestrator, PromptBuilder, SandboxRunner,
    register_core_tools, get_default_registry, get_default_agent,
)
from common.L1_0_definitions.version import VERSION
from common.L4_1_models.cognitive.codegraph.context import IntentRouterContext, get_world_kg
from common.L3_0_base.immutable.safety.base import ImmutableSafetyBase
import logging
_logger = logging.getLogger(__name__)

_NAME = "claw"


def register_claw_tools():
    """兼容旧接口 — 工具注册委托配置驱动加载器"""
    return get_tool_integration_loader().activate(_NAME)


# ═══════════════════════════════════════════════════════
# 保留的自定义算法逻辑（不可配置化部分）
# ═══════════════════════════════════════════════════════

def upgrade_nl_router_with_agent():
    """NL路由集成 — 自定义算法逻辑（含格式化与意图路由编排）"""

    registry = get_default_registry()
    agent = AgentOrchestrator(registry, registry._permission)
    intent_router = IntentRouterContext(get_world_kg())

    def route_with_agent(text: str) -> dict:
        intent, confidence, context = intent_router.route(text)
        agent_result = agent.run_task(
            intent=intent,
            params={"text": text} if intent in ("general", "chat") else {},
            context={"user_text": text, "graph_context": context}
        )
        if agent_result.get("ok"):
            results_text = agent_result.get("summary", "OK")
            return {
                "type": intent,
                "text": f"[{intent}] {results_text}",
                "confidence": confidence,
                "iterations": agent_result.get("iterations", 1),
                "tools_called": [r["tool"] for r in agent_result.get("results", [])],
            }
        else:
            return {
                "type": "general",
                "text": agent_result.get("error", "处理失败"),
                "confidence": 0.3,
                "error": agent_result.get("error", ""),
            }

    return route_with_agent, agent, intent_router


def upgrade_safety_base():
    """SafetyBase + PermissionPipeline 集成 — 自定义算法逻辑（monkey-patch）"""

    pipeline = PermissionPipelineTool(default_level=PermissionLevel.WORKSPACE)
    orig_check = ImmutableSafetyBase.check_generation_allowed

    def safety_pre_hook(tool_name: str, params: dict) -> dict:
        if tool_name in ("execute_code", "write_file", "physics_simulate"):
            if not hasattr(safety_pre_hook, '_base'):
                return {"blocked": False}
            base = safety_pre_hook._base
            if not base._finalized:
                return {"blocked": False}
            try:
                allowed = base.check_generation_allowed(
                    depth=1, meta={"tool": tool_name, "params": str(params)[:100]})
                if not allowed:
                    return {"blocked": True, "reason": "SafetyBase阻止高风险操作"}
            except Exception as e:
                _logger.warning("safety_pre_hook 执行失败: %s", e)
        return {"blocked": False}

    pipeline.add_pre_hook(safety_pre_hook)

    def audit_check_generation_allowed(self, depth: int = 1, bypass_reason: str = "",
                                       meta: dict = None):
        result = orig_check(self, depth, bypass_reason, meta or {})
        pipeline._audit_log.append({
            "action": "safetybase_check",
            "tool": (meta or {}).get("tool", "unknown"),
            "depth": depth,
            "allowed": result,
            "time": time.time(),
        })
        return result

    ImmutableSafetyBase.check_generation_allowed = audit_check_generation_allowed
    return pipeline


def build_agent_system_prompt():
    """系统提示词构建 — 自定义算法逻辑（含天道特定规则注入）"""
    pb = PromptBuilder(agent_name="天道认知矩阵", version=f"v{VERSION}")
    pb.add_rule("不可破坏三大公理: 生存>优化>创造")
    pb.add_rule("所有输出需经过 TripleEvaluator KG/TF/NN 三线评估")
    pb.add_rule("认知状态 (能量/注意力/熵) 实时同步")
    pb.add_rule("图知识引擎 (GraphEngine) 优先于硬编码字典")
    pb.add_instruction_file("rules.md", """# 天道运行规则
1. 安全第一: ImmutableSafetyBase 不可篡改
2. 认知透明: 每次操作前检查认知三轴
3. 模块路由: 先用 IntentRouter 识图, 再用 Agent 执行
4. 双端同步: PC/手机自动配对, WebSocket 实时同步
5. 传感器: 手机端摄像头+麦克风+触摸数据传回服务器处理
""")
    return pb


# ═══════════════════════════════════════════════════════
# 一键集成
# ═══════════════════════════════════════════════════════
def apply_all_claw_integrations():
    """一键集成 — 配置驱动工具/意图 + 保留的自定义集成逻辑"""
    results = {}

    activation = register_claw_tools()
    results["claw_tools"] = activation.get("ok", False)
    results["claw_intent"] = activation.get("intent", False)

    try:
        upgrade_nl_router_with_agent()
        results["nl_router_agent"] = True
    except Exception as e:
        results["nl_router_agent"] = str(e)[:60]

    try:
        upgrade_safety_base()
        results["safety_pipeline"] = True
    except Exception as e:
        results["safety_pipeline"] = str(e)[:60]

    try:
        build_agent_system_prompt()
        results["prompt_builder"] = True
    except Exception as e:
        results["prompt_builder"] = str(e)[:60]

    reg = get_default_registry()
    results["tool_registry"] = reg.stats["registered"] >= 10

    return results


if __name__ == "__main__":
    print("Claw-Code 集成（配置驱动 + 自定义集成逻辑）")
    print("=" * 60)
    res = apply_all_claw_integrations()
    for k, v in res.items():
        print(f"  {k:<25s} {'OK' if v is True else 'FAIL: ' + str(v)[:40]}")

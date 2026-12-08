# -*- coding: utf-8 -*-
"""GenericAgent 模式集成 — A类接线型（配置驱动降解后）

接线模式: 注册调度
保留原因: 含复杂handler（工具注册、会话记忆包装），非纯接线可配置化

接线元数据 → configs/model/wiring/wiring_groups.yaml 的 tool_integrations.self_improvement
执行逻辑   → common.L2_0_tools.connectors.ToolIntegrationLoader

保留在本文件（复杂集成逻辑，非纯接线）：
  - register_self_improvement_tools  (含复杂 handler，保留 Python 实现)
  - wrap_chat_with_memory             (Flask/async 包装逻辑)

A类降解记录：
  - 2026-07-15: 标记为接线型保留
  - 2026-07-16: A2降解 — 意图关键词下沉至 self_improvement_integration.yaml
"""
from __future__ import annotations

import os
from typing import Any, Dict, List

from common.L3_0_base.base.config_loader import BaseConfigLoader
from common.L4_0_engines.evolution.self_improve.self.improvement import (
    TiandaoSelfImprovement, FourLayerMemory,
    PlanExecuteVerify, AutonomousTrigger,
    get_self_improvement,
)
from common.L4_1_models.cognitive.codegraph.context import IntentRouterContext
from common.L4_0_engines.research.claw.tool.system import (
    ToolSpec,
    PermissionLevel,
    get_default_registry
)
import logging
_logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════
# 配置加载
# ═══════════════════════════════════════════════════════
def _resolve_config_path(name: str, fallback: str) -> str:
    """P327/P2' 路由优先：配置路径优先经配置路由解析，失败回退 L8 旧路径"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(name, required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        _logger.debug("_resolve_config_path 执行失败: %s", e)
    return fallback


def _load_self_improvement_config() -> Dict[str, Any]:
    """从 self_improvement_integration.yaml 加载配置"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # src/common/L4_0_engines/evolution/self/improvement → 项目根目录 = 6 层
    project_root = os.path.abspath(os.path.join(current_dir, "../../../../../../"))
    config_path = _resolve_config_path(
        "model_wiring_self_improvement_integration",
        os.path.join(project_root, "configs", "model", "wiring", "self_improvement_integration.yaml"),
    )
    loader = BaseConfigLoader(config_path)
    return loader.get_data()


# ═══════════════════════════════════════════════════════
# 1. ToolRegistry 注册（复杂 handler 保留 Python 实现）
# ═══════════════════════════════════════════════════════
def register_self_improvement_tools():
    reg = get_default_registry()
    si = get_self_improvement()

    reg.register(ToolSpec(
        name="memory_remember",
        description="从成功操作中记忆 (行动验证: No Execution, No Memory)",
        permission=PermissionLevel.WORKSPACE,
        category="self_improvement",
        parameters={
            "action": {"type": "string"},
            "success": {"type": "bool"},
            "result": {"type": "string"},
            "category": {"type": "string", "default": "strategies"},
            "key": {"type": "string", "default": ""},
        },
        handler=lambda action="", success=True, result="", category="strategies",
                        key="", **kw: {
            "remembered": success,
            "action": action,
            "memory_stats": si.memory.stats,
        } if (si.remember(action, success, result, {"category": category, "key": key or action}) or True) else {}
    ))

    reg.register(ToolSpec(
        name="memory_recall",
        description="跨层检索记忆 (L1→L2→L3→L4)",
        permission=PermissionLevel.READ_ONLY,
        category="self_improvement",
        parameters={"query": {"type": "string"}},
        handler=lambda query="", **kw: si.recall(query),
    ))

    reg.register(ToolSpec(
        name="plan_create",
        description="创建 Plan-Execute-Verify 计划 (GenericAgent Plan Mode)",
        permission=PermissionLevel.WORKSPACE,
        category="self_improvement",
        parameters={
            "plan_id": {"type": "string"},
            "goal": {"type": "string"},
            "steps": {"type": "array"},
        },
        handler=lambda plan_id="", goal="", steps=None, **kw: {
            "plan": si.create_plan(plan_id, goal, steps or []),
            "plan_id": plan_id,
        },
    ))

    reg.register(ToolSpec(
        name="plan_progress",
        description="查看计划进度",
        permission=PermissionLevel.READ_ONLY,
        category="self_improvement",
        parameters={"plan_id": {"type": "string"}},
        handler=lambda plan_id="", **kw: {
            "progress": si.plan_progress(plan_id),
            "complete": si.plan_engine.is_complete(plan_id),
        },
    ))

    reg.register(ToolSpec(
        name="autonomous_check",
        description="检查闲置调度器是否应产出维护提示（机械触发：计时器+定时任务表+状态机，非内驱决策）",
        permission=PermissionLevel.READ_ONLY,
        category="self_improvement",
        handler=lambda **kw: {
            "should_trigger": si.autonomous.should_trigger_autonomous() is not None,
            "trigger_text": si.autonomous.should_trigger_autonomous(),
            "idle_seconds": int(si.autonomous.idle_time_seconds),
            "is_enabled": si.autonomous.is_autonomous,
        },
    ))

    reg.register(ToolSpec(
        name="memory_maintain",
        description="触发记忆系统定期维护",
        permission=PermissionLevel.WORKSPACE,
        category="self_improvement",
        handler=lambda **kw: si.maintain() or {"stats": si.stats},
    ))

    return reg


# ═══════════════════════════════════════════════════════
# 2. 意图路由（配置驱动替代硬编码关键词）
# ═══════════════════════════════════════════════════════
def upgrade_intent_router_for_self_improvement():
    """意图路由 — 委托 ToolIntegrationLoader 统一管理（配置驱动）"""
    from common.L2_0_tools.connectors import get_tool_integration_loader
    loader = get_tool_integration_loader()

    result = loader.activate("self_improvement")

    cfg = _load_self_improvement_config()
    for intent_cfg in cfg.get("intent_keywords", []):
        loader.register_intent(
            name=intent_cfg["name"],
            keywords=intent_cfg["keywords"],
            routes=intent_cfg.get("routes", {}),
        )
    return IntentRouterContext


# ═══════════════════════════════════════════════════════
# 3. 会话级自动记忆
# ═══════════════════════════════════════════════════════
def wrap_chat_with_memory(chat_handler):
    """包装 chat 处理函数, 每轮自动注入上下文 + 结束后记忆"""
    si = get_self_improvement()

    async def wrapped(text: str, session_id: str = "default", **kw):
        context = si.inject_context(session_id)
        if context:
            kw["memory_context"] = context

        si.heartbeat()

        result = await chat_handler(text, session_id, **kw)

        if result and result.get("ok", False):
            si.remember(
                action="chat_handler",
                success=True,
                result=result.get("type", "general"),
                meta={"category": "strategies", "key": "chat"}
            )

        return result

    return wrapped


# ═══════════════════════════════════════════════════════
# 4. 一键集成
# ═══════════════════════════════════════════════════════
def apply_all_generic_agent_integrations():
    results = {}
    try: register_self_improvement_tools(); results["tools"] = True
    except Exception as e: results["tools"] = str(e)[:60]
    try:
        r = upgrade_intent_router_for_self_improvement()
        results["intent"] = True
    except Exception as e: results["intent"] = str(e)[:60]
    return results


if __name__ == "__main__":
    print("GenericAgent 集成测试")
    res = apply_all_generic_agent_integrations()
    for k, v in res.items():
        print(f"  {k:<20s} {'OK' if v is True else 'FAIL: ' + str(v)[:40]}")
    stats = get_self_improvement().stats
    print(f"\n  系统状态: memory={stats['memory']}, idle={stats['idle_seconds']}s")

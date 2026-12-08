# -*- coding: utf-8 -*-
"""Agent 集成 — AgentRuntime 注入天道生产链

注入:
  1. 真实工具注册表 (real_tools) → 文件操作/代码执行/知识检索
  2. AgentRuntime (ReAct 模式) → 推理→行动→观察循环
  3. chat_server → 通过 run_agent_task 调用
"""
from __future__ import annotations

from typing import Dict, Any, List

from common.L4_0_engines.agents.runtime import (
    AgentRuntime, IterationBudget, ContextCompressor,
    ParallelToolExecutor, ToolSafetyClassification,
    SubAgentOrchestrator, ProviderFallbackChain,
    get_agent_runtime, create_runtime_with_real_tools,
)
import logging
_logger = logging.getLogger(__name__)


def register_agent_tools():
    """注册真实工具 + Agent 能力，返回 (registry, runtime)。

    这是 agent 框架接入天道的接线点：
      - 注册文件操作/代码执行/知识检索等真实工具
      - 创建带真实工具的 AgentRuntime (ReAct 模式)
      - 返回供 chat_server 使用
    """
    runtime = create_runtime_with_real_tools()
    reg = runtime.executor._registry
    return reg, runtime


def run_agent_task(task: str, session_id: str = "",
                   max_iterations: int = 10,
                   use_reasoner: bool = True) -> dict:
    """chat_server 入口: 用 AgentRuntime 跑一个任务, 返回结构化结果。

    推理内核由 get_reasoner() 提供(可插拔 stub/ollama/local)。
    走 ReAct 模式: 推理→选工具→执行→观察→推理→...
    出错时返回 ok=False, 由调用方决定回退。
    """
    if not task:
        return {"ok": False, "error": "empty task"}
    try:
        reg, runtime = register_agent_tools()

        tools = _get_tool_names(reg)
        result = runtime.run(
            user_message=task,
            session_id=session_id,
            tools=tools,
            max_iterations=max_iterations,
            use_reasoner=use_reasoner,
        )
        return {
            "ok": True,
            "result": {
                "session_id": result.get("session_id", ""),
                "iterations": result.get("iterations", 0),
                "tool_calls": result.get("tool_calls", 0),
                "final_answer": result.get("final_answer", "") or result.get("last_message", ""),
                "compressed": result.get("compressed", False),
                "budget": result.get("budget", {}),
            },
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _get_tool_names(registry) -> List[str]:
    """从注册表获取工具名列表"""
    try:
        tools = registry.list_tools()
        names = []
        for t in tools:
            if hasattr(t, "name"):
                names.append(t.name)
            elif isinstance(t, dict):
                names.append(t.get("name", str(t)))
            else:
                names.append(str(t))
        return names
    except Exception as e:
        _logger.warning("_get_tool_names 执行失败: %s", e)
        return []

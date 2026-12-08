# -*- coding: utf-8 -*-
"""多智能体协作 API 路由（[P1002] 接线：建群 → 派单 → 协调 → 回馈）

把既有 `MultiAgentCoordinator` 接进运行时（此前只有实现、无消费方）：
- 建群：GET  /api/multiagent/status     智能体名册 + 任务/结果统计 + 已注册处理器
- 派单：POST /api/multiagent/task       建任务 → 派给指定智能体
- 协调：POST /api/multiagent/coordinate 按 required_capability 选智能体 → 真实执行 → 回馈结果

真实能力处理器（各独立 L8 降级，失败不拖垮协调）：
- executor   → 真实工具系统（real_tools registry.execute(tool, **params)）
- analyzer   → 知识图谱检索（search_knowledge）
- planner    → 全脑认知态读取（get_live_cognitive）
- monitor    → 工具系统健康（registry.list_tools 计数）

未注册处理器的智能体类型仍走原桩（stub=True 诚实标注），不冒充真实执行。
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime, timezone

from flask import Blueprint, jsonify, request

_logger = logging.getLogger(__name__)

multiagent_bp = Blueprint("multiagent", __name__)

_coordinator = None


def _get_coordinator():
    """惰性单例：首次调用时建群并注册真实能力处理器。"""
    global _coordinator
    if _coordinator is None:
        from common.L4_1_models.cognitive.multi.agent.coordinator import (
            MultiAgentCoordinator,
        )
        co = MultiAgentCoordinator()
        _register_real_handlers(co)
        _coordinator = co
    return _coordinator


def _register_real_handlers(co) -> None:
    """为各类型智能体注册真实能力处理器（每个处理器内部 L8 降级）。"""

    def _executor(agent, task_input):
        try:
            from common.L4_0_engines.agents.tools.real_tools import get_default_registry
            reg = get_default_registry()
            data = task_input.get("data") or {}
            tool = task_input.get("tool") or data.get("tool")
            params = task_input.get("params") or data.get("params") or {}
            if not tool:
                return {"agent_id": agent.id, "agent_type": "executor",
                        "success": False, "error": "缺少 tool 参数（真实工具名）"}
            out = reg.execute(tool, **params)
            return {"agent_id": agent.id, "agent_type": "executor",
                    "success": True, "tool": tool, "output": str(out)[:2000]}
        except Exception as e:  # noqa: BLE001 — L8
            return {"agent_id": agent.id, "agent_type": "executor",
                    "success": False, "error": str(e)[:200]}

    def _analyzer(agent, task_input):
        try:
            from common.L4_0_engines.agents.tools.real_tools import get_default_registry
            reg = get_default_registry()
            data = task_input.get("data") or {}
            query = task_input.get("query") or data.get("query") or ""
            out = reg.execute("search_knowledge", query=query)
            return {"agent_id": agent.id, "agent_type": "analyzer",
                    "success": True, "query": query, "output": str(out)[:2000]}
        except Exception as e:  # noqa: BLE001 — L8
            return {"agent_id": agent.id, "agent_type": "analyzer",
                    "success": False, "error": str(e)[:200]}

    def _planner(agent, task_input):
        try:
            from common.L5_2_services.api.servers.chat_helpers import get_live_cognitive
            cs = get_live_cognitive() or {}
            return {"agent_id": agent.id, "agent_type": "planner", "success": True,
                    "cognitive": {k: cs.get(k) for k in
                                  ("energy", "attention", "entropy", "eci")}}
        except Exception as e:  # noqa: BLE001 — L8
            return {"agent_id": agent.id, "agent_type": "planner",
                    "success": False, "error": str(e)[:200]}

    def _monitor(agent, task_input):
        try:
            from common.L4_0_engines.agents.tools.real_tools import get_default_registry
            reg = get_default_registry()
            tools = reg.list_tools() if hasattr(reg, "list_tools") else []
            return {"agent_id": agent.id, "agent_type": "monitor", "success": True,
                    "tool_count": len(tools)}
        except Exception as e:  # noqa: BLE001 — L8
            return {"agent_id": agent.id, "agent_type": "monitor",
                    "success": False, "error": str(e)[:200]}

    co.register_capability_handler("executor", _executor)
    co.register_capability_handler("analyzer", _analyzer)
    co.register_capability_handler("planner", _planner)
    co.register_capability_handler("monitor", _monitor)


@multiagent_bp.route("/api/multiagent/status", methods=["GET"])
def api_multiagent_status():
    """建群状态：智能体名册 + 任务/结果统计 + 已注册真实处理器。"""
    try:
        co = _get_coordinator()
        status = co.get_system_status()
        status["agents"] = [
            {"id": a.id, "name": a.name, "type": a.type, "status": a.status,
             "capabilities": sorted(list(a.capabilities))}
            for a in co.agents.values()
        ]
        status["handlers"] = sorted(list(co.capability_handlers.keys()))
        return jsonify({"ok": True, **status})
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("api/multiagent/status 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": str(e)[:120]}), 500


@multiagent_bp.route("/api/multiagent/coordinate", methods=["POST"])
def api_multiagent_coordinate():
    """派单 + 协调：按 required_capability 选智能体 → 真实执行 → 回馈 CoordinationResult。"""
    try:
        co = _get_coordinator()
        body = request.get_json(silent=True) or {}
        result = co.coordinate(body)
        return jsonify({
            "ok": True,
            "result": {
                "success": result.success,
                "agent_id": result.agent_id,
                "task_id": result.task_id,
                "output": result.output,
                "error": result.error,
                "execution_time": round(result.execution_time, 4),
            },
            "system": co.get_system_status(),
        })
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("api/multiagent/coordinate 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": str(e)[:120]}), 500


@multiagent_bp.route("/api/multiagent/task", methods=["POST"])
def api_multiagent_task():
    """建任务 + 派单：create_task → assign_task（可选 agent_id）。"""
    try:
        co = _get_coordinator()
        body = request.get_json(silent=True) or {}
        name = body.get("name") or "未命名任务"
        desc = body.get("description") or ""
        priority = int(body.get("priority") or 1)
        task_id = co.create_task(name, desc, priority)
        agent_id = body.get("agent_id") or ""
        assigned = co.assign_task(task_id, agent_id) if agent_id else False
        return jsonify({"ok": True, "task_id": task_id,
                        "assigned": assigned, "agent_id": agent_id})
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("api/multiagent/task 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": str(e)[:120]}), 500


# ═══════════════════════════════════════════════════════════════
#  [P1003] 智能体互操作（MCP ↔ A2A 统一流程）
# ═══════════════════════════════════════════════════════════════

@multiagent_bp.route("/api/multiagent/interop/agents", methods=["GET"])
def api_multiagent_interop_agents():
    """互操作智能体名片列表（已发现/注册的 MCP server 与 A2A 智能体）。"""
    try:
        from common.L4_1_models.cognitive.multi.agent.interop import get_interop_bridge
        cards = get_interop_bridge().list_cards()
        return jsonify({"ok": True, "count": len(cards), "agents": cards})
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("api/multiagent/interop/agents 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": str(e)[:120]}), 500


@multiagent_bp.route("/api/multiagent/interop/discover", methods=["POST"])
def api_multiagent_interop_discover():
    """发现外部 MCP server → 转 AgentCard → 注册进协调器（统一流程第①步）。"""
    try:
        from common.L4_0_engines.cognitive.mcp_hub import MCPHub
        from common.L4_1_models.cognitive.multi.agent.interop import get_interop_bridge
        co = _get_coordinator()
        hub = MCPHub.get_instance()
        # 确保已连接（幂等；内部 L8 失败不抛）
        try:
            if not getattr(hub, "_external_servers", None):
                hub._connect_external_servers()
        except Exception as e:
            _logger.debug("api_multiagent_interop_discover 操作失败: %s", e)
        cards = get_interop_bridge().discover_mcp_agents(hub)
        for card in cards:
            co.register_interop_agent(card)
        return jsonify({"ok": True, "discovered": len(cards),
                        "agents": [c.to_dict() for c in cards],
                        "system": co.get_system_status()})
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("api/multiagent/interop/discover 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": str(e)[:120]}), 500


@multiagent_bp.route("/api/multiagent/interop/register", methods=["POST"])
def api_multiagent_interop_register():
    """注册远程 A2A 智能体名片 → 纳入协调器（统一流程第①步的 A2A 分支）。"""
    try:
        from common.L1_0_definitions.types.cognitive.multi_agent_types import AgentCard
        from common.L4_1_models.cognitive.multi.agent.interop import get_interop_bridge
        co = _get_coordinator()
        body = request.get_json(silent=True) or {}
        card = AgentCard(
            id=body.get("id") or "",
            name=body.get("name") or "remote_agent",
            transport="a2a",
            capabilities=list(body.get("capabilities") or []),
            endpoint=body.get("endpoint") or "",
            description=body.get("description") or "",
            meta=dict(body.get("meta") or {}),
        )
        get_interop_bridge().register_a2a_agent(card)
        co.register_interop_agent(card)
        return jsonify({"ok": True, "card": card.to_dict(),
                        "system": co.get_system_status()})
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("api/multiagent/interop/register 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": str(e)[:120]}), 500


# ═══════════════════════════════════════════════════════════════
#  [P1003] A2A 标准 spec 端点（Agent-to-Agent protocol）
#    Agent Card: GET /.well-known/agent-card.json   （第三方 A2A client 发现本系统）
#    JSON-RPC  : POST /a2a   message/send | tasks/get | tasks/cancel
# ═══════════════════════════════════════════════════════════════

A2A_CARD_PATH = "/.well-known/agent-card.json"
A2A_RPC_PATH = "/a2a"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extract_text(message: dict) -> str:
    """从 A2A message.parts 提取文本（kind=text）。"""
    parts = message.get("parts") or []
    texts = []
    for p in parts:
        if isinstance(p, dict) and (p.get("kind") == "text" or "text" in p):
            texts.append(str(p.get("text") or ""))
    return " ".join(t for t in texts if t).strip()


@multiagent_bp.route(A2A_CARD_PATH, methods=["GET"])
def api_a2a_agent_card():
    """A2A 标准 Agent Card（well-known）—— 供第三方 A2A 智能体发现本系统能力。"""
    try:
        co = _get_coordinator()
        host = request.host_url.rstrip("/")
        skills = [
            {"id": a.id, "name": a.name,
             "description": f"{a.type} 类型智能体",
             "tags": sorted(list(a.capabilities))[:12]}
            for a in co.agents.values()
        ]
        card = {
            "name": "Tiandao Whole-Brain Agent",
            "description": "天道系统全脑认知意识模型 —— 多智能体协调 / 工具执行 / 感知查询",
            "url": f"{host}{A2A_RPC_PATH}",
            "version": "1.0.0",
            "protocolVersion": "0.2.5",
            "capabilities": {"streaming": False, "pushNotifications": False},
            "defaultInputModes": ["text/plain"],
            "defaultOutputModes": ["text/plain"],
            "skills": skills,
        }
        return jsonify(card)
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("a2a agent-card 异常: %s", str(e)[:120])
        return jsonify({"error": str(e)[:120]}), 500


@multiagent_bp.route(A2A_RPC_PATH, methods=["POST"])
def api_a2a_rpc():
    """A2A 标准 JSON-RPC 2.0：message/send / tasks/get / tasks/cancel。

    message/send → 提取文本 → 派给 MultiAgentCoordinator → 返回标准 Task
    （status.state=completed/failed + artifacts[].parts[].text）
    """
    try:
        body = request.get_json(silent=True) or {}
        rid = body.get("id")
        method = str(body.get("method") or "")
        params = body.get("params") or {}
        co = _get_coordinator()

        if method in ("message/send", "message/stream"):
            msg = params.get("message") or {}
            text = _extract_text(msg)
            task_id = str(msg.get("taskId") or f"a2a_{uuid.uuid4().hex[:12]}")
            context_id = str(msg.get("contextId") or f"ctx_{uuid.uuid4().hex[:8]}")
            result = co.coordinate({
                "task_id": task_id, "action": "a2a",
                "data": {"text": text, "query": text},
            })
            out_text = str(result.output) if result.output is not None else (result.error or "")
            state = "completed" if result.success else "failed"
            task = {
                "id": task_id,
                "contextId": context_id,
                "status": {"state": state, "timestamp": _now_iso()},
                "artifacts": [{
                    "artifactId": f"art_{uuid.uuid4().hex[:8]}",
                    "parts": [{"kind": "text", "text": out_text}],
                }],
            }
            return jsonify({"jsonrpc": "2.0", "id": rid, "result": task})

        if method == "tasks/get":
            tid = str(params.get("id") or "")
            return jsonify({"jsonrpc": "2.0", "id": rid,
                            "result": {"id": tid,
                                       "status": {"state": "completed", "timestamp": _now_iso()}}})

        if method == "tasks/cancel":
            tid = str(params.get("id") or "")
            return jsonify({"jsonrpc": "2.0", "id": rid,
                            "result": {"id": tid,
                                       "status": {"state": "canceled", "timestamp": _now_iso()}}})

        return jsonify({"jsonrpc": "2.0", "id": rid,
                        "error": {"code": -32601, "message": f"method not found: {method}"}})
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("a2a rpc 异常: %s", str(e)[:120])
        return jsonify({"jsonrpc": "2.0", "id": None,
                        "error": {"code": -32603, "message": str(e)[:200]}}), 500

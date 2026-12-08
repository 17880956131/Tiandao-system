# -*- coding: utf-8 -*-
"""智能体互操作桥 — AgentInteropBridge（[P1003] 统一流程机制）

一个流程机制，三种执行通道：
  ① 发现/注册 → AgentCard（智能体名片）
  ② 派单 → transport 路由：
       - local：本地能力处理器（coordinator.register_capability_handler）
       - mcp  ：外部 MCP server 工具（MCPHub._call_external，stdio JSON-RPC 2.0）
       - a2a  ：远程 A2A 智能体（HTTP POST 任务，标准 agent card 最小投影）
  ③ 回馈 → 统一 CoordinationResult（由 MultiAgentCoordinator 汇总）

设计约束（项目规则）：
- 不新建独立模块：本桥是 MultiAgentCoordinator 的扩展点，由 routes 装配
- 配置驱动（规则E）：MCP 来源=mcp_tools.yaml external_servers；A2A 来源=注册/配置
- L8 降级：任一 transport 不可用 → 返回 {success: False, error}，不拖垮协调
"""
from __future__ import annotations

import json
import logging
import urllib.request
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.types.cognitive.multi_agent_types import (
    AgentCard, AgentTransport, A2ATask,
)

logger = logging.getLogger(__name__)


class AgentInteropBridge:
    """智能体互操作桥：统一 MCP / A2A / local 三通道的注册与派单。"""

    def __init__(self) -> None:
        self._cards: Dict[str, AgentCard] = {}

    # ── 注册：A2A 名片 ──
    def register_a2a_agent(self, card: AgentCard) -> AgentCard:
        if not card.id:
            card.id = f"a2a:{card.name or 'agent'}"
        if not card.transport:
            card.transport = AgentTransport.A2A
        card.source = card.source or "registered_a2a"
        self._cards[card.id] = card
        logger.info("A2A 智能体注册: %s (%s, %d 能力)",
                    card.id, card.endpoint, len(card.capabilities))
        return card

    # ── 发现：MCP server → AgentCard（能力=工具清单）──
    def discover_mcp_agents(self, hub: Any) -> List[AgentCard]:
        """把 MCPHub 已接入的外部 server 转为 AgentCard（每 server 一张卡）。

        hub: MCPHub 实例；读取其 _external_servers（{key: {ok, tools}}）。
        """
        cards: List[AgentCard] = []
        servers = getattr(hub, "_external_servers", None) or {}
        for key, info in servers.items():
            if not isinstance(info, dict) or not info.get("ok"):
                continue
            tools = list(info.get("tools") or [])
            card = AgentCard(
                id=f"mcp:{key}", name=key, transport=AgentTransport.MCP,
                capabilities=tools, endpoint="",
                description=f"外部 MCP server（{len(tools)} 工具）",
                meta={"server_key": key}, source="discovered_mcp",
            )
            self._cards[card.id] = card
            cards.append(card)
        logger.info("MCP 发现: %d 个 server 转为智能体名片", len(cards))
        return cards

    # ── 查询 ──
    def list_cards(self) -> List[Dict[str, Any]]:
        return [c.to_dict() for c in self._cards.values()]

    def get_card(self, card_id: str) -> Optional[AgentCard]:
        return self._cards.get(card_id)

    # ── 派单：transport 路由 ──
    def dispatch(self, card: AgentCard, task_input: Dict[str, Any]) -> Dict[str, Any]:
        """按 card.transport 路由执行一个任务。返回统一 dict（含 success）。"""
        try:
            if card.transport == AgentTransport.MCP:
                return self._dispatch_mcp(card, task_input)
            if card.transport == AgentTransport.A2A:
                return self._dispatch_a2a(card, task_input)
            return {"agent_id": card.id, "transport": "local",
                    "success": False, "error": "local 通道由 coordinator 处理器执行"}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("互操作派单失败[%s/%s]: %s", card.id, card.transport, e)
            return {"agent_id": card.id, "transport": card.transport,
                    "success": False, "error": str(e)[:200]}

    def _dispatch_mcp(self, card: AgentCard, task_input: Dict[str, Any]) -> Dict[str, Any]:
        """MCP 通道：调用外部 server 的指定工具。"""
        from common.L4_0_engines.cognitive.mcp_hub import MCPHub
        hub = MCPHub.get_instance()
        data = task_input.get("data") or {}
        tool = task_input.get("tool") or data.get("tool")
        args = task_input.get("args") or task_input.get("params") or data.get("args") or {}
        server_key = (card.meta or {}).get("server_key", "")
        # 未指定工具：取该 server 的第一个工具（诚实回执）
        if not tool:
            tools = list(card.capabilities or [])
            if not tools:
                return {"agent_id": card.id, "transport": "mcp", "success": False,
                        "error": "该 MCP server 无可调用工具"}
            tool = tools[0]
        out = hub._call_external(server_key, tool, args)
        return {"agent_id": card.id, "transport": "mcp", "success": True,
                "server_key": server_key, "tool": tool, "output": str(out)[:2000]}

    def _dispatch_a2a(self, card: AgentCard, task_input: Dict[str, Any]) -> Dict[str, Any]:
        """A2A 通道：标准 JSON-RPC 2.0 message/send → 远程智能体。

        标准格式（A2A spec）：
          {"jsonrpc":"2.0","id":1,"method":"message/send",
           "params":{"message":{"role":"user","messageId":..,"taskId":..,"contextId":..,
                                "parts":[{"kind":"text","text":..}]}}}
        响应 result = Task（status.state + artifacts[].parts[].text）
        """
        if not card.endpoint:
            return {"agent_id": card.id, "transport": "a2a", "success": False,
                    "error": "A2A 智能体缺 endpoint"}
        import uuid
        task = A2ATask(
            action=str(task_input.get("action") or "execute"),
            capability=str(task_input.get("required_capability") or ""),
            input=dict(task_input.get("data") or {}),
        )
        text = json.dumps(task.input or {"action": task.action}, ensure_ascii=False)
        rpc = {
            "jsonrpc": "2.0", "id": 1, "method": "message/send",
            "params": {"message": {
                "role": "user",
                "messageId": f"msg_{uuid.uuid4().hex[:12]}",
                "taskId": task.task_id,
                "contextId": f"ctx_{uuid.uuid4().hex[:8]}",
                "parts": [{"kind": "text", "text": text}],
            }},
        }
        headers = {"Content-Type": "application/json"}
        headers.update((card.meta or {}).get("headers") or {})
        timeout = float((card.meta or {}).get("timeout") or 30)
        req = urllib.request.Request(
            card.endpoint, data=json.dumps(rpc, ensure_ascii=False).encode("utf-8"),
            headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "ignore")
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and parsed.get("error"):
            return {"agent_id": card.id, "transport": "a2a", "success": False,
                    "endpoint": card.endpoint, "task_id": task.task_id,
                    "error": parsed["error"]}
        result = (parsed.get("result") if isinstance(parsed, dict) else None) or {}
        state = str((result.get("status") or {}).get("state") or "unknown")
        out_text = ""
        for art in (result.get("artifacts") or []):
            for p in (art.get("parts") or []):
                if isinstance(p, dict) and p.get("kind") == "text":
                    out_text += str(p.get("text") or "")
        return {"agent_id": card.id, "transport": "a2a", "success": state != "failed",
                "endpoint": card.endpoint, "task_id": task.task_id,
                "state": state, "output": out_text or parsed}


_bridge: Optional[AgentInteropBridge] = None


def get_interop_bridge() -> AgentInteropBridge:
    """全局单例（routes 与 coordinator 共用同一张名片表）。"""
    global _bridge
    if _bridge is None:
        _bridge = AgentInteropBridge()
    return _bridge

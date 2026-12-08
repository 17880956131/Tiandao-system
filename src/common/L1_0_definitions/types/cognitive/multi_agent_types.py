# -*- coding: utf-8 -*-
"""多智能体协作类型定义 — 从 L4 下沉到 L1

[P1003] 统一智能体互操作（Agent Interop）类型：
- AgentTransport: 执行通道（local=本地处理器 / mcp=外部MCP server工具 / a2a=远程A2A智能体）
- AgentCard: 智能体名片（A2A 标准 agent card 的最小投影 + transport 路由信息）
- A2ATask: A2A 任务（派单/回执）
统一流程：发现/注册 → AgentCard → 派单 → transport 路由 → 回馈
"""

import time
import uuid
from typing import Any, Optional
from dataclasses import dataclass, field


@dataclass
class AgentTask:
    id: str
    name: str
    description: str
    priority: int = 1
    status: str = "pending"
    assigned_agent: Optional[str] = None
    created_at: float = field(default_factory=time.time)


@dataclass
class CoordinationResult:
    success: bool
    agent_id: str
    task_id: str
    output: Any
    error: Optional[str] = None
    execution_time: float = 0.0


# ═══════════════════════════════════════════════════════════════
#  [P1003] 智能体互操作（Agent Interop）类型
# ═══════════════════════════════════════════════════════════════

class AgentTransport:
    """执行通道常量（字符串常量，避免额外枚举导入成本）。"""
    LOCAL = "local"   # 本地能力处理器（coordinator.register_capability_handler）
    MCP = "mcp"       # 外部 MCP server 工具（MCPHub._call_external）
    A2A = "a2a"       # 远程 A2A 智能体（HTTP POST 任务）


@dataclass
class AgentCard:
    """智能体名片 —— A2A agent card 的最小投影 + 本系统 transport 路由信息。

    A2A 标准字段（最小集）：id/name/description/capabilities/endpoint
    本系统扩展：transport（local/mcp/a2a）、meta（transport 专有：mcp 的 server_key/tool，
    a2a 的 headers/timeout 等）。
    """
    id: str
    name: str
    transport: str = AgentTransport.LOCAL
    capabilities: list = field(default_factory=list)
    endpoint: str = ""          # a2a: HTTP 端点；mcp: 空（用 meta.server_key）
    description: str = ""
    meta: dict = field(default_factory=dict)
    source: str = ""            # 来源：discovered_mcp / registered_a2a / builtin
    created_at: float = field(default_factory=time.time)

    def __post_init__(self):
        if isinstance(self.capabilities, (set, tuple)):
            self.capabilities = list(self.capabilities)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "name": self.name, "transport": self.transport,
            "capabilities": list(self.capabilities), "endpoint": self.endpoint,
            "description": self.description, "meta": dict(self.meta),
            "source": self.source,
        }


@dataclass
class A2ATask:
    """A2A 任务（派单/回执）—— 统一到协调器的 task_input 语义。"""
    task_id: str = field(default_factory=lambda: f"a2a_{uuid.uuid4().hex[:12]}")
    action: str = "execute"          # 动作名（如 execute/query）
    capability: str = ""             # 所需能力（选智能体用）
    input: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {"task_id": self.task_id, "action": self.action,
                "capability": self.capability, "input": dict(self.input)}


__all__ = [
    "AgentTask", "CoordinationResult",
    "AgentTransport", "AgentCard", "A2ATask",
]

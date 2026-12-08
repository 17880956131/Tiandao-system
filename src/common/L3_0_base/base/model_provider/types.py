# -*- coding: utf-8 -*-
"""统一模型适配契约 — 数据类型与异常定义

P1036 缺失项 #1 核心侧：脑手双向解耦的地基。
业务/编排层只依赖这些数据结构与 ModelProvider 抽象，不绑定具体厂商。

全部使用 Python 标准库（dataclasses / json / typing），零第三方依赖。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ============================================================
# 异常体系
# ============================================================


class ProviderError(Exception):
    """模型提供者基础异常"""
    pass


class ProviderNotAvailableError(ProviderError):
    """提供者不可用（未安装 / 未配置 / 初始化失败）"""
    pass


class ProviderNetworkDisabledError(ProviderError):
    """网络被禁用（本系统硬约束：国际互联网不通，禁止联网调用）"""
    pass


# ============================================================
# 工具调用相关数据结构
# ============================================================


@dataclass
class ToolCall:
    """一次工具调用 — OpenAI function-calling 形态

    attributes:
        id: 调用唯一标识，如 "call_abc123"
        name: 工具名
        arguments: 参数字典（to_dict 时序列化为 JSON 字符串）
    """
    id: str
    name: str
    arguments: dict = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }


@dataclass
class ToolSpec:
    """工具声明（供模型选择调用）— JSON Schema 形态

    attributes:
        name: 工具名
        description: 工具描述
        parameters: JSON Schema dict，描述参数结构
    """
    name: str
    description: str
    parameters: dict = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# ============================================================
# 对话消息与响应
# ============================================================


@dataclass
class ChatMessage:
    """单条对话消息 — OpenAI chat message 形态

    attributes:
        role: "system" | "user" | "assistant" | "tool"
        content: 文本内容（tool 角色时为工具返回结果）
        name: 可选名称（多轮工具调用中标识工具返回方）
        tool_calls: assistant 发起的工具调用列表（List[ToolCall]）
    """
    role: str
    content: Optional[str] = None
    name: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"role": self.role}
        if self.content is not None:
            d["content"] = self.content
        if self.name is not None:
            d["name"] = self.name
        if self.tool_calls:
            d["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        return d

    @classmethod
    def user(cls, content: str) -> "ChatMessage":
        return cls(role="user", content=content)

    @classmethod
    def system(cls, content: str) -> "ChatMessage":
        return cls(role="system", content=content)

    @classmethod
    def assistant(cls, content: str = "",
                  tool_calls: Optional[List[ToolCall]] = None) -> "ChatMessage":
        return cls(role="assistant", content=content, tool_calls=tool_calls)

    @classmethod
    def tool(cls, content: str, tool_call_id: str = "",
             name: str = "") -> "ChatMessage":
        msg = cls(role="tool", content=content, name=name or None)
        # tool_call_id 在 OpenAI 协议中属于消息体，这里附加到 name 旁的扩展字段
        # （实际序列化由 provider 自行处理，这里保留原始结构）
        if tool_call_id:
            # 用私有属性传递，不污染 to_dict 的标准形态
            msg.__dict__["_tool_call_id"] = tool_call_id
        return msg


@dataclass
class ChatResponse:
    """统一对话响应

    attributes:
        provider: 提供者标识，如 "mock" / "openai_compatible"
        model: 模型名
        content: 文本输出（finish_reason=stop 时有值）
        tool_calls: 工具调用列表（finish_reason=tool_calls 时有值）
        finish_reason: "stop" | "tool_calls" | "length" | ...
        usage: token 用量 dict
        ok: 调用是否成功
        error: 错误信息（ok=False 时有值）
        raw: 原始响应对象（调试用，不序列化）
    """
    provider: str
    model: str
    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict = field(default_factory=dict)
    ok: bool = True
    error: str = ""
    raw: Any = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "content": self.content,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "finish_reason": self.finish_reason,
            "usage": self.usage,
            "ok": self.ok,
            "error": self.error,
        }


# ============================================================
# 能力声明
# ============================================================


@dataclass
class ModelCapabilities:
    """模型能力声明 — 编排层据此决定路由策略

    attributes:
        supports_chat: 是否支持对话
        supports_function_calling: 是否支持 function calling
        supports_structured_output: 是否支持结构化输出（JSON schema 约束）
        context_window: 上下文窗口 token 数（0=未知）
        max_output_tokens: 最大输出 token 数（0=未知）
    """
    supports_chat: bool = True
    supports_function_calling: bool = False
    supports_structured_output: bool = False
    context_window: int = 0
    max_output_tokens: int = 0

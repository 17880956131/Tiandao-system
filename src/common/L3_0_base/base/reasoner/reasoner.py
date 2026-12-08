# -*- coding: utf-8 -*-
"""推理内核抽象基类 (BaseReasoner) — L3 统一推理入口

系统所有"需要思考/决策/生成"的节点(工具选择/任务分解/对话生成)都应通过
BaseReasoner 调用推理, 而不是硬编码状态机或直接绑定某个模型。

可插拔设计:
    - StubReasoner        : 确定性桩, 供测试/离线兜底
    - OllamaReasoner      : 外部模型(验证脚手架 + 蒸馏教师)
    - LocalModelReasoner  : 自研本地主模型(终局, 达标后热替换)

切换只需改配置(configs/model/reasoner.yaml), agent 执行链零改动。
这是"先用外部模型验证链路、再无缝换成主模型"策略的技术枢纽。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.module.module import BaseModule


@dataclass
class ReasonRequest:
    """推理请求 — 统一输入"""
    prompt: str
    system: str = ""
    context: List[Dict[str, str]] = field(default_factory=list)
    tools: Optional[List[Dict[str, Any]]] = None
    max_tokens: int = 512
    temperature: float = 0.7
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReasonResponse:
    """推理响应 — 统一输出"""
    text: str
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    backend: str = "unknown"
    ok: bool = True
    error: str = ""
    usage: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text, "tool_calls": self.tool_calls,
            "backend": self.backend, "ok": self.ok,
            "error": self.error, "usage": self.usage,
        }


class BaseReasoner(BaseModule, ABC):
    """推理内核统一抽象基类

    子类必须实现 reason(); 可选实现 is_available() / stream() / batch_reason()。
    """

    BACKEND_NAME: str = "base"

    @abstractmethod
    def reason(self, request: ReasonRequest) -> ReasonResponse:
        """执行一次推理, 返回统一响应"""
        ...

    def is_available(self) -> bool:
        """后端是否可用(用于 fallback 决策)"""
        return True

    def complete(self, prompt: str, **kw) -> str:
        """便捷方法: 纯文本补全"""
        resp = self.reason(ReasonRequest(prompt=prompt, **kw))
        return resp.text if resp.ok else ""

    def reason_simple(self, prompt: str, max_tokens: int = 512,
                      temperature: float = 0.7, system: str = "") -> str:
        """便捷方法: 简单推理，直接返回文本"""
        resp = self.reason(ReasonRequest(
            prompt=prompt, system=system,
            max_tokens=max_tokens, temperature=temperature,
        ))
        return resp.text if resp.ok else ""

    def stream(self, request: ReasonRequest):
        """流式推理 — 默认退化为非流式, 子类可重写

        Yields:
            ReasonResponse: 逐步生成的响应片段
        """
        yield self.reason(request)

    def batch_reason(self, requests: List[ReasonRequest]) -> List[ReasonResponse]:
        """批量推理 — 默认串行执行, 子类可重写"""
        return [self.reason(r) for r in requests]

    def select_tool(self, prompt: str, tools: List[Dict[str, Any]],
                    system: str = "") -> Optional[Dict[str, Any]]:
        """工具选择便捷方法 — 返回选中的工具调用，None 表示不需要工具"""
        resp = self.reason(ReasonRequest(
            prompt=prompt, system=system, tools=tools,
        ))
        if resp.tool_calls:
            return resp.tool_calls[0]
        return None

    @property
    def backend(self) -> str:
        return self.BACKEND_NAME

# -*- coding: utf-8 -*-
"""统一模型提供者抽象基类 (ModelProvider)

P1036 缺失项 #1 核心侧 — 脑手双向解耦地基。

业务/编排层只依赖本抽象，经配置即可切换本地 mock / 本地 openai 兼容 /
第三方 openai 兼容模型，业务代码零改动。

设计对标 BaseReasoner：继承 BaseModule，统一生命周期与配置管理。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.module.module import BaseModule

from common.L3_0_base.base.model_provider.types import (
    ChatMessage,
    ChatResponse,
    ModelCapabilities,
    ToolSpec,
)


class ModelProvider(BaseModule, ABC):
    """模型提供者统一抽象基类

    子类必须实现：
        - chat(): 对话补全
        - generate_structured(): 结构化输出
        - capabilities 属性: 能力声明

    可选重写：
        - is_available(): 提供者是否可用（默认 True）
    """

    def __init__(self, provider_id: str,
                 config: Optional[Dict[str, Any]] = None):
        super().__init__(name=provider_id, config=config)
        self.provider_id: str = provider_id
        self.model: str = ""

    # ── 抽象接口 ──────────────────────────────────────────

    @abstractmethod
    def chat(self, messages: List[ChatMessage],
             tools: Optional[List[ToolSpec]] = None,
             tool_choice: Optional[str] = None,
             temperature: float = 0.7,
             max_tokens: int = 512,
             **kwargs) -> ChatResponse:
        """执行一轮对话补全

        Args:
            messages: 对话历史
            tools: 可用工具声明列表（function calling）
            tool_choice: "auto" | "none" | "required" | 指定工具名
            temperature: 采样温度
            max_tokens: 最大输出 token
            **kwargs: 提供者特定扩展参数

        Returns:
            ChatResponse 统一响应
        """
        ...

    @abstractmethod
    def generate_structured(self, messages: List[ChatMessage],
                            schema: dict,
                            temperature: float = 0.7,
                            max_tokens: int = 512,
                            **kwargs) -> dict:
        """按 JSON Schema 生成结构化输出

        Args:
            messages: 对话历史
            schema: JSON Schema 约束
            temperature: 采样温度
            max_tokens: 最大输出 token
            **kwargs: 扩展参数

        Returns:
            JSON 可序列化的 dict
        """
        ...

    @property
    @abstractmethod
    def capabilities(self) -> ModelCapabilities:
        """模型能力声明"""
        ...

    # ── 默认实现 ──────────────────────────────────────────

    def is_available(self) -> bool:
        """提供者是否可用（用于 fallback 决策），默认 True"""
        return True

    def complete(self, prompt: str, **kwargs) -> str:
        """便捷方法：纯文本补全，直接返回文本内容

        内部构造 ChatMessage.user 调 chat，ok 时返回 content。
        """
        resp = self.chat(
            messages=[ChatMessage.user(prompt)],
            **kwargs,
        )
        if resp.ok:
            return resp.content
        return ""

# -*- coding: utf-8 -*-
"""
LLMAdapter — 传统语言模型适配器（包装OllamaBridge实现CognitiveModelInterface）

P142: 系统层只依赖CognitiveModelInterface，LLM适配器使传统语言模型
也能无缝接入全脑系统的Agent Runtime。用于：
- 全脑模型未完成时，用LLM跑通系统层验证设计合理性
- 全脑模型与LLM的AB对比测试
- 混合模式：LLM做语言+全脑做感知
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from common.L3_0_base.models_cognitive.cognitive_model_interface import (
    CognitiveModelInterface,
)

_logger = logging.getLogger(__name__)


class LLMAdapter(CognitiveModelInterface):
    """传统语言模型适配器 — 包装OllamaBridge

    职责：
    - 将感知帧字典转换为文本提示（视觉/音频描述 + 文本指令）
    - 调用OllamaBridge.chat()生成回复
    - 维护简单的对话历史（模拟上下文）
    - 提供能力声明，供系统层调度决策
    """

    def __init__(self):
        self._ollama_bridge = None
        self._ready = False
        self._config = {}
        self._conversation_history: List[Dict[str, str]] = []
        self._max_history = 20

    # ── 生命周期 ──

    def initialize(self, config: Optional[Dict[str, Any]] = None) -> bool:
        """初始化LLM适配器（连接Ollama服务）"""
        try:
            self._config = config or {}
            from common.L4_0_engines.cognitive.ollama_bridge import OllamaBridge
            self._ollama_bridge = OllamaBridge.get_instance()
            self._ollama_bridge._on_init(self._config)
            self._ready = self._ollama_bridge.is_available()
            _logger.info("LLMAdapter 初始化完成: ready=%s, model=%s",
                         self._ready,
                         getattr(self._ollama_bridge, "model", "unknown"))
            return self._ready
        except Exception as e:
            _logger.error("LLMAdapter 初始化失败: %s", e, exc_info=True)
            self._ready = False
            return False

    def is_ready(self) -> bool:
        return self._ready and self._ollama_bridge is not None and \
            self._ollama_bridge.is_available()

    # ── 核心推理 ──

    def think(self, perception: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """一次LLM推理（感知帧→文本提示→chat生成）"""
        if not self.is_ready():
            return {"error": "model not ready", "text": ""}

        try:
            percept = perception or {}
            # 将感知帧转换为文本提示
            prompt_parts = []

            # 文本指令
            text_input = percept.get("text", "")
            if text_input:
                prompt_parts.append(f"用户输入: {text_input}")

            # 视觉描述（简化：只标注有/无，不做真正的视觉理解）
            if percept.get("vision") is not None:
                prompt_parts.append("[系统检测到视觉输入帧]")

            # 音频描述
            if percept.get("audio") is not None:
                prompt_parts.append("[系统检测到音频输入帧]")

            # 上下文/历史
            context = percept.get("context", {})
            if context:
                prompt_parts.append(f"上下文: {context}")

            # 构建系统提示（模拟全脑系统的角色）
            system_prompt = (
                "你是天道系统的认知引擎。请基于输入信息给出简洁、有洞察力的回复。"
                "注意：你当前运行在LLM兼容模式，不具备真正的多模态感知能力。"
            )

            prompt = "\n".join(prompt_parts) if prompt_parts else "你好"

            # 调用Ollama
            response = self._ollama_bridge.chat(prompt, system_prompt=system_prompt)

            if response is None:
                return {"error": "ollama returned None", "text": ""}

            # 更新对话历史
            self._conversation_history.append({"role": "user", "content": prompt})
            self._conversation_history.append({"role": "assistant", "content": response})
            if len(self._conversation_history) > self._max_history * 2:
                self._conversation_history = self._conversation_history[-self._max_history * 2:]

            return {
                "text": response,
                "speech": response,
                "action": {},
                "confidence": 0.7,  # LLM无法给出真实置信度，用默认值
                "attention": {},
                "state": {
                    "history_length": len(self._conversation_history),
                    "model": getattr(self._ollama_bridge, "model", "unknown"),
                },
                "raw": {"prompt": prompt, "response": response},
            }
        except Exception as e:
            _logger.error("LLMAdapter.think 失败: %s", e, exc_info=True)
            return {"error": str(e), "text": ""}

    # ── 学习/训练 ──

    def learn(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """LLM不支持在线学习（权重固定），返回not supported"""
        return {
            "updated": False,
            "error": "LLM does not support online learning (weights are fixed)",
            "loss": 0.0,
        }

    # ── 状态管理 ──

    def get_state(self) -> Dict[str, Any]:
        """获取LLM适配器状态（对话历史）"""
        return {
            "ready": self._ready,
            "history_length": len(self._conversation_history),
            "history": self._conversation_history[-10:],  # 只返回最近10条
        }

    def set_state(self, state: Dict[str, Any]) -> bool:
        """恢复对话历史"""
        try:
            if "history" in state:
                self._conversation_history = state["history"]
            return True
        except Exception as e:
            _logger.error("LLMAdapter.set_state 失败: %s", e)
            return False

    def shutdown(self) -> None:
        """关闭LLM适配器"""
        self._ready = False
        self._conversation_history.clear()
        _logger.info("LLMAdapter 已关闭")

    # ── 元信息 ──

    def get_capabilities(self) -> Dict[str, Any]:
        """LLM能力声明"""
        return {
            "model_type": "llm",
            "model_name": getattr(self._ollama_bridge, "model", "unknown")
                if self._ollama_bridge else "unknown",
            "supports_vision": False,  # 纯文本LLM不支持真正的视觉理解
            "supports_audio": False,
            "supports_touch": False,
            "supports_online_learning": False,  # LLM权重固定
            "max_context_length": 8192,
            "estimated_latency_ms": 2000.0,
            "has_consciousness": False,
            "has_world_model": False,
            "note": "传统语言模型，用于系统层验证和AB对比",
        }

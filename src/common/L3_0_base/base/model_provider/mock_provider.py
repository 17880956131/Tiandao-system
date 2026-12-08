# -*- coding: utf-8 -*-
"""确定性 Mock 模型提供者 — 本地零依赖、零网络、零权重

P1036 缺失项 #1 核心侧：
- 完全确定性：相同输入恒等输出，无随机数
- 无网络：禁止任何外部调用
- 无权重：不加载任何模型参数
- 供离线开发、单元测试、fallback 兜底使用
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from common.L3_0_base.base.model_provider.base import ModelProvider
from common.L3_0_base.base.model_provider.types import (
    ChatMessage,
    ChatResponse,
    ModelCapabilities,
    ToolCall,
    ToolSpec,
)


class OfflineModelProvider(ModelProvider):
    """离线确定性兜底模型提供者（规范名；旧名 MockModelProvider 为兼容别名）

    chat 行为：
        - 若传入 tools 且最后一条 user 消息文本命中触发条件
          （包含某工具名，或包含"调用"/"use"字样），
          返回带确定性 ToolCall 的响应，finish_reason="tool_calls"
        - 否则返回 echo 文本 "[mock] " + 用户文本，finish_reason="stop"

    generate_structured 行为：
        - 按 JSON Schema 递归生成确定性对象
        - string→""，number/integer→0，boolean→False，array→[]
        - object→递归并包含所有 required 键
        - schema 含 "example" 时优先用 example
    """

    def __init__(self, provider_id: str = "mock",
                 config: Optional[Dict[str, Any]] = None):
        super().__init__(provider_id=provider_id, config=config)
        self.model = "mock-deterministic-1"
        self._mode = "echo"
        if isinstance(config, dict):
            self._mode = config.get("mode", "echo")

    # ── 能力声明 ──────────────────────────────────────────

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            supports_chat=True,
            supports_function_calling=True,
            supports_structured_output=True,
            context_window=4096,
            max_output_tokens=512,
        )

    def is_available(self) -> bool:
        return True

    # ── chat ─────────────────────────────────────────────

    def chat(self, messages: List[ChatMessage],
             tools: Optional[List[ToolSpec]] = None,
             tool_choice: Optional[str] = None,
             temperature: float = 0.7,
             max_tokens: int = 512,
             **kwargs) -> ChatResponse:
        """确定性 chat：echo 或触发工具调用"""
        # 取最后一条 user 消息文本
        user_text = ""
        for msg in reversed(messages):
            if msg.role == "user" and msg.content:
                user_text = msg.content
                break

        # 判断是否触发工具调用
        should_call_tool = False
        matched_tool: Optional[ToolSpec] = None

        if tools:
            for tool in tools:
                if tool.name and tool.name in user_text:
                    should_call_tool = True
                    matched_tool = tool
                    break
            if not should_call_tool:
                if "调用" in user_text or "use" in user_text.lower():
                    should_call_tool = True
                    matched_tool = tools[0]  # 默认选第一个工具

        if should_call_tool and matched_tool is not None:
            # 确定性构造 ToolCall
            arguments = self._build_deterministic_args(
                matched_tool, user_text)
            tool_call = ToolCall(
                id="call_mock_0",
                name=matched_tool.name,
                arguments=arguments,
            )
            return ChatResponse(
                provider=self.provider_id,
                model=self.model,
                content="",
                tool_calls=[tool_call],
                finish_reason="tool_calls",
                usage={"prompt_tokens": len(user_text),
                       "completion_tokens": 0,
                       "total_tokens": len(user_text)},
                ok=True,
            )

        # 普通 echo 模式
        return ChatResponse(
            provider=self.provider_id,
            model=self.model,
            content=f"[mock] {user_text}",
            tool_calls=[],
            finish_reason="stop",
            usage={"prompt_tokens": len(user_text),
                   "completion_tokens": len(user_text),
                   "total_tokens": len(user_text) * 2},
            ok=True,
        )

    @staticmethod
    def _build_deterministic_args(tool: ToolSpec,
                                  user_text: str) -> dict:
        """从 tool.parameters (JSON Schema) 确定性构造参数

        规则：
            - 若 properties 含 "query" 或 "q" 参数，值取 user_text
            - 其余参数按类型给确定性默认值
        """
        args: Dict[str, Any] = {}
        props = tool.parameters.get("properties", {}) if tool.parameters else {}
        required = tool.parameters.get("required", []) if tool.parameters else []

        # query/q 参数直接放用户文本
        if "query" in props:
            args["query"] = user_text
        elif "q" in props:
            args["q"] = user_text

        # 其余 required 参数按类型填默认值
        for key in required:
            if key in args:
                continue
            if key not in props:
                args[key] = ""
                continue
            schema_prop = props[key]
            args[key] = OfflineModelProvider._generate_from_schema(schema_prop)

        return args

    # ── generate_structured ───────────────────────────────

    def generate_structured(self, messages: List[ChatMessage],
                            schema: dict,
                            temperature: float = 0.7,
                            max_tokens: int = 512,
                            **kwargs) -> dict:
        """按 JSON Schema 递归生成确定性对象"""
        return self._generate_from_schema(schema)

    @classmethod
    def _generate_from_schema(cls, schema: dict) -> Any:
        """递归遍历 JSON Schema，生成确定性默认值

        优先级：
            1. schema 含 "example" → 直接用 example
            2. 按 type 分支：object/array/string/number/integer/boolean
        """
        if not isinstance(schema, dict):
            return None

        # example 优先
        if "example" in schema:
            return schema["example"]

        schema_type = schema.get("type", "object")

        # 处理枚举
        if "enum" in schema and schema["enum"]:
            return schema["enum"][0]

        if schema_type == "object":
            result: Dict[str, Any] = {}
            props = schema.get("properties", {})
            required_keys = schema.get("required", [])
            # required 键必须包含
            for key in required_keys:
                if key in props:
                    result[key] = cls._generate_from_schema(props[key])
                else:
                    result[key] = ""
            # 可选键也生成（确定性完整输出）
            for key, sub_schema in props.items():
                if key not in result:
                    result[key] = cls._generate_from_schema(sub_schema)
            return result

        if schema_type == "array":
            # 确定性返回空数组（不随机生成元素数）
            return []

        if schema_type == "string":
            return ""

        if schema_type in ("number", "integer"):
            return 0

        if schema_type == "boolean":
            return False

        # 未知类型兜底
        return None


# 兼容别名：旧 dotted class_path / 工厂键 / 既有 import 继续指向本兜底提供者。
MockModelProvider = OfflineModelProvider

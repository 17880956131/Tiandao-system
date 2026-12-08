# -*- coding: utf-8 -*-
"""OpenAI 兼容 ModelProvider 骨架 (P1036 缺失项 #1 — 第三方适配器侧)

用途:
    经配置接入 DeepSeek / Qwen / GLM / Kimi 等任意 OpenAI 兼容端点。
    默认零联网: allow_network=False 时 chat()/generate_structured() 立即抛
    ProviderNetworkDisabledError, 全程不创建 socket、不发起任何请求。

设计约束:
    - 仅用 Python 标准库 (json/urllib/os), 禁止 import openai/requests/httpx。
    - api_key 仅在真正发起请求时从 os.environ[api_key_env] 读取,
      禁止硬编码、禁止写进日志/异常文本。
    - 真实联网链路未经实测; 需用户显式 allow_network=True 并配置可达端点与
      env 密钥后才能验证。本文件是可配置骨架, 不是已验证可用的适配器。
"""

from __future__ import annotations

import json
import os
import urllib.request

from common.L3_0_base.base.model_provider.types import (
    ChatMessage, ToolCall, ToolSpec, ChatResponse,
    ModelCapabilities, ProviderError, ProviderNetworkDisabledError,
)
from common.L3_0_base.base.model_provider.base import ModelProvider


class OpenAICompatibleProvider(ModelProvider):
    """OpenAI 兼容端点适配器 (可配置骨架, 默认禁网)"""

    def __init__(self, provider_id: str, config: dict):
        # 基类签名: __init__(self, provider_id, config=None), 内部自行
        # 以 name=provider_id 转交给 BaseModule。
        super().__init__(provider_id, config)
        cfg = config or {}
        self.base_url = str(cfg.get("base_url", "")).rstrip("/")
        self.model = str(cfg.get("model", ""))
        self.api_key_env = str(cfg.get("api_key_env", "OPENAI_API_KEY"))
        self.allow_network = bool(cfg.get("allow_network", False))
        self.timeout_s = float(cfg.get("timeout_s", 30.0))
        self.extra_headers = dict(cfg.get("extra_headers") or {})
        self.context_window = int(cfg.get("context_window", 0))
        self.max_output_tokens = int(cfg.get("max_output_tokens", 0))

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            supports_function_calling=True,
            supports_structured_output=True,
            context_window=self.context_window,
            max_output_tokens=self.max_output_tokens,
        )

    def is_available(self) -> bool:
        # allow_network=False: 不做任何网络探测, 直接返回 False。
        # allow_network=True: 仅表示"允许联网", 不主动探测端点可达性
        # (避免隐式网络副作用; 真实连通性在 chat() 调用时才暴露)。
        return bool(self.allow_network)

    def _require_network(self) -> None:
        if not self.allow_network:
            raise ProviderNetworkDisabledError(
                f"OpenAICompatibleProvider[{self.provider_id}] "
                "allow_network=False, 禁止发起网络请求。"
                "在配置中显式设置 allow_network=true 并配置可达端点与 "
                "env 密钥后才可联网。"
            )

    def _resolve_api_key(self) -> str:
        # 仅在真正发请求时读取 env; 不缓存、不打印、不写日志。
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise ProviderError(
                f"环境变量 {self.api_key_env} 未设置, 无法获取 API key。"
            )
        return key

    def _build_headers(self) -> dict:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._resolve_api_key()}",
        }
        for k, v in self.extra_headers.items():
            headers[str(k)] = str(v)
        return headers

    def _post(self, path: str, payload: dict) -> dict:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data,
                                     headers=self._build_headers())
        # ProxyHandler({}) 禁用系统代理 (参考 ollama_reasoner 的写法)。
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=self.timeout_s) as resp:
                status = getattr(resp, "status", 200)
                body = resp.read().decode("utf-8")
        except Exception as e:
            # 异常文本不含 api_key / 完整鉴权头信息。
            raise ProviderError(
                f"HTTP 请求失败: {type(e).__name__}: {e}") from e
        if status != 200:
            raise ProviderError(f"端点返回非 200 状态码: {status}")
        try:
            return json.loads(body)
        except json.JSONDecodeError as e:
            raise ProviderError(f"响应 JSON 解析失败: {e}") from e

    @staticmethod
    def _map_tool_call(raw_tc: dict) -> ToolCall:
        tc_id = raw_tc.get("id", "")
        func = raw_tc.get("function") or {}
        name = func.get("name", "")
        args_raw = func.get("arguments", "{}")
        if isinstance(args_raw, str):
            try:
                arguments = json.loads(args_raw) if args_raw.strip() else {}
            except json.JSONDecodeError:
                arguments = {"_raw": args_raw}
        else:
            arguments = args_raw
        return ToolCall(id=tc_id, name=name, arguments=arguments)

    def chat(self, messages, tools=None, tool_choice=None,
             temperature=0.7, max_tokens=512, **kwargs) -> ChatResponse:
        self._require_network()
        if not self.base_url:
            raise ProviderError("配置缺少 base_url")
        payload = {
            "model": self.model,
            "messages": [m.to_dict() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = [t.to_dict() for t in tools]
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        payload.update(kwargs)
        try:
            data = self._post("/chat/completions", payload)
        except ProviderError:
            raise
        except Exception as e:
            raise ProviderError(f"chat 调用失败: {e}") from e

        choices = data.get("choices") or []
        if not choices:
            return ChatResponse(
                provider=self.provider_id, model=self.model,
                content="", tool_calls=[], finish_reason="",
                usage=data.get("usage", {}), ok=False,
                error="响应无 choices", raw=data,
            )
        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        raw_tool_calls = message.get("tool_calls") or []
        tool_calls = [self._map_tool_call(tc) for tc in raw_tool_calls]
        return ChatResponse(
            provider=self.provider_id,
            model=data.get("model", self.model),
            content=content, tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason", ""),
            usage=data.get("usage", {}), ok=True,
            error="", raw=data,
        )

    def generate_structured(self, messages, schema,
                            temperature=0.7, max_tokens=512,
                            **kwargs) -> dict:
        self._require_network()
        if not self.base_url:
            raise ProviderError("配置缺少 base_url")
        payload = {
            "model": self.model,
            "messages": [m.to_dict() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            # 严格 json_schema 模式 (DeepSeek/Qwen/GLM 较新版支持)。
            # 兼容回退: 若端点不支持 json_schema, 可改用
            # response_format={"type": "json_object"} 并在 messages 里
            # 显式要求"只输出 JSON"。此处默认严格 schema, 经实测后再调。
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "schema": schema,
                    "strict": True,
                },
            },
        }
        payload.update(kwargs)
        data = self._post("/chat/completions", payload)
        choices = data.get("choices") or []
        content = ""
        if choices:
            content = (choices[0].get("message") or {}).get("content") or ""
        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            raise ProviderError(
                "structured 输出非合法 JSON: "
                f"{e}; content={content[:200]!r}") from e

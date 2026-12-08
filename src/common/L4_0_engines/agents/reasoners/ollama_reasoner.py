# -*- coding: utf-8 -*-
"""Ollama 推理器 (OllamaReasoner) — 验证脚手架 + 蒸馏教师

用途(依据重构架构书 v1.2 双轨热替换策略):
    - 验证轨: 用外部模型先把 agent 执行链跑通、验证执行力
    - 蒸馏教师: 离线为本地主模型生成训练信号
    - 非终局: 主模型达标后经 reasoner.yaml 热替换掉

网络不可控, 故 is_available() 做连接探测, 失败时上层可 fallback 到 Stub。
"""

from __future__ import annotations

import json
import urllib.request

from common.L3_0_base.base.reasoner.reasoner import (
    BaseReasoner, ReasonRequest, ReasonResponse,
)
import logging
_logger = logging.getLogger(__name__)


class OllamaReasoner(BaseReasoner):
    """Ollama 本地 HTTP 服务推理器(外部模型)"""

    BACKEND_NAME = "ollama"

    def __init__(self, model: Optional[str] = None,
                 host: str = "http://localhost:11434",
                 timeout_s: float = 30.0):
        super().__init__("ollama_reasoner")
        # [2026-08-21 专项修复] model 默认值改为 None（原 granite4.1:8b 已删=断联隐患）。
        # None/auto → 扫描器从 ollama 库按 prefer 自动分配；分配失败保留 None（is_available=False）。
        if model is None or str(model).strip().lower() == "auto":
            try:
                from common.L4_0_engines.cognitive.model_scanner import OllamaModelScanner
                model = OllamaModelScanner.get_instance().resolve_auto(
                    host, prefer=None)
            except Exception as e:
                _logger.warning("__init__ 执行失败: %s", e)
                model = None
        self.model = model
        self.host = host.rstrip("/")
        self.timeout_s = timeout_s

    def is_available(self) -> bool:
        # [2026-08-21 增强] P2 门禁盲区补上：不只探服务连通（/api/tags 200），
        # 还校验 self.model 在库（原只探 200 → "引用已删模型"仍误判可用 → 调用期 404）。
        try:
            req = urllib.request.Request(f"{self.host}/api/tags")
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=3.0) as resp:
                if resp.status != 200:
                    return False
                data = json.loads(resp.read().decode("utf-8"))
            if self.model:
                names = {m.get("name", "") for m in data.get("models", [])}
                if not any(n == self.model or n.split(":")[0] == self.model.split(":")[0]
                           for n in names):
                    return False
            return True
        except Exception as e:
            _logger.debug("is_available 执行失败: %s", e)
            return False

    def _build_system_prompt(self, request: ReasonRequest) -> str:
        """构建系统提示词，包含工具描述

        2026-08-15 修复身份幻觉：外部模型（granite4.1 等）被问"你是谁"时
        自述"我是ChatGPT/GPT-3.5"（微调数据身份幻觉）。调用方未传 system 时
        注入天道身份锚定提示，纠正模型自述。调用方传了 system 则尊重调用方。
        """
        system_content = request.system or ""
        if not system_content:
            # 默认身份锚定（仅当调用方未指定 system 时注入）
            system_content = (
                "你是天道系统（Tiandao System）的认知助手，端侧全脑认知模型的系统侧界面。"
                "你不是 ChatGPT、不是 GPT-3.5、不是任何 OpenAI 或第三方模型——"
                "你是天道系统自研全脑模型驱动的人工智能助手。"
                "回答问题要诚实、简洁、有帮助。"
            )
        if not request.tools:
            return system_content

        tool_descs = []
        for t in request.tools:
            name = t.get("name", "unknown")
            desc = t.get("description", "")
            params = t.get("parameters", [])
            param_strs = []
            if isinstance(params, list):
                for p in params:
                    pname = p.get("name", "?")
                    ptype = p.get("type", "string")
                    preq = " (必填)" if p.get("required", False) else ""
                    pdesc = p.get("description", "")
                    param_strs.append(f"    - {pname} ({ptype}{preq}): {pdesc}")
            param_block = "\n".join(param_strs) if param_strs else "    (无参数)"
            tool_descs.append(f"  - {name}: {desc}\n参数:\n{param_block}")

        tool_list = "\n".join(tool_descs)
        system_content += (
            f"\n\n## 可用工具\n{tool_list}\n\n"
            "## 回复格式\n"
            "如果需要调用工具，使用以下JSON格式（只输出JSON，不要其他文字）：\n"
            '```json\n{"tool_calls": [{"name": "工具名", "arguments": {"参数名": "参数值"}}]}\n```\n'
            "如果不需要调用工具，直接用自然语言回复用户。\n"
            "一次只能调用一个工具。"
        )
        return system_content

    def _parse_tool_calls(self, text: str, tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """从模型输出中解析工具调用

        支持多种格式:
        1. JSON 代码块: ```json ... ```
        2. 纯 JSON 对象
        3. 第一行工具名（兼容旧格式）
        """
        tool_calls = []
        if not text or not tools:
            return tool_calls

        tool_names = {t.get("name", "").lower(): t for t in tools if t.get("name")}

        cleaned = text.strip()

        # 格式1: JSON 代码块
        import re
        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
        if json_match:
            try:
                data = json.loads(json_match.group(1))
                if isinstance(data, dict) and "tool_calls" in data:
                    for tc in data["tool_calls"]:
                        name = tc.get("name", "")
                        if name.lower() in tool_names:
                            tool_calls.append({
                                "name": name,
                                "arguments": tc.get("arguments", {}),
                            })
                    return tool_calls
            except Exception as e:
                _logger.warning("_parse_tool_calls 执行失败: %s", e)

        # 格式2: 纯 JSON 对象
        if cleaned.startswith("{") and cleaned.endswith("}"):
            try:
                data = json.loads(cleaned)
                if isinstance(data, dict) and "tool_calls" in data:
                    for tc in data["tool_calls"]:
                        name = tc.get("name", "")
                        if name.lower() in tool_names:
                            tool_calls.append({
                                "name": name,
                                "arguments": tc.get("arguments", {}),
                            })
                    return tool_calls
                if isinstance(data, dict) and "name" in data:
                    name = data.get("name", "")
                    if name.lower() in tool_names:
                        tool_calls.append({
                            "name": name,
                            "arguments": data.get("arguments", {}),
                        })
                    return tool_calls
            except Exception as e:
                _logger.warning("_parse_tool_calls 执行失败: %s", e)

        # 格式3: 第一行工具名（向后兼容）
        first_line = cleaned.split("\n")[0].strip().lower()
        for tname_lower, tool in tool_names.items():
            if tname_lower and tname_lower in first_line:
                tool_calls.append({"name": tool["name"], "arguments": {}})
                break

        return tool_calls

    def reason(self, request: ReasonRequest) -> ReasonResponse:
        try:
            messages = []
            system_content = self._build_system_prompt(request)
            if system_content:
                messages.append({"role": "system", "content": system_content})
            for m in request.context:
                messages.append(m)
            messages.append({"role": "user", "content": request.prompt})

            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                # [2026-10-12 手机端优化] 新版 ollama 对思考型模型(qwen3.5 等)
                # 默认把回复写进 thinking 字段、content 为空 → OllamaReasoner 拿到空串。
                # think=false 禁用思考链，content 直接返回最终回复（非思考模型忽略该参数）。
                "think": False,
                "options": {
                    "temperature": request.temperature,
                    "num_predict": request.max_tokens,
                },
            }
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.host}/api/chat", data=data,
                headers={"Content-Type": "application/json"})
            # 禁用代理: TRAE/waitress 环境下 urllib 访问 localhost 会误走代理超时
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=self.timeout_s) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            text = result.get("message", {}).get("content", "")

            tool_calls = self._parse_tool_calls(text, request.tools or [])
            usage = {
                "model": self.model,
                "prompt_eval_count": result.get("prompt_eval_count", 0),
                "eval_count": result.get("eval_count", 0),
            }

            return ReasonResponse(
                text=text, backend=self.BACKEND_NAME,
                tool_calls=tool_calls, usage=usage,
            )
        except Exception as e:
            return ReasonResponse(text="", ok=False, error=str(e),
                                  backend=self.BACKEND_NAME)

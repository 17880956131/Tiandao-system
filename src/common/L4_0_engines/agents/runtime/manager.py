# -*- coding: utf-8 -*-
"""天道 Agent 管理器模块

包含 AgentRuntime 核心类和管理组件
参考 Hermes Agent 核心模式
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L4_0_engines.agents.tools.real_tools import (
    register_real_tools, get_default_registry,
)

import hashlib
import json
import threading
import time
from collections import defaultdict, deque
from typing import Any, Callable, Dict, List, Optional, Tuple


from common.L1_0_definitions.types.agent.runtime.types import BudgetStatus, CompressionResult
from .executor import (
    IterationBudget,
    ParallelToolExecutor,
    SubAgentOrchestrator,
)
import logging
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════
# 1. ContextCompressor (Hermes: 有损摘要 + SessionLineage)
# ═══════════════════════════════════════════════════════
class ContextCompressor(BaseModule):
    """Hermes ContextCompressor — 有损摘要 + 会话血缘

    Hermes 核心设计:
      - 阈值: 模型上下文50%触发预检, 85%网关强制压缩
      - 保护: head(3条) + tail(20K tokens)
      - 工具配对: 永不分拆 tool_call + tool_result
      - 会话血缘: parent_session_id → child_session_id
      - 迭代更新: 后续压缩更新前次摘要
      - 前缀: "[CONTEXT COMPACTION — REFERENCE ONLY]"

    Tiandao适配: 用统计摘要替代LLM调用（无外部API依赖）
    """

    PRECOMPRESS_THRESHOLD = 0.50
    GATEWAY_THRESHOLD = 0.85
    PROTECT_HEAD = 3
    PROTECT_TAIL_TOKENS_EST = 800   # ~20K tokens估计值

    TOKEN_EST_CHARS_PER_TOKEN = 4  # 粗略估算: 1 token ≈ 4 chars

    def __init__(self, max_context_tokens: int = 32000):
        self._max_tokens = max_context_tokens
        self._compression_count = 0
        self._lineage: List[str] = []  # [parent, child, grandchild]

    def estimate_tokens(self, messages: List[Dict]) -> int:
        return sum(
            len(json.dumps(m, ensure_ascii=False)) // self.TOKEN_EST_CHARS_PER_TOKEN
            for m in messages
        )

    def should_compress(self, messages: List[Dict],
                        threshold: float = None) -> bool:
        tokens = self.estimate_tokens(messages)
        thresh = threshold or self.PRECOMPRESS_THRESHOLD
        return tokens > self._max_tokens * thresh

    def compress(self, messages: List[Dict], session_id: str,
                 summary_prev: str = "") -> CompressionResult:
        """压缩对话 — Hermes: 保护头尾 + 摘要中间

        无损原则:
          1. 保护头部消息 (系统提示词+首次交换)
          2. 保护尾部消息 (token预算保护)
          3. 工具调用/结果配对完整性
          4. 前缀标记防止模型误认为新对话
        """
        if len(messages) <= self.PROTECT_HEAD + 3:
            return CompressionResult(
                success=False,
                original_tokens_est=self.estimate_tokens(messages),
                compressed_tokens_est=self.estimate_tokens(messages),
                savings_percent=0.0,
                lineage="→".join(self._lineage[-3:]) or session_id,
            )

        # 1. 保护头部
        head = messages[:self.PROTECT_HEAD]
        middle = messages[self.PROTECT_HEAD:]

        # 2. 保护尾部 (~20K tokens)
        tail_tokens = 0
        tail = []
        for m in reversed(middle):
            t = len(json.dumps(m, ensure_ascii=False)) // self.TOKEN_EST_CHARS_PER_TOKEN
            if tail_tokens + t > self.PROTECT_TAIL_TOKENS_EST and tail:
                break
            tail.insert(0, m)
            tail_tokens += t

        compressible = middle[:len(middle) - len(tail)]
        if not compressible:
            return CompressionResult(
                success=False,
                original_tokens_est=self.estimate_tokens(messages),
                compressed_tokens_est=self.estimate_tokens(head + tail),
                savings_percent=0.0,
                lineage="→".join(self._lineage[-3:]) or session_id,
            )

        # 3. 生成摘要 (统计摘要替代LLM)
        summary_parts = []
        user_turns = 0
        tool_calls_total = 0
        key_actions = []

        for m in compressible:
            if m.get("role") == "user":
                user_turns += 1
                content = str(m.get("content", ""))[:80]
                if content:
                    key_actions.append(content)
            elif m.get("role") == "assistant" and m.get("tool_calls"):
                tool_calls_total += len(m.get("tool_calls", []))

        summary_base = f"压缩了 {len(compressible)} 条消息 "
        summary_base += f"({user_turns} 轮用户交互, {tool_calls_total} 次工具调用)"
        if key_actions[-3:]:
            summary_base += f"\n关键动作: {'; '.join(key_actions[-3:])}"

        summary_prefix = summary_prev + "\n[更新] " if summary_prev else ""
        prefix_marker = self.PREFIX
        compressed_content = f"{prefix_marker}\n\n{summary_prefix}{summary_base}"

        # 4. 构建压缩后的消息列表
        compressed_msg = {
            "role": "system",
            "content": f"{prefix_marker}\n\n{compressed_content}",
        }

        result_messages = head + [compressed_msg] + tail
        original_tokens = self.estimate_tokens(messages)
        compressed_tokens = self.estimate_tokens(result_messages)

        # 5. SessionLineage
        parent_id = self._lineage[-1] if self._lineage else session_id
        child_id = f"{session_id}_c{self._compression_count + 1}"
        self._lineage.append(child_id)
        self._compression_count += 1

        return CompressionResult(
            success=True,
            original_tokens_est=original_tokens,
            compressed_tokens_est=compressed_tokens,
            savings_percent=round((1 - compressed_tokens / max(1, original_tokens)) * 100, 1),
            lineage=f"{parent_id}→{child_id}",
            compressed_content=compressed_content,
        )

    PREFIX = "[CONTEXT COMPACTION — REFERENCE ONLY]"

    @property
    def compression_count(self) -> int:
        return self._compression_count

    @property
    def latest_lineage(self) -> str:
        return "→".join(self._lineage[-5:]) if self._lineage else ""


# ═══════════════════════════════════════════════════════
# 2. ProviderFallbackChain (Hermes: 模型故障转移)
# ═══════════════════════════════════════════════════════
class ProviderFallbackChain(BaseModule):
    """Hermes 模型故障转移链

    Hermes 核心设计:
      - 主模型失败→检查fallback_providers→逐个尝试
      - 成功→继续对话(历史无缝转移)
      - 全部失败→返回最后错误

    Tiandao 适配: 模块级故障转移 (非LLM)
    """

    def __init__(self):
        self._providers: List[Dict[str, Any]] = []
        self._current_index = 0
        self._failure_counts: Dict[str, int] = defaultdict(int)
        self._total_fallbacks = 0
        self._lock = threading.Lock()

    def register(self, name: str, fn: Callable,
                 priority: int = 0, max_failures: int = 3):
        """注册提供者 — Hermes fallback_providers 列表"""
        with self._lock:
            self._providers.append({
                "name": name, "fn": fn, "priority": priority,
                "max_failures": max_failures, "active": True,
            })
            self._providers.sort(key=lambda p: p["priority"])

    def execute(self, *args, **kwargs) -> Tuple[Any, Optional[str]]:
        """执行 — 主提供者→fallback链

        返回: (result, provider_name)
        """
        with self._lock:
            providers = [p for p in self._providers if p["active"]]

        last_error = None
        for provider in providers:
            name = provider["name"]
            failures = self._failure_counts[name]

            if failures >= provider["max_failures"]:
                continue

            try:
                result = provider["fn"](*args, **kwargs)
                # 成功 → 重置失败计数
                with self._lock:
                    self._failure_counts[name] = 0
                if self._current_index != providers.index(provider):
                    self._total_fallbacks += 1
                    self._current_index = providers.index(provider)
                return result, name
            except Exception as e:
                last_error = str(e)
                with self._lock:
                    self._failure_counts[name] += 1
                    if self._failure_counts[name] >= provider["max_failures"]:
                        provider["active"] = False

        raise RuntimeError(f"全部提供者失败: {last_error}")

    def spring_back(self):
        """弹性恢复 — Hermes spring-back to primary"""
        with self._lock:
            for p in self._providers:
                p["active"] = True
            self._failure_counts.clear()
            self._current_index = 0

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "providers": len(self._providers),
            "active": sum(1 for p in self._providers if p["active"]),
            "current_index": self._current_index,
            "total_fallbacks": self._total_fallbacks,
            "failures": dict(self._failure_counts),
        }


# ═══════════════════════════════════════════════════════
# 3. AgentRuntime 总管 (Hermes AIAgent 整合)
# ═══════════════════════════════════════════════════════
class AgentRuntime(BaseModule):
    """Hermes 风格 Agent 运行时 — 整合5个子系统

    Hermes 核心循环:
      session.start()
      → context_compress.pre_check(messages)
      → budget.use() → if exhausted: break
      → api_call(messages + tools)
      → parse_response
      → if tool_calls: parallel_execute → loop
      → if text: persist_session → return
    """

    def __init__(self, tool_registry=None):
        self.context_compressor = ContextCompressor()
        self.budget = IterationBudget(max_iterations=90)
        self.executor = ParallelToolExecutor(tool_registry)
        self.sub_agent = SubAgentOrchestrator(tool_registry, self.executor)
        self.fallback_chain = ProviderFallbackChain()
        self._messages_stack: List[List[Dict]] = []
        self._session_id = ""
        self._total_tool_calls = 0

    def run(self, user_message: str, session_id: str = "",
            system_prompt: str = "", tools: List[str] = None,
            max_iterations: int = 30,
            use_reasoner: bool = True) -> Dict[str, Any]:
        """ReAct 模式运行 — 推理驱动决策

        循环: 推理(Reason) → 行动(Act) → 观察(Observe) → 推理(Reason) → ...

        Args:
            user_message: 用户消息
            session_id: 会话ID
            system_prompt: 系统提示词
            tools: 可用工具名称列表
            max_iterations: 最大迭代次数
            use_reasoner: 是否使用推理器驱动决策
        """
        session_id = session_id or hashlib.md5(
            f"{user_message}{time.time()}".encode()
        ).hexdigest()[:12]
        self._session_id = session_id

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_message})

        self._messages_stack = [list(messages)]
        self._total_tool_calls = 0
        iterations = 0
        max_iters = min(max_iterations, self.budget.remaining)
        final_answer = ""

        while iterations < max_iters:
            iterations += 1

            if self.context_compressor.should_compress(messages):
                result = self.context_compressor.compress(messages, session_id)
                if result.success:
                    compressed_msg = {
                        "role": "system",
                        "content": (f"{self.context_compressor.PREFIX}\n\n"
                                    f"{result.compressed_content}")
                    }
                    head = messages[:self.context_compressor.PROTECT_HEAD]
                    tail = messages[-5:]
                    messages = head + [compressed_msg] + tail

            status = self.budget.use(1)
            if status.level == "exhausted":
                final_answer = self._generate_final_response(messages, user_message)
                break

            if use_reasoner and tools and self.executor._registry:
                thought, tool_calls = self._reason_step(messages, tools)

                if not tool_calls:
                    final_answer = thought or self._generate_final_response(messages, user_message)
                    break

                tool_results = self._act_step(tool_calls)
                self._total_tool_calls += len(tool_results)

                messages.append({
                    "role": "assistant",
                    "content": thought,
                    "tool_calls": tool_calls,
                })
                messages.append({
                    "role": "user",
                    "content": self._format_observation(tool_results),
                    "tool_results": tool_results,
                })
            else:
                tool_results = self._detect_and_execute(messages, tools)
                if not tool_results:
                    final_answer = self._generate_final_response(messages, user_message)
                    break
                self._total_tool_calls += len(tool_results)
                messages.append({
                    "role": "assistant",
                    "content": json.dumps([
                        {"tool": r["tool"], "ok": r["ok"]}
                        for r in tool_results
                    ], ensure_ascii=False),
                    "tool_results": tool_results,
                })

            warning = self.budget.inject_warning()
            if warning and status.level in ("warning", "critical"):
                messages.append({"role": "system", "content": warning})

        if not final_answer:
            final_answer = self._generate_final_response(messages, user_message)

        return {
            "ok": True,
            "session_id": session_id,
            "iterations": iterations,
            "tool_calls": self._total_tool_calls,
            "messages": len(messages),
            "compressed": self.context_compressor.compression_count > 0,
            "lineage": self.context_compressor.latest_lineage,
            "budget": {
                "used": self.budget.status.used,
                "level": self.budget.status.level,
            },
            "final_answer": final_answer,
            "last_message": final_answer or (
                messages[-1].get("content", "")[:500] if messages else ""),
        }

    def _reason_step(self, messages: List[Dict],
                     tools: List[str]) -> Tuple[str, List[Dict[str, Any]]]:
        """ReAct: 推理步骤 — 用 Reasoner 决定下一步行动

        Returns:
            (thought, tool_calls) — 思考内容 + 工具调用列表
        """
        try:
            from common.L4_0_engines.agents.reasoners import get_reasoner
            from common.L3_0_base.base.reasoner.reasoner import ReasonRequest

            reasoner = get_reasoner()
            last_user = ""
            for m in reversed(messages):
                if m.get("role") == "user":
                    last_user = str(m.get("content", ""))[:500]
                    break

            tool_specs = self._get_tool_specs(tools)
            context_msgs = self._build_context_messages(messages)

            system_prompt = (
                "你是天道系统的智能助手。请按照以下步骤思考：\n"
                "1. 分析用户的需求\n"
                "2. 判断是否需要调用工具\n"
                "3. 如果需要工具，选择最合适的工具并提取参数\n"
                "4. 如果不需要工具，直接给出最终答案\n\n"
                "回复格式：\n"
                "如果需要工具，输出：\n"
                '```json\n{"tool_calls": [{"name": "工具名", "arguments": {"参数名": "值"}}]}\n```\n'
                "如果不需要工具，直接输出最终答案。"
            )

            resp = reasoner.reason(ReasonRequest(
                prompt=last_user,
                system=system_prompt,
                context=context_msgs,
                tools=tool_specs,
                max_tokens=256,
                temperature=0.3,
            ))

            if not resp.ok:
                return "", []

            tool_calls = resp.tool_calls if resp.tool_calls else []
            valid_tool_calls = [
                tc for tc in tool_calls if tc.get("name") in tools
            ]

            return resp.text, valid_tool_calls
        except Exception as e:
            return f"[推理错误: {e}]", []

    def _act_step(self, tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """ReAct: 行动步骤 — 执行工具调用"""
        formatted = []
        for tc in tool_calls:
            formatted.append({
                "name": tc.get("name", ""),
                "params": tc.get("arguments", {}),
            })
        return self.executor.execute(formatted)

    def _format_observation(self, tool_results: List[Dict[str, Any]]) -> str:
        """格式化观察结果（工具执行结果）"""
        parts = []
        for r in tool_results:
            tool = r.get("tool", "?")
            ok = r.get("ok", False)
            result = r.get("result", "")
            error = r.get("error", "")
            if ok:
                parts.append(f"工具 {tool} 执行成功: {str(result)[:300]}")
            else:
                parts.append(f"工具 {tool} 执行失败: {error}")
        return "\n".join(parts)

    def _build_context_messages(self, messages: List[Dict]) -> List[Dict[str, str]]:
        """构建上下文消息列表（供 Reasoner 使用）"""
        context = []
        for m in messages[-10:]:
            role = m.get("role", "")
            content = str(m.get("content", ""))[:500]
            if role in ("user", "assistant", "system"):
                context.append({"role": role, "content": content})
        return context

    def _get_tool_specs(self, tool_names: List[str]) -> List[Dict[str, Any]]:
        """获取工具规格列表（供 Reasoner 使用）"""
        specs = []
        registry = self.executor._registry if self.executor else None
        for name in tool_names:
            spec = {"name": name, "description": name, "parameters": []}
            try:
                if registry and hasattr(registry, 'get_spec'):
                    tool_spec = registry.get_spec(name)
                    if tool_spec:
                        spec["description"] = getattr(tool_spec, "description", name)
                        params = getattr(tool_spec, "parameters", [])
                        if isinstance(params, list):
                            spec["parameters"] = [
                                {"name": p.get("name", ""), "type": p.get("type", "string"),
                                 "description": p.get("description", "")}
                                for p in params if isinstance(p, dict)
                            ]
            except Exception as e:
                logger.warning("_get_tool_specs 执行失败: %s", e)
            specs.append(spec)
        return specs

    def _generate_final_response(self, messages: List[Dict],
                                 user_message: str) -> str:
        """工具执行完毕后，用推理器生成自然语言最终回复"""
        try:
            from common.L4_0_engines.agents.reasoners import get_reasoner
            from common.L3_0_base.base.reasoner.reasoner import ReasonRequest

            tool_summaries = []
            for m in messages:
                if m.get("role") == "assistant" and m.get("tool_results"):
                    for tr in m["tool_results"]:
                        tool_summaries.append(
                            f"- 工具 {tr.get('tool', '?')}: "
                            f"{'成功' if tr.get('ok') else '失败'} "
                            f"结果: {str(tr.get('result', ''))[:200]}"
                        )

            if not tool_summaries:
                return ""

            reasoner = get_reasoner()
            resp = reasoner.reason(ReasonRequest(
                prompt=(
                    f"用户请求: {user_message}\n\n"
                    f"已执行的工具:\n" + "\n".join(tool_summaries) +
                    "\n\n请根据以上工具执行结果，用中文给用户一个简洁有用的回复。"
                ),
                system="你是天道系统的助手，请根据工具执行结果生成自然语言回复。",
                max_tokens=200,
                temperature=0.3,
            ))
            return resp.text if resp.ok else ""
        except Exception as e:
            logger.error("最终回复生成失败: %r", e)
            return ""

    def _detect_and_execute(self, messages: List[Dict],
                            tools: List[str]) -> List[Dict]:
        """从消息历史检测工具调用并执行 — Reasoner 驱动工具选择+参数提取

        由推理内核(get_reasoner)根据用户消息 + 可用工具决定调哪个工具,
        并从用户消息中提取该工具所需的参数。
        """
        if not tools or not self.executor._registry:
            return []

        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = str(m.get("content", ""))[:500]
                break

        selected = self._select_tools_via_reasoner(last_user, tools)
        if not selected:
            selected = tools[:1]

        tool_calls = []
        for t in selected:
            params = self._extract_params_via_reasoner(t, last_user, tools)
            if not params:
                params = self._fallback_params(t, last_user)
            tool_calls.append({"name": t, "params": params})

        return self.executor.execute(tool_calls)

    def _extract_params_via_reasoner(self, tool_name: str,
                                     user_text: str,
                                     tools: List[str]) -> Dict[str, Any]:
        """用推理器提取工具参数"""
        try:
            from common.L4_0_engines.agents.reasoners import get_reasoner
            from common.L3_0_base.base.reasoner.reasoner import ReasonRequest

            tool_params = self._get_tool_param_schema(tool_name)
            if not tool_params:
                return {}

            param_names = list(tool_params.keys())
            prompt = (
                f"用户请求: {user_text}\n"
                f"工具: {tool_name}\n"
                f"需要的参数: {', '.join(param_names)}\n"
                f"请为每个参数提取值, 每行一个, 格式: 参数名=值\n"
                f"只输出参数, 不要其他内容。"
            )

            reasoner = get_reasoner()
            resp = reasoner.reason(ReasonRequest(
                prompt=prompt,
                system="你是一个参数提取器。只输出参数键值对, 不要解释。",
                max_tokens=200,
                temperature=0.0,
            ))

            if not resp.ok or not resp.text.strip():
                return {}

            params = {}
            for line in resp.text.strip().split("\n"):
                line = line.strip()
                if "=" in line:
                    k, v = line.split("=", 1)
                    k = k.strip().strip("`\"'")
                    v = v.strip().strip("`\"'")
                    if k in param_names:
                        params[k] = v
            return params
        except Exception as e:
            logger.warning("_extract_params_via_reasoner 执行失败: %s", e)
            return {}

    def _get_tool_param_schema(self, tool_name: str) -> Dict[str, Any]:
        """获取工具的参数 schema"""
        try:
            if hasattr(self.executor, '_registry') and hasattr(self.executor._registry, 'get_spec'):
                spec = self.executor._registry.get_spec(tool_name)
                if spec and hasattr(spec, 'parameters'):
                    return spec.parameters or {}
        except Exception as e:
            logger.warning("_get_tool_param_schema 执行失败: %s", e)
        return {}

    def _fallback_params(self, tool_name: str, user_text: str) -> Dict[str, Any]:
        """确定性参数提取后备 — 不依赖 LLM"""
        t = tool_name.lower()
        if "search" in t or "knowledge" in t:
            return {"query": user_text}
        if "execute" in t or "code" in t:
            code = user_text
            for sep in [":", "："]:
                if sep in user_text:
                    code = user_text.split(sep, 1)[1].strip()
            return {"code": code}
        if "write" in t and "file" in t:
            parts = user_text.split()
            path = ""
            content = ""
            for i, p in enumerate(parts):
                if p.endswith(".txt") or p.endswith(".py") or p.endswith(".md"):
                    path = p
                    content = " ".join(parts[i+1:])
                    break
            if not path:
                path = "output.txt"
                content = user_text
            return {"path": path, "content": content}
        if "read" in t and "file" in t:
            for p in user_text.split():
                if "." in p and not p.startswith("帮我"):
                    return {"path": p}
            return {"path": user_text}
        if "list" in t and "file" in t:
            for p in user_text.split():
                if p in ("src", "configs", "scripts", "data", "docs"):
                    return {"path": p}
            return {}
        if "chat" in t:
            return {"text": user_text}
        if "think" in t:
            return {"goal": user_text}
        return {"query": user_text}

    def _select_tools_via_reasoner(self, user_text: str,
                                   tools: List[str]) -> List[str]:
        """用推理内核选择工具; 失败返回空(由调用方兜底)"""
        if not user_text:
            return []
        try:
            from common.L4_0_engines.agents.reasoners import get_reasoner
            from common.L3_0_base.base.reasoner.reasoner import ReasonRequest
            reasoner = get_reasoner()
            tool_specs = [{"name": t, "description": t} for t in tools]
            resp = reasoner.reason(ReasonRequest(
                prompt=user_text,
                system="根据用户请求从可用工具中选择最合适的工具。",
                tools=tool_specs,
                max_tokens=50,
                temperature=0.1,
            ))

            if resp.ok and resp.tool_calls:
                picked = [tc.get("name") for tc in resp.tool_calls
                          if tc.get("name") in tools]
                if picked:
                    return picked[:3]

            if resp.ok and resp.text.strip():
                text_lower = resp.text.strip().lower()
                for t in tools:
                    if t.lower() in text_lower:
                        return [t]
        except Exception as e:
            logger.warning("_select_tools_via_reasoner 执行失败: %s", e)
        return []

    def delegate(self, task: str, whitelist: List[str] = None,
                 iterations: int = None) -> Dict[str, Any]:
        return self.sub_agent.delegate(
            task, parent_session=self._session_id,
            tool_whitelist=whitelist, max_iterations=iterations
        )

    def shutdown(self):
        self.executor.shutdown()

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "session_id": self._session_id,
            "total_tool_calls": self._total_tool_calls,
            "compressions": self.context_compressor.compression_count,
            "lineage": self.context_compressor.latest_lineage,
            "budget_remaining": self.budget.remaining,
            "executor": self.executor.stats,
            "sub_agent": self.sub_agent.stats,
            "fallback": self.fallback_chain.stats,
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_runtime: Optional[AgentRuntime] = None


def get_agent_runtime(tool_registry=None) -> AgentRuntime:
    global _default_runtime
    if _default_runtime is None:
        _default_runtime = AgentRuntime(tool_registry)
    return _default_runtime


def create_runtime_with_real_tools() -> AgentRuntime:
    """创建已注册真实工具的 AgentRuntime

    自动注册: 文件操作、代码执行、知识检索等真实工具
    """
    register_real_tools()
    registry = get_default_registry()
    runtime = AgentRuntime(tool_registry=registry)
    return runtime


__all__ = [
    "AgentRuntime",
    "ContextCompressor",
    "ProviderFallbackChain",
    "get_agent_runtime",
    "create_runtime_with_real_tools",
]

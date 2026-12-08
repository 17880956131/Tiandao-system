# -*- coding: utf-8 -*-
"""
天道 Thor Agent — 上下文管理组件

提取自 engine.py，包含:
  TieredCompactor       — ml-intern 分层上下文压缩
  DualUploader          — ml-intern 双重持久化上载器
  EventBroadcasterBase  — ml-intern SSE流式事件广播
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import re, threading, queue, os, time, json
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

from common.L1_0_definitions.constants.path_constants import LOGS_DIR
from common.L4_0_engines.agents.thor._types import EventType
import logging
_logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════
# 4. 分层上下文压缩 (ml-intern ContextManager.compact)
# ═══════════════════════════════════════════════════════
class TieredCompactor(BaseModule):
    """ml-intern ContextManager.compact() — 三级保留+LLM压缩

    ml-intern 压缩策略:
      - 第一级: 系统提示词 (永不被压缩)
      - 第二级: 第一条用户消息/任务提示 (永不被压缩)
      - 第三级: 最近 N 条消息 (untouched_messages=5, 默认保留)
      - 中间消息: LLM压缩为简要决策摘要
      - 超大消息截断: 单条 > 50K tokens → 占位符替换
      - 压缩失败: CompactionFailedError 终止会话 (防止无限循环烧钱)

    Tiandao 适配:
      认知历史的智能压缩 — 保留关键决策, 压缩中间试探
    """

    MAX_MESSAGE_LENGTH = 50000     # ml-intern: 单消息截断阈值
    UNTOUCHED_HEAD = 2             # 头保留 (系统提示+首任务)
    UNTOUCHED_TAIL = 5             # 尾保留 (最近N条)
    COMPACT_THRESHOLD = 0.90       # 模型上下文90%阈值

    def __init__(self, max_context_tokens: int = 128000,
                 compact_threshold: float = None):
        self._max_tokens = max_context_tokens
        self._threshold = compact_threshold or self.COMPACT_THRESHOLD
        self._compaction_count = 0

    def estimate_tokens(self, messages: List[dict]) -> int:
        """ml-intern: token估算"""
        total = 0
        for msg in messages:
            content = str(msg.get("content", ""))
            total += len(content) // 4  # ~4 chars/token
        return total

    def should_compact(self, messages: List[dict]) -> bool:
        return self.estimate_tokens(messages) > self._max_tokens * self._threshold

    def compact(self, messages: List[dict],
                system_prompt: str = "",
                task_prompt: str = "") -> Tuple[List[dict], dict]:
        """ml-intern ContextManager.compact — 分层压缩

        Returns: (压缩后的消息列表, 压缩统计)
        """
        if len(messages) <= self.UNTOUCHED_HEAD + self.UNTOUCHED_TAIL + 2:
            return list(messages), {"compacted": False, "reason": "too_short"}

        # 1. 第一级: 系统提示词 (总是保留)
        head = []
        if system_prompt:
            head.append({"role": "system", "content": system_prompt})

        # 2. 第二级: 首条用户消息 (任务提示, 永不压缩)
        task_msg = None
        for msg in messages:
            if msg.get("role") == "user" and not task_msg:
                task_msg = dict(msg)
                break
        if task_msg:
            head.append(task_msg)

        # 3. 第三级: 中间消息 (LLM压缩为摘要)
        middle = []
        tail_offset = min(self.UNTOUCHED_TAIL, len(messages))
        for msg in messages[len(head):-tail_offset]:
            middle.append(msg)

        # 压缩中间消息为摘要
        summary = self._summarize_middle(middle)
        compacted_msg = {
            "role": "system",
            "content": f"[CONTEXT COMPACTION #{self._compaction_count + 1}] {summary}",
        }

        # 4. 尾部: 最近N条 (未触碰)
        tail = messages[-tail_offset:]

        # 5. 超大消息截断
        for msg in head + tail:
            content = str(msg.get("content", ""))
            if len(content) > self.MAX_MESSAGE_LENGTH:
                msg["content"] = content[:200] + f"... [TRUNCATED {len(content)} chars]"

        result = head + [compacted_msg] + tail
        self._compaction_count += 1

        return result, {
            "compacted": True,
            "removed": len(middle),
            "kept": len(tail) + len(head),
            "compaction_id": self._compaction_count,
        }

    def _summarize_middle(self, messages: List[dict]) -> str:
        """ml-intern: LLM压缩中间消息为简要摘要

        简化: 统计摘要 (无LLM调用时)
        """
        user_turns = sum(1 for m in messages if m.get("role") == "user")
        assistant_turns = sum(1 for m in messages if m.get("role") == "assistant")
        tool_calls = 0
        for m in messages:
            if m.get("role") == "assistant" and m.get("tool_calls"):
                tool_calls += len(m.get("tool_calls", []))

        return (
            f"压缩了 {len(messages)} 条中间消息 "
            f"({user_turns} 用户轮次, {assistant_turns} Agent响应, {tool_calls} 工具调用). "
            f"关键决策已在上下文中体现, 详细试探步骤已移除。"
        )

    def check_compaction_fail(self, messages: List[dict]) -> Optional[str]:
        """ml-intern: 压缩失败保护"""
        est = self.estimate_tokens(messages)
        if est > self._max_tokens * 1.1:
            return (
                f"CompactionFailedError: 压缩后仍超上下文 ({est} > {self._max_tokens}). "
                f"建议拆分任务或缩短对话历史。"
            )
        return None

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "compactions": self._compaction_count,
            "max_tokens": self._max_tokens,
            "threshold": f"{self._threshold:.0%}",
        }


# ═══════════════════════════════════════════════════════
# 5. 双重持久化上载器 (ml-intern SessionUploader)
# ═══════════════════════════════════════════════════════
class DualUploader(BaseModule):
    """ml-intern SessionUploader — 轨迹双重持久化

    ml-intern 模式:
      - 共享组织数据集 (KPI): 用于指标统计
      - 个人私有数据集 (Trace Viewer): 用于调试回溯
      - fire-and-forget: 异步上传, 不阻塞主循环
      - 密钥红化: 保存前自动清理 tokens/secrets

    Tiandao:
      - 管道结果双地上传
      - 清理敏感信息 (token/API key)
    """

    def __init__(self, local_dir: str = None,
                 shared_dir: str = None):
        self._local_dir = local_dir or str(LOGS_DIR / "session")
        self._shared_dir = shared_dir or str(LOGS_DIR / "shared")
        os.makedirs(self._local_dir, exist_ok=True)
        os.makedirs(self._shared_dir, exist_ok=True)
        self._upload_queue: queue.Queue = queue.Queue(maxsize=200)
        self._redaction_patterns = [
            re.compile(r'(sk-[a-zA-Z0-9]{16,})'),
            re.compile(r'(hf_[a-zA-Z0-9]{16,})'),
            re.compile(r'(Bearer\s+[a-zA-Z0-9\-_\.]{16,})'),
            re.compile(r'(api[_-]?key[=:]\s*["\']?[a-zA-Z0-9\-_]{8,}["\']?)', re.I),
        ]
        self._local_count = 0
        self._shared_count = 0
        self._worker = None

    def start_worker(self):
        """ml-intern: 启动后台上传worker"""
        def _worker():
            while True:
                try:
                    session_id, data, meta = self._upload_queue.get(timeout=1)
                    self._do_upload(session_id, data, meta)
                except queue.Empty as e:
                    _logger.warning("_worker 执行失败: %s", e)
                    continue
                except Exception as e:
                    _logger.warning("_worker 执行失败: %s", e)

        self._worker = threading.Thread(target=_worker, daemon=True)
        self._worker.start()

    def upload(self, session_id: str, data: dict,
               meta: dict = None, dual: bool = True):
        """ml-intern: fire-and-forget 异步上传"""
        self._upload_queue.put((session_id, data, meta or {}))

    def _do_upload(self, session_id: str, data: dict, meta: dict):
        """ml-intern: 执行上传 + 密钥红化"""
        redacted = self._redact_secrets(json.dumps(data, ensure_ascii=False))

        # 本地 (Trace Viewer)
        local_path = os.path.join(self._local_dir, f"{session_id}.jsonl")
        with open(local_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps({"data": redacted, "meta": meta}, ensure_ascii=False) + "\n")
        self._local_count += 1

        # 共享 (KPI)
        shared_path = os.path.join(self._shared_dir, f"{session_id}_kpi.jsonl")
        with open(shared_path, 'a', encoding='utf-8') as f:
            kpi_entry = {
                "session_id": session_id,
                "timestamp": time.time(),
                "steps": meta.get("steps", 0),
                "tools_called": meta.get("tools", 0),
                "success": meta.get("success", False),
            }
            f.write(json.dumps(kpi_entry, ensure_ascii=False) + "\n")
        self._shared_count += 1

    def _redact_secrets(self, text: str) -> str:
        """ml-intern: 密钥红化 — 清理tokens/secrets"""
        for pat in self._redaction_patterns:
            text = pat.sub("[REDACTED]", text)
        return text

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "local_uploads": self._local_count,
            "shared_uploads": self._shared_count,
            "queue_size": self._upload_queue.qsize(),
        }


class EventBroadcasterBase(BaseModule):
    """ml-intern EventBroadcaster — SSE流式事件广播

    ml-intern 流程:
      agent内部事件 → event_queue → EventBroadcaster → SSE → 多客户端

    Tiandao:
      管道事件 → broadcast → 客户端实时展示
    """

    def __init__(self, buffer_size: int = 1000):
        self._event_queue: queue.Queue = queue.Queue(maxsize=2000)
        self._subscribers: List[Callable] = []
        self._event_history: deque = deque(maxlen=buffer_size)
        self._lock = threading.Lock()
        self._event_count = 0

    def subscribe(self, callback: Callable):
        """ml-intern: 注册SSE订阅者"""
        with self._lock:
            self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable):
        with self._lock:
            self._subscribers = [s for s in self._subscribers if s != callback]

    def broadcast(self, event_type: EventType, data: Any = None,
                  **extra):
        """ml-intern: 广播事件到所有订阅者"""
        self._event_count += 1
        event = {
            "event_id": self._event_count,
            "type": event_type.value,
            "data": data,
            "timestamp": time.time(),
            **extra,
        }

        # 异步入队 + 历史记录
        self._event_queue.put(event)
        self._event_history.append(event)

        # 推送到所有订阅者
        with self._lock:
            for subscriber in self._subscribers:
                try:
                    subscriber(event)
                except Exception as e:
                    _logger.warning("broadcast 执行失败: %s", e)

    def broadcast_sse(self, event_type: EventType, data: Any = None,
                      **extra) -> str:
        """ml-intern SSE格式 — data: {json}\n\n"""
        self.broadcast(event_type, data, **extra)
        event = self._event_history[-1]
        return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    def get_recent_events(self, n: int = 50) -> List[dict]:
        return list(self._event_history)[-n:]

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "events": self._event_count,
            "subscribers": len(self._subscribers),
            "queue_size": self._event_queue.qsize(),
        }

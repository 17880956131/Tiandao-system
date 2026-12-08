# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
r"""天道自完善记忆系统 — L1-L4 记忆层

GenericAgent 核心设计:
  L0 (META-SOP): 记忆系统本身的元规则 — 如何更新记忆
  L1 (极简索引): global_mem_insight.txt (≤30行) — 导航指针层
  L2 (事实库): global_mem.txt — 环境事实(路径/凭证/配置/经验)
  L3 (记录库): memory/*.md + *.py — 任务级精简记录 + SOP脚本
  L4 (原始会话): L4_raw_sessions/ — 压缩的历史会话

核心公理 (来自 GenericAgent):
  1. 行动验证原则: 任何写入记忆的信息必须源自成功的工具调用结果
     (No Execution, No Memory)
  2. 神圣不可删改: 已验证的有效配置严禁被遗忘/覆盖
  3. 禁止存储易变状态: PID/Session ID/时间戳等禁止入记忆
  4. 最小充分指针: 上层只留最短标识指向下层
"""

import os, time, json, threading, re, logging
from collections import OrderedDict
from typing import Any, Dict, List, Optional
from pathlib import Path

from common.L1_0_definitions.constants.path_constants import resolve, PROJECT_ROOT

from ._types import InsightEntry

_l = logging.getLogger(__name__)


def _resolve_project_root() -> str:
    """解析项目根目录 — 锚定 path_constants 探测出的 PROJECT_ROOT（结构校验：configs/ + src/）"""
    return str(PROJECT_ROOT)


# ═══════════════════════════════════════════════════════
# 1. L1: 极简索引 — GenericAgent global_mem_insight.txt
# ═══════════════════════════════════════════════════════
class Layer1Index(BaseModule):
    """L1 极简索引 — GenericAgent 的 global_mem_insight.txt

    约束:
      - ≤30 行 (GenericAgent 规范)
      - 每行 ≤120 字符
      - 只存储指针, 不存具体内容
      - 按 access_count 热度排序
    """

    MAX_LINES = 30
    MAX_LINE_LENGTH = 120
    MEMORY_SUBDIR = "data"

    def __init__(self, root_dir: str = None):
        self.root_dir = root_dir or _resolve_project_root()
        self._entries: OrderedDict[str, InsightEntry] = OrderedDict()
        self._lock = threading.Lock()
        self._loaded = False

    def _get_path(self) -> str:
        return os.path.join(self.root_dir, self.MEMORY_SUBDIR, "memory", "L1_insight.json")

    def load(self):
        path = self._get_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                for item in data:
                    entry = InsightEntry(**item)
                    self._entries[entry.topic] = entry
        except Exception as e:
            _l.debug("TAG-SI-1: %s", e)
        self._loaded = True

    def save(self):
        path = self._get_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with self._lock:
            items = []
            for e in list(self._entries.values())[:self.MAX_LINES]:
                items.append({
                    "topic": e.topic, "layer": e.layer,
                    "pointer": e.pointer, "summary": e.summary[:80],
                    "verified": e.verified, "created_at": e.created_at,
                    "access_count": e.access_count,
                })
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(items, f, ensure_ascii=False, indent=2)

    def add(self, topic: str, layer: str, pointer: str,
            summary: str = "", verified: bool = True):
        if not verified:
            return
        with self._lock:
            if topic in self._entries:
                entry = self._entries[topic]
                entry.pointer = pointer
                entry.summary = summary or entry.summary
                entry.access_count += 1
            else:
                entry = InsightEntry(
                    topic=topic, layer=layer, pointer=pointer,
                    summary=summary, verified=verified
                )
                self._entries[topic] = entry
            while len(self._entries) > self.MAX_LINES:
                sorted_entries = sorted(
                    self._entries.values(),
                    key=lambda e: (e.access_count, e.created_at)
                )
                if sorted_entries:
                    self._entries.pop(sorted_entries[0].topic, None)
            self._entries.move_to_end(topic)

    def get(self, topic: str) -> Optional[InsightEntry]:
        with self._lock:
            entry = self._entries.get(topic)
            if entry:
                entry.access_count += 1
                self.save()
            return entry

    def search(self, query: str) -> List[InsightEntry]:
        q = query.lower()
        results = []
        with self._lock:
            for e in self._entries.values():
                if q in e.topic.lower() or q in e.summary.lower():
                    results.append(e)
        return results[:10]

    def to_prompt(self) -> str:
        lines = ["=== 记忆导航 (L1) ==="]
        with self._lock:
            for e in list(self._entries.values())[:self.MAX_LINES]:
                limit = self.MAX_LINE_LENGTH - 20
                pointer_str = e.pointer[:30]
                summary_str = (e.summary or "")[:limit]
                tag = "[V]" if e.verified else "[U]"
                lines.append(f"{tag} [{e.layer}] {e.topic} → {pointer_str}")
                if summary_str:
                    lines.append(f"    {summary_str}")
        return "\n".join(lines)

    @property
    def count(self) -> int:
        return len(self._entries)


# ═══════════════════════════════════════════════════════
# 2. L2: 事实库 — GenericAgent global_mem.txt
# ═══════════════════════════════════════════════════════
class Layer2Facts(BaseModule):
    """L2 环境事实 + 经验库

    GenericAgent 存储:
      - 环境配置 (路径/端点/凭证)
      - 用户偏好 (画图风格/颜色偏好/复杂度)
      - 避坑经验 (某些操作会导致错误)
      - 已验证的执行策略

    行动验证原则: 只有成功执行过的信息才可写入
    """

    FACT_CATEGORIES = [
        "environment",
        "preferences",
        "gotchas",
        "strategies",
        "endpoints",
    ]

    def __init__(self, root_dir: str = None):
        self.root_dir = root_dir or _resolve_project_root()
        self._facts: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._loaded = False

    def _get_path(self) -> str:
        return str(resolve('data_root', 'data')) + '/memory/L2_facts.json'

    def load(self):
        path = self._get_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as f:
                    self._facts = json.load(f)
        except Exception as e:
            _l.debug("TAG-SI-2: %s", e)
        self._loaded = True

    def save(self):
        path = self._get_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with self._lock:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(self._facts, f, ensure_ascii=False, indent=2)

    def set(self, category: str, key: str, value: Any,
            verified: bool = False):
        if not verified:
            return
        if category not in self.FACT_CATEGORIES:
            return
        with self._lock:
            self._facts.setdefault(category, {})[key] = {
                "value": value,
                "updated_at": time.time(),
                "verified": True,
            }
            self.save()

    def get(self, category: str, key: str) -> Optional[Any]:
        with self._lock:
            cat = self._facts.get(category, {})
            entry = cat.get(key, {})
            return entry.get("value") if entry else None

    def get_all(self, category: str) -> Dict[str, Any]:
        with self._lock:
            return {
                k: v.get("value") for k, v in
                self._facts.get(category, {}).items()
            }

    def remove(self, category: str, key: str):
        with self._lock:
            cat = self._facts.get(category, {})
            entry = cat.get(key, {})
            if entry and not entry.get("verified"):
                del cat[key]
                self.save()

    def to_prompt(self) -> str:
        lines = ["=== 环境事实 (L2) ==="]
        with self._lock:
            for cat in self.FACT_CATEGORIES:
                cat_data = self._facts.get(cat, {})
                if cat_data:
                    lines.append(f"[{cat}]")
                    for k, v in list(cat_data.items())[:5]:
                        val_str = str(v.get("value", ""))[:80]
                        lines.append(f"  {k}: {val_str}")
        return "\n".join(lines) if len(lines) > 1 else ""


# ═══════════════════════════════════════════════════════
# 3. L3: SOP管理器 — GenericAgent SOP .md 模式
# ═══════════════════════════════════════════════════════
class Layer3SOP(BaseModule):
    """L3 SOP标准操作流程管理器

    GenericAgent 的 SOP 特点:
      - .md 文件既是文档也是可执行流程
      - helper.py 脚本提供代码级执行支持
      - Plan Mode: 探索→规划→执行→验证 三阶段
      - [D] 委托标注: 大工作自动 delegation
      - 执行协议: 每轮 file_read(plan.md) → 找第一个[ ] → 执行 → file_patch标记[✓]

    天道适配:
      - SOP 直接调用 ToolRegistry / AgentOrchestrator
      - 验证阶段调用 TripleEvaluator
      - 记忆更新调用 Layer1Index + Layer2Facts
    """

    def __init__(self, root_dir: str = None):
        self.root_dir = root_dir or _resolve_project_root()
        self._sops: Dict[str, dict] = {}
        self._lock = threading.Lock()

    def _get_sop_dir(self) -> str:
        d = str(resolve('data_root', 'data')) + '/memory/sops'
        os.makedirs(d, exist_ok=True)
        return d

    def register(self, name: str, content: str):
        path = os.path.join(self._get_sop_dir(), f"{name}.md")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        self._sops[name] = {
            "path": path, "content": content,
            "updated_at": time.time()
        }

    def load(self):
        sop_dir = self._get_sop_dir()
        if not os.path.isdir(sop_dir):
            return
        for fname in os.listdir(sop_dir):
            if fname.endswith(".md"):
                name = fname[:-3]
                path = os.path.join(sop_dir, fname)
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    self._sops[name] = {
                        "path": path, "content": content,
                        "updated_at": os.path.getmtime(path)
                    }
                except Exception as e:
                    _l.debug("TAG-SI-3: %s", e)

    def get(self, name: str) -> Optional[str]:
        sop = self._sops.get(name)
        return sop.get("content") if sop else None

    def get_all_names(self) -> List[str]:
        return list(self._sops.keys())

    def to_prompt(self, name: str = None) -> str:
        if name:
            return self.get(name) or f"SOP '{name}' not found"
        lines = ["=== 可用 SOP (L3) ==="]
        for name, sop in self._sops.items():
            content = sop.get("content", "")
            for line in content.split("\n")[:3]:
                if line.startswith("#"):
                    lines.append(f"  {name}: {line.lstrip('# ')[:60]}")
                    break
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════
# 4. L4: 会话压缩 — GenericAgent compress_session.py
# ═══════════════════════════════════════════════════════
class Layer4SessionArchive(BaseModule):
    """L4 原始会话压缩归档

    GenericAgent compress_session.py 逻辑:
      - 自动识别 JSON (Claude content blocks) vs 原始文本
      - 剥离 system prompt + assistant 回显
      - 仅保留 Prompt + Response + USER 交互
      - 按时间戳压缩, scheduler 每12小时触发
    """

    def __init__(self, root_dir: str = None):
        self.root_dir = root_dir or _resolve_project_root()
        self._archive_dir = ""

    def _get_archive_dir(self) -> str:
        if not self._archive_dir:
            self._archive_dir = os.path.join(
                self.root_dir, "data", "memory", "L4_archive"
            )
            os.makedirs(self._archive_dir, exist_ok=True)
        return self._archive_dir

    def compress_turn(self, session_id: str, user_text: str,
                      response_text: str, tool_results: List[dict] = None,
                      metadata: dict = None):
        archive_dir = self._get_archive_dir()
        archive_file = os.path.join(
            archive_dir, f"session_{session_id}.jsonl"
        )
        response_text = self._clean_response(response_text)
        entry = {
            "ts": time.time(),
            "user": user_text[:500],
            "response": response_text[:2000],
            "tools_called": [t.get("tool", "") for t in (tool_results or [])],
            "meta": metadata or {},
        }
        with open(archive_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _clean_response(self, text: str) -> str:
        text = re.sub(r'<thinking>.*?</thinking>', '', text, flags=re.DOTALL)
        text = re.sub(r'<summary>.*?</summary>', '', text, flags=re.DOTALL)
        lines = []
        seen = set()
        for line in text.split("\n"):
            stripped = line.strip()
            if stripped and stripped not in seen:
                lines.append(line)
                seen.add(stripped)
        return "\n".join(lines)

    def get_recent(self, session_id: str, limit: int = 20) -> List[dict]:
        archive_file = os.path.join(
            self._get_archive_dir(), f"session_{session_id}.jsonl"
        )
        if not os.path.exists(archive_file):
            return []
        entries = []
        with open(archive_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    entries.append(json.loads(line.strip()))
                except Exception as e:
                    _l.debug("TAG-SI-4: %s", e)
        return entries[-limit:]

    def get_history_summary(self, session_id: str, limit: int = 10) -> str:
        entries = self.get_recent(session_id, limit)
        if not entries:
            return ""
        lines = ["--- RECENT HISTORY ---"]
        for e in entries:
            user = e.get("user", "")[:120]
            resp = e.get("response", "")[:200]
            if user:
                lines.append(f"[USER] {user}")
            lines.append(f"[Agent] {resp}")
            tools = e.get("tools_called", [])
            if tools:
                lines.append(f"  tools: {', '.join(tools[:3])}")
        lines.append("--- END HISTORY ---")
        return "\n".join(lines)

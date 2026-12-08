# -*- coding: utf-8 -*-
"""天道 Agent 运行时类型定义

包含 dataclass 类型定义和枚举类
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple
from enum import Enum, auto


# ═══════════════════════════════════════════════════════
# 1. BudgetStatus (迭代预算状态)
# ═══════════════════════════════════════════════════════
@dataclass
class BudgetStatus:
    """预算状态"""
    remaining: int
    used: int
    total: int
    level: str   # "normal"|"warning"|"critical"|"exhausted"
    message: str = ""


# ═══════════════════════════════════════════════════════
# 2. CompressionResult (上下文压缩结果)
# ═══════════════════════════════════════════════════════
@dataclass
class CompressionResult:
    """压缩结果"""
    success: bool
    original_tokens_est: int
    compressed_tokens_est: int
    savings_percent: float
    lineage: str          # 会话血缘: parent→child
    compressed_content: str = ""
    prefix: str = "[CONTEXT COMPACTION — REFERENCE ONLY]"


# ═══════════════════════════════════════════════════════
# 3. ToolSafetyClassification (工具安全分类)
# ═══════════════════════════════════════════════════════
class ToolSafetyClassification:
    """Hermes 工具安全分类"""

    # 可并行工具: 只读, 无副作用
    PARALLEL_SAFE_TOOLS = {
        "diagnose_cognitive", "check_convergence", "audit_safety",
        "search_knowledge", "graph_metrics", "memory_recall",
        "meme_stats", "show_genes", "plan_progress",
        "evolve_signals", "autonomous_check",
    }

    # 路径作用域工具: 不同文件可并行
    PATH_SCOPED_TOOLS = {
        "read_file", "index_code",
    }

    # 永不并行工具: 互斥
    NEVER_PARALLEL_TOOLS = {
        "chat_nl",       # 用户交互
        "ask_user",      # 中断提问
        "paint_action",  # 画布修改
        "optimize_code", # 文件修改
        "meme_cycle",    # 种群修改
    }

    # 破坏性命令检测正则
    DESTRUCTIVE_PATTERNS = [
        re.compile(r'\brm\s+-rf\b'), re.compile(r'\bmv\s+\S+\s+/'),
        re.compile(r'\bgit\s+reset\s+--hard'), re.compile(r'\bdd\s+if='),
        re.compile(r'>\s*/dev/'), re.compile(r'\bformat\b'),
        re.compile(r'\bdel\s+/[FS]'),  # Windows
    ]

    @classmethod
    def is_parallel_safe(cls, tool_name: str) -> bool:
        return tool_name in cls.PARALLEL_SAFE_TOOLS

    @classmethod
    def is_never_parallel(cls, tool_name: str) -> bool:
        return tool_name in cls.NEVER_PARALLEL_TOOLS

    @classmethod
    def is_path_scoped(cls, tool_name: str) -> bool:
        return tool_name in cls.PATH_SCOPED_TOOLS

    @classmethod
    def detect_destructive(cls, command: str) -> Optional[str]:
        for pat in cls.DESTRUCTIVE_PATTERNS:
            if pat.search(command):
                return f"检测到破坏性命令: {pat.pattern}"
        return None


__all__ = [
    "BudgetStatus",
    "CompressionResult",
    "ToolSafetyClassification",
]

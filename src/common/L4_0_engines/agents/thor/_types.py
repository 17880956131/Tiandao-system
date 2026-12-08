# -*- coding: utf-8 -*-
from __future__ import annotations
import hashlib
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from common.L3_0_base import BaseModule


# ═══════════════════════════════════════════════════════
# 1. OpType 操作路由 (ml-intern OpType + Actor模型)
# ═══════════════════════════════════════════════════════
from common.L1_0_definitions.types.hardware.compute_engine_types import OpType


@dataclass
class Operation:
    """ml-intern 操作"""
    op_type: OpType
    payload: Any = None
    timestamp: float = field(default_factory=time.time)
    op_id: str = field(default_factory=lambda: hashlib.md5(str(time.time()).encode()).hexdigest()[:8])


# ═══════════════════════════════════════════════════════
# 2. 审批策略引擎 风险等级
# ═══════════════════════════════════════════════════════
class ToolRisk(str, Enum):
    """ml-intern 工具风险等级"""
    READ_ONLY = "read_only"
    SAFE_WRITE = "safe_write"
    NEEDS_APPROVAL = "needs_approval"
    DESTRUCTIVE = "destructive"


@dataclass(frozen=True)
class ToolCallSignature(BaseModule):
    """ml-intern ToolCallSignature — 工具调用指纹

    ML-IT 设计要点:
      - 包含 result_hash: 区分合法轮询(结果变化) vs 死循环(结果不变)
      - 规范化JSON: sort_keys + 紧凑分隔符保证等价JSON产生相同哈希
    """
    name: str
    args_hash: str
    result_hash: Optional[str] = None


@dataclass
class ApprovalRequest:
    """ml-intern approval_required 事件等价"""
    request_id: str
    tool_name: str
    args: dict
    risk: ToolRisk
    reason: str = ""
    timestamp: float = field(default_factory=time.time)


# ═══════════════════════════════════════════════════════
# 3. 事件类型
# ═══════════════════════════════════════════════════════
class EventType(str, Enum):
    """ml-intern 事件类型"""
    TOKEN_STREAM = "token_stream"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    APPROVAL_REQUIRED = "approval_required"
    DOOM_LOOP = "doom_loop"
    ERROR = "error"
    DONE = "done"
    COMPACTED = "compacted"
    COGNITIVE_STATE = 'COGNITIVE_STATE'
    CORRECTION = 'CORRECTION'
    GRIP_FORCE = 'GRIP_FORCE'
    SPEECH = 'SPEECH'
    VERIFICATION = 'VERIFICATION'
    WAIT = 'WAIT'
    YOLO_DETECT = 'YOLO_DETECT'

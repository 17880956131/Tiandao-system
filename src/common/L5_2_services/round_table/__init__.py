# -*- coding: utf-8 -*-
"""
圆桌协议 — 系统间平等协商通讯架构

11 个 C4 系统通过圆桌空间进行通讯：
- 广播模式：一系统发布议题，所有订阅系统收到
- 请求-响应模式：一系统发起请求，指定系统响应
- 轮值议长制：按轮次选举议长，主持议程

设计文档: docs/SYSTEM_TREE_ARCHITECTURE.md 第三章
"""

from __future__ import annotations

from common.L1_0_definitions.types.round_table.message_types import (
    RoundTableMessage, MessagePriority, ConsensusState,
)
from .seat import Seat, SeatStatus
from .space import RoundTableSpace, get_round_table

__all__ = [
    "RoundTableMessage",
    "MessagePriority",
    "ConsensusState",
    "Seat",
    "SeatStatus",
    "RoundTableSpace",
    "get_round_table",
]

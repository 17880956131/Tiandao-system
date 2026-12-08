# -*- coding: utf-8 -*-
"""前馈反馈命令总线类型定义 — L1 定义层版本

从 L4_0_engines.infra.command.frontback.command.bus 下沉的纯类型:
  ChannelCommand / CommandResult (dataclass)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional


@dataclass
class ChannelCommand:
    command_id: str = ""
    channel: str = ""
    wave_band: str = ""
    source: str = ""
    target: str = ""
    payload: Any = None
    priority: int = 3
    ttl_ms: float = 0.0
    sent_at: float = 0.0
    received_at: float = 0.0
    callback: Optional[Callable] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CommandResult:
    command_id: str = ""
    success: bool = False
    latency_ms: float = 0.0
    channel: str = ""
    output: Any = None
    error: str = ""


__all__ = [
    "ChannelCommand",
    "CommandResult",
]

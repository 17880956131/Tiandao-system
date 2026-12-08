# -*- coding: utf-8 -*-
"""社交频道适配器类型定义 — L1 定义层版本

从 L4_0_engines.desktop.services.social.channel.adapter 下沉的纯类型:
  ChannelStatus / AuthMethod (Enum)
  ChannelConfig / ChannelDoctorReport (dataclass)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List


class ChannelStatus(Enum):
    OK = "ok"
    DEGRADED = "degraded"
    DISABLED = "disabled"
    UNKNOWN = "unknown"


class AuthMethod(Enum):
    NONE = "none"
    COOKIE = "cookie"
    TOKEN = "token"
    API_KEY = "api_key"
    LOGIN = "login"


@dataclass
class ChannelConfig:
    """频道配置 — 对标 Agent-Reach 的渠道配置"""
    name: str = ""
    display_name: str = ""
    description: str = ""
    auth_method: AuthMethod = AuthMethod.NONE
    auth_configured: bool = False
    enabled: bool = True
    icon: str = "🌐"
    upstream_tool: str = ""
    search_supported: bool = True
    read_supported: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ChannelDoctorReport:
    """频道自检报告 — 对标 agent-reach doctor"""
    name: str = ""
    status: ChannelStatus = ChannelStatus.UNKNOWN
    auth_ok: bool = False
    upstream_available: bool = False
    search_ok: bool = False
    read_ok: bool = False
    errors: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    latency_ms: float = 0.0


__all__ = [
    "ChannelStatus",
    "AuthMethod",
    "ChannelConfig",
    "ChannelDoctorReport",
]

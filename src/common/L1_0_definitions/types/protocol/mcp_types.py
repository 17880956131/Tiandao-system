# -*- coding: utf-8 -*-
"""MCP 协议类型定义 — L1 定义层版本"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MCPRequest:
    method: str
    params: Dict[str, Any] = field(default_factory=dict)
    request_id: Optional[str] = None


@dataclass
class MCPResponse:
    result: Any = None
    error: Optional[str] = None
    request_id: Optional[str] = None


@dataclass
class MCPToolDescription:
    name: str
    description: str
    parameters: Dict[str, Dict[str, Any]] = field(default_factory=dict)


__all__ = ["MCPRequest", "MCPResponse", "MCPToolDescription"]

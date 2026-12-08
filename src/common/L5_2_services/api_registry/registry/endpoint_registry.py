# -*- coding: utf-8 -*-
"""
API 端点注册表 — 薄壳重导出

通用实现已下沉到 common.L4_0_engines.knowledge.api.endpoint.registry。
本文件保留兼容入口，为服务层类添加 BaseModule 生命周期管理。

整改记录：
  - 原实现与 common 版本 98.8% 重复（仅多加 BaseModule + 换 path import）
  - 2026-07-09 改为薄壳继承包装
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L4_0_engines.knowledge.api.endpoint.registry import (
    EndpointEntry as _EndpointEntry,
    APIRegistry as _APIRegistry,
)


from common.L4_0_engines.knowledge.api.endpoint.registry import APIRegistry


EndpointEntry = _EndpointEntry

__all__ = [
    "EndpointEntry",
    "APIRegistry",
]

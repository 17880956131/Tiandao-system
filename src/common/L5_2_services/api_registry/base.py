# -*- coding: utf-8 -*-
"""API Registry 基类与公共接口

金字塔沉积架构 — 基类在上，具体实现在下

包含:
  - APIEntry: API条目数据类型
  - APIRegistry: 统一API端点注册表
  - EndpointEntry: 端点条目数据类
  - APIMarkdownParser: README.md解析器
  - APIFormatValidator: 格式校验器
  - URLChecker: HTTP存活检测器
  - APIKnowledgeBase: 知识库索引
  - APIKnowledgePipeline: 完整数据管线
"""
from __future__ import annotations

from common.L3_0_base import BaseModule

from typing import Any, Callable, Dict, List, Optional


class APIBaseModule(BaseModule):
    """API Registry 所有模块的根基类"""
    pass


__all__ = [
    "APIBaseModule",
]
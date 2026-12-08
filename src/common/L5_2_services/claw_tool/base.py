# -*- coding: utf-8 -*-
"""Claw Tool 基类与公共接口

金字塔沉积架构 — 基类在上，具体实现在下

包含:
  - ClawToolBase: 工具系统所有模块的根基类
  - AgentOrchestrator: Agent循环编排器
  - PromptBuilder: 系统提示词构建器
  - SandboxRunner: 沙箱代码执行器
"""
from __future__ import annotations

from common.L3_0_base import BaseModule

from typing import Any, Dict, List, Optional


class ClawToolBase(BaseModule):
    """Claw Tool 系统所有模块的根基类"""
    pass


__all__ = [
    "ClawToolBase",
]
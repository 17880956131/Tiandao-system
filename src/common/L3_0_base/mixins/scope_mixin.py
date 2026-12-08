# -*- coding: utf-8 -*-
"""ScopeUtilsMixin — 训练范围规范化（共享层）

从 WholeBrainTrainingEngine 下沉（2026-09-18），通用 scope 规范化工具，
其他组件/系统也可继承使用。

提供：
- _normalize_scope：规范化训练范围（仅接受 full/language/video/image）
- _scope：获取当前训练范围（已规范化）
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class ScopeUtilsMixin:
    """训练范围规范化 Mixin（共享层）

    用法：任何需要控制训练范围（full/language/video/image）的组件继承本 Mixin。
    """

    @staticmethod
    def _normalize_scope(scope: str) -> str:
        """规范化训练范围：仅接受 full/language/video/image，否则回退 full（安全默认）。"""
        s = (scope or "full").strip().lower()
        return s if s in ("full", "language", "video", "image") else "full"

    def _scope(self) -> str:
        """当前训练范围（已规范化）。scope 统一控制数据源与损失合并。"""
        return self._normalize_scope(getattr(self, "_training_scope", "full"))

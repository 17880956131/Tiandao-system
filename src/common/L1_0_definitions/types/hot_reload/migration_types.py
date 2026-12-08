# -*- coding: utf-8 -*-
"""热重载迁移类型定义 — L1 定义层版本"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


from common.L4_0_engines.infra.hot_reload.hot.reload._types import StateMigrationRule


from common.L4_0_engines.infra.hot_reload.hot.reload._types import MigrationPlan


__all__ = ["StateMigrationRule", "MigrationPlan"]

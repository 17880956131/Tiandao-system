# -*- coding: utf-8 -*-
"""
模块统计信息（L1层：纯数据结构层）

从L3_0_base.base.module.module下沉而来。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class ModuleStats:
    """模块统计信息"""
    created_at: float = field(default_factory=time.time)
    call_count: int = 0
    error_count: int = 0
    total_time_ms: float = 0.0
    last_called_at: float = 0.0

    @property
    def avg_time_ms(self) -> float:
        if self.call_count == 0:
            return 0.0
        return self.total_time_ms / self.call_count

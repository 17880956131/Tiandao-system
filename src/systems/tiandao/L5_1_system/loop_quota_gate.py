# -*- coding: utf-8 -*-
"""自主循环配额门控（P73）— 品牌层向后兼容薄壳

规范入口: systems.whole_brain_system.L5_1_system.loop_quota_gate
"""
from systems.whole_brain_system.L5_1_system.loop_quota_gate import *  # noqa: F401,F403
from systems.whole_brain_system.L5_1_system.loop_quota_gate import (  # noqa: F401
    LoopQuotaGate,
    PROCEED,
    QUOTA_EXHAUSTED,
    NO_PROGRESS,
    HEALTH_BLOCKED,
    USER_GATE,
)

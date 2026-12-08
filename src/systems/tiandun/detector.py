# -*- coding: utf-8 -*-
"""天盾 detector — 品牌层向后兼容薄壳

规范入口: systems.defense_chain.detector
"""
from systems.defense_chain.detector import *  # noqa: F401,F403
from systems.defense_chain.detector import (  # noqa: F401
    AdaptiveRateLimiter,
    BehaviorProfiler,
    SecurityScorer,
)

# -*- coding: utf-8 -*-
"""
天机 (Tianji) — 品牌层向后兼容薄壳

[架构-品牌分离] 本目录仅作向后兼容再导出；规范入口为中性目录:
    systems.decision_reasoner (arch_name: DecisionReasoner)

底层代码应使用中性名:
    from systems.decision_reasoner import DecisionReasonerSystem
"""
from systems.decision_reasoner import *  # noqa: F401,F403
from systems.decision_reasoner import __all__  # noqa: F401

from systems.decision_reasoner import (  # noqa: F401
    DecisionReasonerSystem,
    TianjiSystem,
)

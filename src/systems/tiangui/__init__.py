# -*- coding: utf-8 -*-
"""
天规 (Tiangui) — 品牌层向后兼容薄壳

[架构-品牌分离] 本目录仅作向后兼容再导出；规范入口为中性目录:
    systems.rule_engine (arch_name: RuleEngine)

底层代码应使用中性名:
    from systems.rule_engine import RuleEngineSystem
"""
from systems.rule_engine import *  # noqa: F401,F403
from systems.rule_engine import __all__  # noqa: F401

from systems.rule_engine import (  # noqa: F401
    GuardState,
    GuardCheckResult,
    RecursiveSafetyGuard,
    RuleEngineSystem,
    TianguiSystem,
)

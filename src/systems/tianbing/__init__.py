# -*- coding: utf-8 -*-
"""
天兵 (Tianbing) — 品牌层向后兼容薄壳

[架构-品牌分离] 本目录仅作向后兼容再导出；规范入口为中性目录:
    systems.execution_agency (arch_name: ExecutionAgency)

底层代码应使用中性名:
    from systems.execution_agency import ExecutionAgencySystem, TianbingArmy
"""
from systems.execution_agency import *  # noqa: F401,F403
from systems.execution_agency import __all__  # noqa: F401

from systems.execution_agency import (  # noqa: F401
    TianbingAgent,
    TianbingArmy,
    TianbingScheduler,
    TaskPriority,
    TianbingSystem,
    ExecutionAgencySystem,
)

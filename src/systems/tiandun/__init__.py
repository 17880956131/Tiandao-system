# -*- coding: utf-8 -*-
"""
天盾 (Tiandun) — 品牌层向后兼容薄壳

[架构-品牌分离] 本目录仅作向后兼容再导出；规范入口为中性目录:
    systems.defense_chain (arch_name: DefenseChain)

底层代码应使用中性名:
    from systems.defense_chain import DefenseChainSystem, TiandunShield
"""
from systems.defense_chain import *  # noqa: F401,F403
from systems.defense_chain import __all__  # noqa: F401

from systems.defense_chain import (  # noqa: F401
    TiandunShield,
    DefenseChainSystem,
    TiandunSystem,
)

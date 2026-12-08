# -*- coding: utf-8 -*-
"""
天牢 (Tianlao) — 品牌层向后兼容薄壳

[架构-品牌分离] 本目录仅作向后兼容再导出；规范入口为中性目录:
    systems.isolation_layer (arch_name: IsolationLayer)

底层代码应使用中性名:
    from systems.isolation_layer import IsolationLayerSystem, TianlaoPrison
"""
from systems.isolation_layer import *  # noqa: F401,F403
from systems.isolation_layer import __all__  # noqa: F401

from systems.isolation_layer import (  # noqa: F401
    TianlaoPrison,
    IsolationLayerSystem,
    TianlaoSystem,
)

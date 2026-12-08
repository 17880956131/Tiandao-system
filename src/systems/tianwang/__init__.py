# -*- coding: utf-8 -*-
"""
天网 (Tianwang) — 品牌层向后兼容薄壳

[架构-品牌分离] 本目录仅作向后兼容再导出；规范入口为中性目录:
    systems.perception_gateway (arch_name: PerceptionGateway)

底层代码应使用中性名:
    from systems.perception_gateway import PerceptionGatewaySystem, NeuroPerception
"""
from systems.perception_gateway import *  # noqa: F401,F403
from systems.perception_gateway import __all__  # noqa: F401

from systems.perception_gateway import (  # noqa: F401
    NeuroPerception,
    NeuroTianwang,
    NeuroVisualState,
    PerceptionMCPGateway,
    PerceptionGatewaySystem,
    TianWangMCPGateway,
    TianwangSystem,
)

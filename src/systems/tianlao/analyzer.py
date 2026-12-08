# -*- coding: utf-8 -*-
"""天牢 analyzer — 品牌层向后兼容薄壳

规范入口: systems.isolation_layer.analyzer
"""
from systems.isolation_layer.analyzer import *  # noqa: F401,F403
from systems.isolation_layer.analyzer import (  # noqa: F401
    RecidivismDetector,
    CapacityPredictor,
    ViolationCluster,
    RecidivismReport,
    ClusterGroup,
)

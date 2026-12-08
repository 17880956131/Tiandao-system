# -*- coding: utf-8 -*-
"""安全模块 — 物理密钥 + 服务隔离 + 异步引擎 + 维护

层级注册表聚合：
  顶层导入一行可达所有子类：
    from common.L4_0_engines.safety.real.time.security import PhysicalKeyAuth, IsolatedServiceMatrix
"""
from common.L4_0_engines.cognitive.security.auth import PhysicalKeyAuth

_SUBMODULES = {
    "matrix": ["IsolatedServiceMatrix"],
    "instance": ["CognitiveInstance"],
    "engine": ["AsyncParallelEngine"],
    "maintenance": ["SelfMaintenanceSystem"],
    "platform": ["CommercialCognitivePlatform"],
    "cost": ["CostEstimator"],
}


def __getattr__(name):
    import importlib
    _pkg = "common.L4_0_engines.cognitive.security"
    for submod, exports in _SUBMODULES.items():
        if name in exports:
            mod = importlib.import_module(f"{_pkg}.{submod}")
            obj = getattr(mod, name)
            globals()[name] = obj
            return obj
    raise AttributeError(f"module '{_pkg}' has no attribute '{name}'")


__all__ = ["PhysicalKeyAuth"] + [
    name for names in _SUBMODULES.values() for name in names
]

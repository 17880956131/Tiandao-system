"""兼容占位 — 重定向到 pass/manager.py 的真实实现

注意: 'pass' 是 Python 关键字，无法用点号语法导入，
故沿用代码库既有约定，通过 importlib 字符串加载。
"""
import importlib as _il

_m = _il.import_module("common.L4_0_engines.modeling.parameters.pass.manager")

ParameterPassManager = _m.ParameterPassManager
get_param_manager = _m.get_param_manager
initialize_param_manager = _m.initialize_param_manager

__all__ = [
    "ParameterPassManager",
    "get_param_manager",
    "initialize_param_manager",
]

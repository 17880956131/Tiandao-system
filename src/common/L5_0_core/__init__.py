# -*- coding: utf-8 -*-
"""
核心层（common/L5_0_core/）

从 systems.tiandao.L5_0_core 迁移而来。
所有核心组件的通用实现，可被任何系统复用。

迁移记录 (2026-07-06):
  - annotation, audio, camera, cognitive, kg, memory, permissions,
    security, video, vision 全部从 systems.tiandao.L5_0_core 迁入
"""
from __future__ import annotations

import importlib as _importlib
import sys as _sys

_SUBMODULES = [
    "annotation",
    "audio",
    "camera",
    "cognitive",
    "kg",
    "memory",
    "permissions",
    "security",
    "video",
    "vision",
    "path_constants",
    "types",
]

__all__ = list(_SUBMODULES)


class _LazySubmodule:
    """延迟加载子模块代理

    首次属性访问时，用真实模块替换 sys.modules 中的占位，
    以提供 __path__ 等包属性，避免深层子模块导入递归。
    """

    def __init__(self, fqname: str):
        self._fqname = fqname

    def __getattr__(self, name: str):
        fqname = self.__dict__["_fqname"]
        # 移除占位后再真实导入，避免 import 系统命中占位对象造成递归
        if _sys.modules.get(fqname) is self:
            _sys.modules.pop(fqname, None)
        mod = _importlib.import_module(fqname)
        _sys.modules[fqname] = mod
        return getattr(mod, name)


# 预注册子模块到 sys.modules，使 `from common.L5_0_core.kg import ...` 可用
for _name in _SUBMODULES:
    _key = f"common.L5_0_core.{_name}"
    if _key not in _sys.modules:
        _sys.modules[_key] = _LazySubmodule(_key)


def __getattr__(name: str):
    """懒加载子模块与符号"""
    if name in _SUBMODULES:
        mod = _importlib.import_module(f"common.L5_0_core.{name}")
        setattr(_sys.modules[__name__], name, mod)
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

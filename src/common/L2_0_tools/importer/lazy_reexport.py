# -*- coding: utf-8 -*-
"""LazyReExporter — 符号名→子模块懒加载的通用 __getattr__ 实现

    原本散落在各包 __init__.py 里的模式：
        _SYMBOL_MAP = {"X": "pkg.sub.X"}
        def __getattr__(name):
            if name in _SYMBOL_MAP:
                mod = importlib.import_module(_SYMBOL_MAP[name])
                obj = getattr(mod, name)
                globals()[name] = obj
                return obj
            raise AttributeError(...)

    收敛为：
        _lazy = LazyReExporter(_SYMBOL_MAP)
        __getattr__ = _lazy.__getattr__  # + 可选 __dir__ / __all__ 合并

    扫描器通过 hasattr(module, '_lazy_reexport_map') 判断是否为懒加载壳，不再用正
    则猜 docstring。
"""
import importlib
from typing import Any, Dict, Optional, List


class LazyReExporter:
    def __init__(self, symbol_map: Dict[str, str],
                 default_globals: Optional[Dict[str, Any]] = None,
                 ):
        self._map = dict(symbol_map)
        self._globals = default_globals or {}
        self._loaded: Dict[str, Any] = {}

    # -- 核心：__getattr__ 替代 --
    def __getattr__(self, name: str) -> Any:
        if name in self._loaded:
            return self._loaded[name]
        if name in self._map:
            module_path = self._map[name]
            module = importlib.import_module(module_path)
            obj = getattr(module, name)
            self._loaded[name] = obj
            if self._globals is not None:
                self._globals[name] = obj
            return obj
        raise AttributeError(
            f"module has no attribute '{name}'")

    # -- 辅助：生成 __all__ 合并 --
    def merge_all(self, existing_all: Optional[List[str]] = None) -> List[str]:
        base = list(existing_all or [])
        for sym in self._map:
            if sym not in base:
                base.append(sym)
        return base

    # -- 辅助：生成 __dir__ --
    def __dir__(self) -> List[str]:
        return sorted(set(self._map.keys()) | set(self._loaded.keys()))

    # -- 显式标记，供扫描器读取 --
    @property
    def symbol_names(self) -> List[str]:
        return list(self._map.keys())

    @property
    def symbol_map(self) -> Dict[str, str]:
        return dict(self._map)

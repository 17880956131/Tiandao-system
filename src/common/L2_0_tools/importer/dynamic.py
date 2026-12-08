# -*- coding: utf-8 -*-
"""DynamicImporter — 统一动态导入解析器

禁止预编码导入 (from .xxx import), 所有子模块间依赖通过此工具动态解析。

用法:
  from common.L2_0_tools.importer.dynamic import resolve
  CognitiveWaveState = resolve("cognitive.wave_monitor", "CognitiveWaveState")

配置:
  configs/common/registries/dynamic_imports.yaml — 目录→模块映射, 记录每个模块的可用导出符号。
"""

from __future__ import annotations

import importlib
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("DynamicImporter")

_CONFIG: Optional[Dict[str, Any]] = None
_CACHE: Dict[str, Any] = {}
_LOCK = threading.RLock()
_CONFIG_PATH = "configs/common/registries/dynamic_imports.yaml"
_PROJECT_ROOT = "."


def _load_config(project_root: str = ".") -> Dict[str, Any]:
    global _CONFIG
    if _CONFIG is not None:
        return _CONFIG
    with _LOCK:
        if _CONFIG is not None:
            return _CONFIG
        try:
            import yaml
            # [P327] 优先走配置路由（配置文件可能已迁移到子目录）
            fpath = None
            try:
                from common.L3_0_base.config.config_router import get_config_path
                routed = get_config_path("dynamic_imports", required=False)
                if routed:
                    fpath = Path(routed)
            except Exception:  # noqa: BLE001 — L8
                fpath = None
            if fpath is None or not fpath.exists():
                fpath = Path(project_root) / _CONFIG_PATH
            if fpath.exists():
                with open(fpath, "r", encoding="utf-8") as f:
                    _CONFIG = yaml.safe_load(f) or {}
            else:
                _CONFIG = {}
        except Exception:
            _CONFIG = {}
        return _CONFIG


def resolve(group: str, symbol: str,
             project_root: str = None) -> Any:
    """动态解析一个模块符号。

    Args:
      group: 模块路径 (如 "cognitive.wave_monitor")
      symbol: 要解析的类名/函数名 (如 "CognitiveWaveState")
      project_root: 项目根目录, 默认读取 _PROJECT_ROOT

    Returns:
      解析后的类/函数对象, 失败返回 None
    """
    root = project_root or _PROJECT_ROOT

    cache_key = f"{group}:{symbol}"
    if cache_key in _CACHE:
        return _CACHE[cache_key]

    cfg = _load_config(root)
    group_cfg = cfg.get("groups", {}).get(group, {})

    python_path = group_cfg.get("python_path") or group.replace(
        "/", ".").replace("\\", ".")

    with _LOCK:
        if cache_key in _CACHE:
            return _CACHE[cache_key]

        try:
            mod = importlib.import_module(python_path)
            obj = getattr(mod, symbol, None)
            if obj is not None:
                _CACHE[cache_key] = obj
                return obj

            export_map = group_cfg.get("exports", {})
            if symbol in export_map:
                attr_name = export_map[symbol]
                obj = getattr(mod, attr_name, None)
                if obj is not None:
                    _CACHE[cache_key] = obj
                    return obj

        except ImportError as e:
            logger.debug("动态导入失败 %s.%s: %s", group, symbol,
                          str(e)[:60])
        except Exception as e:
            logger.debug("动态解析失败 %s.%s: %s", group, symbol,
                          str(e)[:60])

    return None


def resolve_many(group: str, *symbols: str,
                  project_root: str = None) -> tuple:
    return tuple(resolve(group, s, project_root) for s in symbols)


def inject_locals(frame_globals: dict, group: str,
                   *symbols: str, project_root: str = None):
    for sym in symbols:
        obj = resolve(group, sym, project_root)
        if obj is not None:
            frame_globals[sym] = obj


def set_project_root(path: str):
    global _PROJECT_ROOT
    _PROJECT_ROOT = path


def reload_config():
    global _CONFIG, _CACHE
    with _LOCK:
        _CONFIG = None
        _CACHE.clear()


def get_stats() -> dict:
    return {
        "cached_entries": len(_CACHE),
        "config_groups": len(
            (_CONFIG or {}).get("groups", {})) if _CONFIG else 0,
    }


def init(project_root: str = "."):
    set_project_root(project_root)
    _load_config(project_root)


__all__ = ["resolve", "resolve_many", "inject_locals",
           "set_project_root", "reload_config", "get_stats", "init"]

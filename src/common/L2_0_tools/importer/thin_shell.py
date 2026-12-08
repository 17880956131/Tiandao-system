"""薄壳层通用工具 — 配置驱动的模块别名与懒加载

5 个层级薄壳（L4_0 / L4_1 / L5_0 / L5_1 / L5_2）共享同一套模式：
  - 从 alias_registry.yaml 加载映射表（软失败回退到硬编码基线）
  - 注册 sys.modules 别名（from systems.tiandao.Lx_y.zzz 重定向到 common.Lx_y.zzz）
  - __getattr__ 懒加载子模块

本模块收敛这三套重复逻辑，消除 5 份拷贝。
"""
from __future__ import annotations

import importlib
import os
import sys
from typing import Any, Callable, Dict, Optional
from common.L1_0_definitions.strict_init import handle_init_error


import logging
_logger = logging.getLogger(__name__)
def load_thin_map_from_yaml(
    yaml_key: str,
    fallback_map: Dict[str, str],
    here_file: str,
    yaml_filename: str = "alias_registry.yaml",
) -> Dict[str, str]:
    """从 alias_registry.yaml 加载薄壳映射表。

    多路径回退（参照项目中央配置约定）：
      configs/common/registries/alias_registry.yaml
      ../configs/common/registries/alias_registry.yaml
      ../../configs/common/registries/alias_registry.yaml
      （以及相对于 here_file 的若干层级）

    软失败：yaml 不存在、段缺失、解析失败时，一律回退到 fallback_map。
    """
    here = os.path.dirname(os.path.abspath(here_file))
    candidates = []
    # P327: 优先走配置路由（配置文件可能已迁移到子目录，如 registries/）；
    # 路由不可用时回退到下方多路径探测（L8 自护，不崩）。
    try:
        from common.L3_0_base.config.config_router import get_config_path as _get_cfg
        _stem = os.path.splitext(os.path.basename(yaml_filename))[0]
        _routed = _get_cfg(_stem, required=False)
        if _routed:
            candidates.append(_routed)
    except Exception as e:  # noqa: BLE001
        handle_init_error("thin_shell", e, logger=_logger)
        _logger.debug("load_thin_map_from_yaml 操作失败: %s", e)
    # 优先使用 PathManager 统一路径解析
    try:
        from common.L2_0_tools.path.manager import PathManager
        pm = PathManager()
        pm_path = str(pm.get_configs_dir() / yaml_filename)
        candidates.append(pm_path)
    except Exception as e:  # noqa: BLE001
        handle_init_error("thin_shell", e, logger=_logger)
        _logger.debug("load_thin_map_from_yaml 操作失败: %s", e)
    candidates.extend([
        os.path.abspath(os.path.join(here, "..", "..", "..", "..", "configs", "registries", yaml_filename)),
        os.path.abspath(os.path.join(here, "..", "..", "..", "..", "configs", yaml_filename)),
        os.path.abspath(os.path.join(here, "..", "..", "..", "configs", "registries", yaml_filename)),
        os.path.abspath(os.path.join(here, "..", "..", "..", "configs", yaml_filename)),
        os.path.abspath(os.path.join(here, "..", "..", "configs", "registries", yaml_filename)),
        os.path.abspath(os.path.join(here, "..", "..", "configs", yaml_filename)),
        os.path.abspath(os.path.join("configs", "registries", yaml_filename)),
        os.path.abspath(os.path.join("configs", yaml_filename)),
    ])
    for p in candidates:
        if not os.path.exists(p):
            continue
        try:
            import yaml  # type: ignore
            with open(p, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            tm = cfg.get(yaml_key)
            if isinstance(tm, dict) and tm:
                return dict(tm)
        except Exception as e:  # noqa: BLE001
            handle_init_error("thin_shell", e, logger=_logger)
            continue
    return dict(fallback_map)


class LazyModuleAlias:
    """sys.modules 懒加载别名 — 首次属性访问时才真正导入目标模块。

    用例:
        sys.modules["common.L4_0_engines.cognitive"] = \
            LazyModuleAlias("common.L4_0_engines.cognitive")
    """

    def __init__(self, target_name: str, alias_name: Optional[str] = None):
        self._target_name = target_name
        self._alias_name = alias_name or target_name
        self._loaded: Optional[Any] = None

    def _load(self) -> Any:
        if self._loaded is None:
            self._loaded = importlib.import_module(self._target_name)
            sys.modules[self._alias_name] = self._loaded
        return self._loaded

    def __getattr__(self, name: str) -> Any:
        return getattr(self._load(), name)

    def __dir__(self):
        return dir(self._load())

    def __repr__(self) -> str:
        return f"<LazyModuleAlias {self._alias_name!r} -> {self._target_name!r}>"


def register_module_aliases(
    package_name: str,
    thin_map: Dict[str, str],
) -> None:
    """批量注册 sys.modules 别名，使 `from package.alias import ...` 重定向到目标模块。

    Args:
        package_name: 薄壳包的全名，如 "systems.tiandao.L4_0_engines"
        thin_map: {别名: 目标模块全名}，如 {"cognitive": "common.L4_0_engines.cognitive"}
    """
    for alias, target in thin_map.items():
        key = f"{package_name}.{alias}"
        if key not in sys.modules:
            sys.modules[key] = LazyModuleAlias(target, key)


def make_getattr(
    thin_map: Dict[str, str],
    module_globals: Dict[str, Any],
) -> Callable[[str], Any]:
    """生成包级 __getattr__ 函数，实现子模块的懒加载重导出。

    用法（在 __init__.py 末尾）:
        __getattr__ = make_getattr(_THIN_MAP, globals())
    """
    def __getattr__(name: str) -> Any:
        if name in thin_map:
            mod = importlib.import_module(thin_map[name])
            module_globals[name] = mod
            key = f"{module_globals.get('__name__', '')}.{name}"
            if key in sys.modules and isinstance(sys.modules[key], LazyModuleAlias):
                sys.modules[key] = mod
            return mod
        raise AttributeError(f"module {module_globals.get('__name__', '?')!r} has no attribute {name!r}")
    return __getattr__


def setup_thin_shell(
    yaml_key: str,
    fallback_map: Dict[str, str],
    here_file: str,
    module_globals: Dict[str, Any],
) -> Dict[str, str]:
    """一站式薄壳初始化：加载 yaml → 注册别名 → 安装 __getattr__。

    Args:
        yaml_key: alias_registry.yaml 中的段名，如 "l4_0_engines_thin_map"
        fallback_map: yaml 缺失时的回退映射
        here_file: 调用方 __file__（用于路径推算）
        module_globals: 调用方 globals()（用于注入 __getattr__ 和已加载模块）

    Returns:
        实际生效的 thin_map（来自 yaml 或 fallback）
    """
    thin_map = load_thin_map_from_yaml(yaml_key, fallback_map, here_file)
    package_name = module_globals.get("__name__", "")
    register_module_aliases(package_name, thin_map)
    module_globals["__getattr__"] = make_getattr(thin_map, module_globals)
    return thin_map

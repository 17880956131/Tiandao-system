"""配置叠加加载器 — ConfigStack

统一管理模块集成配置，支持主配置文件 + 子目录分片叠加加载。

加载顺序 (优先级从低到高):
  1. 子文件目录 (configs/systems/integration/modules/*.yaml, 按文件名排序)
     - 同名字段: 先加载的低优先级, 后加载的高优先级覆盖
     - modules/alias_map: 深度合并 (Deep Merge)
     - 顶层键: 浅覆盖 (Shallow Override)
     - 文件内 _priority 整数越大优先级越高
  2. 主配置文件 (configs/systems/integration/module_integration.yaml)
     - _import_dir: "modules/"    → 加载该目录下所有 .yaml
     - _import: ["a.yaml","b.yaml"] → 加载指定文件
     - 自身键值为最高优先级 (覆盖子文件)
  3. 回退路径: 主文件 → 单文件完整加载 (向后兼容)

主文件设计 (≤1000行):
  version: "4.0"
  description: "天道模块集成配置"
  _import_dir: "modules/"
  # 以下为可选覆盖 — 仅在需要覆盖子文件时设置
  # system_mount: {...}
  # training_data_pipeline: {...}

用法:
  from common.L5_2_services.module_registry.config_loader import load_config, reload_config
from common.L1_0_definitions.brand import get_logger
  config = load_config()
  config = load_config(force_reload=True)    # 强制刷新缓存
  config = load_config("modules_override")   # 多目录叠加
"""
import os, yaml
from pathlib import Path
from typing import Dict, Any, Optional, List
from collections import OrderedDict


_CONFIG_ROOT = None
_CACHED_CONFIG: Optional[Dict[str, Any]] = None
_CACHED_REVISION: str = ""


def _try_project_root() -> Path:
    try:
        from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
        return PROJECT_ROOT
    except ImportError:
        return Path(__file__).resolve().parent.parent.parent.parent


def _find_config_root() -> Optional[Path]:
    global _CONFIG_ROOT
    if _CONFIG_ROOT is not None:
        return _CONFIG_ROOT
    candidates = [
        Path("configs"),
        _try_project_root() / "configs",
        Path(os.getcwd()) / "configs",
    ]
    for p in candidates:
        if p.is_dir():
            _CONFIG_ROOT = p
            return p
    return None


def _resolve_integration_root() -> Optional[Path]:
    """P327 批次34：优先用路由定位集成配置目录（configs/systems/integration/），
    路由不可用则回退到 configs/（降级，兼容旧布局）。

    返回集成主配置所在目录；路由命中时该目录同时作为 _import_dir / _import 的解析基准。
    """
    try:
        from common.L3_0_base.config.config_router import get_config_path as _route_get_config_path
        routed = _route_get_config_path("module_integration", required=False)
    except Exception:
        routed = None
    if routed:
        return Path(routed).parent
    return _find_config_root()


def _yaml_load(path: Path) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        import logging
        get_logger("config").error(
            "[配置] YAML 解析失败: %s — %s", path.name, str(e)[:120])
        return {}
    except FileNotFoundError:
        import logging
        get_logger("config").warning(
            "[配置] 文件不存在: %s", path.name)
        return {}
    except UnicodeDecodeError:
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                data = yaml.safe_load(f)
        except Exception:
            import logging
            get_logger("config").warning(
                "[配置] 编码错误: %s", path.name)
            return {}
    return data or {}


def _file_revision(paths: List[Path]) -> str:
    """基于文件列表的 mtime 生成版本标识"""
    import hashlib
    h = hashlib.md5()
    for p in sorted(paths):
        if p.is_file():
            h.update(str(p).encode())
            h.update(str(p.stat().st_mtime).encode())
    return h.hexdigest()


def _load_directory(dir_path: Path) -> List[Dict[str, Any]]:
    """加载目录下所有 .yaml 文件, 按 _priority + 文件名排序"""
    entries = []
    for f in sorted(dir_path.iterdir()):
        if not f.suffix in (".yaml", ".yml"):
            continue
        data = _yaml_load(f)
        if not isinstance(data, dict):
            import logging
            get_logger("config").warning(
                "[配置] 跳过非dict文件: %s (类型=%s)", f.name, type(data).__name__)
            continue
        priority = data.pop("_priority", 0) if isinstance(data, dict) else 0
        entries.append((priority, f.name, data))
    entries.sort(key=lambda x: (x[0], x[1]))
    return [e[2] for e in entries]


def _shallow_merge(base: dict, overlay: dict) -> dict:
    """浅合并: overlay 中的键覆盖 base"""
    merged = dict(base)
    for k, v in overlay.items():
        if k in ("modules", "alias_map"):
            continue
        merged[k] = v
    return merged


def _deep_merge_dicts(base: dict, overlay: dict, path: str = "") -> dict:
    """深度合并两个字典, overlay 覆盖 base"""
    merged = dict(base)
    for k, v in overlay.items():
        key_path = f"{path}.{k}" if path else k
        if k in merged:
            if isinstance(merged[k], dict) and isinstance(v, dict):
                if k == "modules":
                    merged[k] = _merge_modules(merged[k], v, key_path)
                else:
                    merged[k] = _deep_merge_dicts(merged[k], v, key_path)
            else:
                merged[k] = v
        else:
            merged[k] = v
    return merged


def _merge_modules(base: dict, overlay: dict, path: str = "") -> dict:
    """模块合并: 检查重复并报错"""
    merged = dict(base)
    for k, v in overlay.items():
        if k in merged:
            prev_module = merged[k]
            prev_id = prev_module.get("module_id", "?") if isinstance(prev_module, dict) else "?"
            new_id = v.get("module_id", "?") if isinstance(v, dict) else "?"
            if prev_id != new_id and new_id != "?":
                raise ValueError(
                    f"模块冲突 [{path}.{k}]: 已有 module_id='{prev_id}', "
                    f"新值为 '{new_id}'"
                )
            merged[k] = v
        else:
            merged[k] = v
    return merged


def _scan_all_files(root: Path, master_name: str = "module_integration.yaml",
                    extra_dirs: List[str] = None) -> List[Dict[str, Any]]:
    """扫描主文件 + 子目录, 返回按优先级排序的配置片段列表"""
    layers: List[Dict[str, Any]] = []
    seen_files: set = set()

    # Step 0: 预加载 - 先检查是否有 _import_dir 或 _import 的顶层映射文件
    master_path = root / master_name
    if master_path.is_file():
        master_data = _yaml_load(master_path)
        seen_files.add(str(master_path))

        import_dirs = master_data.pop("_import_dir", None)
        import_files = master_data.pop("_import", None)

        # Step 1: 子目录加载 (低优先级)
        all_dirs = []
        if import_dirs:
            if isinstance(import_dirs, str):
                all_dirs.append(import_dirs)
            elif isinstance(import_dirs, list):
                all_dirs.extend(import_dirs)

        if extra_dirs:
            all_dirs.extend(extra_dirs)

        if not all_dirs:
            all_dirs.append("modules/")

        for d in all_dirs:
            dir_path = (root / d) if not os.path.isabs(d) else Path(d)
            if dir_path.is_dir():
                sub_layers = _load_directory(dir_path)
                layers.extend(sub_layers)

        # Step 2: 显式 _import 文件加载
        if import_files:
            if isinstance(import_files, str):
                import_files = [import_files]
            for f in import_files:
                fp = (root / f) if not os.path.isabs(f) else Path(f)
                if fp.is_file() and str(fp) not in seen_files:
                    layers.append(_yaml_load(fp))
                    seen_files.add(str(fp))

        # Step 3: 主文件自身键 (最高优先级)
        if master_data:
            layers.append(master_data)

    elif master_path.parent.is_dir():
        # 无主文件: 回退到 modules/ 目录
        default_dir = root / "modules"
        if default_dir.is_dir():
            layers = _load_directory(default_dir)
        else:
            raise FileNotFoundError(
                f"找不到配置文件: {root} (既无 {master_name} 也无 modules/ 目录)"
            )

    return layers


def _merge_layers(layers: List[Dict[str, Any]]) -> Dict[str, Any]:
    """按优先级合并多个配置层"""
    merged: Dict[str, Any] = {"modules": {}, "alias_map": {}}

    for layer in layers:
        if not isinstance(layer, dict):
            import logging
            get_logger("config").warning(
                "[配置] _merge_layers 跳过非dict层 (类型=%s)", type(layer).__name__)
            continue

        merged = _shallow_merge(merged, layer)

        if "modules" in layer:
            if isinstance(layer["modules"], dict):
                merged["modules"] = _merge_modules(
                    merged["modules"], layer["modules"], "modules")
            else:
                import logging
                get_logger("config").warning(
                    "[配置] modules 不是 dict (类型=%s)，该层模块配置被丢弃",
                    type(layer["modules"]).__name__)

        if "alias_map" in layer:
            if isinstance(layer["alias_map"], dict):
                merged["alias_map"] = _deep_merge_dicts(
                    merged["alias_map"], layer["alias_map"], "alias_map")
            else:
                import logging
                get_logger("config").warning(
                    "[配置] alias_map 不是 dict (类型=%s)，该层别名配置被丢弃",
                    type(layer["alias_map"]).__name__)

    return merged


def load_config(extra_dirs: List[str] = None, force_reload: bool = False) -> Dict[str, Any]:
    """加载合并后的完整配置 (主入口)

    加载链: 子文件(low) → 主文件(high) → 合并

    Args:
      extra_dirs: 额外的子文件目录 (最高优先级)
      force_reload: 强制重新加载, 忽略缓存
    """
    global _CACHED_CONFIG, _CACHED_REVISION

    root = _resolve_integration_root()
    if root is None:
        raise FileNotFoundError("找不到 configs/ 目录")

    if not force_reload and _CACHED_CONFIG is not None:
        return _CACHED_CONFIG

    layers = _scan_all_files(root, extra_dirs=extra_dirs)
    config = _merge_layers(layers)
    _CACHED_CONFIG = config
    return config


def reload_config() -> Dict[str, Any]:
    """强制重新加载 (不清子文件缓存)"""
    global _CACHED_CONFIG
    _CACHED_CONFIG = None
    return load_config(force_reload=True)


def load_module_config(**kwargs) -> Dict[str, Any]:
    """向后兼容别名 → load_config"""
    return load_config(**kwargs)


def get_config_path() -> str:
    """返回实际加载路径"""
    root = _resolve_integration_root()
    if root is None:
        return "configs/"
    master = root / "module_integration.yaml"
    if master.is_file():
        modules_dir = root / "modules"
        if modules_dir.is_dir():
            return f"{root.name}/module_integration.yaml + {len(list(modules_dir.iterdir()))} 子文件"
        return str(master)
    return str(root)


def get_loaded_files() -> int:
    """返回已加载的配置文件数量"""
    root = _resolve_integration_root()
    if root is None:
        return 0
    count = 0
    master = root / "module_integration.yaml"
    if master.is_file():
        count += 1
    modules_dir = root / "modules"
    if modules_dir.is_dir():
        count += len([f for f in modules_dir.iterdir() if f.suffix in (".yaml", ".yml")])
    return count


def validate_config(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """验证配置完整性并返回报告"""
    if config is None:
        config = load_config()

    modules = config.get("modules", {})
    aliases = config.get("alias_map", {})
    init_order = config.get("init_order", [])

    enabled = {k: v for k, v in modules.items()
               if isinstance(v, dict) and v.get("enabled", True)}

    report = {
        "total_modules": len(modules),
        "enabled_modules": len(enabled),
        "total_aliases": len(aliases),
        "init_order_entries": len(init_order),
        "files_loaded": get_loaded_files(),
        "top_level_keys": [k for k in config.keys()
                          if k not in ("modules", "alias_map")],
    }
    return report


def print_config_summary():
    """打印配置摘要 (调试用)"""
    report = validate_config()
    print(f"配置加载摘要:")
    print(f"  文件数:   {report['files_loaded']}")
    print(f"  模块:     {report['enabled_modules']}/{report['total_modules']} 启用")
    print(f"  别名:     {report['total_aliases']}")
    print(f"  初始化:   {report['init_order_entries']} 条目")
    print(f"  顶层键:   {report['top_level_keys']}")

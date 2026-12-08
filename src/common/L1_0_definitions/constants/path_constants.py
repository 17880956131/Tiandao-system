# -*- coding: utf-8 -*-
"""
统一路径系统 — 项目所有路径的唯一入口

读取 configs/common/path/path_registry.yaml → 模块级 Path 常量 → resolve() 统一查询

用法:
  from common.L1_0_definitions.constants.path_constants import CONFIG_DIR, WEIGHTS_DIR, resolve
  config = CONFIG_DIR / "config.yaml"
  weight_file = resolve("data_weights_dir") / "cognitive_matrix.npy"

与 path_registry.yaml 声明一致 — 这是唯一权威路径来源。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

_REGISTRY = "configs/common/path/path_registry.yaml"
# P327: path_registry.yaml 已迁入 configs/common/path/；旧路径保留用于降级（L8）。
# 权威路径必须置于首位：否则 src/ 等中间层级若残留同名占位目录，
# _find_project_root() 会在该层误判为项目根（历史事故：PROJECT_ROOT 解析为 src）。
_REGISTRY_CANDIDATES = (
    "configs/common/path/path_registry.yaml",
    "configs/common/path/path_registry.yaml",
    "configs/common/path/path_registry.yaml",
)


import logging
_logger = logging.getLogger(__name__)
def _looks_like_project_root(path: Path) -> bool:
    # 项目根结构判据：须同时含 configs/ 与 src/ 目录。
    # 中间层（如 src/、src/common/）即使残留同名注册表文件也无法通过此校验，
    # 从根本上杜绝 PROJECT_ROOT 误落 src\。
    return (path / "configs").is_dir() and (path / "src").is_dir()


def _find_project_root() -> Path:
    # 必须校验为「文件」：历史上 src/ 下残留过同名空目录（如
    # src/configs/common/path/path_registry.yaml 是目录），.exists() 会被目录诱骗，
    # 导致 PROJECT_ROOT 误判为 src（进而 data/users.db、configs/... 全部锚错）。
    # 叠加 _looks_like_project_root 结构校验，双重防护。
    current = Path(__file__).resolve().parent
    for _ in range(10):
        for _rel in _REGISTRY_CANDIDATES:
            if (current / _rel).is_file() and _looks_like_project_root(current):
                return current
        if current.parent == current:
            break
        current = current.parent
    # 回退保护：CWD 可能落在 src/ 等中间层级，绝不无条件采信。
    # 仅当 CWD 通过结构校验时才采用；否则回退到源码仓的确定位置
    # （path_constants.py 上溯 4 级 = 项目根），避免影子目录写入源码仓。
    cwd = Path.cwd()
    if _looks_like_project_root(cwd):
        return cwd
    return Path(__file__).resolve().parents[4]


PROJECT_ROOT: Path = _find_project_root()


def _anchor(candidate: Path) -> Path:
    """相对路径一律锚定到项目根，禁止 CWD 落在 src/ 时把产物写入源码仓"""
    if candidate.is_absolute():
        return candidate
    if PROJECT_ROOT is not None:
        return PROJECT_ROOT / candidate
    return candidate


def _resolve_registry_path() -> Path:
    """P327 路由优先：优先从配置路由获取 path_registry 路径，失败回退候选路径（L8 降级）。"""
    try:
        from common.L3_0_base.config.config_router import get_config_path

        routed = get_config_path("path_registry", required=False)
        if routed and os.path.isfile(routed):
            return Path(routed)
    except Exception as e:
        _logger.debug("_resolve_registry_path 操作失败: %s", e)
    for rel in _REGISTRY_CANDIDATES:
        candidate = PROJECT_ROOT / rel
        if candidate.is_file():
            return candidate
    return PROJECT_ROOT / _REGISTRY


def _load_path_registry() -> Dict[str, Path]:
    registry = _resolve_registry_path()
    if not registry.exists():
        return {}

    try:
        config = yaml.safe_load(registry.read_text(encoding="utf-8"))
        if not config or 'paths' not in config:
            return {}

        paths: Dict[str, Path] = {}
        for key, info in config['paths'].items():
            raw = info.get('path', str(info)) if isinstance(info, dict) else str(info)
            paths[key] = _anchor(Path(os.path.expandvars(raw)).expanduser())
        return paths
    except (yaml.YAMLError, OSError, KeyError):
        return {}


_PATHS = _load_path_registry()


def _get(key: str, default: str) -> Path:
    return _anchor(_PATHS.get(key, Path(default)))


# ── 模块级 Path 常量 ──

CONFIG_DIR: Path  = _get('config_root', 'configs')
DATA_DIR: Path     = _get('data_root', 'data')
LOGS_DIR: Path     = _get('logs_root', 'logs')
BACKUPS_DIR: Path  = _get('backups_root', 'backups')
SCRIPTS_DIR: Path  = _get('script_root', 'scripts')
SRC_DIR: Path      = _get('src_root', 'src')
TESTS_DIR: Path    = _get('test_root', 'tests')
DOCS_DIR: Path     = _get('docs_root', 'docs')

PATH_REGISTRY_FILE: Path    = _get('path_registry_config', 'configs/common/path/path_registry.yaml')
MODULE_CONFIG_FILE: Path    = _get('module_config', 'configs/module_config.yaml')
SYSTEM_CONFIG_FILE: Path    = _get('system_config', 'configs/common/runtime/system.yaml')
MODEL_REGISTRY_FILE: Path   = _get('model_registry_config', 'configs/common/registries/model_registry.yaml')
INTEGRATION_FLOW_FILE: Path = _get('integration_flow_config', 'configs/model/cognitive/integration_flow.yaml')
PATH_MAPPINGS_FILE: Path    = _get('path_mappings_config', 'configs/path_mappings.json')

OUTPUT_DIR: Path      = _get('logs_output_dir', 'logs/output')
REFLECTIONS_DIR: Path = _get('logs_reflections_dir', 'logs/reflections')
ERRORS_DIR: Path      = _get('logs_errors_dir', 'logs/errors')

MODELS_DIR: Path    = _get('data_models_dir', 'data/models')
WEIGHTS_DIR: Path   = _get('data_weights_dir', 'data/weights')
KNOWLEDGE_DIR: Path = _get('data_knowledge_dir', 'data/knowledge')
EXPORTS_DIR: Path   = _get('exports_dir', 'data/exports')
CACHE_DIR: Path     = _get('cache_dir', 'data/cache')
FEATURE_SLICES_DIR: Path = _get('feature_slices', 'data/slices')
DATABASE_DIR: Path  = _get('data_database_dir', 'data/database')
STATES_DIR: Path    = _get('data_states_dir', 'data/states')
KNOWLEDGE_DB: Path  = _get('data_knowledge_db', 'data/database/knowledge.db')
TIANDAO_STATE: Path = _get('data_tiandao_state', 'data/states/tiandao_state.json')

CHECKPOINTS_DIR: Path     = _get('data_checkpoints_dir', 'data/checkpoints')
DATA_BACKUPS_DIR: Path    = _get('data_backups_dir', 'data/backups')
SNAPSHOTS_DIR: Path       = _get('data_snapshots_dir', 'data/snapshots')
MEMORIES_DB: Path         = _get('data_memories_db', 'data/database/memories.db')
KG_FILE: Path             = _get('data_knowledge_graph', 'data/knowledge/knowledge_graph.json')
KG_WEIGHT_MAPPINGS: Path  = _get('data_knowledge_weight_mappings', 'data/knowledge/knowledge_weight_mappings.json')
MODEL_REGISTRY: Path      = _get('data_model_registry', 'data/models/model_registry.json')
INTEGRITY_MANIFEST: Path  = _get('data_integrity_manifest', 'data/states/integrity_manifest.json')
API_REGISTRY: Path        = _get('data_api_registry', 'data/external/api_registry.json')
KG_EXPORT: Path           = _get('data_kg_export', 'data/knowledge/kg_export.json')
DIAGNOSTIC_DIR: Path      = _get('data_diagnostic_reports', 'logs/diagnostics')


def reload() -> None:
    global _PATHS
    _PATHS = _load_path_registry()


def get_path(key: str, default: Optional[str] = None) -> Optional[Path]:
    found = _PATHS.get(key, Path(default) if default else None)
    return _anchor(found) if found is not None else None


def resolve(key: str, default: Optional[str] = None) -> Path:
    """统一路径查询 — 全项目唯一入口"""
    return _anchor(_PATHS.get(key, Path(default) if default else Path(key)))


def resolve_rel(key: str, default: Optional[str] = None) -> str:
    """返回相对项目根目录的路径字符串"""
    return str(resolve(key, default)).replace("\\", "/")


_SYS_CONFIG: Optional[Dict[str, Any]] = None


def _resolve_system_config_path() -> Path:
    """P327 路由优先：优先从配置路由获取 system 路径，失败回退旧路径（L8 降级）。"""
    try:
        from common.L3_0_base.config.config_router import get_config_path

        routed = get_config_path("system", required=False)
        if routed and os.path.exists(routed):
            return Path(routed)
    except Exception as e:
        _logger.debug("_resolve_system_config_path 操作失败: %s", e)
    for candidate in (
        PROJECT_ROOT / "configs" / "runtime" / "system.yaml",
        PROJECT_ROOT / "configs" / "system.yaml",
    ):
        if candidate.exists():
            return candidate
    return PROJECT_ROOT / "configs" / "runtime" / "system.yaml"


def get_system_config(reload: bool = False) -> Dict[str, Any]:
    global _SYS_CONFIG
    if _SYS_CONFIG is not None and not reload:
        return _SYS_CONFIG
    cfg_path = _resolve_system_config_path()
    try:
        if cfg_path.exists():
            _SYS_CONFIG = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        else:
            _SYS_CONFIG = {}
    except Exception:
        _SYS_CONFIG = {}
    return _SYS_CONFIG


def config_get(*keys: str, default: Any = None) -> Any:
    cfg = get_system_config()
    val = cfg
    for k in keys:
        if isinstance(val, dict) and k in val:
            val = val[k]
        else:
            return default
    return val


__all__ = [
    'PROJECT_ROOT',
    'CONFIG_DIR', 'DATA_DIR', 'LOGS_DIR', 'BACKUPS_DIR',
    'SCRIPTS_DIR', 'SRC_DIR', 'TESTS_DIR', 'DOCS_DIR',
    'PATH_REGISTRY_FILE', 'MODULE_CONFIG_FILE', 'SYSTEM_CONFIG_FILE',
    'MODEL_REGISTRY_FILE', 'INTEGRATION_FLOW_FILE', 'PATH_MAPPINGS_FILE',
    'OUTPUT_DIR', 'REFLECTIONS_DIR', 'ERRORS_DIR',
    'MODELS_DIR', 'WEIGHTS_DIR', 'KNOWLEDGE_DIR',
    'CHECKPOINTS_DIR', 'DATA_BACKUPS_DIR', 'SNAPSHOTS_DIR',
    'MEMORIES_DB', 'KG_FILE', 'KG_WEIGHT_MAPPINGS',
    'MODEL_REGISTRY', 'INTEGRITY_MANIFEST',
    'API_REGISTRY', 'KG_EXPORT', 'DIAGNOSTIC_DIR',
    'reload', 'get_path', 'resolve', 'config_get', 'get_system_config',
]

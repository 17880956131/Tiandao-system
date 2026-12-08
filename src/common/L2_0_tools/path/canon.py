r"""
路径规范解析器 (Path Canon) — 项目唯一路径入口

合并 path_spec.yaml + path_registry.yaml,
提供别名重定向、前缀强制、合规检查。

用法:
    from common.L2_0_tools.path.canon import path_canon
    path_canon.resolve("data/weights/core")   # → data/weights/core
    path_canon.resolve("data/temp/cache")     # → data/temp/cache
    path_canon.ensure("data/checkpoints/latest")  # → ensure data/checkpoints/latest exists
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L2_0_tools.tools_core.tool_base import ToolBase

import os, yaml, logging
from common.L1_0_definitions.brand import get_logger
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT as _PROJECT_ROOT
from pathlib import Path
from typing import Dict, List, Optional

from common.L1_0_definitions.strict_init import handle_init_error
_logger = get_logger("path_canon")


class PathCanon(ToolBase):
    _instance: Optional[PathCanon] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def __init__(self):
        if self._loaded:
            return
        self._loaded = True
        self._project_root = _PROJECT_ROOT
        self._registry: Dict[str, str] = {}
        self._aliases: Dict[str, str] = {}
        self._data_prefix: List[str] = []
        self._logs_prefix: List[str] = []
        self._forbidden: List[str] = []
        self._violations: List[str] = []
        # 顶层实体绑定（systems / models / modules / shells）
        self._systems: Dict[str, dict] = {}
        self._models: Dict[str, dict] = {}
        self._module_registry: Dict[str, dict] = {}
        self._shell_resolution: Dict[str, str] = {}

        self._load_configs()

    def _load_configs(self):
        configs_dir = self._project_root / "configs"

        spec_path = configs_dir / "path_spec.yaml"  # P327 降级用当前路径
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _routed = get_config_path("path_spec", required=False)
            if _routed and Path(_routed).exists():
                spec_path = Path(_routed)
        except Exception as e:  # noqa: BLE001
            handle_init_error("path_canon", e, logger=_logger)
            _logger.debug("_load_configs 操作失败: %s", e)
        if spec_path.exists():
            with open(spec_path, "r", encoding="utf-8") as f:
                spec = yaml.safe_load(f) or {}
            self._aliases = {str(k): str(v) for k, v in spec.get("aliases", {}).items()}
            self._data_prefix = [str(x) for x in spec.get("data_prefix_enforced", [])]
            self._logs_prefix = [str(x) for x in spec.get("logs_prefix_enforced", [])]
            self._forbidden = [str(x) for x in spec.get("forbidden_dirs", [])]
            _logger.debug("path_spec loaded: %d aliases, %d data_prefix, %d forbidden",
                         len(self._aliases), len(self._data_prefix), len(self._forbidden))

        registry_path = configs_dir / "path_registry.yaml"  # P327 降级用当前路径
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _routed = get_config_path("path_registry", required=False)
            if _routed and Path(_routed).exists():
                registry_path = Path(_routed)
        except Exception as e:  # noqa: BLE001
            handle_init_error("path_canon", e, logger=_logger)
            _logger.debug("_load_configs 操作失败: %s", e)
        if registry_path.exists():
            with open(registry_path, "r", encoding="utf-8") as f:
                reg = yaml.safe_load(f) or {}
            paths = reg.get("paths", {})
            for key, val in paths.items():
                if isinstance(val, dict):
                    p = val.get("path", "")
                    if p:
                        self._registry[str(key)] = str(p)
                elif isinstance(val, str):
                    self._registry[str(key)] = str(val)
            # 加载顶层实体绑定（systems / models）
            self._systems = reg.get("systems", {}) or {}
            self._models = reg.get("models", {}) or {}
            _logger.debug("path_registry loaded: %d paths, %d systems, %d models",
                         len(self._registry), len(self._systems), len(self._models))

    def _load_module_registry(self):
        """懒加载 configs/module_registry（切片目录，单文件回退）— 与 module_registry 协同"""
        if self._module_registry:
            return
        # 用智能配置路由找 module_registry/ 目录
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _index_path = get_config_path("module_registry", required=False)
            if _index_path:
                # 取 _index.yaml 的目录，就是 module_registry/ 目录
                reg_dir = Path(_index_path).parent
            else:
                reg_dir = self._project_root / "configs" / "model" / "module_registry"
        except Exception as e:  # noqa: BLE001
            handle_init_error("path_canon", e, logger=_logger)
            reg_dir = self._project_root / "configs" / "model" / "module_registry"
        entries = []
        if reg_dir.is_dir():
            for f in sorted(reg_dir.rglob("[0-9]*.yaml")):
                try:
                    with open(f, "r", encoding="utf-8") as fh:
                        reg = yaml.safe_load(fh) or {}
                    entries.extend(reg.get("modules", []) or [])
                except Exception as e:  # noqa: BLE001
                    handle_init_error("path_canon", e, logger=_logger)
                    _logger.debug("module_registry shard load failed: %s", e)
        else:
            registry_path = self._project_root / "configs" / "_archive" / "20260804_module_registry.yaml"
            if not registry_path.exists():
                return
            try:
                with open(registry_path, "r", encoding="utf-8") as f:
                    reg = yaml.safe_load(f) or {}
                entries = reg.get("modules", []) or []
            except Exception as e:  # noqa: BLE001
                handle_init_error("path_canon", e, logger=_logger)
                _logger.debug("module_registry load failed: %s", e)
                return
        for m in entries:
            mid = m.get("module_id")
            if mid:
                self._module_registry[str(mid)] = m

    def _load_shell_resolution(self):
        """懒加载 configs/common/infra/shell_resolution.yaml — 与 shell_resolution 协同"""
        if self._shell_resolution:
            return
        # P327: 优先走配置路由（配置文件可能已迁移到子目录）；
        # 路由不可用 / 未注册 / 目标缺失 → 降级为 configs/common/infra/shell_resolution.yaml（L8 自护，不崩）
        shell_path = None
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _routed = _get_cfg("shell_resolution", required=False)
            if _routed:
                shell_path = Path(_routed)
        except Exception:  # noqa: BLE001 — 路由不可用时回退旧路径
            shell_path = None
        if shell_path is None:
            shell_path = self._project_root / "configs" / "shell_resolution.yaml"
        if not shell_path.exists():
            return
        try:
            with open(shell_path, "r", encoding="utf-8") as f:
                reg = yaml.safe_load(f) or {}
            resolutions = reg.get("resolutions", {}) or {}
            # resolutions 在 YAML 中是 dict（key 为条目名），统一提取为 list of dict
            entries = (resolutions.values() if isinstance(resolutions, dict)
                       else resolutions)
            for r in entries:
                if not isinstance(r, dict):
                    continue
                shell = r.get("shell_path") or r.get("shell_file")
                real = r.get("real_path") or r.get("real_file")
                if shell and real:
                    self._shell_resolution[str(shell)] = str(real)
        except Exception as e:  # noqa: BLE001
            handle_init_error("path_canon", e, logger=_logger)
            _logger.debug("shell_resolution load failed: %s", e)

    @property
    def project_root(self) -> Path:
        return self._project_root

    def reload(self):
        self._registry.clear()
        self._aliases.clear()
        self._data_prefix.clear()
        self._logs_prefix.clear()
        self._forbidden.clear()
        self._systems.clear()
        self._models.clear()
        self._module_registry.clear()
        self._shell_resolution.clear()
        self._load_configs()

    # ── 核心: 路径解析 ─────────────────────────────────────

    def resolve(self, path: str, strict: bool = True) -> str:
        """
        解析路径 → 合规化

        规则:
          1. 别名重定向: config → configs, temp → data/temp
          2. 前缀强制: weights → data/weights
          3. 禁止检查: 不返回禁止目录
        """
        if not path:
            return path

        original = path
        path = path.replace("\\", "/")

        # 1. 别名重定向
        parts = path.strip("/").split("/")
        if parts[0] in self._aliases:
            new_first = self._aliases[parts[0]]
            parts = new_first.split("/") + parts[1:]
            path = "/".join(parts)

        # 2. 前缀强制: weights → data/weights (如果第一段在 data_prefix 中)
        parts = path.strip("/").split("/")
        if parts[0] in self._data_prefix:
            parts = ["data"] + parts
            path = "/".join(parts)

        # 3. logs 前缀强制
        parts = path.strip("/").split("/")
        if parts[0] == "logs":
            pass
        elif len(parts) >= 2 and parts[0] == "data" and parts[1] in self._logs_prefix:
            # 日志子目录不应该在 data/ 下, 迁移到 logs/
            if strict:
                old_path = path
                parts[0] = "logs"
                path = "/".join(parts)
                _logger.debug("logs prefix corrected: %s → %s", old_path, path)

        # 4. 禁止检查
        parts = path.strip("/").split("/")
        if parts[0] in self._forbidden:
            path = "data/" + path
            if strict:
                self._violations.append(f"forbidden_dir: {original} → auto-corrected to {path}")

        return path

    def resolve_path(self, path: str) -> Path:
        return self._project_root / self.resolve(path)

    def ensure(self, path: str) -> Path:
        p = self.resolve_path(path)
        p.mkdir(parents=True, exist_ok=True)
        return p

    # ── 便捷方法 ────────────────────────────────────────────

    def get_data_dir(self, sub: str = "") -> Path:
        return self.resolve_path(f"data/{sub}") if sub else self.resolve_path("data")

    def get_weights_dir(self, sub: str = "") -> Path:
        return self.resolve_path(f"data/weights/{sub}") if sub else self.resolve_path("data/weights")

    def get_checkpoints_dir(self, sub: str = "") -> Path:
        return self.resolve_path(f"data/checkpoints/{sub}") if sub else self.resolve_path("data/checkpoints")

    def get_logs_dir(self, sub: str = "") -> Path:
        return self.resolve_path(f"logs/{sub}") if sub else self.resolve_path("logs")

    def get_configs_dir(self, name: str = "") -> Path:
        if not name:
            return self.resolve_path("configs")
        # P327: 优先走配置路由（配置文件可能已迁移到子目录）；
        # 路由不可用 / 未注册 / 目标缺失 → 降级为 configs/<name>（L8 自护，不崩）
        if "/" not in name and "\\" not in name:
            _key = name
            for _ext in (".yaml", ".yml", ".json"):
                if _key.endswith(_ext):
                    _key = _key[: -len(_ext)]
                    break
            try:
                from common.L3_0_base.config.config_router import get_config_path as _get_cfg
                _routed = _get_cfg(_key, required=False)
                if _routed:
                    return Path(_routed)
            except Exception as e:
                _logger.debug("get_configs_dir 操作失败: %s", e)
        return self.resolve_path(f"configs/{name}")

    # ── 合规扫描 ───────────────────────────────────────────

    def get_violations(self) -> List[str]:
        return list(self._violations)

    def clear_violations(self):
        self._violations.clear()

    def check_dir_exists(self, rel_path: str) -> bool:
        return self.resolve_path(rel_path).exists()

    # ── 顶层实体自动分配（systems / models / modules / shells）──────
    #
    # 未来所有新功能通过名字查找路径：
    #   get_system_dir("tianwang")  → src/tianwang/
    #   get_model_dir("self_assembling_model") → src/common/L4_0_engines/evolution/self_evolving/
    #   resolve_entity("tianwang")  → 统一入口，先 systems 再 models 再 paths
    #
    # 与其他配置文件协同（不 import 业务模块，纯读 YAML）：
    #   get_module_path(module_id)   → 读 module_registry.yaml 的 python_path 字段
    #   resolve_shell(shell_path)   → 读 shell_resolution.yaml 的 real_path
    # ───────────────────────────────────────────────────────────────

    def list_systems(self, only_active: bool = True) -> List[str]:
        """列出所有 C4 系统名（tiandao / tianwang / tianshu / ...）"""
        return [name for name, cfg in self._systems.items()
                if not only_active or cfg.get("active", True)]

    def list_models(self, only_active: bool = True) -> List[str]:
        """列出所有模型名"""
        return [name for name, cfg in self._models.items()
                if not only_active or cfg.get("active", True)]

    def get_system_entry(self, name: str) -> Optional[dict]:
        """按系统名取入口配置（path/entry_class/entry_file/base_class/...）"""
        cfg = self._systems.get(name)
        # 别名容错：用户可能传 "天网" / "天书" 等中文名
        if not cfg:
            cfg = self._find_by_chinese_name(self._systems, name)
        return dict(cfg) if cfg else None

    def get_system_dir(self, name: str) -> Optional[Path]:
        """按系统名取源码目录路径

        示例:
            path_canon.get_system_dir("tianwang")  → Path("src/tianwang")
            path_canon.get_system_dir("天书")       → Path("src/tianshu")
        """
        entry = self.get_system_entry(name)
        if not entry:
            return None
        p = entry.get("path")
        return self.resolve_path(p) if p else None

    def get_system_entry_file(self, name: str) -> Optional[Path]:
        """按系统名取入口文件完整路径（如 tiandao_system.py）"""
        entry = self.get_system_entry(name)
        if not entry:
            return None
        f = entry.get("entry_file")
        return self.resolve_path(f) if f else None

    def get_model_entry(self, name: str) -> Optional[dict]:
        """按模型名取入口配置

        若该模型已淘汰（active=false），且 redirects_to 指向另一个模型，
        则跟随重定向返回目标模型的配置。
        """
        cfg = self._models.get(name)
        if not cfg:
            cfg = self._find_by_chinese_name(self._models, name)
        if not cfg:
            return None
        # 跟随 redirects_to（如 tiandao_core_model → self_assembling_model）
        redirect = cfg.get("redirects_to")
        if redirect and redirect in self._models:
            cfg = self._models[redirect]
        return dict(cfg) if cfg else None

    def get_model_dir(self, name: str) -> Optional[Path]:
        """按模型名取源码目录路径

        示例:
            path_canon.get_model_dir("self_assembling_model")
                → Path("src/common/L4_0_engines/evolution/self_evolving")
            path_canon.get_model_dir("tiandao_core_model")
                → 自动跟随 redirects_to，返回 self_assembling_model 的路径
        """
        entry = self.get_model_entry(name)
        if not entry:
            return None
        p = entry.get("path")
        return self.resolve_path(p) if p else None

    def get_model_entry_file(self, name: str) -> Optional[Path]:
        """按模型名取入口文件完整路径"""
        entry = self.get_model_entry(name)
        if not entry:
            return None
        f = entry.get("entry_file")
        return self.resolve_path(f) if f else None

    def resolve_entity(self, name: str) -> Optional[Path]:
        """统一入口：按名字查路径，依次尝试 systems → models → paths → module_registry

        示例:
            path_canon.resolve_entity("tianwang")               → src/tianwang/
            path_canon.resolve_entity("self_assembling_model")  → src/common/L4_0_engines/evolution/self_evolving/
            path_canon.resolve_entity("data_users_db")           → data/users.db
            path_canon.resolve_entity("tiandao.L4_0_engines.xxx")     → 通过 module_registry 查找
        """
        # 1) systems
        p = self.get_system_dir(name)
        if p:
            return p
        # 2) models
        p = self.get_model_dir(name)
        if p:
            return p
        # 3) paths (registry 中的 key)
        if name in self._registry:
            return self.resolve_path(self._registry[name])
        # 4) module_registry（python_path 形式）
        p = self.get_module_path(name)
        if p:
            return p
        # 5) shell_resolution（若 name 是空壳路径）
        resolved = self.resolve_shell(name)
        if resolved != name:
            return self.resolve_path(resolved)
        return None

    def get_module_path(self, module_id: str) -> Optional[Path]:
        """通过模块 ID 查找源码路径（协同 module_registry.yaml）

        module_registry.yaml 中每个模块有 python_path 字段（如 "tiandao.L4_0_engines.xxx"），
        本方法将其转换为文件系统路径（src/common/L4_0_engines/xxx）。

        C4 系统名（tiandao/tianwang/tianshu/...）会自动加 src/ 前缀。
        """
        self._load_module_registry()
        entry = self._module_registry.get(module_id)
        if not entry:
            return None
        python_path = entry.get("python_path") or ""
        if not python_path:
            return None
        # python_path → 文件路径
        # common.L4_0_engines.xxx → src/common/L4_0_engines/xxx
        # tianwang.xxx         → src/tianwang/xxx
        parts = python_path.split(".")
        if not parts:
            return None
        rel = "src/" + "/".join(parts)
        return self.resolve_path(rel)

    def resolve_shell(self, shell_path: str) -> str:
        """解析空壳路径到真实路径（协同 shell_resolution.yaml）

        若 shell_path 是已注册的空壳，返回 real_path；否则原样返回。
        """
        self._load_shell_resolution()
        return self._shell_resolution.get(shell_path, shell_path)

    def _find_by_chinese_name(self, table: Dict[str, dict], name: str) -> Optional[dict]:
        """中文名容错查找（如 "天网" → tianwang 条目）"""
        for key, cfg in table.items():
            if cfg.get("chinese_name") == name:
                return cfg
        return None


path_canon = PathCanon()


def get_path_canon() -> PathCanon:
    return path_canon


def resolve(path: str) -> str:
    return path_canon.resolve(path)


def resolve_path(path: str) -> Path:
    return path_canon.resolve_path(path)


def ensure_path(path: str) -> Path:
    return path_canon.ensure(path)


def resolve_entity(name: str) -> Optional[Path]:
    """模块级便捷函数 — 按名字查路径（systems → models → paths → module_registry）"""
    return path_canon.resolve_entity(name)


__all__ = ["PathCanon", "path_canon", "get_path_canon", "resolve", "resolve_path", "ensure_path",
           "resolve_entity"]




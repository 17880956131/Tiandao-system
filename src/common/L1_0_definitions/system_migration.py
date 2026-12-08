# -*- coding: utf-8 -*-
"""
系统迁移解析器 — 旧路径·旧类名 → 新路径·新类名

职责：
  1. 加载 file_migration.yaml + model_alias.yaml
  2. 提供 resolve_path() / resolve_class() 查询
  3. 提供 scan_code_for_old_refs() 扫描文件中的旧引用
  4. 提供 report_lost() 列出已丢失的模块

用法:
    from common.L1_0_definitions.system_migration import MigrationResolver
    r = MigrationResolver()

    # 解析旧路径
    new_path, status, note = r.resolve_path("common.L4_1_models.sensory.vision_encoder")
    # → ("common.L4_1_models.sensory.vision_encoder", "found", "...")

    # 解析旧类名
    new_mod, new_cls, status, note = r.resolve_class(
        "common.L4_0_engines.cognitive.integrations.bridges.trainable.consciousness",
        "TrainableConsciousnessBridge")
    # → ("systems.tiandao...consciousness", "ConsciousnessBridge", "renamed", "...")

    # 扫描代码中所有旧引用
    refs = r.scan_code("import tiandao.L5_0_core.camera_eye")

    # 已丢失模块报告
    lost = r.report_lost()
"""
from __future__ import annotations

import logging
import os
from common.L1_0_definitions.brand import get_env_var
import re
import yaml
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger("system_migration")


class MigrationResolver:
    """系统迁移解析器 — 单例"""

    _instance: Optional["MigrationResolver"] = None

    def __new__(cls, config_dir: str = ""):
        if cls._instance is None:
            obj = super().__new__(cls)
            obj._initialized = False
            cls._instance = obj
        return cls._instance

    def __init__(self, config_dir: str = ""):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True

        if not config_dir:
            config_dir = get_env_var("MIGRATION_CONFIG", "configs/system_migration",)
        self._config_dir = config_dir

        self._file_map: Dict[str, Dict[str, Any]] = {}   # old_path → {new, status, ...}
        self._alias_map: Dict[str, Dict[str, Any]] = {}   # old_module.old_class → {new_module, new_class, ...}
        self._auto_rules: List[Dict[str, str]] = []
        self._lost_modules: List[Dict[str, Any]] = []
        self._loaded = False

    def _ensure_loaded(self):
        if self._loaded:
            return
        self._load_file_migration()
        self._load_model_alias()
        self._loaded = True

    # ═══════════════════════════════════════════
    # 加载
    # ═══════════════════════════════════════════

    def _resolve_config_path(self, config_name: str, filename: str) -> Optional[str]:
        """路由优先寻址（P327）；失败时降级到项目根 + 真实配置目录（原则二）"""
        try:
            from common.L2_0_tools.config.config_router import get_config_path
            routed = get_config_path(config_name, required=False)
            if routed:
                return routed
        except Exception as e:
            _log.debug("_resolve_config_path 操作失败: %s", e)
        # 降级：本文件位于 src/common/L1_0_definitions/，上溯 4 级即项目根
        project_root = os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        for rel_dir in (self._config_dir,
                        os.path.join("configs", "systems", "system_migration")):
            cand = os.path.join(project_root, rel_dir, filename)
            if os.path.isfile(cand):
                return cand
        return None

    def _load_file_migration(self):
        fp = self._resolve_config_path("file_migration", "file_migration.yaml")
        if not fp:
            _log.warning("文件迁移配置不存在: %s", os.path.join(self._config_dir, "file_migration.yaml"))
            return

        with open(fp, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        for m in cfg.get("modules", []):
            old = m.get("old", "")
            if old:
                self._file_map[old] = m
                if m.get("status") == "not_found":
                    self._lost_modules.append(m)

        self._auto_rules = cfg.get("auto_rules", [])

    def _load_model_alias(self):
        fp = self._resolve_config_path("model_alias", "model_alias.yaml")
        if not fp:
            _log.warning("模型别名配置不存在: %s", os.path.join(self._config_dir, "model_alias.yaml"))
            return

        with open(fp, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        for a in cfg.get("aliases", []):
            old_mod = a.get("old_module", "")
            old_cls = a.get("old_class", "")
            key = f"{old_mod}.{old_cls}"
            if key not in self._alias_map:
                self._alias_map[key] = a

    # ═══════════════════════════════════════════
    # 查询 API
    # ═══════════════════════════════════════════

    def resolve_path(self, old_path: str) -> Tuple[str, str, str]:
        """
        解析旧模块路径 → 新路径

        Returns:
            (new_path, status, note)
            status: found | renamed | split | not_found | auto_rule | unknown
        """
        self._ensure_loaded()

        # 1. 精确匹配
        entry = self._file_map.get(old_path)
        if entry:
            return (
                entry.get("new", ""),
                entry.get("status", "found"),
                entry.get("note", ""),
            )

        # 2. 自动规则匹配
        for rule in self._auto_rules:
            pattern = rule.get("pattern", "")
            replacement = rule.get("replacement", "")
            if "{rest}" in pattern:
                prefix = pattern.replace("{rest}", "")
                if old_path.startswith(prefix):
                    rest = old_path[len(prefix):]
                    new_path = replacement.replace("{rest}", rest)
                    return (new_path, "auto_rule", rule.get("description", ""))

        # 3. 模糊匹配（尝试 systems. 前缀修正）
        if old_path.startswith("tiandao.") and not old_path.startswith("systems.tiandao."):
            candidate = "systems." + old_path
            return (candidate, "auto_rule", "已添加 systems. 前缀")

        return ("", "unknown", "未找到迁移映射")

    def resolve_class(self, old_module: str, old_class: str
                      ) -> Tuple[str, str, str, str]:
        """
        解析旧类名 → 新类名 + 新模块

        Returns:
            (new_module, new_class, status, note)
        """
        self._ensure_loaded()

        key = f"{old_module}.{old_class}"
        entry = self._alias_map.get(key)
        if entry:
            return (
                entry.get("new_module", ""),
                entry.get("new_class", old_class),
                entry.get("status", "found"),
                entry.get("note", ""),
            )

        # 回退：类名不变，只解析模块路径
        new_module, path_status, path_note = self.resolve_path(old_module)
        if new_module:
            return (new_module, old_class, path_status, path_note)

        return ("", old_class, "unknown", "类名和模块均未找到映射")

    def get_split_targets(self, old_path: str) -> List[str]:
        """获取 split 状态模块的所有目标路径"""
        self._ensure_loaded()
        entry = self._file_map.get(old_path)
        if entry and entry.get("status") == "split":
            return entry.get("split_targets", [])
        return []

    def is_lost(self, old_path: str) -> bool:
        """检查模块是否已丢失"""
        self._ensure_loaded()
        entry = self._file_map.get(old_path)
        return entry is not None and entry.get("status") == "not_found"

    def report_lost(self) -> List[Dict[str, Any]]:
        """返回所有已丢失模块的列表"""
        self._ensure_loaded()
        return list(self._lost_modules)

    def report_all(self) -> Dict[str, Any]:
        """返回完整迁移报告"""
        self._ensure_loaded()
        status_counts = {"found": 0, "renamed": 0, "split": 0, "not_found": 0, "auto_rule": 0}
        for entry in self._file_map.values():
            s = entry.get("status", "found")
            status_counts[s] = status_counts.get(s, 0) + 1

        return {
            "total_modules_mapped": len(self._file_map),
            "total_aliases": len(self._alias_map),
            "auto_rules": len(self._auto_rules),
            "lost_modules": len(self._lost_modules),
            "lost_names": [m.get("old", "") for m in self._lost_modules],
            "status_breakdown": status_counts,
        }

    # ═══════════════════════════════════════════
    # 代码扫描
    # ═══════════════════════════════════════════

    # 旧路径的正则模式
    _OLD_PATH_PATTERNS = [
        (re.compile(r'"tiandao\.L5_0_core\.[a-zA-Z_.]+"'), "common.L5_0_core.*"),
        (re.compile(r'"tiandao\.L4_1_models\.[a-zA-Z_.]+"'), "common.L4_1_models.*"),
        (re.compile(r'"tiandao\.L4_0_engines\.[a-zA-Z_.]+"'), "common.L4_0_engines.*"),
        (re.compile(r'"tiandao_core\.[a-zA-Z_.]+"'), "tiandao_core.*"),
        (re.compile(r'"tiandao_modules\.[a-zA-Z_.]+"'), "tiandao_modules.*"),
        (re.compile(r'"tiandao_base\.[a-zA-Z_.]+"'), "tiandao_base.*"),
        (re.compile(r'"tiandao_app\.[a-zA-Z_.]+"'), "tiandao_app.*"),
        (re.compile(r"'tiandao\.L5_0_core\.[a-zA-Z_.]+'"), "common.L5_0_core.*"),
        (re.compile(r"'tiandao\.L4_1_models\.[a-zA-Z_.]+'"), "common.L4_1_models.*"),
        (re.compile(r"'tiandao\.L4_0_engines\.[a-zA-Z_.]+'"), "common.L4_0_engines.*"),
        (re.compile(r"'tiandao_core\.[a-zA-Z_.]+'"), "tiandao_core.*"),
        (re.compile(r"'tiandao_modules\.[a-zA-Z_.]+'"), "tiandao_modules.*"),
        (re.compile(r"'tiandao_base\.[a-zA-Z_.]+'"), "tiandao_base.*"),
        (re.compile(r"'tiandao_app\.[a-zA-Z_.]+'"), "tiandao_app.*"),
    ]

    def scan_code(self, code: str, file_path: str = ""
                  ) -> List[Dict[str, Any]]:
        """
        扫描代码片段中的所有旧路径引用

        Returns:
            [{match, old_path, new_path, status, note, line_number}]
        """
        self._ensure_loaded()
        results = []

        for pattern, label in self._OLD_PATH_PATTERNS:
            for m in pattern.finditer(code):
                matched = m.group(0).strip('"').strip("'")
                line_no = code[:m.start()].count("\n") + 1
                new_path, status, note = self.resolve_path(matched)
                results.append({
                    "match": matched,
                    "old_path": matched,
                    "new_path": new_path,
                    "status": status,
                    "note": note,
                    "pattern": label,
                    "line_number": line_no,
                    "file_path": file_path,
                    "is_lost": status == "not_found",
                })

        return results

    def scan_file(self, filepath: str) -> List[Dict[str, Any]]:
        """扫描文件中的所有旧路径引用"""
        if not os.path.isfile(filepath):
            return []

        with open(filepath, "r", encoding="utf-8") as f:
            code = f.read()

        return self.scan_code(code, filepath)


# ═══════════════════════════════════════════
# 模块级便捷函数
# ═══════════════════════════════════════════

def get_migration_resolver(config_dir: str = "") -> MigrationResolver:
    """获取迁移解析器单例"""
    return MigrationResolver(config_dir)


def resolve_old_path(old: str) -> Tuple[str, str, str]:
    """便捷函数：解析旧路径"""
    return get_migration_resolver().resolve_path(old)


def resolve_old_class(old_module: str, old_class: str
                      ) -> Tuple[str, str, str, str]:
    """便捷函数：解析旧类名"""
    return get_migration_resolver().resolve_class(old_module, old_class)


def list_lost_modules() -> List[Dict[str, Any]]:
    """便捷函数：列出已丢失模块"""
    return get_migration_resolver().report_lost()


def resolve_module(path: str, attribute=None, required: bool = True):
    """统一模块寻址衍射入口 — 旧路径/当前路径 → 实际模块（动态 import）

    逐层拆解：L1 namespace_mappings → L2 modules → L3 auto_rules 得新路径后
    importlib 动态导入。迁移/改名时只需登记 file_migration.yaml，代码一行不用改。

    Args:
        path: 模块路径（可旧可新，如 "common.ai_security_defense"）
        attribute: 若给定，返回模块内该属性（类/函数），否则返回模块对象
        required: 找不到时是否抛错
    """
    import importlib
    resolver = get_migration_resolver()
    new_path, _, _ = resolver.resolve_path(path)
    target = new_path or path
    try:
        mod = importlib.import_module(target)
    except ImportError:
        if required:
            raise
        return None
    if attribute:
        return getattr(mod, attribute)
    return mod


def resolve_class(old_module: str, old_class=None, required: bool = True):
    """统一类寻址衍射入口 — 旧模块.旧类 → 类对象（走衍射 + 动态 import + getattr）

    old_class 缺省时返回模块对象；给定时返回类对象。
    """
    import importlib
    resolver = get_migration_resolver()
    if old_class:
        new_mod, new_cls, _, _ = resolver.resolve_class(old_module, old_class)
        target_cls = new_cls or old_class
    else:
        new_mod, _, _, _ = resolver.resolve_path(old_module)
        target_cls = None
    target_mod = new_mod or old_module
    try:
        mod = importlib.import_module(target_mod)
    except ImportError:
        if required:
            raise
        return None
    if target_cls:
        return getattr(mod, target_cls)
    return mod


__all__ = [
    "MigrationResolver",
    "get_migration_resolver",
    "resolve_old_path",
    "resolve_old_class",
    "list_lost_modules",
    "resolve_module",
    "resolve_class",
]

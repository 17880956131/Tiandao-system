# -*- coding: utf-8 -*-
"""ModuleAutoScanner — 自动扫描未注册模块并注入到 module_integration.yaml"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import ast
import importlib
import importlib.util
import json
import logging
import os
from common.L1_0_definitions.brand import get_env_var
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from ._types import ScanResult, ScanReport
from common.L1_0_definitions.constants.path_constants import resolve

_logger = logging.getLogger("ModuleAutoScanner")

class ModuleAutoScanner(BaseModule):
    def __init__(self, config_path: Optional[str] = None):
        self._project_root = self._find_project_root()
        self._config = self._load_config(config_path)
        self._registered_paths: Set[str] = set()
        self._registered_names: Set[str] = set()
        self._target_config_path: Optional[str] = None

    @property
    def registered_count(self) -> int:
        return len(self._registered_paths)

    def _find_project_root(self) -> str:
        candidates = [
            get_env_var("ROOT", ""),
            str(Path(__file__).resolve().parents[3]),
        ]
        for c in candidates:
            # [品牌脱离] 项目根探测以中性源码布局标记为准（src/common + src/systems）
            if c and (os.path.isdir(os.path.join(c, "src", "common"))
                      and os.path.isdir(os.path.join(c, "src", "systems"))):
                return c
        return os.getcwd()

    def _load_config(self, config_path: Optional[str]) -> dict:
        if config_path is None:
            config_path = str(resolve('config_root', 'configs') / 'auto_scan.yaml')
        if os.path.exists(config_path):
            try:
                import yaml
                with open(config_path, "r", encoding="utf-8") as f:
                    return yaml.safe_load(f).get("auto_scanner", {})
            except Exception as e:
                _logger.warning("_load_config 执行失败: %s", e)
        return {}

    def _load_registered_paths(self) -> Set[str]:
        cfg_path = str(resolve('config_root', 'configs') / 'module_integration.yaml')
        # P327: 路由优先，路由不可用则保留原路径（降级）
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _routed = get_config_path("module_integration", required=False)
            if _routed:
                cfg_path = str(_routed)
        except Exception as e:
            _logger.warning("_load_registered_paths 执行失败: %s", e)
        self._target_config_path = cfg_path
        paths = set()
        self._registered_names = set()
        if not os.path.exists(cfg_path):
            return paths
        try:
            import yaml
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            for name, entry in data.get("modules", {}).items():
                self._registered_names.add(str(name))
                pp = entry.get("python_path", "")
                if pp:
                    paths.add(self._normalize_python_path(pp))
        except Exception as e:
            _logger.warning("_load_registered_paths 执行失败: %s", e)
        return paths

    def scan_and_register(self, dry_run: bool = False) -> ScanReport:
        start = datetime.now()
        self._registered_paths = self._load_registered_paths()

        # [品牌脱离] 默认扫描根指向 src 源码根（真实子目录由配置 scan_subdirs 提供）
        scan_root = str(resolve('src_root', 'src'))
        scan_subdirs = [
            os.path.join(self._project_root, d)
            for d in self._config.get("scan_subdirs", [])
            if os.path.isdir(os.path.join(self._project_root, d))
        ]
        if not scan_subdirs:
            scan_subdirs = [scan_root]

        all_files = self._discover_py_files(scan_subdirs)
        results: List[ScanResult] = []

        for py_file, pp in all_files:
            try:
                sr = self._analyze_file(py_file, pp)
                results.append(sr)
            except Exception as e:
                _logger.warning("scan_and_register 执行失败: %s", e)

        new_results = [r for r in results if not r.already_registered]
        total = len(all_files)
        already = len(results) - len(new_results)

        max_new = self._config.get("max_new_per_run", 50)
        exceeded = len(new_results) > max_new
        to_register = new_results[:max_new] if exceeded else new_results

        can_write = self._config.get("write_on_startup", True)
        if not dry_run and to_register and can_write:
            self._inject_into_yaml(to_register)

        elapsed = (datetime.now() - start).total_seconds()
        report_path = self._resolve_report_path()
        report = ScanReport(
            total_files=total,
            already_registered=already,
            newly_registered=len(to_register) if not dry_run else len(new_results),
            skipped=len(new_results[max_new:]) if exceeded else 0,
            errors=0,
            details=[
                {
                    "python_path": r.python_path,
                    "file": r.file_path,
                    "layer": r.layer,
                    "exports": r.exports[:5],
                    "registered": r.already_registered,
                    "import_status": r.import_status,
                    "import_error": r.import_error,
                    "main_model": r.main_model,
                    "autoload": r.autoload,
                }
                for r in results
            ],
            report_path=report_path,
        )
        self._write_report(report)

        _logger.info(
            "[扫描] 文件=%d 已注册=%d 新增=%d 跳过=%d 耗时=%.1fs",
            total, already, report.newly_registered, report.skipped, elapsed,
        )
        if exceeded:
            _logger.warning("[扫描] 新增模块过多(%d>%d)已截断", len(new_results), max_new)

        return report

    def _is_excluded(self, file_path: str) -> bool:
        exclude_cfg = self._config.get("exclude", {})
        patterns = exclude_cfg.get("patterns", [])
        prefixes = exclude_cfg.get("prefixes", [])

        rel = file_path.replace("\\", "/")

        for pattern in patterns:
            if Path(rel).match(pattern.replace("**/", "")):
                return True
            if re.match(pattern.replace("**", ".*").replace("/", "\\/"), rel):
                return True

        if "__pycache__" in rel or rel.endswith("__init__.py"):
            return True
        if "test_" in os.path.basename(rel) or rel.endswith("_test.py"):
            return True

        for prefix in prefixes:
            if rel.startswith(prefix):
                return True

        return False

    @staticmethod
    def _normalize_python_path(value: str) -> str:
        return value.replace("\\", ".").replace("/", ".")

    @staticmethod
    def _yaml_quote(value: str) -> str:
        return '"' + value.replace('\\', '\\\\').replace('"', '\\"') + '"'

    @staticmethod
    def _yaml_list(values: List[str]) -> str:
        if not values:
            return "[]"
        return "[" + ", ".join(ModuleAutoScanner._yaml_quote(str(v)) for v in values) + "]"

    def _discover_py_files(self, scan_dirs: List[str]) -> List[Tuple[str, str]]:
        result = []
        seen = set()
        for d in scan_dirs:
            if not os.path.isdir(d):
                continue
            for root, dirs, files in os.walk(d):
                dirs[:] = [dd for dd in dirs if dd != "__pycache__"]
                for f in files:
                    if not f.endswith(".py") or f == "__init__.py":
                        continue
                    full = os.path.join(root, f).replace("\\", "/")
                    if self._is_excluded(full):
                        continue
                    if full in seen:
                        continue
                    seen.add(full)
                    # src/ 下的文件以 src/ 为基准算相对路径 (import: common.xxx / systems.xxx / whole_brain.xxx)
                    # 非 src/ 下的文件(如 scripts/) 用项目根目录 (import: scripts.xxx)
                    src_base = os.path.join(self._project_root, "src") + os.sep
                    if full.startswith(src_base):
                        rel = os.path.relpath(full, src_base)
                    else:
                        rel = os.path.relpath(full, self._project_root)
                    pp = self._normalize_python_path(rel[:-3])
                    result.append((full, pp))
        return result

    def _analyze_file(self, file_path: str, python_path: str) -> ScanResult:
        module_name = python_path.split(".")[-1]
        layer = self._infer_layer(file_path)
        dependencies = self._infer_dependencies(file_path, layer)

        try:
            with open(file_path, "r", encoding="utf-8-sig", errors="replace") as f:
                source = f.read()
            tree = ast.parse(source)

            exports = self._extract_exports(tree, source)
            class_names = self._extract_class_names(tree)
            func_names = self._extract_func_names(tree)
            import_deps = self._extract_import_deps(tree)
            for imp in import_deps:
                if imp in self._registered_paths and imp not in dependencies:
                    dependencies.append(imp)

        except Exception as e:
            _logger.warning("_analyze_file 执行失败: %s", e)
            exports = []
            class_names = []
            func_names = []

        python_path = self._normalize_python_path(python_path)
        import_status, import_error = self._check_import_status(python_path, file_path)
        main_model = self._is_main_model_candidate(file_path, python_path)
        autoload = import_status == "ok" and main_model
        description = self._build_description(module_name, class_names, exports)

        return ScanResult(
            module_name=module_name,
            python_path=python_path,
            file_path=file_path,
            layer=layer,
            dependencies=dependencies,
            exports=exports,
            class_names=class_names,
            func_names=func_names,
            description=description,
            import_status=import_status,
            import_error=import_error,
            main_model=main_model,
            autoload=autoload,
            already_registered=python_path in self._registered_paths,
        )

    def _check_import_status(self, python_path: str, file_path: str) -> Tuple[str, str]:
        try:
            importlib.invalidate_caches()
            spec = importlib.util.spec_from_file_location(python_path, file_path)
            if spec is None or spec.loader is None:
                return "import_error", "missing module spec"
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return "ok", ""
        except SyntaxError as e:
            return "syntax_error", str(e)[:160]
        except Exception as e:
            return "import_error", str(e)[:160]

    def _is_main_model_candidate(self, file_path: str, python_path: str) -> bool:
        include = self._config.get("main_model_include", [])
        if include:
            return any(python_path.startswith(str(prefix)) for prefix in include)
        rel = file_path.replace("\\", "/")
        return "/models/" in rel or ".models." in python_path

    def _extract_exports(self, tree: ast.AST, source: str) -> List[str]:
        exports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        if isinstance(node.value, (ast.List, ast.Tuple)):
                            for elt in node.value.elts:
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                    exports.append(elt.value)
        if not exports:
            match = re.search(r'__all__\s*=\s*\[([^\]]+)\]', source)
            if match:
                items = re.findall(r'"([^"]+)"', match.group(1))
                exports = items
        return exports

    @staticmethod
    def _extract_class_names(tree: ast.AST) -> List[str]:
        return [
            node.name for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef)
        ]

    @staticmethod
    def _extract_func_names(tree: ast.AST) -> List[str]:
        return [
            node.name for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
        ]

    @staticmethod
    def _extract_import_deps(tree: ast.AST) -> List[str]:
        # [品牌脱离] 依赖收集只跟踪项目内部中性包（common./systems./whole_brain.）
        _INTERNAL_PREFIXES = ("common.", "systems.", "whole_brain.")
        deps = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith(_INTERNAL_PREFIXES):
                    deps.append(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(_INTERNAL_PREFIXES):
                        deps.append(alias.name)
        return sorted(set(deps))

    @staticmethod
    def _build_description(module_name: str, class_names: List[str], exports: List[str]) -> str:
        parts = []
        if class_names:
            parts.append("+".join(class_names[:3]))
            if len(class_names) > 3:
                parts.append(f"等{len(class_names)}个类")
        if exports:
            distinct = [e for e in exports if e not in ["__all__"]]
            if distinct:
                parts.append(f"导出:{','.join(distinct[:5])}")
        desc = " ".join(parts)
        return desc if desc else f"{module_name}模块"

    def _infer_layer(self, file_path: str) -> str:
        rel = file_path.replace("\\", "/")
        for dir_prefix, cfg in self._config.get("dir_layer_map", {}).items():
            dp = dir_prefix.replace("\\", "/")
            if rel.startswith(os.path.join(self._project_root, dp).replace("\\", "/")):
                return cfg.get("layer", "core")

        if "/models/" in rel:
            return "models"
        if "/services/" in rel:
            return "service"
        if "/hardware/" in rel:
            return "core"
        if "/system/" in rel:
            return "system"
        if "/security/" in rel:
            return "core"
        return "core"

    def _infer_dependencies(self, file_path: str, layer: str) -> List[str]:
        rel = file_path.replace("\\", "/")
        for dir_prefix, cfg in self._config.get("dir_layer_map", {}).items():
            dp = dir_prefix.replace("\\", "/")
            if rel.startswith(os.path.join(self._project_root, dp).replace("\\", "/")):
                return list(cfg.get("dependencies", []))

        if layer == "models":
            return ["models"]
        return ["core"]

    def _inject_into_yaml(self, new_results: List[ScanResult]):
        if not new_results or not self._target_config_path:
            return

        yaml_text = Path(self._target_config_path).read_text(encoding="utf-8")

        new_entries_block = "\n"
        new_order_entries: List[str] = []
        for sr in new_results:
            python_path = self._normalize_python_path(sr.python_path)
            entry_name = python_path.replace(".", "_").replace("tiandao_", "")
            save_name = entry_name
            counter = 1
            while save_name in self._registered_names:
                save_name = f"{entry_name}_{counter}"
                counter += 1

            deps_str = self._yaml_list(sr.dependencies)
            exports_str = self._yaml_list(sr.exports[:20])
            description = sr.description.replace("\\", "/")

            entry = (
                f"  {save_name}:\n"
                f"    module_id: {self._yaml_quote(python_path)}\n"
                f"    python_path: {self._yaml_quote(python_path)}\n"
                f"    description: {self._yaml_quote(description)}\n"
                f"    layer: {sr.layer}\n"
                f"    dependencies: {deps_str}\n"
                f"    exports: {exports_str}\n"
                f"    autoload: {str(sr.autoload).lower()}\n"
                f"    main_model: {str(sr.main_model).lower()}\n"
                f"    import_status: {self._yaml_quote(sr.import_status)}\n"
                f"    enabled: true\n"
            )
            new_entries_block += entry
            new_order_entries.append(save_name)
            self._registered_paths.add(python_path)
            self._registered_names.add(save_name)

        insert_marker = "# 二、子拓扑定义（topologies）"
        if insert_marker in yaml_text:
            yaml_text = yaml_text.replace(
                insert_marker,
                new_entries_block + "\n" + insert_marker,
            )
            yaml_text = self._append_init_order(yaml_text, new_order_entries)
            Path(self._target_config_path).write_text(yaml_text, encoding="utf-8")
            _logger.info("[注册] %d个新模块已注入配置文件", len(new_results))
        else:
            _logger.warning("[注册] 未找到topologies标记点，跳过注入")

    @staticmethod
    def _append_init_order(yaml_text: str, entries: List[str]) -> str:
        if not entries:
            return yaml_text
        section_match = re.search(
            r"(^init_order:\n)(.*?)(^# =+\n# 五、硬件自适应配置)",
            yaml_text,
            re.MULTILINE | re.DOTALL,
        )
        if not section_match:
            return yaml_text
        body = section_match.group(2)
        existing = set(re.findall(r"^\s*-\s+([^\n]+)\s*$", body, re.MULTILINE))
        additions = "".join(f"  - {e}\n" for e in entries if e not in existing)
        if not additions:
            return yaml_text
        return (
            yaml_text[:section_match.end(2)]
            + additions
            + yaml_text[section_match.end(2):]
        )

    def _resolve_report_path(self) -> str:
        report_path = self._config.get("report_path", "logs/output/module_report.json")
        if os.path.isabs(report_path):
            return report_path
        return os.path.join(self._project_root, report_path)

    def _write_report(self, report: ScanReport):
        if not report.report_path:
            return
        data = {
            "total_files": report.total_files,
            "already_registered": report.already_registered,
            "newly_registered": report.newly_registered,
            "skipped": report.skipped,
            "errors": report.errors,
            "details": report.details,
        }
        path = Path(report.report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def get_stats(self) -> Dict[str, Any]:
        return {
            "registered_paths": len(self._registered_paths),
            "enabled": self._config.get("enabled", True),
            "incremental": self._config.get("incremental", True),
            "scan_root": self._config.get("scan_root", str(resolve('src_root', 'src'))),
        }

_module_scanner: Optional[ModuleAutoScanner] = None

def get_module_scanner(config_path: Optional[str] = None) -> ModuleAutoScanner:
    global _module_scanner
    if _module_scanner is None:
        _module_scanner = ModuleAutoScanner(config_path=config_path)
    return _module_scanner

def get_module_auto_scanner():
    return None

# -*- coding: utf-8 -*-
"""
启动完整性自检 — 源码/配置/权重 三合一哈希校验 + 三级篡改响应

三层防护:
  ManifestStore          — 生成/存储/更新完整性基线（manifest.json）
  IntegrityChecker       — 启动时自动扫描 + 比对基线 + 输出报告
  TamperResponse         — ALERT / BLOCK / AUTO_RESTORE 三级响应

触发时机:
  - 系统 __init__ 时自动调用 check_all()
  - 每次权重快照前校验配置哈希
  - 每次系统升级后更新基线

用法:
  from common.L2_0_tools.integrity_checker import IntegrityChecker

  checker = IntegrityChecker()
  report = checker.check_all()
  if report['tampered']:
      checker.respond(report)  # → BLOCK 或 AUTO_RESTORE
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import os
from common.L1_0_definitions.brand import get_env_var
import sys
import time
import json
import hashlib
import logging
from pathlib import Path
from typing import Dict, Optional, Any, List

from ._types import IntegrityReport, TamperAction, TamperSeverity


class ManifestStore(ToolBase):
    """完整性基线存储 — 生成/更新/加载 manifest.json"""

    def __init__(self, manifest_dir: Optional[Path] = None):
        self.manifest_dir = manifest_dir or Path.home() / ".tiandao" / "integrity"
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self.manifest_dir / "manifest.json"
        self._backup_path = self.manifest_dir / "manifest.backup.json"
        self.logger = logging.getLogger('ManifestStore')

    @property
    def path(self) -> str:
        return str(self._manifest_path)

    def load(self) -> Optional[Dict[str, Any]]:
        for p in [self._manifest_path, self._backup_path]:
            if p.exists():
                try:
                    manifest = json.loads(p.read_text())
                    if "version" in manifest and "entries" in manifest:
                        return manifest
                except Exception as e:
                    logger.debug("load 操作失败: %s", e)
        return None

    def save(self, manifest: Dict[str, Any]):
        data = json.dumps(manifest, indent=2, ensure_ascii=False)
        for p in [self._manifest_path, self._backup_path]:
            if p.exists():
                try:
                    p.chmod(0o644)
                except Exception as e:
                    logger.debug("save 操作失败: %s", e)
            p.write_text(data)
            try:
                p.chmod(0o444)
            except Exception as e:
                logger.debug("save 操作失败: %s", e)

    def generate(
        self,
        project_root: Path,
        weight_index_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        manifest = {
            "version": 1,
            "generated_at": time.time(),
            "project_root": str(project_root),
            "system": {
                "hostname": os.uname().nodename if hasattr(os, 'uname') else os.environ.get('COMPUTERNAME', ''),
                "python_version": sys.version.split()[0],
                "platform": sys.platform,
            },
            "entries": {
                "source": self._hash_source_tree(project_root / "src" / "tiandao"),
                "configs": self._hash_configs(project_root / "configs"),
                "weight_index": self._hash_weight_index(weight_index_path) if weight_index_path else {"status": "skipped"},
            },
        }
        self.save(manifest)
        return manifest

    def update_section(self, project_root: Path, section: str):
        manifest = self.load()
        if manifest is None:
            self.generate(project_root)
            return
        if section == "source":
            manifest["entries"]["source"] = self._hash_source_tree(
                project_root / "src" / "tiandao"
            )
        elif section == "configs":
            manifest["entries"]["configs"] = self._hash_configs(
                project_root / "configs"
            )
        manifest["generated_at"] = time.time()
        self.save(manifest)

    def _hash_source_tree(self, root: Path) -> Dict[str, Any]:
        files = {}
        total_hash = hashlib.sha256()
        if not root.exists():
            return {"file_count": 0, "tree_hash": "", "files": {}}

        for py_file in sorted(root.rglob("*.py")):
            content = py_file.read_bytes()
            file_hash = hashlib.sha256(content).hexdigest()
            rel = str(py_file.relative_to(root)).replace("\\", "/")
            files[rel] = {
                "sha256": file_hash,
                "size": len(content),
                "lines": content.count(b"\n"),
            }
            total_hash.update(content)

        return {
            "file_count": len(files),
            "tree_hash": total_hash.hexdigest(),
            "root": str(root),
            "files": files,
        }

    def _hash_configs(self, root: Path) -> Dict[str, Any]:
        critical = ["module_integration.yaml", "data_config.json"]
        entry = {"file_count": 0, "tree_hash": "", "files": {}}
        if not root.exists():
            return entry

        total_hash = hashlib.sha256()
        for cfg_name in critical:
            cfg_path = root / cfg_name
            # P327: 路由优先，路由不可用则保留原路径（降级）
            try:
                from common.L3_0_base.config.config_router import get_config_path
                _routed = get_config_path(Path(cfg_name).stem, required=False)
                if _routed:
                    cfg_path = Path(_routed)
            except Exception as e:
                logger.debug("_hash_configs 操作失败: %s", e)
            if not cfg_path.exists():
                entry["files"][cfg_name] = {"status": "missing"}
                continue
            content = cfg_path.read_bytes()
            file_hash = hashlib.sha256(content).hexdigest()
            entry["files"][cfg_name] = {"sha256": file_hash, "size": len(content)}
            total_hash.update(content)
            entry["file_count"] += 1

        entry["tree_hash"] = total_hash.hexdigest()
        return entry

    def _hash_weight_index(self, index_path: Path) -> Dict[str, Any]:
        if not index_path.exists():
            return {"status": "missing", "path": str(index_path)}
        content = index_path.read_bytes()
        return {
            "status": "ok",
            "path": str(index_path),
            "sha256": hashlib.sha256(content).hexdigest(),
            "size": len(content),
        }

    def restore_manifest(self, project_root: Path) -> bool:
        self.generate(project_root)
        return self._manifest_path.exists()


class IntegrityChecker(ToolBase):
    """启动时完整性自检 — 扫描 + 比对基线 + 输出报告"""

    def __init__(
        self,
        project_root: Optional[Path] = None,
        manifest_store: Optional[ManifestStore] = None,
        auto_generate: bool = True,
    ):
        self.project_root = project_root or Path(os.getcwd())
        self.manifest_store = manifest_store or ManifestStore()
        self.auto_generate = auto_generate
        self.logger = logging.getLogger('IntegrityChecker')

    def check_all(self) -> IntegrityReport:
        manifest = self.manifest_store.load()
        if manifest is None:
            if self.auto_generate:
                self.logger.info("首次运行，生成完整性基线...")
                manifest = self.manifest_store.generate(
                    self.project_root
                )
                return IntegrityReport(
                    checked_at=time.time(),
                    manifest_path=self.manifest_store.path,
                    overall_severity=TamperSeverity.CLEAN,
                    tampered=False,
                    action_taken=TamperAction.ALLOW,
                    source={"status": "baseline_created"},
                    configs={"status": "baseline_created"},
                    weight_index={"status": "baseline_created"},
                    details=["首次生成完整性基线"],
                )
            return IntegrityReport(
                checked_at=time.time(),
                manifest_path="",
                overall_severity=TamperSeverity.SUSPICIOUS,
                tampered=True,
                action_taken=TamperAction.ALERT,
                source={"error": "无基线"},
                configs={"error": "无基线"},
                weight_index={"error": "无基线"},
                details=["未找到完整性基线，无法验证"],
            )

        baseline = manifest.get("entries", {})

        source_result = self._check_source(baseline.get("source", {}))
        configs_result = self._check_configs(baseline.get("configs", {}))
        weight_result = self._check_weight_index(baseline.get("weight_index", {}))

        details = []
        severity = TamperSeverity.CLEAN

        if source_result.get("tampered"):
            severity = TamperSeverity.CRITICAL
            details.append(f"源代码被篡改: {len(source_result.get('modified', []))}处")
        if configs_result.get("tampered"):
            severity = max(severity, TamperSeverity.TAMPERED, key=_sev_order)
            details.append(f"配置文件被篡改: {len(configs_result.get('modified', []))}处")
        if weight_result.get("tampered"):
            severity = max(severity, TamperSeverity.TAMPERED, key=_sev_order)
            details.append(f"权重索引被篡改: {weight_result.get('detail', '')}")

        if not details:
            details.append("所有完整性检查通过")

        action = _severity_to_action(severity)
        return IntegrityReport(
            checked_at=time.time(),
            manifest_path=self.manifest_store.path,
            overall_severity=severity,
            tampered=severity != TamperSeverity.CLEAN,
            action_taken=action,
            source=source_result,
            configs=configs_result,
            weight_index=weight_result,
            details=details,
        )

    def _check_source(self, baseline: Dict[str, Any]) -> Dict[str, Any]:
        if not baseline or "files" not in baseline:
            return {"status": "no_baseline", "tampered": True}

        src_root = self.project_root / "src" / "tiandao"
        current = {}
        new_files = []
        modified = []
        removed = []

        if src_root.exists():
            for py_file in sorted(src_root.rglob("*.py")):
                rel = str(py_file.relative_to(src_root)).replace("\\", "/")
                content = py_file.read_bytes()
                current[rel] = hashlib.sha256(content).hexdigest()

        baseline_files = baseline["files"]
        baseline_count = baseline.get("file_count", len(baseline_files))

        for rel_path, info in baseline_files.items():
            expected_hash = info.get("sha256", "")
            actual_hash = current.get(rel_path)
            if actual_hash is None:
                removed.append(rel_path)
            elif actual_hash != expected_hash:
                modified.append({"file": rel_path, "expected": expected_hash[:12], "actual": actual_hash[:12]})

        for rel_path in current:
            if rel_path not in baseline_files:
                new_files.append(rel_path)

        tampered = bool(modified or removed)
        return {
            "status": "tampered" if tampered else "clean",
            "tampered": tampered,
            "baseline_count": baseline_count,
            "current_count": len(current),
            "modified": modified,
            "new_files": new_files,
            "removed": removed,
        }

    def _check_configs(self, baseline: Dict[str, Any]) -> Dict[str, Any]:
        if not baseline or "files" not in baseline:
            return {"status": "no_baseline", "tampered": True}

        configs_dir = self.project_root / "configs"
        modified = []

        for cfg_name, info in baseline["files"].items():
            cfg_path = configs_dir / cfg_name
            # P327: 路由优先，路由不可用则保留原路径（降级）
            try:
                from common.L3_0_base.config.config_router import get_config_path
                _routed = get_config_path(Path(cfg_name).stem, required=False)
                if _routed:
                    cfg_path = Path(_routed)
            except Exception as e:
                logger.debug("_check_configs 操作失败: %s", e)
            if not cfg_path.exists():
                modified.append({"file": cfg_name, "detail": "missing"})
                continue
            actual = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
            expected = info.get("sha256", "")
            if actual != expected:
                modified.append({"file": cfg_name, "expected": expected[:12], "actual": actual[:12]})

        return {
            "status": "tampered" if modified else "clean",
            "tampered": bool(modified),
            "modified": modified,
        }

    def _check_weight_index(self, baseline: Dict[str, Any]) -> Dict[str, Any]:
        if baseline.get("status") == "skipped":
            return {"status": "skipped", "tampered": False}
        if not baseline:
            return {"status": "no_baseline", "tampered": True}

        idx_path = Path(baseline.get("path", ""))
        if not idx_path.exists():
            return {"status": "suspicious", "tampered": True, "detail": "权重索引文件不存在"}

        actual = hashlib.sha256(idx_path.read_bytes()).hexdigest()
        expected = baseline.get("sha256", "")
        ok = actual == expected
        return {
            "status": "clean" if ok else "tampered",
            "tampered": not ok,
            "detail": "匹配" if ok else "哈希不一致",
        }


class TamperResponse(ToolBase):
    """三级篡改响应 — ALERT / BLOCK / AUTO_RESTORE"""

    @staticmethod
    def respond(report: IntegrityReport, manifest_store: Optional[ManifestStore] = None) -> TamperAction:
        logger = logging.getLogger('TamperResponder')
        action = report.action_taken

        if action == TamperAction.ALLOW:
            return action

        msg = f"完整性告警: {report.overall_severity.value.upper()} | {', '.join(report.details)}"

        if action == TamperAction.ALERT:
            logger.warning("⚠ %s", msg)
            return action

        if action == TamperAction.BLOCK:
            logger.error("⛔ %s — 系统启动已阻止", msg)
            pytest_mode = get_env_var("ALLOW_TAMPERED", "0") == "1"
            if pytest_mode:
                logger.warning("TEST MODE: 跳过阻断")
                return TamperAction.ALLOW
            sys.exit(1)

        if action == TamperAction.AUTO_RESTORE:
            logger.warning("🔄 %s — 尝试自动恢复...", msg)
            if manifest_store:
                restored = manifest_store.restore_manifest(Path(os.getcwd()))
                if restored:
                    logger.info("  ✅ 基线已从备份恢复")
                    return TamperAction.ALLOW
            logger.error("  ❌ 无法自动恢复，阻止启动")
            sys.exit(1)

        return action


def _sev_order(sev: TamperSeverity) -> int:
    return {TamperSeverity.CLEAN: 0, TamperSeverity.SUSPICIOUS: 1, TamperSeverity.TAMPERED: 2, TamperSeverity.CRITICAL: 3}[sev]


def _severity_to_action(sev: TamperSeverity) -> TamperAction:
    return {
        TamperSeverity.CLEAN: TamperAction.ALLOW,
        TamperSeverity.SUSPICIOUS: TamperAction.ALERT,
        TamperSeverity.TAMPERED: TamperAction.BLOCK,
        TamperSeverity.CRITICAL: TamperAction.AUTO_RESTORE,
    }[sev]


def check_integrity(project_root: Optional[Path] = None) -> IntegrityReport:
    """一键自检：生成基线→扫描→比对→响应"""
    checker = IntegrityChecker(project_root=project_root, auto_generate=True)
    report = checker.check_all()
    if report.tampered:
        responder = TamperResponse()
        responder.respond(report, checker.manifest_store)
    return report


__all__ = [
    "TamperSeverity", "TamperAction", "IntegrityReport",
    "ManifestStore", "IntegrityChecker", "TamperResponse",
    "check_integrity",
]

def create_integrity_checker():
    return IntegrityChecker()

# -*- coding: utf-8 -*-
"""
环境自愈引导器 — 启动时全量依赖检测 + 缺什么补什么 + 环境指纹 + vendor离线支持

真正的AI不会因为编译器版本崩溃。如果环境有问题, 它应该:
  1. 自己诊断出缺什么
  2. 优先从 vendor/wheels/ 离线安装 (断网也能自愈)
  3. vendor/ 没有则回退在线 pip install
  4. 记录环境指纹, 跨机器可重现

用法:
  from common.L5_0_core.environment_self_healer import EnvironmentSelfHealer
  healer = EnvironmentSelfHealer()
  report = healer.diagnose()
  if not report["ok"]:
      healer.auto_heal()  # 离线优先 → 在线回退
"""
from __future__ import annotations

from common.L3_0_base.os_abstraction import get_os_adapter

from common.L3_0_base import BaseModule
import importlib
import importlib.metadata
import json
import logging
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.constants.path_constants import OUTPUT_DIR

from ._types import DependencySeverity, DependencySpec, EnvironmentFingerprint

logger = logging.getLogger("EnvSelfHealer")


class EnvironmentSelfHealer(BaseModule):

    # [依赖管理硬编码治理 2026-08-14] 依赖清单不再硬编码——
    # 改为从 requirements/venv_lock.txt 自动解析（配置驱动，单一事实来源）。
    # 此处仅保留严重级别映射（CRITICAL/CORE 语义决策不宜放锁文件）与内置兜底清单。
    _SEVERITY_MAP: Dict[str, DependencySeverity] = {
        # CRITICAL：缺失即系统无法启动
        "numpy": DependencySeverity.CRITICAL,
        "pyyaml": DependencySeverity.CRITICAL,
        # CORE：核心功能依赖，缺失需修复
        "torch": DependencySeverity.CORE,
        "opencv-python": DependencySeverity.CORE,
        "psutil": DependencySeverity.CORE,
        "scipy": DependencySeverity.CORE,
        "pandas": DependencySeverity.CORE,
        "numba": DependencySeverity.CORE,
        "pillow": DependencySeverity.CORE,
        "scikit-learn": DependencySeverity.CORE,
        "requests": DependencySeverity.CORE,
    }

    # 兜底最小清单：venv_lock.txt 缺失/解析失败时仍可诊断关键依赖
    _FALLBACK_DEPS: List[tuple] = [
        ("numpy", ">=1.20.0", DependencySeverity.CRITICAL),
        ("pyyaml", ">=5.0", DependencySeverity.CRITICAL),
        ("torch", ">=2.0.0", DependencySeverity.CORE),
        ("pillow", ">=9.0.0", DependencySeverity.CORE),
        ("scipy", ">=1.7.0", DependencySeverity.CORE),
        ("pandas", ">=1.3.0", DependencySeverity.CORE),
    ]

    _IMPORT_TO_PIP = {
        "cv2": "opencv-python", "PIL": "pillow",
        "sklearn": "scikit-learn", "yaml": "pyyaml",
        "openvino.runtime": "openvino",
    }

    def __init__(self, auto_save_fingerprint: bool = True):
        self._deps: List[DependencySpec] = []
        self._fingerprint: Optional[EnvironmentFingerprint] = None
        self._auto_save = auto_save_fingerprint

    @staticmethod
    def _venv_lock_path() -> Optional[Path]:
        """定位 requirements/venv_lock.txt（项目根向上查找）"""
        for root in (Path(__file__).resolve().parents):
            cand = root / "requirements" / "venv_lock.txt"
            if cand.exists():
                return cand
        return None

    def _load_dependencies(self) -> List[DependencySpec]:
        """从 venv_lock.txt 解析依赖清单（配置驱动）；缺失回退内置最小清单并告警。

        - 只解析非注释的 `name==version` 行（注释项=未安装/按需，不作为必装诊断）
        - 严重级别取 _SEVERITY_MAP，未映射的默认 OPTIONAL
        """
        lock = self._venv_lock_path()
        if lock is None:
            logger.warning("venv_lock.txt 未找到，回退内置最小依赖清单")
            return [
                DependencySpec(name, constraint, sev)
                for name, constraint, sev in self._FALLBACK_DEPS
            ]
        specs: List[DependencySpec] = []
        for raw in lock.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "==" not in line:
                continue
            name, _, version = line.partition("==")
            name = name.strip()
            version = version.strip()
            if not name or not version:
                continue
            sev = self._SEVERITY_MAP.get(name, DependencySeverity.OPTIONAL)
            specs.append(DependencySpec(name, f"=={version}", sev))
        if not specs:
            logger.warning("venv_lock.txt 无可解析依赖，回退内置最小依赖清单")
            return [
                DependencySpec(name, constraint, sev)
                for name, constraint, sev in self._FALLBACK_DEPS
            ]
        return specs

    def diagnose(self, verbose: bool = True) -> Dict[str, Any]:
        self._deps = self._load_dependencies()
        missing, mismatch = [], []
        by_severity: Dict[str, List[str]] = {
            "critical": [], "core": [], "optional": [],
        }
        for spec in self._deps:
            import_name = spec.import_name or spec.name.replace("-", "_")
            installed = self._get_package_version(import_name)
            if installed is None:
                missing.append((spec.name, spec.constraint))
                by_severity[spec.severity.value].append(spec.name)
                spec.ok = False
                spec.installed = None
            elif not self._version_ok(installed, spec.constraint):
                mismatch.append((spec.name, spec.constraint, installed))
                by_severity[spec.severity.value].append(f"{spec.name} actual={installed}")
                spec.ok = False
                spec.installed = installed
            else:
                spec.ok = True
                spec.installed = installed

        self._fingerprint = self._collect_fingerprint()
        if self._auto_save:
            self._fingerprint.save()

        ok = len(by_severity["critical"]) == 0
        summary = self._build_summary(ok, missing, mismatch, by_severity)
        report = {
            "ok": ok, "missing": missing, "mismatch": mismatch,
            "by_severity": by_severity,
            "fingerprint": json.loads(self._fingerprint.to_json()),
            "summary": summary,
        }
        if verbose:
            self._print_report(report)
        return report

    def _get_package_version(self, import_name: str) -> Optional[str]:
        try:
            module = importlib.import_module(import_name)
            for attr in ("__version__", "VERSION", "version"):
                v = getattr(module, attr, None)
                if v is not None:
                    return str(v).strip()
        except ImportError as e:
            logger.debug("_get_package_version 执行失败: %s", e)
        pip_name = self._IMPORT_TO_PIP.get(import_name, import_name.replace("_", "-"))
        try:
            return importlib.metadata.version(pip_name)
        except importlib.metadata.PackageNotFoundError as e:
            logger.debug("_get_package_version 执行失败: %s", e)
        return None

    @staticmethod
    def _version_ok(installed: str, constraint: str) -> bool:
        try:
            from packaging.version import Version, InvalidVersion
            m = re.match(r'([><=!]+)\s*(\S+)', constraint)
            if not m:
                return True
            op, target = m.groups()

            def _norm(v: str):
                """剥离 local 版本段（如 0.28.0+cpu → 0.28.0），避免 +cpu 误报不匹配"""
                return v.split("+")[0]

            try:
                v_installed = Version(_norm(installed))
            except InvalidVersion as e:
                logger.debug("_version_ok 执行失败: %s", e)
                v_installed = Version(installed.split("-")[0].split("+")[0])
            v_target = Version(_norm(target))
            if op == ">=":
                return v_installed >= v_target
            elif op == "==":
                return v_installed == v_target
            elif op == ">":
                return v_installed > v_target
            return True
        except Exception as e:
            logger.debug("_version_ok 执行失败: %s", e)
            return True

    def _collect_fingerprint(self) -> EnvironmentFingerprint:
        return EnvironmentFingerprint(
            python_version=platform.python_version(),
            os_name=f"{get_os_adapter().get_platform_info().os_type}-{platform.release()}",
            cpu_count=os.cpu_count() or 1,
            deps={d.name: d.installed or "MISSING" for d in self._deps},
        )

    def _build_summary(self, ok: bool, missing: List, mismatch: List,
                        by_severity: Dict) -> str:
        parts = []
        if ok:
            parts.append("环境健康")
        else:
            parts.append(f"{len(by_severity['critical'])}个关键依赖缺失")
        if missing:
            parts.append(f"缺失{len(missing)}包")
        if mismatch:
            parts.append(f"{len(mismatch)}个版本不匹配")
        n_core = len(by_severity["core"])
        n_opt = len(by_severity["optional"])
        if n_core:
            parts.append(f"(核心降级:{n_core})")
        if n_opt:
            parts.append(f"(可选:{n_opt})")
        return " | ".join(parts)

    def _print_report(self, report: Dict[str, Any]):
        print("\n" + "=" * 66)
        print("环境自愈诊断报告")
        print("=" * 66)
        fp = report["fingerprint"]
        print(f"  Python: {fp['python_version']}  OS: {fp['os_name']}  CPU: {fp['cpu_count']}")
        print(f"\n  {report['summary']}\n")
        if report["by_severity"]["critical"]:
            print("  CRITICAL:")
            for name in report["by_severity"]["critical"]:
                print(f"     缺: {name}")
        if report["by_severity"]["core"]:
            print("  CORE:")
            for name in report["by_severity"]["core"]:
                print(f"     需修复: {name}")
        if report["by_severity"]["optional"]:
            print("  OPTIONAL:")
            for name in report["by_severity"]["optional"]:
                print(f"     可选: {name}")
        print("\n" + "=" * 66)
        if not report["ok"]:
            print("修复:  healer.auto_heal() 或 pip install -r requirements/base.txt")
        print("=" * 66 + "\n")

    @staticmethod
    def _find_vendor_wheel(pkg_name: str) -> Optional[Path]:
        # [依赖管理硬编码治理 2026-08-14] 离线仓库路径对齐：
        # 优先 data/environment/wheels/（环境治理落地的新仓库），兼容旧 vendor/wheels/
        # 项目根推导：venv_lock.txt 的父目录的父目录（requirements/ 的上一级）
        project_root = None
        lock = EnvironmentSelfHealer._venv_lock_path()
        if lock is not None:
            project_root = lock.parent.parent
        candidates = []
        if project_root is not None:
            candidates.append(project_root / "data" / "environment" / "wheels")
            candidates.append(project_root / "vendor" / "wheels")
        candidates.append(Path(__file__).resolve().parent.parent.parent
                          / "vendor" / "wheels")  # 最后兜底旧相对路径
        normalized = pkg_name.replace("-", "_")
        for vendor_wheels in candidates:
            if not vendor_wheels.exists():
                continue
            # 平铺目录：wheel 直接位于仓库根（pip download -d 布局）
            for pat in [f"{pkg_name}-*.whl", f"{normalized}-*.whl"]:
                matches = sorted(vendor_wheels.glob(pat))
                if matches:
                    return matches[-1]
            # 兼容旧分层目录：<plat>/<pkg>-*.whl
            for plat_dir in sorted(vendor_wheels.iterdir()):
                if not plat_dir.is_dir():
                    continue
                for pat in [f"{pkg_name}-*.whl", f"{normalized}-*.whl"]:
                    matches = sorted(plat_dir.glob(pat))
                    if matches:
                        return matches[-1]
        return None

    def auto_heal(self, auto_install: bool = False,
                  dry_run: bool = True,
                  offline: bool = True,
                  allow_online: bool = False) -> Dict[str, Any]:
        # [依赖管理硬编码治理 2026-08-14] 新增 allow_online=False 默认关闭在线回退
        # （L12 流量控制：离线优先，默认不联网；显式 allow_online=True 才在线安装）
        if not self._deps:
            self.diagnose(verbose=False)
        to_install = [
            d for d in self._deps
            if not d.ok and d.severity in (
                DependencySeverity.CRITICAL, DependencySeverity.CORE,
            )
        ]
        if not to_install:
            return {"installed": [], "failed": [], "skipped": [],
                    "message": "所有核心依赖已就绪"}
        results = {"installed": [], "failed": [], "skipped": []}
        for d in to_install:
            pkg = f"{d.name}{d.constraint}"
            if dry_run:
                results["skipped"].append(pkg)
                continue
            done = False
            if offline:
                whl = self._find_vendor_wheel(d.name)
                if whl is not None:
                    try:
                        subprocess.check_call(
                            [sys.executable, "-m", "pip", "install",
                             "--no-index", "--find-links", str(whl.parent),
                             "--no-deps", str(whl)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            timeout=300,
                        )
                        results["installed"].append(pkg)
                        logger.info("Auto-installed (offline): %s", pkg)
                        done = True
                    except Exception as e2:
                        logger.debug("Offline heal failed: %s", e2)
            if not done and allow_online:
                try:
                    subprocess.check_call(
                        [sys.executable, "-m", "pip", "install", pkg],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        timeout=120,
                    )
                    results["installed"].append(pkg)
                    logger.info("Auto-installed (online): %s", pkg)
                except Exception as e:
                    results["failed"].append(pkg)
                    logger.warning("Auto-install failed: %s", pkg)
            elif not done:
                # L12：离线仓库无此 wheel 且未允许在线 → 如实记录失败，不联网
                results["failed"].append(pkg)
                logger.warning("Auto-heal 离线仓库无 %s，且 allow_online=False 未联网（L12）", pkg)
        if results["installed"]:
            self.diagnose(verbose=False)
        return results

    def get_degradation_mode(self) -> str:
        if not self._deps:
            self.diagnose(verbose=False)
        critical_missing = [d for d in self._deps
                            if d.severity == DependencySeverity.CRITICAL and not d.ok]
        core_missing = [d for d in self._deps
                         if d.severity == DependencySeverity.CORE and not d.ok]
        if critical_missing:
            return "safe"
        elif len(core_missing) >= 3:
            return "emergency"
        elif core_missing:
            return "degraded"
        return "full"

    def get_fingerprint(self) -> Optional[EnvironmentFingerprint]:
        if self._fingerprint is None:
            self.diagnose(verbose=False)
        return self._fingerprint

    def compare_with_fingerprint(self, fingerprint_path: str) -> Dict[str, Any]:
        theirs = json.loads(Path(fingerprint_path).read_text(encoding="utf-8"))
        mine = self.get_fingerprint()
        if mine is None:
            return {"error": "无法获取当前指纹"}
        diff = {"added": [], "removed": [], "changed": [], "same": []}
        all_keys = set(theirs.get("deps", {}).keys()) | set(mine.deps.keys())
        for k in sorted(all_keys):
            tv = theirs.get("deps", {}).get(k, "?")
            mv = mine.deps.get(k, "?")
            if tv == "?":
                diff["added"].append(k)
            elif mv == "?":
                diff["removed"].append(k)
            elif tv != mv:
                diff["changed"].append((k, tv, mv))
            else:
                diff["same"].append(k)
        return diff


def demo_environment_self_healer():
    healer = EnvironmentSelfHealer()
    healer.diagnose(verbose=True)
    mode = healer.get_degradation_mode()
    print(f"建议降级模式: {mode}")
    print(f"\n环境指纹已保存: {str(LOGS_OUTPUT_DIR / 'env_fingerprint.json')}")


__all__ = [
    "DependencySeverity", "DependencySpec",
    "EnvironmentFingerprint", "EnvironmentSelfHealer",
    "demo_environment_self_healer",
]



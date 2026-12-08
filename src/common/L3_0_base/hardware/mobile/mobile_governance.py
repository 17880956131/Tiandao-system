# -*- coding: utf-8 -*-
"""mobile_governance.py — P823 手机端系统治理标准 API 服务层（工作包 B）。

后端无关的 API 服务层：只面向冻结的后端原语接口编程（鸭子类型），
不 import 任何具体后端。后端由配置 ``load_yaml_config("mobile_governance")``
声明，运行时按 ``backends.<name>.class_path`` 动态导入实例化（P714 套路：
importlib.import_module + getattr 取类）。配置缺失时走内置默认 dict 兜底，
本类必须可在无配置环境下实例化（方法返回错误 dict）。

四组公共能力：
  1. 系统自检 self_check：全量采集 + 基线对比 + 阈值诊断 + 健康分
  2. 应用治理 list_apps / scan_suspicious / uninstall / cleanup_residue
  3. 权限审计 audit_permissions / audit_all_permissions / revoke_permission
  4. 缓存清理 get_cache_sizes / preview_reclaimable / clear_cache

所有公共方法返回纯 dict/list（可 JSON 序列化）；任何异常包装为
{"success": False, "error": str} 返回，不向上抛。
作者：P823 工作包 B（AI 代理生成）；日期：2026-10-20。
"""
from __future__ import annotations

import importlib
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.L3_0_base.config.config_router import load_yaml_config
from common.L5_0_core.path_canon import path_canon

# 内置兜底配置：configs/systems/mobile_governance.yaml 未落盘时使用。
_DEFAULT_CONFIG: Dict[str, Any] = {
    "_meta": {"default_backend": "adb"},
    "backends": {
        "adb": {"class_path": "common.L3_0_base.hardware.mobile.mobile_system.ADBBackend",
                "enabled": True, "default_kwargs": {}},
        "mock": {"class_path": "common.L3_0_base.hardware.mobile.mobile_mock_backend.MockBackend",
                 "enabled": True, "default_kwargs": {}},
    },
    "device": {"device_id": None, "auto_detect": True},
    "self_check": {
        "baseline_dir": "data/governance",
        "anomaly_thresholds": {"battery_level_min": 15, "temperature_max_c": 45.0,
                               "storage_free_min_mb": 1000, "memory_free_min_mb": 200,
                               "cache_reclaim_threshold_mb": 500},
    },
    "suspicious": {
        "scoring": {"threshold": 60, "max_score": 100,
                    "installer_weights": {"unknown": 20, "sideload": 30, "official": 0}},
        "permission_combos": [],
        "pkg_features": [{"pattern": "刷|抢|外挂|root|破解", "weight": 10,
                          "reason": "包名特征可疑"}],
    },
    "permissions": {"revocable_whitelist": [
        "android.permission.SEND_SMS", "android.permission.READ_SMS",
        "android.permission.READ_CALL_LOG", "android.permission.ACCESS_FINE_LOCATION",
        "android.permission.RECORD_AUDIO", "android.permission.CAMERA",
        "android.permission.READ_CONTACTS"]},
    "governance": {"protected_packages": [
        "com.tiandao.tiandao_mobile_client", "com.android.shell"]},
}

# 判定为官方商店安装的 installer source 集合。
_OFFICIAL_SOURCES = {
    "com.android.vending", "com.google.android.feedback",
    "com.android.packageinstaller",
}


import logging
_logger = logging.getLogger(__name__)
class MobileGovernanceService:
    """手机端系统治理服务层（后端无关，鸭子类型面向冻结后端接口）。"""

    def __init__(self, config_name: str = "mobile_governance",
                 device_id: Optional[str] = None) -> None:
        """加载配置（缺失走内置默认），按 default_backend 动态实例化后端。"""
        cfg: Optional[dict] = None
        try:
            cfg = load_yaml_config(config_name, required=False)
        except Exception:
            cfg = None
        self.config: Dict[str, Any] = cfg or dict(_DEFAULT_CONFIG)
        self.device_id: Optional[str] = device_id
        self.backend: Any = None
        self._backend_error: Optional[str] = None
        try:
            self._setup_backend()
        except Exception as exc:  # 后端不可用不致命：方法调用时返回错误 dict
            self._backend_error = str(exc)

    # ── 后端装载（P714 动态导入套路）────────────────────────────
    def _setup_backend(self) -> None:
        meta = self.config.get("_meta", {}) or {}
        name = meta.get("default_backend", "adb")
        dev_cfg = self.config.get("device", {}) or {}
        if self.device_id is None:
            self.device_id = dev_cfg.get("device_id")
        be_conf = (self.config.get("backends", {}) or {}).get(name, {}) or {}
        if not be_conf.get("enabled", True):
            raise RuntimeError(f"backend [{name}] disabled by config")
        class_path = be_conf.get("class_path", "")
        if not class_path:
            raise RuntimeError(f"backend [{name}] missing class_path")
        module_path, _, cls_name = class_path.rpartition(".")
        module = importlib.import_module(module_path)
        cls = getattr(module, cls_name)
        self.backend = cls(**dict(be_conf.get("default_kwargs") or {}))
        if self.device_id is None and dev_cfg.get("auto_detect", True):
            self.device_id = self._auto_detect_device()
        if self.device_id is not None and hasattr(self.backend, "device_id"):
            self.backend.device_id = self.device_id

    def _auto_detect_device(self) -> Optional[str]:
        """后端有 list_devices() 用第一个在线设备；否则解析 adb devices。"""
        try:
            lst = getattr(self.backend, "list_devices", None)
            if callable(lst):
                for item in (lst() or []):
                    if isinstance(item, dict):
                        sid = item.get("serial") or item.get("device_id")
                        if sid:
                            return str(sid)
                    elif item:
                        # 非 dict（如 DeviceInfo 对象）：取属性而非 str()，
                        # str() 会得到 dataclass 全字段 repr（超长字符串），
                        # 污染 device_id → adb -s 命令全失败 + 基线文件名非法。
                        sid = (getattr(item, "device_id", None)
                               or getattr(item, "serial", None))
                        if sid:
                            return str(sid)
        except Exception as e:
            _logger.debug("_auto_detect_device 操作失败: %s", e)
        try:
            out = subprocess.run(["adb", "devices"], capture_output=True,
                                 text=True, timeout=5)
            for line in (out.stdout or "").splitlines()[1:]:
                line = line.strip()
                if line and "\tdevice" in line:
                    return line.split("\t")[0]
        except Exception as e:
            _logger.debug("_auto_detect_device 操作失败: %s", e)
        return None

    def _need_backend(self) -> Optional[dict]:
        """后端可用性检查；不可用时返回错误 dict，可用返回 None。"""
        if self.backend is None:
            return {"success": False,
                    "error": f"backend unavailable: {self._backend_error}"}
        return None

    def _revocable_whitelist(self) -> list:
        return ((self.config.get("permissions", {}) or {})
                .get("revocable_whitelist", []) or [])

    # ── 基线路径（path_canon，禁止硬编码）───────────────────────
    def _baseline_dir(self) -> Path:
        rel = (self.config.get("self_check", {}) or {}).get(
            "baseline_dir", "data/governance")
        d = Path(str(path_canon.canonicalize(rel)))
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _baseline_path(self) -> Path:
        dev = re.sub(r"[^A-Za-z0-9_.-]", "_", self.device_id or "default")
        return self._baseline_dir() / f"baseline_{dev}.json"

    @staticmethod
    def _anom(anomalies: list, metric: str, value, threshold,
              severity: str, message: str) -> None:
        anomalies.append({"metric": metric, "value": value,
                          "threshold": threshold, "severity": severity,
                          "message": message})

    # ── 1. 系统自检 ──────────────────────────────────────────
    def self_check(self) -> dict:
        try:
            err = self._need_backend()
            if err is not None:
                return err
            b = self.backend
            battery = b.get_battery_snapshot() or {}
            memory = b.get_memory_snapshot() or {}
            storage = b.get_storage_snapshot() or {}
            thermal = b.get_thermal_snapshot() or {}
            process = b.get_process_snapshot() or {}
            network = b.get_network_snapshot() or {}
            pkg_count = len(b.get_package_list(False) or [])
            disk = b.get_diskstats_map() or {}
            cache_total_b = sum((v or {}).get("cache_size_b", 0) or 0
                                for v in disk.values())
            collected = {"battery": battery, "memory": memory,
                         "storage": storage, "thermal": thermal,
                         "process": process, "network": network,
                         "package_count": pkg_count,
                         "cache_total_b": cache_total_b}
            anomalies: List[dict] = []
            bp = self._baseline_path()
            baseline: Optional[dict] = None
            if bp.exists():
                try:
                    baseline = json.loads(bp.read_text(encoding="utf-8"))
                except Exception:
                    baseline = None
            self._compare_baseline(baseline, collected, anomalies)
            self._threshold_checks(collected, anomalies)
            if baseline is None:
                bp.write_text(
                    json.dumps(collected, ensure_ascii=False, indent=2),
                    encoding="utf-8")
            score = 100
            for item in anomalies:
                score -= 25 if item.get("severity") == "critical" else 10
            score = max(0, score)
            health = ("ok" if score >= 85
                      else ("warn" if score >= 60 else "critical"))
            return {"device_id": self.device_id, "ts": int(time.time()),
                    "collected": collected, "baseline": baseline,
                    "anomalies": anomalies, "health": health,
                    "score": score}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def _threshold_checks(self, collected: dict, anomalies: list) -> None:
        th = ((self.config.get("self_check", {}) or {})
              .get("anomaly_thresholds", {}) or {})
        level = (collected.get("battery") or {}).get("level")
        if level is not None and level < th.get("battery_level_min", 15):
            self._anom(anomalies, "battery_level", level,
                       th.get("battery_level_min", 15), "critical",
                       f"电池电量 {level}% 低于下限")
        temp = (collected.get("thermal") or {}).get("temperature_c")
        if temp is not None and temp > th.get("temperature_max_c", 45.0):
            self._anom(anomalies, "temperature_c", temp,
                       th.get("temperature_max_c", 45.0), "critical",
                       f"机身温度 {temp}°C 超阈值")
        storage = collected.get("storage", {}) or {}
        free_mb = (storage.get("free_kb")
                   or storage.get("available_kb") or 0) / 1024.0
        if free_mb < th.get("storage_free_min_mb", 1000):
            self._anom(anomalies, "storage_free_mb", round(free_mb, 1),
                       th.get("storage_free_min_mb", 1000), "warn",
                       f"可用存储 {free_mb:.0f}MB 不足")
        mem_mb = ((collected.get("memory") or {}).get("free_kb") or 0) / 1024.0
        if mem_mb < th.get("memory_free_min_mb", 200):
            self._anom(anomalies, "memory_free_mb", round(mem_mb, 1),
                       th.get("memory_free_min_mb", 200), "warn",
                       f"可用内存 {mem_mb:.0f}MB 偏低")
        cache_mb = (collected.get("cache_total_b") or 0) / 1048576.0
        if cache_mb > th.get("cache_reclaim_threshold_mb", 500):
            self._anom(anomalies, "cache_total_mb", round(cache_mb, 1),
                       th.get("cache_reclaim_threshold_mb", 500), "warn",
                       f"缓存总量 {cache_mb:.0f}MB 可回收")

    def _compare_baseline(self, baseline: Optional[dict],
                          collected: dict, anomalies: list) -> None:
        if not baseline:
            return
        old_b = (baseline.get("battery") or {}).get("level")
        new_b = (collected.get("battery") or {}).get("level")
        if old_b is not None and new_b is not None and old_b - new_b >= 15:
            self._anom(anomalies, "battery_drift_pct", new_b, old_b - 15,
                       "warn", f"电池较基线掉电 {old_b - new_b}%")
        old_used = (baseline.get("storage") or {}).get("used_kb")
        new_used = (collected.get("storage") or {}).get("used_kb")
        if old_used and new_used and new_used - old_used > 500 * 1024:
            mb = (new_used - old_used) / 1024.0
            self._anom(anomalies, "storage_growth_mb", round(mb, 1), 500,
                       "warn", f"存储使用较基线增长 {mb:.0f}MB")

    # ── 2. 应用治理 ──────────────────────────────────────────
    def list_apps(self, include_system: bool = False) -> list:
        try:
            err = self._need_backend()
            if err is not None:
                return err
            b = self.backend
            out: List[dict] = []
            for pkg in (b.get_package_list(include_system=include_system)
                        or []):
                try:
                    cache_b = b.get_cache_size(pkg)
                except Exception:
                    cache_b = None
                try:
                    source = b.get_installer_source(pkg)
                except Exception:
                    source = None
                out.append({"pkg": pkg, "cache_b": cache_b,
                            "installed_via": source})
            return out
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def scan_suspicious(self, threshold: Optional[int] = None) -> list:
        try:
            err = self._need_backend()
            if err is not None:
                return err
            b = self.backend
            sus = self.config.get("suspicious", {}) or {}
            scoring = sus.get("scoring", {}) or {}
            if threshold is None:
                threshold = scoring.get("threshold", 60)
            iw = scoring.get("installer_weights", {}) or {}
            results: List[dict] = []
            for pkg in (b.get_package_list(False) or []):
                score = 0
                reasons: List[str] = []
                try:
                    src = b.get_installer_source(pkg)
                except Exception:
                    src = None
                if not src:
                    score += iw.get("unknown", 20)
                    reasons.append("未知安装来源")
                elif src not in _OFFICIAL_SOURCES:
                    score += iw.get("sideload", 30)
                    reasons.append(f"侧载安装({src})")
                try:
                    granted = {p.get("permission")
                               for p in (b.get_granted_permissions(pkg) or [])
                               if p.get("granted", True)}
                except Exception:
                    granted = set()
                for combo in (sus.get("permission_combos") or []):
                    perms = combo.get("permissions") or []
                    if perms and all(p in granted for p in perms):
                        score += combo.get("weight", 0)
                        reasons.append(combo.get("reason", "危险权限组合"))
                for feat in (sus.get("pkg_features") or []):
                    pat = feat.get("pattern")
                    if pat and re.search(pat, pkg):
                        score += feat.get("weight", 0)
                        reasons.append(feat.get("reason", "包名特征可疑"))
                if score >= threshold:
                    risk = ("high" if score >= 80
                            else ("medium" if score >= threshold + 10
                                  else "low"))
                    results.append({"pkg": pkg, "score": score,
                                    "threshold": threshold,
                                    "reasons": reasons, "risk": risk})
            results.sort(key=lambda x: -x["score"])
            return results
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def uninstall(self, pkg: str, keep_data: bool = False,
                  force: bool = False) -> dict:
        try:
            err = self._need_backend()
            if err is not None:
                return err
            pkg = (pkg or "").strip()
            if not pkg:
                return {"success": False, "message": "包名为空", "pkg": pkg}
            gov = self.config.get("governance", {}) or {}
            if pkg in (gov.get("protected_packages", []) or []):
                return {"success": False, "message": "受保护包，拒绝卸载",
                        "pkg": pkg, "action": "uninstall"}
            third_party = self.backend.get_package_list(False) or []
            if pkg not in third_party and not force:
                return {"success": False,
                        "message": "非第三方应用，需 force=True",
                        "pkg": pkg, "action": "uninstall"}
            res = self.backend.uninstall_package(pkg) or {}
            return {"success": bool(res.get("success")),
                    "message": res.get("message", ""), "pkg": pkg,
                    "action": "uninstall"}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def cleanup_residue(self, pkg: str) -> dict:
        try:
            err = self._need_backend()
            if err is not None:
                return err
            res = self.backend.cleanup_external_residue(pkg) or {}
            return {"success": bool(res.get("success")),
                    "removed": res.get("removed", []),
                    "message": res.get("message", ""), "pkg": pkg}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    # ── 3. 权限审计 ──────────────────────────────────────────
    def audit_permissions(self, pkg: str) -> dict:
        try:
            err = self._need_backend()
            if err is not None:
                return err
            perms = self.backend.get_granted_permissions(pkg) or []
            whitelist = self._revocable_whitelist()
            dangerous = [{"permission": p.get("permission"), "dangerous": True}
                         for p in perms
                         if p.get("granted", True) and p.get("dangerous")]
            count = sum(1 for p in perms if p.get("granted", True))
            n = len(dangerous)
            risk = "high" if n >= 3 else ("medium" if n >= 1 else "low")
            revocable = [d["permission"] for d in dangerous
                         if d["permission"] in whitelist]
            return {"pkg": pkg, "granted_count": count,
                    "granted_dangerous": dangerous, "risk": risk,
                    "revocable": revocable}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def audit_all_permissions(self, top_n: int = 20) -> list:
        try:
            err = self._need_backend()
            if err is not None:
                return err
            pkgs = (self.backend.get_package_list(False) or [])[:top_n]
            out: List[dict] = []
            for pkg in pkgs:
                try:
                    res = self.audit_permissions(pkg)
                    if res.get("success") is not False:
                        out.append(res)
                except Exception:
                    continue
            return out
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def revoke_permission(self, pkg: str, permission: str) -> dict:
        try:
            err = self._need_backend()
            if err is not None:
                return err
            if permission not in self._revocable_whitelist():
                return {"success": False, "pkg": pkg, "permission": permission,
                        "message": "不在可回收白名单"}
            audit = self.audit_permissions(pkg)
            dangerous = {d["permission"]
                         for d in audit.get("granted_dangerous", [])}
            if permission not in dangerous:
                return {"success": False, "pkg": pkg, "permission": permission,
                        "message": "未授权/不可回收"}
            res = self.backend.revoke_permission(pkg, permission) or {}
            return {"success": bool(res.get("success")),
                    "message": res.get("message", ""), "pkg": pkg,
                    "permission": permission}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    # ── 4. 缓存清理 ──────────────────────────────────────────
    def get_cache_sizes(self, top_n: int = 20) -> list:
        try:
            err = self._need_backend()
            if err is not None:
                return err
            disk = self.backend.get_diskstats_map() or {}
            rows = [{"pkg": pkg,
                     "cache_b": (info or {}).get("cache_size_b") or 0,
                     "app_b": (info or {}).get("app_size_b") or 0,
                     "data_b": (info or {}).get("data_size_b") or 0}
                    for pkg, info in disk.items()]
            rows.sort(key=lambda x: -x["cache_b"])
            return rows[:top_n]
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def preview_reclaimable(self) -> dict:
        try:
            err = self._need_backend()
            if err is not None:
                return err
            top = self.get_cache_sizes(top_n=10)
            total = sum(r["cache_b"] for r in top)
            return {"total_cache_b": total, "top_apps": top,
                    "reclaimable_b": total,
                    "note": ("按包缓存来自 dumpsys diskstats，清除外置缓存"
                             "可回收；内置缓存需 pm clear（含数据，高风险）")}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def clear_cache(self, pkg: str, full: bool = False) -> dict:
        try:
            err = self._need_backend()
            if err is not None:
                return err
            if not (pkg or "").strip():
                return {"success": False, "message": "包名为空", "pkg": pkg}
            if full:
                res = self.backend.clear_app_data(pkg) or {}
                return {"success": bool(res.get("success")),
                        "message": res.get("message", ""), "pkg": pkg,
                        "action": "full_reset"}
            res = self.backend.clear_external_cache(pkg) or {}
            return {"success": bool(res.get("success")),
                    "freed_b": res.get("freed_b"),
                    "message": res.get("message", ""), "pkg": pkg,
                    "action": "clear_external_cache"}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    # ── 注册 ────────────────────────────────────────────────
    def register_with(self, orchestrator) -> None:
        """鸭子类型注册：orchestrator.register_service 即可。"""
        orchestrator.register_service("mobile_governance", self)

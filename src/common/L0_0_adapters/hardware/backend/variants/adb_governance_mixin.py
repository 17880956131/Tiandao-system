# -*- coding: utf-8 -*-
"""ADB 设备后端「系统治理」能力 Mixin（P823 工作包 A，P168 Mixin 模式）。

为 ADBBackend 追加手机端治理原语：电量/内存/存储/温控/进程/网络快照、
包枚举与安装来源、权限与 AppOps 查询/撤销、外置残留与缓存清理、
dumpsys diskstats 包级磁盘用量并行数组解析。依赖宿主 self._run()/self._s()。
全部方法容错：命令失败/输出为空/解析异常均返回安全默认值，绝不外抛。
写操作（uninstall/revoke/appops set/clear/rm）由服务层确认后调用。
创建时间：2026-10-20。
"""

import json
import logging
import re
from typing import Dict, List, Optional

logger = logging.getLogger("ADBGovernanceMixin")

# 危险权限前缀（SMS/通话/定位/相机/麦克风/联系人/存储等）
_DANGEROUS_PERMISSION_PREFIXES = (
    "android.permission.READ_", "android.permission.RECORD_",
    "android.permission.SEND_", "android.permission.ACCESS_FINE_",
    "android.permission.ACCESS_COARSE_", "android.permission.CAMERA",
    "android.permission.CALL_", "android.permission.GET_ACCOUNTS",
)
_DANGEROUS_PERMISSION_EXACT = frozenset({
    "android.permission.CAMERA", "android.permission.RECORD_AUDIO",
    "android.permission.SYSTEM_ALERT_WINDOW", "android.permission.WRITE_SETTINGS",
    "android.permission.READ_CALL_LOG", "android.permission.WRITE_CALL_LOG",
    "android.permission.PROCESS_OUTGOING_CALLS",
    "android.permission.BIND_ACCESSIBILITY_SERVICE",
})


def _is_dangerous_permission(perm: str) -> bool:
    """按前缀+精确名单判定危险权限。"""
    if not perm:
        return False
    if perm in _DANGEROUS_PERMISSION_EXACT:
        return True
    return any(perm.startswith(p) for p in _DANGEROUS_PERMISSION_PREFIXES)


def _to_int(text: str, default: Optional[int] = None) -> Optional[int]:
    """提取首个整数，失败返回 default。"""
    m = re.search(r"-?\d+", text or "")
    return int(m.group(0)) if m else default


def _to_float(text: str, default: Optional[float] = None) -> Optional[float]:
    """提取首个浮点，失败返回 default。"""
    m = re.search(r"-?\d+(?:\.\d+)?", text or "")
    return float(m.group(0)) if m else default


class ADBGovernanceMixin:
    """ADB 系统治理原语 Mixin（与 ADBBackend 多继承组合）。"""

    def _shell(self, args: List[str], timeout: int = 15) -> str:
        """执行 adb shell <args>，失败返回空串（不抛异常）。"""
        try:
            r = self._run(self._s() + ["shell"] + args,
                          timeout=timeout, allow_fail=True)
            if not r or r.returncode != 0:
                return ""
            return r.stdout or ""
        except Exception as exc:  # noqa: BLE001 - 治理原语必须容错
            logger.debug("治理命令异常 %s: %s", args[:3], exc)
            return ""

    # ── 快照类原语 ──

    def get_battery_snapshot(self) -> dict:
        """解析 dumpsys battery：level/status/health/temp_c/voltage_mv。"""
        out = {"level": None, "status": None, "health": None,
               "temperature_c": None, "voltage_mv": None,
               "ac_powered": False, "present": False}
        try:
            text = self._shell(["dumpsys", "battery"])
            for line in text.splitlines():
                s = line.strip()
                if s.startswith("level:"):
                    out["level"] = _to_int(s)
                elif s.startswith("status:"):
                    out["status"] = _to_int(s)
                elif s.startswith("health:"):
                    out["health"] = _to_int(s)
                elif s.startswith("temperature:"):
                    t = _to_int(s)
                    out["temperature_c"] = t / 10.0 if t is not None else None
                elif s.startswith("voltage:"):
                    out["voltage_mv"] = _to_int(s)
                elif s.startswith("AC powered:"):
                    out["ac_powered"] = "true" in s.lower()
                elif s.startswith("present:"):
                    out["present"] = "true" in s.lower()
        except Exception as exc:  # noqa: BLE001
            logger.debug("battery 解析异常: %s", exc)
        return out

    def get_memory_snapshot(self) -> dict:
        """解析 /proc/meminfo：total_kb/free_kb/available_kb。"""
        out = {"total_kb": None, "free_kb": None, "available_kb": None}
        try:
            for line in self._shell(["cat", "/proc/meminfo"]).splitlines():
                if line.startswith("MemTotal:"):
                    out["total_kb"] = _to_int(line)
                elif line.startswith("MemFree:"):
                    out["free_kb"] = _to_int(line)
                elif line.startswith("MemAvailable:"):
                    out["available_kb"] = _to_int(line)
        except Exception as exc:  # noqa: BLE001
            logger.debug("meminfo 解析异常: %s", exc)
        return out

    def get_storage_snapshot(self) -> dict:
        """解析 df /data（1K-blocks）：total/used/avail_kb 与 use_pct。"""
        out = {"mount": "/data", "total_kb": None, "used_kb": None,
               "available_kb": None, "use_pct": None}
        try:
            for line in self._shell(["df", "/data"]).splitlines():
                parts = line.split()
                if len(parts) >= 6 and parts[0].startswith("/dev/"):
                    out["total_kb"] = _to_int(parts[1])
                    out["used_kb"] = _to_int(parts[2])
                    out["available_kb"] = _to_int(parts[3])
                    out["use_pct"] = _to_float(parts[4])
                    out["mount"] = parts[5]
        except Exception as exc:  # noqa: BLE001
            logger.debug("storage 解析异常: %s", exc)
        return out

    def get_thermal_snapshot(self) -> dict:
        """解析 dumpsys thermalservice：thermal_status 与电池温度。"""
        out = {"thermal_status": "", "temperature_c": None}
        try:
            text = self._shell(["dumpsys", "thermalservice"])
            for line in text.splitlines():
                if line.strip().startswith("Thermal Status:"):
                    out["thermal_status"] = line.strip().split(":", 1)[1].strip()
            # 优先 HAL 当前电池温度，其次缓存温度
            for marker in ("Current temperatures from HAL", "Cached temperatures"):
                idx = text.find(marker)
                if idx < 0:
                    continue
                for line in text[idx: idx + 4000].splitlines():
                    if "mName=battery" in line and "mValue=" in line:
                        out["temperature_c"] = _to_float(
                            line.split("mValue=", 1)[1])
                        break
                if out["temperature_c"] is not None:
                    break
        except Exception as exc:  # noqa: BLE001
            logger.debug("thermal 解析异常: %s", exc)
        return out

    def get_process_snapshot(self) -> dict:
        """解析 top -n 1 -b：task_count/cpu_usage_pct/top_processes(前10)。"""
        out = {"task_count": None, "cpu_usage_pct": None,
               "top_processes": []}
        try:
            text = self._shell(["top", "-n", "1", "-b"], timeout=10)
            for line in text.splitlines():
                s = line.strip()
                if s.startswith("Tasks:"):
                    m = re.search(r"(\d+)\s+total", s)
                    if m:
                        out["task_count"] = int(m.group(1))
                elif "%cpu" in s and "idle" in s:
                    tm = re.search(r"(\d+)%cpu", s)
                    im = re.search(r"(\d+)%idle", s)
                    if tm and im:
                        total, idle = int(tm.group(1)), int(im.group(1))
                        if total > 0:
                            out["cpu_usage_pct"] = round(
                                max(0, total - idle) / total * 100.0, 1)
            data_started = False
            for line in text.splitlines():
                if line.strip().startswith("PID"):
                    data_started = True
                    continue
                if not data_started:
                    continue
                parts = line.split()
                if len(parts) < 11:
                    continue
                try:
                    out["top_processes"].append({
                        "pid": int(parts[0]), "user": parts[1],
                        "cpu_pct": float(parts[8]),
                        "mem_pct": float(parts[9]),
                        "args": " ".join(parts[11:]),
                    })
                except (ValueError, IndexError):
                    continue
                if len(out["top_processes"]) >= 10:
                    break
        except Exception as exc:  # noqa: BLE001
            logger.debug("process 解析异常: %s", exc)
        return out

    def get_network_snapshot(self) -> dict:
        """解析 dumpsys connectivity：活动网络/Wi-Fi/移动数据/SSID。"""
        out = {"active_network": "unknown", "has_wifi": False,
               "wifi_ssid": None, "has_mobile_data": False}
        try:
            for line in self._shell(["dumpsys", "connectivity"]).splitlines():
                s = line.strip()
                if "type: WIFI" in s:
                    out["has_wifi"] = True
                    out["active_network"] = "WIFI"
                elif "type: MOBILE" in s:
                    out["has_mobile_data"] = True
                    if out["active_network"] == "unknown":
                        out["active_network"] = "MOBILE"
                elif s.startswith("Extra info:"):
                    ssid = s.split(":", 1)[1].strip()
                    if ssid:
                        out["wifi_ssid"] = ssid
        except Exception as exc:  # noqa: BLE001
            logger.debug("network 解析异常: %s", exc)
        return out

    # ── 包管理原语 ──

    def get_package_list(self, include_system: bool = False) -> List[str]:
        """pm list packages（-3 仅第三方），返回包名列表。"""
        try:
            args = ["pm", "list", "packages"]
            if not include_system:
                args.append("-3")
            pkgs = []
            for line in self._shell(args).splitlines():
                s = line.strip()
                if s.startswith("package:"):
                    pkgs.append(s[len("package:"):].strip())
            return pkgs
        except Exception as exc:  # noqa: BLE001
            logger.debug("package list 异常: %s", exc)
            return []

    def get_installer_source(self, pkg: str) -> Optional[str]:
        """dumpsys package <pkg> 的 installerPackageName= 值；未知 None。"""
        if not pkg:
            return None
        try:
            for line in self._shell(["dumpsys", "package", pkg]).splitlines():
                s = line.strip()
                if s.startswith("installerPackageName="):
                    val = s.split("=", 1)[1].strip()
                    return val if val and val.lower() != "null" else None
        except Exception as exc:  # noqa: BLE001
            logger.debug("installer source 异常: %s", exc)
        return None

    def uninstall_package(self, pkg: str) -> dict:
        """pm uninstall <pkg>（高风险，服务层确认后调用）。"""
        res = {"success": False, "message": "", "pkg": pkg}
        if not pkg:
            res["message"] = "empty pkg"
            return res
        try:
            r = self._run(self._s() + ["shell", "pm", "uninstall", pkg],
                          allow_fail=True)
            out = ((r.stdout or "") if r else "").strip()
            res["message"] = out
            res["success"] = bool(r and r.returncode == 0
                                  and "Success" in out)
        except Exception as exc:  # noqa: BLE001
            res["message"] = f"exception: {exc}"
        return res

    def cleanup_external_residue(self, pkg: str) -> dict:
        """清理 /sdcard/Android/{data,obb}/<pkg> 外置残留（读得到才删）。"""
        res = {"success": False, "removed": [], "message": ""}
        if not pkg:
            res["message"] = "empty pkg"
            return res
        candidates = [f"/sdcard/Android/data/{pkg}",
                      f"/sdcard/Android/obb/{pkg}"]
        existing = [p for p in candidates if p in self._shell(["ls", "-d", p])]
        if not existing:
            res["success"] = True
            res["message"] = "no external residue"
            return res
        try:
            paths = " ".join(f"'{p}'" for p in existing)
            self._run(self._s() + ["shell", "rm", "-rf", paths],
                      allow_fail=True)
            res["removed"] = existing
            res["success"] = True
            res["message"] = f"removed {len(existing)} path(s)"
        except Exception as exc:  # noqa: BLE001
            res["message"] = f"exception: {exc}"
        return res

    def get_granted_permissions(self, pkg: str) -> List[dict]:
        """解析 requested permissions 段：[{permission, granted, dangerous}]。"""
        out: List[dict] = []
        if not pkg:
            return out
        try:
            text = self._shell(["dumpsys", "package", pkg])
            in_section = False
            for line in text.splitlines():
                s = line.strip()
                if s.startswith("requested permissions:"):
                    in_section = True
                    continue
                if not in_section:
                    continue
                if not s:
                    in_section = False
                    continue
                # 子段边界（install/runtime permissions: 等）
                if s.endswith(":") and not s.startswith("android.permission."):
                    in_section = False
                    continue
                m = re.match(r"(android\.permission\.[A-Z_]+)", s)
                if not m:
                    continue
                perm = m.group(1)
                out.append({"permission": perm,
                            "granted": "granted=true" in s.lower(),
                            "dangerous": _is_dangerous_permission(perm)})
        except Exception as exc:  # noqa: BLE001
            logger.debug("permissions 解析异常: %s", exc)
        return out

    def revoke_permission(self, pkg: str, permission: str) -> dict:
        """pm revoke <pkg> <permission>（高风险，服务层确认后调用）。"""
        res = {"success": False, "message": ""}
        if not pkg or not permission:
            res["message"] = "empty pkg/permission"
            return res
        try:
            r = self._run(self._s() + ["shell", "pm", "revoke",
                                       pkg, permission], allow_fail=True)
            out = ((r.stdout or "") if r else "")
            err = ((r.stderr or "") if r else "")
            res["message"] = (out or err).strip()
            res["success"] = bool(r and r.returncode == 0)
        except Exception as exc:  # noqa: BLE001
            res["message"] = f"exception: {exc}"
        return res

    def get_appops(self, pkg: str, op: str) -> Optional[str]:
        """appops get <pkg> <op>，返回模式串（allow/ignore/deny…）或 None。"""
        if not pkg or not op:
            return None
        try:
            text = self._shell(["appops", "get", pkg, op])
            for mode in ("allow", "ignore", "deny", "ask",
                         "default", "foreground"):
                if re.search(rf"\b{mode}\b", text, re.IGNORECASE):
                    return mode
        except Exception as exc:  # noqa: BLE001
            logger.debug("appops get 异常: %s", exc)
        return None

    def set_appops(self, pkg: str, op: str, mode: str) -> dict:
        """appops set <pkg> <op> <mode>（写操作，服务层确认后调用）。"""
        res = {"success": False, "message": ""}
        if not pkg or not op or not mode:
            res["message"] = "empty pkg/op/mode"
            return res
        try:
            r = self._run(self._s() + ["shell", "appops", "set",
                                       pkg, op, mode], allow_fail=True)
            out = ((r.stdout or "") if r else "")
            err = ((r.stderr or "") if r else "")
            res["message"] = (out or err).strip()
            res["success"] = bool(r and r.returncode == 0)
        except Exception as exc:  # noqa: BLE001
            res["message"] = f"exception: {exc}"
        return res

    # ── 磁盘用量原语（diskstats 并行数组） ──

    def _extract_json_array(self, text: str, label: str) -> list:
        """从 'Label: [json]' 行提取并解析 JSON 数组；失败 []。"""
        for line in text.splitlines():
            s = line.strip()
            if s.startswith(label):
                lo, hi = s.find("["), s.rfind("]")
                if 0 <= lo < hi:
                    try:
                        return json.loads(s[lo:hi + 1])
                    except ValueError:
                        return []
        return []

    def get_diskstats_map(self) -> Dict[str, dict]:
        """解析 diskstats 四并行数组：pkg -> {app/data/cache_size_b}。"""
        out: Dict[str, dict] = {}
        try:
            text = self._shell(["dumpsys", "diskstats"], timeout=20)
            pkgs = self._extract_json_array(text, "Package Names:")
            apps = self._extract_json_array(text, "App Sizes:")
            datas = self._extract_json_array(text, "App Data Sizes:")
            caches = self._extract_json_array(text, "Cache Sizes:")
            n = min(len(pkgs), len(apps), len(datas), len(caches))
            for i in range(n):
                try:
                    out[str(pkgs[i])] = {
                        "app_size_b": int(apps[i]),
                        "data_size_b": int(datas[i]),
                        "cache_size_b": int(caches[i]),
                    }
                except (ValueError, TypeError):
                    continue
        except Exception as exc:  # noqa: BLE001
            logger.debug("diskstats 解析异常: %s", exc)
        return out

    def get_cache_size(self, pkg: str) -> Optional[int]:
        """从 diskstats 取该包缓存字节；未知 None。"""
        if not pkg:
            return None
        try:
            entry = self.get_diskstats_map().get(pkg)
            if entry:
                return entry.get("cache_size_b")
        except Exception as exc:  # noqa: BLE001
            logger.debug("cache size 异常: %s", exc)
        return None

    def clear_external_cache(self, pkg: str) -> dict:
        """清理 /sdcard/Android/data/<pkg>/cache；freed_b 用 du 估算。"""
        res = {"success": False, "freed_b": None, "message": ""}
        if not pkg:
            res["message"] = "empty pkg"
            return res
        path = f"/sdcard/Android/data/{pkg}/cache"
        if path not in self._shell(["ls", "-d", path]):
            res["success"] = True
            res["message"] = "no external cache dir"
            return res
        try:
            du = self._shell(["du", "-sk", path]).split()
            kb = _to_int(du[0]) if du else None
            res["freed_b"] = kb * 1024 if kb else None
        except Exception:  # noqa: BLE001
            res["freed_b"] = None
        try:
            self._run(self._s() + ["shell", "rm", "-rf", path],
                      allow_fail=True)
            res["success"] = True
            res["message"] = "external cache cleared"
        except Exception as exc:  # noqa: BLE001
            res["message"] = f"exception: {exc}"
        return res

    def clear_app_data(self, pkg: str) -> dict:
        """pm clear <pkg>（全清数据，高风险，服务层确认后调用）。"""
        res = {"success": False, "message": ""}
        if not pkg:
            res["message"] = "empty pkg"
            return res
        try:
            r = self._run(self._s() + ["shell", "pm", "clear", pkg],
                          allow_fail=True)
            out = ((r.stdout or "") if r else "").strip()
            res["message"] = out
            res["success"] = bool(r and r.returncode == 0
                                  and " Cleared" in (" " + out))
        except Exception as exc:  # noqa: BLE001
            res["message"] = f"exception: {exc}"
        return res

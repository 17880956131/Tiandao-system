# -*- coding: utf-8 -*-
"""
src/common/L3_0_base/os_abstraction/process_query_mixin.py — 进程查询 Mixin

[P168] Mixin 扩展模式：进程查询/终止能力从 generic.py 拆分（P515 去 psutil
改造后 generic.py 超 1000 行约束）。GenericOSAdapter 继承本 Mixin。

[P515 修复] 全链路去 psutil：psutil 进程/内存查询在 Windows Job Object 环境下
可触发进程静默退出（P490 实证：多次实证 M3→cleanup→进程静默退出）。
Windows 改用 ctypes（OpenProcess/GetExitCodeProcess/GetProcessTimes/
TerminateProcess）+ WMI 直调，非 Windows 保留 psutil 降级。
"""
from __future__ import annotations

import logging
import sys
from typing import Any, Dict, List, Optional

_logger = logging.getLogger(__name__)


class ProcessQueryMixin:
    """进程存在性 / 启动时间 / 终止 / 命令行查询

    Windows：ctypes + WMI 直调（无 psutil）；非 Windows：psutil 降级。
    依赖宿主实现 run_wmi_query（GenericOSAdapter 提供）。
    """

    def stop_process(self, pid: int) -> bool:
        """[P515 修复] 终止进程——Windows ctypes TerminateProcess 直调。

        去 psutil：psutil 查询在 Job Object 环境下可触发进程静默退出（P490 实证），
        终止动作本身也避免引入 psutil 枚举。非 Windows 保留 psutil 降级。
        """
        try:
            if sys.platform == "win32":
                import ctypes
                ctypes.windll.kernel32.OpenProcess.restype = ctypes.c_void_p
                PROCESS_TERMINATE = 0x0001
                h = ctypes.windll.kernel32.OpenProcess(
                    PROCESS_TERMINATE, False, int(pid))
                if not h:
                    return False
                try:
                    ok = ctypes.windll.kernel32.TerminateProcess(h, 1)
                    return bool(ok)
                finally:
                    ctypes.windll.kernel32.CloseHandle(h)
            import psutil
            proc = psutil.Process(pid)
            proc.terminate()
            return True
        except Exception as e:
            _logger.debug("stop_process失败 %d: %s", pid, e)
            return False

    def get_processes_by_cmdline(self, keyword_groups: List[List[str]]) -> List[Dict[str, Any]]:
        """按命令行关键词组过滤进程（忽略大小写），返回 [{pid, cmd, started}]。

        每组内关键词需全部命中（AND），任一组命中即匹配（OR）。
        [P515 修复] Windows 改用 WMI 查询（powershell 子进程），不再 psutil
        process_iter 枚举——psutil 枚举在 Job Object 环境下可触发进程静默退出
        （P490 实证，cleanup 已因此跳过）；本函数仅供孤儿清理/强制重启低频使用。
        """
        results: List[Dict[str, Any]] = []
        try:
            if sys.platform == "win32":
                rows = self.run_wmi_query(
                    "Win32_Process",
                    ["ProcessId", "CommandLine", "CreationDate"],
                    timeout=15.0)
                groups = [[k.lower() for k in g] for g in keyword_groups]
                for row in rows:
                    try:
                        cmdline = str(row.get("CommandLine") or "")
                        cmd_text = cmdline.lower()
                        if not any(all(k in cmd_text for k in g) for g in groups):
                            continue
                        started = 0.0
                        cd = row.get("CreationDate")
                        if cd:
                            try:
                                started = float(cd)
                            except (TypeError, ValueError):
                                started = 0.0
                        results.append({
                            "pid": int(row.get("ProcessId") or 0),
                            "cmd": cmdline,
                            "started": started,
                        })
                    except (TypeError, ValueError):
                        continue
                return results
            import psutil
            groups = [[k.lower() for k in g] for g in keyword_groups]
            for proc in psutil.process_iter(["pid", "cmdline", "create_time"]):
                try:
                    cmdline = proc.info.get("cmdline") or []
                    cmd_text = " ".join(cmdline).lower()
                    if any(all(k in cmd_text for k in g) for g in groups):
                        results.append({
                            "pid": int(proc.info["pid"]),
                            "cmd": " ".join(cmdline),
                            "started": float(proc.info.get("create_time") or 0.0),
                        })
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except Exception as e:
            _logger.debug("get_processes_by_cmdline失败: %s", e)
        return results

    def process_exists(self, pid: int) -> bool:
        """[P515 修复] 进程存在性——Windows ctypes OpenProcess 直调（无 psutil）。

        OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION) 打不开 = 进程不存在；
        GetExitCodeProcess(STILL_ACTIVE) 二次确认存活。非 Windows psutil 降级。
        """
        try:
            if sys.platform == "win32":
                import ctypes
                ctypes.windll.kernel32.OpenProcess.restype = ctypes.c_void_p
                PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
                STILL_ACTIVE = 259
                h = ctypes.windll.kernel32.OpenProcess(
                    PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
                if not h:
                    return False
                try:
                    code = ctypes.c_ulong()
                    ctypes.windll.kernel32.GetExitCodeProcess(
                        h, ctypes.byref(code))
                    return int(code.value) == STILL_ACTIVE
                finally:
                    ctypes.windll.kernel32.CloseHandle(h)
            import psutil
            return psutil.pid_exists(pid)
        except Exception:
            return False

    def get_process_start_time(self, pid: int) -> Optional[float]:
        """[P515 修复] 进程启动时间——Windows ctypes GetProcessTimes 直调（无 psutil）。

        返回 epoch 秒；失败返回 None。非 Windows psutil 降级。
        """
        try:
            if sys.platform == "win32":
                import ctypes
                ctypes.windll.kernel32.OpenProcess.restype = ctypes.c_void_p

                class FILETIME(ctypes.Structure):
                    _fields_ = [("dwLowDateTime", ctypes.c_ulong),
                                ("dwHighDateTime", ctypes.c_ulong)]

                PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
                h = ctypes.windll.kernel32.OpenProcess(
                    PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
                if not h:
                    return None
                try:
                    created = FILETIME()
                    exit_t = FILETIME()
                    kernel_t = FILETIME()
                    user_t = FILETIME()
                    if not ctypes.windll.kernel32.GetProcessTimes(
                            h, ctypes.byref(created), ctypes.byref(exit_t),
                            ctypes.byref(kernel_t), ctypes.byref(user_t)):
                        return None
                    ft = (created.dwHighDateTime << 32) | created.dwLowDateTime
                    if ft <= 0:
                        return None
                    # FILETIME(100ns since 1601) → epoch 秒
                    EPOCH_DIFF = 116444736000000000
                    return (ft - EPOCH_DIFF) / 10000000.0
                finally:
                    ctypes.windll.kernel32.CloseHandle(h)
            import psutil
            return psutil.Process(pid).create_time()
        except Exception as e:
            _logger.debug("get_process_start_time失败 %d: %s", pid, e)
            return None

# -*- coding: utf-8 -*-
"""
src/common/L3_0_base/os_abstraction/win32_ctypes.py — Windows ctypes 共享封装

[P515 去 psutil 专项] psutil 进程/内存查询在 Windows Job Object 环境下
可触发进程静默退出（P490 实证）。本模块提供无 psutil 的 Windows API 直调：
内存（GlobalMemoryStatusEx / GetProcessMemoryInfo）、进程存在性/启动时间
（OpenProcess / GetExitCodeProcess / GetProcessTimes）、电池
（GetSystemPowerStatus）、CPU 时间（GetSystemTimes）。

非 Windows 调用方自行降级 psutil；本模块仅在 win32 平台 import 后使用。
"""
from __future__ import annotations

import ctypes
from typing import Optional, Tuple

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_TERMINATE = 0x0001
STILL_ACTIVE = 259
# FILETIME(1601 起 100ns) → Unix epoch 秒 的差值
_EPOCH_DIFF = 116444736000000000


import logging
_logger = logging.getLogger(__name__)
class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_ulong),
                ("dwHighDateTime", ctypes.c_ulong)]


class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_byte),
        ("BatteryFlag", ctypes.c_byte),
        ("BatteryLifePercent", ctypes.c_byte),
        ("SystemStatusFlag", ctypes.c_byte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


def ensure_handle_types() -> None:
    """设置 HANDLE 返回/参数类型（64 位句柄防截断，幂等）。

    GetCurrentProcess/OpenProcess 返回 HANDLE（64 位指针），默认 c_int 会截断
    导致 API 失败（伪句柄 -1 尤其明显）；psapi.GetProcessMemoryInfo 的
    HANDLE 参数同理。调用一次后全局生效。
    """
    _k32 = ctypes.windll.kernel32
    _k32.GetCurrentProcess.restype = ctypes.c_void_p
    _k32.OpenProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = (
        ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        ctypes.c_size_t)


def mem_status() -> Optional[Tuple[int, int, int, int, int]]:
    """物理内存/页面文件状态 → (total, avail, load_pct, page_total, page_avail)"""
    try:
        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return (int(m.ullTotalPhys), int(m.ullAvailPhys),
                    int(m.dwMemoryLoad), int(m.ullTotalPageFile),
                    int(m.ullAvailPageFile))
    except Exception as e:
        _logger.debug("mem_status 操作失败: %s", e)
    return None


def self_mem() -> Optional[Tuple[int, int]]:
    """当前进程 (WorkingSet, PagefileUsage) 字节"""
    try:
        ensure_handle_types()
        c = PROCESS_MEMORY_COUNTERS()
        c.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(
                h, ctypes.byref(c), c.cb):
            return (int(c.WorkingSetSize), int(c.PagefileUsage))
    except Exception as e:
        _logger.debug("self_mem 操作失败: %s", e)
    return None


def process_alive(pid: int) -> bool:
    """进程存在且存活（STILL_ACTIVE）"""
    try:
        ensure_handle_types()
        h = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
            return int(code.value) == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(h)
    except Exception:
        return False


def process_start_time(pid: int) -> Optional[float]:
    """进程启动时间 → epoch 秒（失败 None）"""
    try:
        ensure_handle_types()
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
            return (ft - _EPOCH_DIFF) / 10000000.0
        finally:
            ctypes.windll.kernel32.CloseHandle(h)
    except Exception:
        return None


def battery_status() -> Optional[Tuple[int, int, int]]:
    """(ACLineStatus, BatteryFlag, BatteryLifePercent)；无电池时 BatteryFlag 0xFF/128"""
    try:
        sps = SYSTEM_POWER_STATUS()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(sps)):
            return (int(sps.ACLineStatus), int(sps.BatteryFlag),
                    int(sps.BatteryLifePercent))
    except Exception as e:
        _logger.debug("battery_status 操作失败: %s", e)
    return None


def cpu_times() -> Optional[Tuple[int, int, int]]:
    """GetSystemTimes 累计 (idle, kernel, user) 100ns 计数"""
    try:
        idle = FILETIME()
        kern = FILETIME()
        user = FILETIME()
        if ctypes.windll.kernel32.GetSystemTimes(
                ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
            return ((idle.dwHighDateTime << 32) | idle.dwLowDateTime,
                    (kern.dwHighDateTime << 32) | kern.dwLowDateTime,
                    (user.dwHighDateTime << 32) | user.dwLowDateTime)
    except Exception as e:
        _logger.debug("cpu_times 操作失败: %s", e)
    return None


def process_rss_by_pid(pid: int) -> Optional[int]:
    """指定 pid 进程常驻内存字节（OpenProcess + GetProcessMemoryInfo）"""
    try:
        ensure_handle_types()
        h = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return None
        try:
            c = PROCESS_MEMORY_COUNTERS()
            c.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                    h, ctypes.byref(c), c.cb):
                return int(c.WorkingSetSize)
            return None
        finally:
            ctypes.windll.kernel32.CloseHandle(h)
    except Exception:
        return None


def stop_process(pid: int) -> bool:
    """TerminateProcess 强杀（返回是否成功）"""
    try:
        ensure_handle_types()
        h = ctypes.windll.kernel32.OpenProcess(PROCESS_TERMINATE, False, int(pid))
        if not h:
            return False
        try:
            return bool(ctypes.windll.kernel32.TerminateProcess(h, 1))
        finally:
            ctypes.windll.kernel32.CloseHandle(h)
    except Exception:
        return False

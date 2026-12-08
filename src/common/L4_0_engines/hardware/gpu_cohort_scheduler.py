# -*- coding: utf-8 -*-
"""
GPU 组队并发调度器 — GpuCohortScheduler（P502 专项落地）

背景：全脑装配把所有 GPU 组件 + 大模型权重一次性全搬 GPU，显存需求远超
Arc 130T 16GB 预算池 → OOM 触发 xpu 装配 hang / 训练崩溃。VramQuotaMixin
（P450）提供显存限额 + 分级换出（被动降级），但缺"主动并发限额 + 排队组队"。

P502 职责：
  1. 维护显存预算池（vram_capacity × headroom 为可用池，留安全余量）。
  2. 组件申请 GPU（acquire）时实时门控：预算池够 + 组队大小未超 → 驻留；
     超限 → 排队（FIFO + 优先级插入）。
  3. 释放（release）后唤醒队列中可调度的组件（预算 + 组队双约束）。
  4. 配置驱动：max_cohort_size / vram_capacity_mb / headroom / enabled 从
      brain_assembler.vram_quota.gpu_cohort 读取，实时启用（禁止组件一次性全上 GPU）。

约束（保证"内存范围内流畅运行"）：
  - 显存预算：used + size <= available（available = capacity × headroom）
  - 组队上限：resident_components < max_cohort_size
  两约束同时满足才驻留；否则排队，释放后按优先级唤醒。
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Optional, Sequence

logger = logging.getLogger("gpu_cohort_scheduler")


# ── [P502-自适应] 组队上限自适应计算（替代硬编码 3/32/4）──────────────────────
# 用户判定：组队数量不应是配置硬编码，应由"硬件画像（显存/核数/能力分）+
# 组件真实规模（申请额度统计）+ 运行期负载"算法计算。配置只提供算法系数
# （compute_scheduler.adaptive 段），数量本身由算法输出。
# [P502-全量审计 2026-10-07] 用户判定升级：不能把整机资源全部暂放给本程序——
# 必须全量审计"操作系统自身 + 所有外在进程（并列计算任务等）"的占用，
# 用真实剩余可用资源计算池容量与组队上限。审计走 Windows 性能计数器
# （P515 教训：Job Object 下 psutil 可触发静默退出，禁用 psutil）。

# 默认自适应系数（compute_scheduler.yaml adaptive 段可覆盖；P363 配置驱动）
DEFAULT_ADAPTIVE_CFG: Dict[str, Any] = {
    "enabled": True,
    "audit_enabled": True,      # 全量资源审计开关（OS+外在进程占用）
    "os_reserve_gpu_mb": 2048,  # GPU：操作系统/驱动/桌面合成显式预留（MB）
    "os_reserve_ram_mb": 4096,  # 内存：操作系统/系统服务显式预留（MB）
    "est_component_mb": 32,     # 无运行时统计时每组件额度估计（MB）
    "min_cohort": 2,            # 组队下限（防算法异常导致过严卡装配）
    "base_score": 50.0,         # [P270] 能力分基准（scale=1.0 对应的分数）
    "min_scale": 0.5,           # 能力缩放下限
    "max_scale": 1.5,           # 能力缩放上限
    "idle_weight": 0.6,         # [P273] 负载缩放：空闲权重
    "load_weight": 0.4,         # [P273] 负载缩放：负载权重（负载 0-1）
    "gpu_cap_bins": [           # GPU 显存分档 → 并发安全上限（MB → 组队数）
        (16384, 8), (8192, 6), (4096, 4), (0, 2),
    ],
    "cpu_cores_coeff": 2.0,     # CPU 上限 = 可用逻辑核数 × 系数（防线程风暴）
    "cpu_cap_min": 8,           # CPU 上限下限
    "cpu_cap_max": 64,          # CPU 上限上限
    "npu_cap": 4,               # NPU 算子级并发上限（小）
    "audit_refresh_interval_s": 60,  # [周期刷新] 全量审计刷新周期（秒；0=仅启动一次）
}


def _load_adaptive_cfg(adaptive_cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """合并自适应配置：传入段覆盖默认（P363）。"""
    merged = dict(DEFAULT_ADAPTIVE_CFG)
    if isinstance(adaptive_cfg, dict):
        merged.update(adaptive_cfg)
    return merged


def _hardware_profile() -> Dict[str, Any]:
    """[自适应] 硬件画像：scan_hardware（P270 同源），失败返回空（调用方降级）。"""
    try:
        from common.L3_0_base.hardware.capabilities import scan_hardware
        hw = scan_hardware()
        cores = float((getattr(hw, "cpu", {}) or {}).get("logical_cores", 0) or 0)
        ram = float(getattr(hw, "ram_gb", 0) or 0)
        gpu = 1 if (getattr(hw, "xpu_available", False)
                    or getattr(hw, "cuda_available", False)
                    or getattr(hw, "openvino_devices", None)) else 0
        npu = 1 if getattr(hw, "npu_available", False) else 0
        vram_mb = 0
        try:
            vram_mb = int(getattr(hw, "xpu_vram_mb", 0) or 0) or int(
                getattr(hw, "gpu_vram_mb", 0) or 0)
        except Exception as e:  # noqa: BLE001
            logger.warning("_hardware_profile 执行失败: %s", e)
            vram_mb = 0
        # [P270] 能力分同源公式：ram*0.5 + cores*2.0 + gpu*20 + npu*10
        score = ram * 0.5 + cores * 2.0 + gpu * 20 + npu * 10
        return {"vram_mb": vram_mb, "ram_gb": ram, "cores": cores,
                "capability_score": score}
    except Exception as e:  # noqa: BLE001 — 画像失败走保守默认
        logger.warning("_hardware_profile 执行失败: %s", e)
        return {}


def _run_counter_sum(counter_path: str) -> Optional[float]:
    """[P502-全量审计] Windows 性能计数器求和采集（subprocess+PowerShell）。

    P515 教训：Job Object 环境下 psutil 可触发静默退出/崩溃 → 审计走系统
    性能计数器（Get-Counter），非 Windows / 采集失败 → None（调用方不扣减）。
    单次 ~1-3s，仅在调度器初始化/池构建时调用（一次性，非热路径）。
    """
    if os.name != "nt":
        return None
    try:
        import subprocess
        _ps = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"(Get-Counter '{counter_path}' -ErrorAction SilentlyContinue)."
             "CounterSamples | Measure-Object -Property CookedValue -Sum | "
             "Select-Object -ExpandProperty Sum"],
            capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # [P879] 弹窗治理：计数器采集 powershell 不闪黑窗
        _txt = (_ps.stdout or "").strip()
        if not _txt:
            return None
        return float(_txt)
    except Exception as e:  # noqa: BLE001 — 计数器不可用不阻塞
        logger.warning("_run_counter_sum 执行失败: %s", e)
        return None


def _resource_audit(adaptive_cfg: Optional[Dict[str, Any]] = None
                    ) -> Dict[str, Any]:
    """[P502-全量审计] 全量资源审计：操作系统 + 所有外在进程占用。

    返回（均为 MB/百分比；采集失败项保守为 0 不扣减）：
      gpu_other_mb   : 其他进程 GPU 显存占用（'\\GPU Process Memory(*)\\Local Usage'）
      gpu_total_mb   : GPU 显存总量（scan_hardware / 画像；失败 0）
      mem_available_mb: 系统可用内存（scan_hardware ram_available_gb；失败 0）
      cpu_util_pct   : CPU 总利用率%（'\\Processor Information(_Total)\\% Processor Utility'）
      audited        : 是否至少审计到一项（供日志/降级）
    """
    try:
        from common.L3_0_base.hardware.capabilities import scan_hardware
        hw = scan_hardware()
    except Exception as _e:  # noqa: BLE001
        hw = None
        logger.warning("[Compute-Cohort] 审计: scan_hardware 失败(%s)，走计数器兜底", _e)
    out: Dict[str, Any] = {"gpu_other_mb": 0.0, "gpu_total_mb": 0.0,
                           "mem_available_mb": 0.0, "cpu_util_pct": 0.0,
                           "audited": False}
    # 内存可用量（OS 级）：scan_hardware → ctypes 原生 → 性能计数器
    try:
        if hw is not None:
            _avail = float(getattr(hw, "ram_available_gb", 0) or 0)
            if _avail > 0:
                out["mem_available_mb"] = _avail * 1024.0
    except Exception as e:  # noqa: BLE001
        logger.warning("_resource_audit 执行失败: %s", e)
    if out["mem_available_mb"] <= 0:
        _m = _mem_available_mb_native()
        if _m is None:
            _m = _run_counter_sum(r"\Memory\Available MBytes")
        if _m is not None and _m > 0:
            out["mem_available_mb"] = _m
    # GPU 其他进程显存 + CPU 总利用率（单次采集，排除系统自身进程树；
    # 字节→MB；含并列计算任务进程如 txtai；[周期刷新] 不重复扣自身训练显存）
    _w = _windows_audit_once()
    if _w is not None:
        out["gpu_other_mb"] = _w["gpu_other_bytes"] / (1024.0 * 1024.0)
        out["cpu_util_pct"] = _w["cpu_util_pct"]
    else:
        # 单次采集失败 → 走独立计数器兜底（GPU 排除自身、CPU 总占用）
        _g = _gpu_other_process_mb()
        if _g is not None:
            out["gpu_other_mb"] = _g
        _c = _run_counter_sum(r"\Processor Information(_Total)\% Processor Utility")
        if _c is not None:
            out["cpu_util_pct"] = max(0.0, min(100.0, _c))
    # GPU 显存总量：scan_hardware → WMI Name 解析
    try:
        if hw is not None:
            _v = int(getattr(hw, "xpu_vram_mb", 0) or 0) or int(
                getattr(hw, "gpu_vram_mb", 0) or 0)
            out["gpu_total_mb"] = float(_v)
    except Exception as e:  # noqa: BLE001
        logger.warning("_resource_audit 执行失败: %s", e)
    if out["gpu_total_mb"] <= 0:
        out["gpu_total_mb"] = _gpu_total_mb_wmi()
    out["audited"] = bool(out["gpu_other_mb"] or out["mem_available_mb"]
                          or out["cpu_util_pct"])
    if not out["audited"]:
        logger.warning(
            "[Compute-Cohort] 审计: 全量采集未获数据 "
            "(scan_hw=%s mem=%.0fMB gpu_other=%.0fMB cpu=%.1f%%)，保守不扣减",
            bool(hw), out["mem_available_mb"], out["gpu_other_mb"],
            out["cpu_util_pct"])
    return out


def _windows_audit_once() -> Optional[Dict[str, float]]:
    """[周期刷新] Windows 一次采集：其他进程 GPU 显存(字节) + CPU 总利用率(%)。

    合并为单次 subprocess（减少子进程开销，支撑更灵敏刷新间隔）。
    排除口径 = 命令行匹配系统入口（main.py/adaptive_watchdog/start.py）的
    全部 python 进程（覆盖 .venv 与 python-sdk 双版本，P359 唯一主入口）——
    系统自身进程都是"自己"，其他程序才是外在。失败 → None（不扣减）。
    """
    if os.name != "nt":
        return None
    try:
        import subprocess
        _cf = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # [P877] 弹窗治理：周期采集 powershell 不弹控制台窗
        _ps = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "$selfs = (Get-CimInstance Win32_Process -Filter "
             "\"Name like 'python%'\" | Where-Object "
             "{ $_.CommandLine -match 'main\\.py|adaptive_watchdog|start\\.py' } | "
             "Select-Object -ExpandProperty ProcessId) -join '|'; "
             "$s = Get-Counter '\\GPU Process Memory(*)\\Local Usage',"
             "'\\Processor Information(_Total)\\% Processor Utility' "
             "-ErrorAction SilentlyContinue; "
             "$gpu = $s.CounterSamples | Where-Object "
             "{ $_.Path -like '*GPU Process Memory*' } | "
             "Where-Object { -not $selfs -or "
             "$_.InstanceName -notmatch ('pid_(' + $selfs + ')_') } | "
             "Measure-Object -Property CookedValue -Sum | "
             "Select-Object -ExpandProperty Sum; "
             "$cpu = $s.CounterSamples | Where-Object "
             "{ $_.Path -like '*Processor Information*' } | "
             "Measure-Object -Property CookedValue -Sum | "
             "Select-Object -ExpandProperty Sum; "
             "Write-Output \"$gpu|$cpu\""],
            capture_output=True, text=True, timeout=10, creationflags=_cf)
        _txt = (_ps.stdout or "").strip()
        if not _txt or "|" not in _txt:
            return None
        _g, _c = _txt.split("|", 1)
        return {"gpu_other_bytes": float(_g or 0),
                "cpu_util_pct": max(0.0, min(100.0, float(_c or 0)))}
    except Exception as e:  # noqa: BLE001 — 计数器不可用不阻塞
        logger.warning("_windows_audit_once 执行失败: %s", e)
        return None


def _gpu_total_mb_wmi() -> float:
    """[周期刷新] GPU 显存总量探测（WMI Name 解析，如 'Arc(TM) 130T GPU (16GB)')。

    scan_hardware 探测不到 xpu_vram_mb 时的补充路径；Win32_VideoController
    的 AdapterRAM 为 32 位字段（16GB 溢出为 4）→ 从 Name '(NNGB)' 解析。
    失败 → 0（审计走降级分支 cfg_cap−其他，不误伤）。
    """
    if os.name != "nt":
        return 0.0
    try:
        import re
        import subprocess
        _ps = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_VideoController -ErrorAction "
             "SilentlyContinue | Where-Object { $_.Name -match 'Arc|Intel|NVIDIA|AMD' } | "
             "Select-Object -First 1 -ExpandProperty Name)"],
            capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # [P879] 弹窗治理延续：P877-续 f566182 漏补此调用点
        _name = (_ps.stdout or "").strip()
        if not _name:
            return 0.0
        _m = re.search(r"\((\d+)\s*GB\)", _name, re.IGNORECASE)
        if _m:
            return float(_m.group(1)) * 1024.0
        return 0.0
    except Exception as e:  # noqa: BLE001
        logger.warning("_gpu_total_mb_wmi 执行失败: %s", e)
        return 0.0


def _gpu_other_process_mb() -> Optional[float]:
    """[周期刷新] 其他进程 GPU 显存占用（MB）：单次采集的 GPU 字段封装。"""
    _a = _windows_audit_once()
    if _a is None:
        return None
    return _a["gpu_other_bytes"] / (1024.0 * 1024.0)


def _mem_available_mb_native() -> Optional[float]:
    """[周期刷新] 系统可用内存原生采集（ctypes GlobalMemoryStatusEx）。

    不依赖 powershell/psutil（P515 Job Object 限制），Windows 全环境可用。
    失败 → None（调用方走性能计数器）。
    """
    if os.name != "nt":
        return None
    try:
        import ctypes
        class _MEMORYSTATUSEX(ctypes.Structure):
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
        _st = _MEMORYSTATUSEX()
        _st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(_st)):
            return float(_st.ullAvailPhys) / (1024.0 * 1024.0)
        return None
    except Exception as e:  # noqa: BLE001
        logger.debug("_mem_available_mb_native 执行失败: %s", e)
        return None


def _audit_effective_capacity(
    device: str, cfg_cap_mb: int, audit: Dict[str, Any],
    cfg: Dict[str, Any],
) -> int:
    """[P502-全量审计] 有效池容量 = min(配置容量, 真实可用 − 外在占用 − OS 预留)。

    - gpu:  显存总量 − 其他进程占用 − OS/驱动预留（配置 os_reserve_gpu_mb）
    - cpu:  系统可用内存 − OS 预留（配置 os_reserve_ram_mb）
    - npu:  无独立审计源 → 保守用配置容量（NPU 内存走 OpenVINO 托管）
    审计缺失（audited=false 或单项 0）→ 该项不扣减（保守不误伤）。
    """
    if device == "gpu":
        _total = float(audit.get("gpu_total_mb", 0) or 0)
        _other = float(audit.get("gpu_other_mb", 0) or 0)
        _os = float(cfg.get("os_reserve_gpu_mb", 2048) or 2048)
        if _total > 0:
            return max(1, int(min(cfg_cap_mb, _total - _other - _os)))
        # 总量未知：仍扣已知外在进程占用（不把已占显存暂放给本程序）
        return max(1, int(cfg_cap_mb - _other))
    if device == "cpu":
        _avail = float(audit.get("mem_available_mb", 0) or 0)
        _os = float(cfg.get("os_reserve_ram_mb", 4096) or 4096)
        if _avail > 0:
            return max(1, int(min(cfg_cap_mb, _avail - _os)))
        return max(1, int(cfg_cap_mb))
    return max(1, int(cfg_cap_mb))


def _device_hw_cap(device: str, profile: Dict[str, Any],
                   cfg: Dict[str, Any],
                   audit: Optional[Dict[str, Any]] = None) -> int:
    """设备硬件上限：GPU=显存分档、CPU=可用核数×系数、NPU=固定小值。

    从硬编码数量改为硬件画像驱动：显存越大/核数越多 → 并发上限越高。
    [P502-全量审计] CPU 用"审计后可用核数"（总核数 × (1 − 其他进程 CPU 占用%)），
    即算上操作系统与其他进程的 CPU 占用，不把整机核数全部暂放给本程序。
    """
    if device == "gpu":
        vram_mb = int(profile.get("vram_mb", 0) or 0)
        if vram_mb <= 0:
            # 画像缺失：保守按 12GB 档（容量配置同语义）
            vram_mb = 12288
        # [全量审计] 用"有效显存 = 总量 − 外在进程占用 − OS/驱动预留"分档：
        # 并列任务吃掉显存 → GPU 组队上限也随之下调（不只看静态总量）
        if audit is not None:
            _total = float(audit.get("gpu_total_mb", 0) or 0)
            _other = float(audit.get("gpu_other_mb", 0) or 0)
            _os = float(cfg.get("os_reserve_gpu_mb", 2048) or 2048)
            if _total > 0:
                _eff = max(0.0, _total - _other - _os)
                if _eff > 0:
                    vram_mb = int(_eff)
        for threshold, cap in cfg.get("gpu_cap_bins", []):
            if vram_mb >= int(threshold):
                return max(int(cfg.get("min_cohort", 2)), int(cap))
        return max(int(cfg.get("min_cohort", 2)), 2)
    if device == "cpu":
        cores = float(profile.get("cores", 0) or 0)
        if cores <= 0:
            cores = 8.0  # 画像缺失保守默认 8 核
        # [全量审计] 扣掉其他进程/OS 的 CPU 占用（占用 50% → 可用核数减半）
        if audit is not None:
            _util = float(audit.get("cpu_util_pct", 0) or 0)
            _util = max(0.0, min(100.0, _util))  # 防御非法注入（clamp 0-100）
            if _util > 0:
                cores = max(1.0, cores * (1.0 - _util / 100.0))
        cap = int(round(cores * float(cfg.get("cpu_cores_coeff", 2.0))))
        return max(int(cfg.get("cpu_cap_min", 8)),
                   min(int(cfg.get("cpu_cap_max", 64)), cap))
    return max(int(cfg.get("min_cohort", 2)), int(cfg.get("npu_cap", 4)))


def _scale_factors(cfg: Dict[str, Any],
                   profile: Dict[str, Any]) -> tuple:
    """能力缩放 + 负载缩放（[P270]/[P273] 同源语义，解耦自训练引擎避免循环依赖）。

    - 能力分：ram*0.5+cores*2+gpu*20+npu*10（profile 缺失 → 1.0 中性）
    - scale = clamp(score/base_score, min_scale, max_scale)
    - load  = idle_weight + load_weight × load_factor（默认 0.5 中性）
    """
    score = float(profile.get("capability_score", 0) or 0)
    base = float(cfg.get("base_score", 50.0) or 50.0)
    if score <= 0 or base <= 0:
        scale = 1.0
    else:
        scale = max(float(cfg.get("min_scale", 0.5)),
                    min(float(cfg.get("max_scale", 1.5)), score / base))
    load = float(cfg.get("idle_weight", 0.6)) + float(
        cfg.get("load_weight", 0.4)) * 0.5
    return scale, max(0.5, min(1.0, load))


def compute_adaptive_max_cohort(
    device: str,
    pool_mb: Optional[int] = None,
    seen_sizes: Optional[Sequence[int]] = None,
    adaptive_cfg: Optional[Dict[str, Any]] = None,
    hw: Optional[Dict[str, Any]] = None,
    audit: Optional[Dict[str, Any]] = None,
) -> int:
    """[P502-自适应] 组队上限由硬件画像 + 组件规模 + 负载算法计算。

    公式（可解释、配置系数化）：
      1) 设备硬件上限 hw_cap：GPU=显存分档、CPU=可用核数×系数、NPU=固定小值
         （[全量审计] audit 提供外在进程/OS 占用：CPU 可用核数扣减、GPU 池
         已由 ComputeScheduler 按审计后有效容量传入 pool_mb）
      2) 显存容纳数（仅 GPU）：floor(组件池 / est_component_mb)
         est = 运行时申请额度均值（seen_sizes）或配置 fallback；防 1MB 失真
         下限 8MB、上限 512MB
      3) 上限 = min(hw_cap, 显存容纳数)（GPU）；其他设备 = hw_cap
      4) scale/load = 能力分缩放 × 负载缩放（[P270]/[P273] 同源语义）
      5) cohort = clamp(round(上限 × scale × load), min_cohort, 上限)

    Returns: 组队上限（≥ min_cohort）。
    """
    cfg = _load_adaptive_cfg(adaptive_cfg)
    if not cfg.get("enabled", True):
        return -1  # 未启用 → 调用方用显式/默认值
    profile = hw or _hardware_profile()
    hw_cap = _device_hw_cap(device, profile, cfg, audit)
    cap = hw_cap
    if device == "gpu":
        pool = int(pool_mb or 0)
        if pool > 0:
            seen = list(seen_sizes or [])
            if seen:
                est = max(8, min(512, int(sum(seen) / max(1, len(seen)))))
            else:
                est = max(8, min(512, int(cfg.get("est_component_mb", 32) or 32)))
            vram_cap = max(1, pool // est) if est > 0 else hw_cap
            est_ref = int(cfg.get("est_component_mb", 32) or 32)
            hard_cap = max(int(cfg.get("min_cohort", 2)),
                           int(cfg.get("cohort_hard_cap", 24) or 24))
            if est < est_ref:
                # [装配期放宽] 真实组件规模 < 预估 → 装配的是小组件：
                # 组队上限改由显存容纳数驱动（min(vram_cap, hard_cap)），
                # 不再被硬件分档（hw_cap）卡死——83 组件装配不再排长队；
                # vram_cap 保证显存安全，hard_cap 防止并发失控。
                cap = max(int(cfg.get("min_cohort", 2)),
                          min(vram_cap, hard_cap))
            else:
                # 组件规模符合/超过预估 → 原语义：min(硬件分档, 显存容纳数)
                cap = min(hw_cap, vram_cap)
    scale, load = _scale_factors(cfg, profile)
    cohort = int(round(cap * scale * load))
    return max(int(cfg.get("min_cohort", 2)), min(cap, cohort))


@dataclass
class _Request:
    """排队请求：名称、显存需求(MB)、优先级（高者先调度）。"""
    name: str
    size_mb: int
    priority: int = 0


class GpuCohortScheduler:
    """GPU 组队并发调度器：显存预算内组队并行，组间排队，实时门控。"""

    DEFAULT_VRAM_MB = 12000      # 16GB 卡留 4GB 给系统/驱动
    DEFAULT_HEADROOM = 0.85      # 可用池 = capacity × headroom
    DEFAULT_MAX_COHORT = 3       # 组队上限：同时驻留 GPU 的组件数
    DEFAULT_SELF_RESERVE_MB = 64  # 调度器自身常驻预留：自身运行开销+管理缓冲，
                                  # 实测自身对象仅 ~0.1MB，预留 64MB 提供管理空间，
                                  # 使"组件申请 + 调度器自身开销"总和 ≤ 总限额

    def __init__(
        self,
        vram_capacity_mb: Optional[int] = None,
        max_cohort_size: Optional[int] = None,
        headroom: Optional[float] = None,
        self_reserve_mb: Optional[int] = None,
        device: str = "gpu",
        adaptive_cfg: Optional[Dict[str, Any]] = None,
        audit: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._device = device
        self._capacity = int(vram_capacity_mb or self.DEFAULT_VRAM_MB)
        self._headroom = float(
            headroom if headroom is not None else self.DEFAULT_HEADROOM
        )
        # headroom 必须在 (0,1]，否则按默认
        if not 0 < self._headroom <= 1:
            self._headroom = self.DEFAULT_HEADROOM
        # [P502-自适应] 组队上限：显式配置优先；None → 硬件画像+组件规模+负载
        # 算法计算（替代硬编码 DEFAULT_MAX_COHORT=3）。adaptive_cfg.enabled=false
        # 且未显式配置 → 回退默认 3（保守零回归）。
        self._explicit_cohort = False
        self._adaptive_cohort = False
        if max_cohort_size is not None:
            self._max_cohort = max(1, int(max_cohort_size))
            self._explicit_cohort = True
        else:
            _pool = int(self._capacity * self._headroom)
            _cfg = _load_adaptive_cfg(adaptive_cfg)
            if _cfg.get("enabled", True):
                self._max_cohort = compute_adaptive_max_cohort(
                    device, pool_mb=_pool, adaptive_cfg=adaptive_cfg,
                    audit=audit)
                self._adaptive_cohort = True
                logger.info(
                    "[GPU-Cohort] 组队上限自适应: %s 池%dMB → %d "
                    "(硬件画像+外在进程审计+组件规模+负载算法，替代硬编码)",
                    device, _pool, self._max_cohort)
            else:
                self._max_cohort = max(1, self.DEFAULT_MAX_COHORT)
        # 运行时已见申请额度统计（真实参数传递反馈进自适应计算）
        self._seen_sizes: list = []
        # 调度器自身常驻预留：自身运行开销 + 管理缓冲，从总可用池扣出，
        # 使"组件申请 + 调度器自身开销"总和不超过总限额。
        self._self_reserve = int(
            self_reserve_mb
            if self_reserve_mb is not None
            else self.DEFAULT_SELF_RESERVE_MB
        )
        self._self_reserve = max(0, self._self_reserve)
        self._available = int(self._capacity * self._headroom)
        # 组件可用池 = 总可用 - 调度器自身预留（组件+自身总和 ≤ 限额）
        self._component_available = max(1, self._available - self._self_reserve)
        self._residents: Dict[str, int] = {}   # name -> size_mb（当前驻留 GPU）
        self._queue: Deque[_Request] = deque()
        self._used = 0
        self._cv = threading.Condition()  # 阻塞排队唤醒用（组件搬显存前排队等待）
        # [周期刷新] 保留 adaptive_cfg/audit 供 refresh() 重算上限
        self._adaptive_cfg = adaptive_cfg
        self._audit = audit
        logger.info(
            "[GPU-Cohort] 调度器: 池=%dMB 总可用=%dMB 组件池=%dMB(自身预留%dMB) 组队上限=%d",
            self._capacity, self._available, self._component_available,
            self._self_reserve, self._max_cohort,
        )

    def refresh(self, capacity_mb: Optional[int] = None,
                audit: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """[周期刷新] 运行期重算池容量与组队上限（全量审计变化驱动）。

        - 收缩语义：只影响未来申请——已驻留组件不驱逐（驻留数 > 新上限时
          等释放自然收敛）；预算池收缩不回收已占内存。
        - 显式 max_cohort_size 配置 → 上限不随审计变（仅容量随有效容量变）。
        - 审计为 None → 仅重算容量/上限，不更新 audit 快照。
        Returns: 刷新摘要（供日志）。
        """
        with self._cv:
            if audit is not None:
                self._audit = audit
            _before_cap, _before_cohort = self._capacity, self._max_cohort
            if capacity_mb is not None and capacity_mb > 0:
                self._capacity = int(capacity_mb)
            self._available = int(self._capacity * self._headroom)
            self._component_available = max(
                1, self._available - self._self_reserve)
            if self._adaptive_cohort:
                _pool = int(self._capacity * self._headroom)
                _new = compute_adaptive_max_cohort(
                    self._device, pool_mb=_pool, seen_sizes=self._seen_sizes,
                    adaptive_cfg=self._adaptive_cfg, audit=self._audit)
                if _new > 0:
                    self._max_cohort = _new
            return {
                "device": self._device,
                "capacity_before": _before_cap,
                "capacity_after": self._capacity,
                "cohort_before": _before_cohort,
                "cohort_after": self._max_cohort,
                "resident": len(self._residents),
                "changed": (_before_cap != self._capacity
                            or _before_cohort != self._max_cohort),
            }

    # ---- 实时门控 ----

    def _try_acquire(self, name: str, size_mb: int, priority: int) -> bool:
        """锁内调用：尝试驻留或排队。返回是否驻留成功（未驻留则已入队）。"""
        size_mb = max(1, int(size_mb))
        # [P502-自适应] 真实申请额度统计（参数传递反馈：组件规模 → 组队上限）
        self._seen_sizes.append(size_mb)
        if len(self._seen_sizes) > 4096:
            del self._seen_sizes[:2048]
        if name in self._residents:
            return True  # 已驻留，幂等
        if self._can_host(size_mb):
            self._residents[name] = size_mb
            self._used += size_mb
            logger.info(
                "[GPU-Cohort] 驻留 %s (%dMB), 组件池 %d/%dMB, 组 %d/%d",
                name, size_mb, self._used, self._component_available,
                len(self._residents), self._max_cohort,
            )
            return True
        self._enqueue(name, size_mb, priority)
        logger.info(
            "[GPU-Cohort] %s (%dMB) 超限排队, 组件池 %d/%dMB 组%d/%d, 队列%d",
            name, size_mb, self._used, self._component_available,
            len(self._residents), self._max_cohort, len(self._queue),
        )
        return False

    def acquire(self, name: str, size_mb: int, priority: int = 0) -> bool:
        """申请驻留 GPU（非阻塞）。

        - 预算池够 + 组队未满 → 驻留，返回 True。
        - 超限 → 排队（优先级插入），返回 False。
        - 已在驻留 → 幂等返回 True。
        """
        with self._cv:
            return self._try_acquire(name, size_mb, priority)

    def acquire_and_wait(self, name: str, size_mb: int, priority: int = 0,
                         timeout: Optional[float] = None) -> bool:
        """阻塞等待获得驻留配额——GPU 组件搬显存前真正的排队门控。

        超限时入队等待，释放唤醒后再返回 True（调用方可安全 .to(device)）；
        排队超时仍无配额 → 返回 False（调用方降级 CPU，不阻塞装配）。
        """
        with self._cv:
            if self._try_acquire(name, size_mb, priority):
                return True
            deadline = time.time() + timeout if timeout is not None else None
            while name not in self._residents:
                if deadline is not None:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        logger.info(
                            "[GPU-Cohort] %s 排队超时未获配额(降级CPU)", name)
                        return False
                    self._cv.wait(timeout=min(0.5, remaining))
                else:
                    self._cv.wait(timeout=0.5)
            return True

    def release(self, name: str) -> None:
        """释放驻留，唤醒队列中等待的组件（广播 notify）。"""
        with self._cv:
            if name in self._residents:
                self._used -= self._residents.pop(name)
                logger.info(
                    "[GPU-Cohort] 释放 %s, 组件池 %d/%dMB",
                    name, self._used, self._component_available,
                )
            self._dispatch()
            self._cv.notify_all()

    # ---- 内部 ----

    def _can_host(self, size_mb: int) -> bool:
        """预算 + 组队双约束：组件申请 + 调度器自身预留 ≤ 总限额（组件池内），且组队未满。"""
        return (
            self._used + size_mb <= self._component_available
            and len(self._residents) < self._max_cohort
        )

    def _enqueue(self, name: str, size_mb: int, priority: int) -> None:
        """按优先级降序插入（高优先级在前，同优先级 FIFO）。"""
        req = _Request(name, size_mb, priority)
        idx = len(self._queue)
        for i, r in enumerate(self._queue):
            if r.priority < req.priority:
                idx = i
                break
        self._queue.insert(idx, req)

    def _dispatch(self) -> None:
        """从队列调度可驻留的请求（预算 + 组队双约束）。"""
        if not self._queue:
            return
        remaining: Deque[_Request] = deque()
        while self._queue:
            req = self._queue.popleft()
            if self._can_host(req.size_mb):
                self._residents[req.name] = req.size_mb
                self._used += req.size_mb
                logger.info(
                    "[GPU-Cohort] 队列唤醒 %s (%dMB), 使用 %d/%dMB 组%d/%d",
                    req.name, req.size_mb, self._used, self._available,
                    len(self._residents), self._max_cohort,
                )
            else:
                remaining.append(req)
        self._queue = remaining

    # ---- 观测 ----

    def waiting(self) -> int:
        return len(self._queue)

    def residents(self) -> Dict[str, int]:
        return dict(self._residents)

    def used_mb(self) -> int:
        return self._used

    def available_mb(self) -> int:
        """组件可用池 = 总可用 - 调度器自身预留（组件申请可用的额度）。"""
        return self._component_available

    def self_reserve_mb(self) -> int:
        """调度器自身常驻预留（自身开销 + 管理缓冲）。"""
        return self._self_reserve

    def seen_sizes(self) -> list:
        """[P502-自适应] 已见申请额度统计（组件真实规模样本）。"""
        return list(self._seen_sizes)

    def _seen_stats(self) -> Dict[str, float]:
        """已见额度统计：均值/峰值/样本数（供自适应与观测）。"""
        if not self._seen_sizes:
            return {"count": 0, "avg_mb": 0.0, "max_mb": 0.0}
        return {"count": len(self._seen_sizes),
                "avg_mb": round(sum(self._seen_sizes) / len(self._seen_sizes), 2),
                "max_mb": max(self._seen_sizes)}

    def get_report(self) -> Dict[str, Any]:
        return {
            "capacity_mb": self._capacity,
            "total_available_mb": self._available,
            "available_mb": self._component_available,
            "self_reserve_mb": self._self_reserve,
            "used_mb": self._used,
            "total_usage_mb": self._used + self._self_reserve,  # 组件+自身总和
            "max_cohort_size": self._max_cohort,
            "cohort_source": ("explicit" if self._explicit_cohort else
                              ("adaptive" if self._adaptive_cohort else "default")),
            "headroom": self._headroom,
            "resident_components": len(self._residents),
            "waiting_components": len(self._queue),
            "residents": dict(self._residents),
            "queue": [r.name for r in self._queue],
            "within_budget": self._used + self._self_reserve <= self._available,
            "cohort_ok": len(self._residents) <= self._max_cohort,
            "seen_stats": self._seen_stats(),
        }


def build_gpu_cohort_scheduler(cfg: Optional[Dict[str, Any]] = None) -> Optional[GpuCohortScheduler]:
    """从配置构建调度器（brain_assembler.vram_quota.gpu_cohort 段）。

    - cfg 为 None 时：从配置路由 load_yaml_config("brain_assembler") 读取
      brain_assembler.vram_quota.gpu_cohort 段；读不到则用默认启用参数
      （12000MB / 组队上限3 / headroom 0.85），保证仓库管理员能开门。
    - cfg.get("enabled", True)：实时启用开关，false 时返回 None。
    """
    if cfg is None:
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _cfg = load_yaml_config("brain_assembler")
            cfg = _cfg.get("brain_assembler", {}).get(
                "vram_quota", {}).get("gpu_cohort", {})
        except Exception as e:  # noqa: BLE001 — 配置路由不可用时默认启用
            logger.debug("build_gpu_cohort_scheduler 执行失败: %s", e)
            cfg = {}
    if not cfg.get("enabled", True):
        logger.info("[GPU-Cohort] 未启用（enabled=false），返回 None")
        return None
    return GpuCohortScheduler(
        vram_capacity_mb=cfg.get("vram_capacity_mb"),
        max_cohort_size=cfg.get("max_cohort_size"),
        headroom=cfg.get("headroom"),
        self_reserve_mb=cfg.get("self_reserve_mb"),
    )


# ── [P502 泛化] 算力组件统一调度器：GPU/CPU/NPU 多设备池 ──
# 用户要求调度器属"算力引擎部分"，管理所有算力组件（GPU 显存、CPU 并发/内存、
# NPU 算子/内存）。统一"申请→排队→组队→限额"框架，每设备独立池（GpuCohortScheduler）。


class ComputeScheduler:
    """算力组件统一调度器：按设备分池管理 GPU/CPU/NPU 算力组件。

    - gpu/cpu/npu 各自独立池（容量/headroom/self_reserve/max_cohort）。
    - 任何算力组件申请资源前经对应设备池 acquire/release 排队，
      防并发资源挤爆（OOM / 卡死 / 线程风暴）。
    - 设备池未启用（enabled=false）→ 不建池，该设备申请不门控（保持原行为）。
    """

    def __init__(self, devices=None, capacity_mb=None, max_cohort_size=None,
                 headroom=None, self_reserve_mb=None, task_aware=False,
                 adaptive_cfg=None):
        self._pools: Dict[str, GpuCohortScheduler] = {}
        # [P515-A3] 任务-活动联动：task_aware=true 且 ATS 任务存在时，
        # 新申请（默认低优先=活动）排队降一档，让位给高优先（任务）申请；
        # 默认 false 零回归（P502 原行为）。
        self._task_aware = bool(task_aware)
        self._adaptive_cfg = adaptive_cfg
        # [P502-全量审计] 一次性审计：OS + 外在进程占用（性能计数器）。
        # audit_enabled=false 或自适应未启用 → 不审计（池容量=配置，零回归）。
        _cfg = _load_adaptive_cfg(adaptive_cfg)
        self._audit = None
        if _cfg.get("enabled", True) and _cfg.get("audit_enabled", True):
            self._audit = _resource_audit(adaptive_cfg)
            if self._audit is not None and self._audit.get("audited"):
                logger.info(
                    "[Compute-Cohort] 全量资源审计: GPU其他进程=%.0fMB "
                    "GPU总量=%.0fMB 可用内存=%.0fMB CPU占用=%.1f%%",
                    self._audit.get("gpu_other_mb", 0),
                    self._audit.get("gpu_total_mb", 0),
                    self._audit.get("mem_available_mb", 0),
                    self._audit.get("cpu_util_pct", 0))
            else:
                logger.info("[Compute-Cohort] 全量资源审计未采到数据（保守不扣减）")
        devs = devices if isinstance(devices, dict) else {}
        base = {"capacity_mb": capacity_mb, "max_cohort_size": max_cohort_size,
                "headroom": headroom, "self_reserve_mb": self_reserve_mb}
        # 每设备配置容量（刷新时以配置原值重算，避免逐轮叠加收缩）
        self._cfg_cap: Dict[str, int] = {}
        # 显式配置的设备池
        for dev, dcfg in devs.items():
            if dcfg is None or dcfg.get("enabled", True):
                merged = {k: v for k, v in base.items() if v is not None}
                if isinstance(dcfg, dict):
                    merged.update({k: v for k, v in dcfg.items() if k != "enabled"})
                # [全量审计] 池容量 = min(配置, 真实可用 − 外在占用 − OS 预留)
                _cap_cfg = int(merged.get("capacity_mb") or 12000)
                self._cfg_cap[dev] = _cap_cfg
                _cap_eff = _audit_effective_capacity(dev, _cap_cfg, self._audit or {},
                                                     _cfg)
                # [P502-自适应] 显式 max_cohort_size → 优先；缺省 → 算法自适应
                self._pools[dev] = GpuCohortScheduler(
                    vram_capacity_mb=_cap_eff,
                    max_cohort_size=merged.get("max_cohort_size"),
                    headroom=merged.get("headroom"),
                    self_reserve_mb=merged.get("self_reserve_mb"),
                    device=dev,
                    adaptive_cfg=self._adaptive_cfg,
                    audit=self._audit)
        # [P502-自适应] 兜底：gpu/cpu/npu 未配置也建池——组队上限不再硬编码
        # (12000,3)/(30000,32)/(12000,4)，改为硬件画像+全量审计算法自适应
        # （防极端并发，不限制正常；显存分档/可用核数×系数驱动）。
        for dev, cap in {"gpu": 12000, "cpu": 30000, "npu": 12000}.items():
            if dev not in self._pools:
                self._cfg_cap[dev] = cap
                _cap_eff = _audit_effective_capacity(dev, cap, self._audit or {}, _cfg)
                self._pools[dev] = GpuCohortScheduler(
                    vram_capacity_mb=_cap_eff, max_cohort_size=None,
                    headroom=0.85, self_reserve_mb=64,
                    device=dev, adaptive_cfg=self._adaptive_cfg,
                    audit=self._audit)
        # [周期刷新] 后台 daemon 线程：定时重采全量审计 → 重算各池容量/上限。
        # 刷新间隔配置化（audit_refresh_interval_s，0=仅启动一次）；
        # daemon 线程随进程退出，不阻塞停机。捕获异常保留上次值。
        _refresh_s = int(_cfg.get("audit_refresh_interval_s", 60) or 0)
        if (_cfg.get("enabled", True) and _cfg.get("audit_enabled", True)
                and _refresh_s > 0):
            self._refresh_interval_s = max(10, _refresh_s)
            threading.Thread(
                target=self._audit_refresh_loop, daemon=True,
                name="compute-audit-refresh",
            ).start()
            logger.info(
                "[Compute-Cohort] 全量审计周期刷新: 每%d秒重采OS+外在进程占用",
                self._refresh_interval_s)
        else:
            self._refresh_interval_s = 0

    def _audit_refresh_loop(self) -> None:
        """后台审计刷新循环（daemon）：周期重采 → 重算池容量/组队上限。"""
        while True:
            time.sleep(self._refresh_interval_s)
            try:
                self.refresh_audit()
            except Exception as e:  # noqa: BLE001 — 单次刷新失败保留上次值继续
                logger.warning("_audit_refresh_loop 执行失败: %s", e)
                logger.warning("[Compute-Cohort] 审计刷新失败，保留上次值继续")

    def refresh_audit(self, audit: Optional[Dict[str, Any]] = None
                      ) -> Dict[str, Any]:
        """[周期刷新] 重采全量审计并重算各池容量/组队上限。

        audit 可注入（验证脚本用）；None → 真实采集。收缩不驱逐已驻留。
        """
        cfg = _load_adaptive_cfg(self._adaptive_cfg)
        if not (cfg.get("enabled", True) and cfg.get("audit_enabled", True)):
            return {"skipped": True}
        if audit is None:
            audit = _resource_audit(self._adaptive_cfg)
        # 注入路径防御：sanity 归一（真实采集已 clamp，注入值不可信）
        audit = dict(audit or {})
        audit["gpu_other_mb"] = max(0.0, float(audit.get("gpu_other_mb", 0) or 0))
        audit["gpu_total_mb"] = max(0.0, float(audit.get("gpu_total_mb", 0) or 0))
        audit["mem_available_mb"] = max(0.0, float(audit.get("mem_available_mb", 0) or 0))
        audit["cpu_util_pct"] = max(0.0, min(100.0, float(audit.get("cpu_util_pct", 0) or 0)))
        self._audit = audit
        changed = False
        out: Dict[str, Any] = {"audit": audit, "pools": {}}
        for dev, pool in self._pools.items():
            cap_cfg = self._cfg_cap.get(dev, 12000)
            cap_eff = _audit_effective_capacity(dev, cap_cfg, audit, cfg)
            r = pool.refresh(capacity_mb=cap_eff, audit=audit)
            out["pools"][dev] = r
            changed = changed or bool(r.get("changed"))
        if changed:
            logger.info(
                "[Compute-Cohort] 审计刷新: GPU其他=%.0fMB 可用内存=%.0fMB "
                "CPU占用=%.1f%% → 池/上限已重算 (不驱逐已驻留)",
                audit.get("gpu_other_mb", 0), audit.get("mem_available_mb", 0),
                audit.get("cpu_util_pct", 0))
        return out

    def _ats_task_active(self) -> bool:
        """[P515-A3] 任务-活动联动查询：ATS 任务存在 → True（L8 失败 → False 零回归）。"""
        try:
            from common.L4_0_engines.infra.activity_task_scheduler import (
                get_activity_task_scheduler,
            )
            return bool(get_activity_task_scheduler().task_active())
        except Exception as e:  # noqa: BLE001 — L8：ATS 不可用 → 不联动（原行为）
            logger.warning("_ats_task_active 执行失败: %s", e)
            return False

    def _task_aware_priority(self, priority: int) -> int:
        """任务存在时低优先（默认 0 = 活动）申请降一档排队让位；高优先（任务）不动。"""
        if self._task_aware and self._ats_task_active() and priority < 1:
            return priority - 1
        return priority

    def acquire(self, name, size_mb, device="gpu", priority=0):
        pool = self._pools.get(device)
        if pool is None:
            return True
        return pool.acquire(name, size_mb, self._task_aware_priority(priority))

    def acquire_and_wait(self, name, size_mb, device="gpu", priority=0, timeout=None):
        pool = self._pools.get(device)
        if pool is None:
            return True
        return pool.acquire_and_wait(
            name, size_mb, self._task_aware_priority(priority), timeout)

    def release(self, name, device="gpu"):
        pool = self._pools.get(device)
        if pool:
            pool.release(name)

    def pools(self) -> Dict[str, GpuCohortScheduler]:
        return dict(self._pools)

    def get_report(self, device=None):
        if device and device in self._pools:
            return {"device": device, **self._pools[device].get_report()}
        return {d: p.get_report() for d, p in self._pools.items()}


_COMPUTE_INSTANCE: Optional[ComputeScheduler] = None
_COMPUTE_LOCK = threading.Lock()


def get_compute_scheduler(
    cfg: Optional[Dict[str, Any]] = None,
) -> Optional[ComputeScheduler]:
    """获取全局算力组件调度器单例（多设备池，仓库管理员）。

    - cfg=None → 读 compute_scheduler 配置（routes 注册）；失败用默认多设备池。
    - 复用同一实例，装配链各处（GPU/CPU/NPU 组件）经对应设备池排队。
    - 线程安全：并发首调用双重检查锁，防多实例竞态（多线程首次 move_compute
      会同时看到 None 各自构建，导致部分驻留分到不同实例而丢失）。
    """
    global _COMPUTE_INSTANCE
    if _COMPUTE_INSTANCE is None:
        with _COMPUTE_LOCK:
            if _COMPUTE_INSTANCE is None:
                if cfg is None:
                    try:
                        from common.L3_0_base.config.config_router import load_yaml_config
                        _c = load_yaml_config("compute_scheduler")
                        cfg = _c.get("compute_scheduler", {}) if isinstance(_c, dict) else {}
                    except Exception as e:  # noqa: BLE001 — 配置不可用走默认多设备池
                        logger.warning("get_compute_scheduler 执行失败: %s", e)
                        cfg = {}
                devs = cfg.get("devices", {}) if isinstance(cfg, dict) else {}
                _COMPUTE_INSTANCE = ComputeScheduler(
                    devices=devs,
                    task_aware=bool(cfg.get("task_aware", False))
                    if isinstance(cfg, dict) else False,
                    adaptive_cfg=cfg.get("adaptive")
                    if isinstance(cfg, dict) else None,
                )
                logger.info("[Compute-Cohort] 算力调度器就绪: 设备池=%s",
                            list(_COMPUTE_INSTANCE.pools().keys()))
    return _COMPUTE_INSTANCE


def reset_compute_scheduler() -> None:
    """重置全局算力调度器单例（测试/热重载用）。"""
    global _COMPUTE_INSTANCE
    _COMPUTE_INSTANCE = None


def get_gpu_cohort_scheduler(
    cfg: Optional[Dict[str, Any]] = None,
) -> Optional[GpuCohortScheduler]:
    """GPU 显存池（算力调度器的 gpu 设备池，单一实例向后兼容）。"""
    cs = get_compute_scheduler(cfg)
    return cs.pools().get("gpu") if cs else None


def reset_gpu_cohort_scheduler() -> None:
    """重置算力调度器单例（兼容旧名）。"""
    reset_compute_scheduler()

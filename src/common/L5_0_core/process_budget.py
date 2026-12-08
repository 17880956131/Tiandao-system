# -*- coding: utf-8 -*-
"""
进程级内存预算判据（P1006，2026-11-07）

用途：
  替换 P895-c 全脑装配护栏原"整机 used%"口径（GlobalMemoryStatusEx.dwMemoryLoad，
  含 Windows 非分页池/驱动/共享显存约 6GB 与其它应用占用），改为进程级训练预算口径，
  解决"P1001 刚判 standard 放行、34 秒后 P895-c 以整机 used 62% 拒绝"的口径错位
  （已 5 次误拒：17:32:36 / 17:34:58 / 20:05:48 / 20:08:00 / 22:43:13）。

判据（两条独立语义，不混算）：
  (a) 防 OOM：整机可用物理内存 sys_avail_gb < hard_floor_gb → 拒
      （语义与旧 avail<3GB 一致，阈值改为配置 hard_floor_gb，默认 2.0GB）
  (b) 规则W：预计训练进程 WS projected_gb = proc_ws_gb + delta_gb
      > train_limit_gb (= total_gb × train_limit_ratio) → 拒
      （规则W 原文：训练 WS ≤ 整机物理×65%；其它进程占用与 Windows 基线
       绝不并入训练预算）

接入点：
  src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap_core.py
    - 装配前（BrainSoul.awaken 前）：evaluate(phase="pre", delta_pct=...)
    - 装配后（awaken 返回后）：evaluate(phase="post")
  配置：configs/common/infra/assembly_budget.yaml 顶层段 process_budget:

回退方式：
  process_budget.enabled=false 时，本模块完全回退旧整机 used% 口径
  （pre: avail<3.0GB or used_pct+delta>0.65；post: used_pct>0.65），
  零回归。探针 S4 证明此路径与旧口径逐字段一致。

失败安全（L8 降级）：
  任何探测/配置读取异常 → allow=True（不阻断装配，与旧"探测失败不阻断"一致），
  reason 标记 fallback。进程 WS 探测失败时退到旧整机口径（不误放行也不误拒）。
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional, Tuple

_logger = logging.getLogger(__name__)

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None

try:
    from common.L3_0_base.os_abstraction import win32_ctypes as _w32
except Exception:  # pragma: no cover
    _w32 = None


# ── 配置读取 ─────────────────────────────────────────────
def _load_cfg() -> Dict[str, Any]:
    """从 assembly_budget.yaml 顶层 process_budget 段读配置；失败返回 {}。"""
    try:
        import yaml
        from common.L3_0_base.config.config_router import get_config_path as _gp
        _p = _gp("assembly_budget", required=False)
        if not _p:
            return {}
        with open(_p, "r", encoding="utf-8") as f:
            _cfg = yaml.safe_load(f) or {}
        return _cfg.get("process_budget", {}) or {}
    except Exception as e:  # noqa: BLE001
        _logger.debug("[P1006] process_budget 配置加载失败: %s", e)
        return {}


# ── 探测 ─────────────────────────────────────────────────
def _probe_system() -> Dict[str, float]:
    """整机内存探测 → {total_gb, avail_gb, used_pct}；失败返回空 dict。"""
    out: Dict[str, float] = {}
    try:
        if _w32 is not None and os.name == "nt":
            _st = _w32.mem_status()
            if _st:
                out["total_gb"] = round(_st[0] / (1024 ** 3), 3)
                out["avail_gb"] = round(_st[1] / (1024 ** 3), 3)
                out["used_pct"] = round(_st[2] / 100.0, 4)
                return out
        if psutil is not None:
            _vm = psutil.virtual_memory()
            out["total_gb"] = round(_vm.total / (1024 ** 3), 3)
            out["avail_gb"] = round(_vm.available / (1024 ** 3), 3)
            out["used_pct"] = round(_vm.percent / 100.0, 4)
    except Exception as e:  # noqa: BLE001
        _logger.debug("[P1006] 整机内存探测失败: %s", e)
    return out


def _probe_proc_ws() -> Optional[float]:
    """本进程工作集（GB）；psutil 优先，ctypes GetProcessMemoryInfo 降级。"""
    try:
        if psutil is not None:
            return round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3), 3)
    except Exception as e:  # noqa: BLE001
        _logger.debug("[P1006] psutil WS 探测失败: %s", e)
    try:
        if _w32 is not None and os.name == "nt":
            _m = _w32.self_mem()
            if _m:
                return round(_m[0] / (1024 ** 3), 3)
    except Exception as e:  # noqa: BLE001
        _logger.debug("[P1006] ctypes WS 探测失败: %s", e)
    return None


# ── 决策核心（可被探针注入固定读数直接调用，不 monkey patch）──
def _decide(sys_info: Dict[str, float],
            proc_ws: Optional[float],
            cfg: Dict[str, Any],
            phase: str,
            delta_pct: float,
            already_awake: bool) -> Dict[str, Any]:
    """纯决策函数：给定探测读数与配置，返回判定结果。

    sys_info: {total_gb, avail_gb, used_pct}；空 dict = 整机探测失败。
    proc_ws: 本进程 WS(GB)；None = 进程探测失败。
    """
    enabled = bool(cfg.get("enabled", True))

    # 整机探测失败 → 不阻断（与旧 L8 降级一致）
    if not sys_info:
        return {
            "allow": True, "reason": "p895c_probe_failed (sys)",
            "proc_ws_gb": proc_ws, "sys_avail_gb": None,
            "total_gb": None, "train_limit_gb": None,
            "projected_gb": None, "used_pct": None,
            "fallback_legacy": False, "enabled": enabled,
        }

    total_gb = sys_info["total_gb"]
    avail_gb = sys_info["avail_gb"]
    used_pct = sys_info["used_pct"]

    # ── 回退旧口径（enabled=false 或进程 WS 探测不足）──
    if not enabled or proc_ws is None:
        return _decide_legacy(phase, delta_pct, already_awake,
                              total_gb, avail_gb, used_pct, proc_ws,
                              legacy_block=not enabled)

    # ── 新口径：进程级预算 ──
    ratio = float(cfg.get("train_limit_ratio", 0.65))
    hard_floor = float(cfg.get("hard_floor_gb", 2.0))
    train_limit_gb = round(total_gb * ratio, 3)

    # delta_gb：装配预估增量（按 total 换算）；已觉醒 → 0
    if already_awake:
        delta_pct = 0.0
    delta_gb = round(delta_pct * total_gb, 3)
    projected_gb = round(proc_ws + delta_gb, 3)

    # (a) 防 OOM：整机可用 < hard_floor
    if avail_gb < hard_floor:
        reason = (f"p895c_low_memory_pre "
                  f"(avail {avail_gb:.2f}GB < floor {hard_floor:.2f}GB)")
        return _pack(False, reason, proc_ws, avail_gb, total_gb,
                     train_limit_gb, projected_gb, used_pct, enabled)

    # (b) 规则W：预计进程 WS > 训练预算
    if projected_gb > train_limit_gb:
        reason = (f"p895c_over_redline "
                  f"(proj WS {projected_gb:.2f}GB > limit {train_limit_gb:.2f}GB "
                  f"[proc {proc_ws:.2f}+d {delta_gb:.2f}])")
        return _pack(False, reason, proc_ws, avail_gb, total_gb,
                     train_limit_gb, projected_gb, used_pct, enabled)

    reason = (f"p895c_ok (proj WS {projected_gb:.2f}GB <= limit "
              f"{train_limit_gb:.2f}GB; avail {avail_gb:.2f}GB)")
    return _pack(True, reason, proc_ws, avail_gb, total_gb,
                 train_limit_gb, projected_gb, used_pct, enabled)


def _decide_legacy(phase: str,
                   delta_pct: float,
                   already_awake: bool,
                   total_gb: float,
                   avail_gb: float,
                   used_pct: float,
                   proc_ws: Optional[float],
                   legacy_block: bool = True) -> Dict[str, Any]:
    """旧整机 used% 口径（enabled=false 零回归路径 / 进程 WS 探测失败降级）。

    复刻 bootstrap_core.py 旧逻辑：
      pre:  avail < 3.0GB OR used_pct + delta_pct > 0.65 → 拒
      post: used_pct > 0.65 → 拒
    """
    if already_awake:
        delta_pct = 0.0

    if phase == "post":
        if used_pct > 0.65:
            reason = f"p895c_over_redline ({used_pct*100:.1f}%)"
            allow = False
        else:
            reason = f"p895c_ok_legacy (used {used_pct*100:.1f}% <= 65%)"
            allow = True
    else:
        if avail_gb < 3.0:
            reason = f"p895c_low_memory_pre ({avail_gb:.1f}GB < 3GB)"
            allow = False
        elif used_pct is not None and (used_pct + delta_pct) > 0.65:
            reason = (f"p895c_over_redline_pre (used {used_pct*100:.1f}% "
                      f"+ delta {delta_pct*100:.0f}% > 65%)")
            allow = False
        else:
            reason = (f"p895c_ok_legacy (used {used_pct*100:.1f}% "
                      f"+ delta {delta_pct*100:.0f}% <= 65%)")
            allow = True

    return {
        "allow": allow, "reason": reason,
        "proc_ws_gb": proc_ws, "sys_avail_gb": avail_gb,
        "total_gb": total_gb, "train_limit_gb": None,
        "projected_gb": None, "used_pct": used_pct,
        "fallback_legacy": legacy_block, "enabled": not legacy_block,
    }


def _pack(allow: bool,
          reason: str,
          proc_ws: Optional[float],
          avail_gb: float,
          total_gb: float,
          train_limit_gb: float,
          projected_gb: float,
          used_pct: float,
          enabled: bool) -> Dict[str, Any]:
    return {
        "allow": allow, "reason": reason,
        "proc_ws_gb": proc_ws, "sys_avail_gb": avail_gb,
        "total_gb": total_gb, "train_limit_gb": train_limit_gb,
        "projected_gb": projected_gb, "used_pct": used_pct,
        "fallback_legacy": False, "enabled": enabled,
    }


# ── 对外主入口 ───────────────────────────────────────────
def evaluate(phase: str = "pre",
             delta_pct: float = 0.0,
             already_awake: bool = False) -> Dict[str, Any]:
    """评估进程级内存预算。

    Args:
        phase: "pre"=装配前（BrainSoul.awaken 前）；"post"=装配后（awaken 后）。
        delta_pct: 装配预估增量占整机比例（由 bootstrap_core 按
                   awaken_in_phases/already_awake 算好传入；0.16/0.10/0.0）。
        already_awake: BrainSoul 单例已觉醒（bootstrap_core 判定）。

    Returns:
        {allow, reason, proc_ws_gb, sys_avail_gb, total_gb,
         train_limit_gb, projected_gb, used_pct, fallback_legacy, enabled}
        allow=True → 放行；False → 拒（装配跳过/阻塞）。
    """
    cfg = _load_cfg()
    sys_info = _probe_system()
    proc_ws = _probe_proc_ws()
    return _decide(sys_info, proc_ws, cfg, phase, delta_pct, already_awake)

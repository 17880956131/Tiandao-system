# -*- coding: utf-8 -*-
"""
全脑内存治理（配置驱动）— P498 阶段3

问题：全脑装配 ≈25GB / 总 RAM 31.4GB（无 swap），峰值叠加顶满 → OS 杀进程无声退出（20:03 实例）。
方案：配置驱动内存治理（configs/common/infra/memory_governance.yaml）——
      启动预检（预算检查）+ 运行时监控（超 warn 告警、超 hard 降级链）+ 峰值错峰建议，
      避免 OS 杀进程无声退出。

机制：
  memory_budget.total_ram_ratio  全系统 RAM 占用上限比例 → budget = total_ram × ratio
  memory_budget.hard_limit_gb    硬上限（超限触发降级链）
  memory_budget.warn_ratio       预警阈值（超限告警不降级）
  degradation.order              超限降级链顺序（warn→offload→skip_unused→reduce_batch）

接入：
  from common.L5_0_core.memory_governance import preflight_check, monitor
  装配启动前：preflight_check()（超限降级/告警）
  训练循环：monitor()（超 warn 告警、超 hard 返回降级动作）

不建独立模块：此为 L5_0_core 核心工具（path_canon/loading_pool 同级），非业务模块/训练器。
[2026-10-04 创建] P498 内存治理阶段3
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

_logger = logging.getLogger(__name__)

try:
    import psutil
except Exception:  # pragma: no cover — L8 降级
    psutil = None

try:
    from common.L3_0_base.os_abstraction import win32_ctypes as _w32
except Exception:  # pragma: no cover — L8 降级
    _w32 = None


def _resolve_config_path() -> str:
    # [P327] 优先走配置路由；路由不可用时降级默认路径（L8 自护，不崩）。
    try:
        from common.L3_0_base.config.config_router import get_config_path as _get_cfg
        _routed = _get_cfg("memory_governance", required=False)
        if _routed:
            return _routed
    except Exception as e:
        _logger.debug("_resolve_config_path 操作失败: %s", e)
    _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    return os.path.join(_root, "configs", "common", "infra", "memory_governance.yaml")


def load_config() -> Dict[str, Any]:
    """从配置路由加载 memory_governance（失败用默认，L8 自护）。"""
    cfg: Dict[str, Any] = {}
    try:
        import yaml
        with open(_resolve_config_path(), "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception as e:  # noqa: BLE001
        _logger.warning("[MemoryGovernance] 配置加载失败 %s，使用默认值", e)
    return cfg


# ── 系统内存查询 ─────────────────────────────────────────
def get_total_ram_gb() -> float:
    """总物理内存（GB）。[P515 修复] Windows ctypes 直读（psutil 在
    Job Object 下可触发静默退出，P490 实证）；psutil 仅非 Windows 降级。"""
    if _w32 is not None and os.name == "nt":
        _st = _w32.mem_status()
        if _st:
            return round(_st[0] / (1024 ** 3), 2)
        return 31.4
    if psutil is not None:
        try:
            return round(psutil.virtual_memory().total / (1024 ** 3), 2)
        except Exception as e:
            _logger.debug("get_total_ram_gb 操作失败: %s", e)
    try:
        return round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / (1024 ** 3), 2)
    except Exception:  # noqa: BLE001
        return 31.4


def get_process_rss_gb() -> float:
    """当前进程常驻内存（GB）。[P515 修复] Windows ctypes 直读。"""
    if _w32 is not None and os.name == "nt":
        _m = _w32.self_mem()
        if _m:
            return round(_m[0] / (1024 ** 3), 2)
        return 0.0
    if psutil is not None:
        try:
            return round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3), 2)
        except Exception as e:
            _logger.debug("get_process_rss_gb 操作失败: %s", e)
    return 0.0


def get_available_ram_gb() -> float:
    """系统可用内存（GB）。[P515 修复] Windows ctypes 直读。"""
    if _w32 is not None and os.name == "nt":
        _st = _w32.mem_status()
        if _st:
            return round(_st[1] / (1024 ** 3), 2)
        return 0.0
    if psutil is not None:
        try:
            return round(psutil.virtual_memory().available / (1024 ** 3), 2)
        except Exception as e:
            _logger.debug("get_available_ram_gb 操作失败: %s", e)
    return 0.0


def get_force_include_layers() -> list:
    """[P1004] 按需强制放开的 L2 原生层名单（配置 assembly_budget.force_include_layers。

    为什么需要它：整档放开 full 会把 8 个 L2 原生层一起装（含 npu_accel/ocr_channel 等），
    在 31.4GB 机型上代价过大；而 2026-11-06 22:14 首判 standard（可用 13.81GB < 阈值 14.14GB）
    会把 camera_video_stream / unified_sensor_pool / perception_hud 一并跳过 →
    摄像头"有对象无原生层"（无真实帧）+ STT/HUD 半装配。
    折中：只放开被诊断证明必需的单层，其余维持档位裁剪。
    配置缺失或解析失败 → 返回空列表（零回归，行为与改动前一致）。
    """
    try:
        ab = _load_assembly_budget()
        _v = ab.get("force_include_layers", []) or []
        return [str(x) for x in _v]
    except Exception:  # noqa: BLE001
        return []


def get_minimal_extra() -> list:
    """[P1-4] minimal 档白名单额外保留名单（配置 whitelist_policy.minimal_extra）。

    core_encoders_only 收缩规则只保留名含 encoder/decoder 的组件；视觉编码器
    （vision_encoder）等必需链若名称不匹配会被误裁，故在此显式声明保留。
    配置缺失/解析失败 → 空列表（零回归，行为与改动前一致）。
    """
    try:
        ab = _load_assembly_budget()
        _wl = ab.get("whitelist_policy", {}) or {}
        _v = _wl.get("minimal_extra", []) or []
        return [str(x) for x in _v]
    except Exception:  # noqa: BLE001
        return []


# ── 预算与阈值 ───────────────────────────────────────────
def budget_info() -> Dict[str, float]:
    """计算内存预算与阈值（配置驱动）。"""
    cfg = load_config()
    mb = cfg.get("memory_budget", {})
    total = get_total_ram_gb()
    ratio = float(mb.get("total_ram_ratio", 0.75))
    budget = round(total * ratio, 2)
    hard = float(mb.get("hard_limit_gb", budget))
    warn = round(float(mb.get("warn_ratio", 0.70)) * hard, 2)
    return {"total_ram": total, "budget": budget, "hard_limit": hard, "warn_threshold": warn}


# ── 启动预检 ─────────────────────────────────────────────
def preflight_check() -> Dict[str, Any]:
    """装配启动前内存预检：超 warn 告警、超 hard 降级（避免装配后 OS 杀无声退出）。

    Returns: {status, usage_ratio, current_gb, budget, degradation, action}
      status: ok / warn / critical
    """
    info = budget_info()
    current = get_process_rss_gb() + 4.0  # 预估装配前已占 + 装配预留（保守）
    hard = info["hard_limit"]
    warn = info["warn_threshold"]
    ratio = current / hard if hard else 0.0
    order = load_config().get("degradation", {}).get("order", ["warn", "offload", "skip_unused", "reduce_batch"])

    if ratio >= 1.0:
        status = "critical"
        action = order[1:] if len(order) > 1 else []
        _logger.warning("[MemoryGovernance] 预检 CRITICAL: 预估 %sGB / 硬上限 %sGB（%.0f%%）→ 建议 %s",
                        current, hard, ratio * 100, action)
    elif current >= warn and warn > 0:
        status = "warn"
        action = ["warn"]
        _logger.warning("[MemoryGovernance] 预检 WARN: 预估 %sGB / 硬上限 %sGB（%.0f%%）", current, hard, ratio * 100)
    else:
        status = "ok"
        action = []
        _logger.info("[MemoryGovernance] 预检 OK: 预估 %sGB / 预算 %sGB", current, info["budget"])
    return {
        "status": status, "usage_ratio": round(ratio, 2), "current_gb": current,
        "budget_gb": info["budget"], "hard_limit_gb": hard, "degradation": action,
    }


# ── 运行时监控 ───────────────────────────────────────────
def monitor() -> Dict[str, Any]:
    """训练循环运行时监控：进程 RSS + 整机可用双判据（P1001 扩展）。

    Returns: {status, rss_gb, warn_threshold_gb, hard_limit_gb, degradation,
              available_gb, available_status, critical_below_gb, warn_below_gb}
    """
    info = budget_info()
    rss = get_process_rss_gb()
    hard = info["hard_limit"]
    warn = info["warn_threshold"]
    ratio = rss / hard if hard else 0.0
    order = load_config().get("degradation", {}).get(
        "order", ["warn", "offload", "skip_unused", "reduce_batch"])
    # [P1001] 整机可用内存判据：原实现只判进程 RSS（主进程 12.9GB < 硬限 24GB 判 ok，
    # 但整机仅剩 0.50GB/97.1%，护栏全程未触发）——双判据取更严重者。
    _avail = available_ram_status()
    _rank = {"ok": 0, "warn": 1, "critical": 2}
    if ratio >= 1.0:
        _proc_status = "critical"
    elif warn > 0 and rss >= warn:
        _proc_status = "warn"
    else:
        _proc_status = "ok"
    _avail_status = _avail.get("status", "ok")
    status = (_proc_status
              if _rank.get(_proc_status, 0) >= _rank.get(_avail_status, 0)
              else _avail_status)
    if status == "critical":
        action = order[1:]
        _logger.warning(
            "[MemoryGovernance] 运行时 CRITICAL: RSS %sGB/%sGB(%.0f%%) 整机可用 %sGB → 降级 %s",
            rss, hard, ratio * 100, _avail.get("available_gb"), action)
    elif status == "warn":
        action = ["warn"]
        _logger.warning(
            "[MemoryGovernance] 运行时 WARN: RSS %sGB/%sGB(%.0f%%) 整机可用 %sGB",
            rss, hard, ratio * 100, _avail.get("available_gb"))
    else:
        action = []
    return {
        "status": status, "rss_gb": rss, "warn_threshold_gb": warn, "hard_limit_gb": hard,
        "usage_ratio": round(ratio, 2), "degradation": action,
        "available_gb": _avail.get("available_gb"),
        "available_status": _avail_status,
        "critical_below_gb": _avail.get("critical_below_gb"),
        "warn_below_gb": _avail.get("warn_below_gb"),
    }


# ── 峰值错峰建议 ─────────────────────────────────────────
def peak_advice(phase: str = "training") -> Dict[str, Any]:
    """峰值错峰建议（训练 vs 推理/感知错峰，训练间隙 offload 优化器状态）。"""
    cfg = load_config()
    tr = cfg.get("training", {})
    return {
        "peak_mitigation": bool(tr.get("peak_mitigation", True)),
        "offload_unused": bool(tr.get("offload_unused", True)),
        "advice": "训练与推理/感知分时错峰，训练间隙 offload 优化器状态避免峰值叠加" if phase == "training"
                  else "推理/感知优先，训练组件 offload 释放",
    }


# ── 装配档位判定（P1001，2026-11-06）──────────────────────
def _load_assembly_budget() -> Dict[str, Any]:
    """加载 assembly_budget 配置（走路由；失败返回空 → 回退 P1001 前静态行为）。"""
    try:
        import yaml
        from common.L3_0_base.config.config_router import get_config_path as _gp
        _p = _gp("assembly_budget", required=False)
        if not _p:
            return {}
        with open(_p, "r", encoding="utf-8") as f:
            _cfg = yaml.safe_load(f) or {}
        return _cfg.get("assembly_budget", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8 自护
        _logger.debug("[P1001] assembly_budget 加载失败: %s", e)
        return {}


# [P1004] 档位锁存缓存：首次判定后锁定，装配期间不因可用内存下降而降档。
# 根因：装配过程本身"加载→可用内存下降"，用下降后的内存重判档位 = 边装边降，
#   5 分钟内 full→standard，L2 原生层被静默砍掉（camera_video_stream 等 8 项）。
# 配置开关：assembly_budget.tier_policy.sticky_first_decision（默认 true）。
_resolved_tier_cache: Optional[Dict[str, Any]] = None


def resolve_assembly_tier() -> Dict[str, Any]:
    """[P1001] 按整机可用内存选装配档位（消费方据此裁装配范围）。

    缺口背景（P1001 取证）：原装配链路只有静态分层（L0/L1/L2）与静态白名单，
    没有"按可用资源决定装配范围"的判定；preflight_check() 返回值被调用方丢弃。
    本函数填补该缺口：读 assembly_budget 档位表 + 整机可用内存 → 返回 scope。

    [P1004] 锁档 + 滞回：首次判定后锁定（sticky_first_decision），装配期间
    不因可用内存下降而降档；sticky=false 时走滞回（升档线 0.47 / 降档线 0.42），
    避免阈值边界抖动。

    Returns:
        {enabled, tier, scope, available_gb, preload_mode, allow_service,
         allow_optional, whitelist_policy, reason, rejected, locked}
    """
    global _resolved_tier_cache
    ab = _load_assembly_budget()
    avail = get_available_ram_gb()
    _policy = ab.get("tier_policy", {}) or {}
    _sticky = bool(_policy.get("sticky_first_decision", True))

    # [P1004] 安全阀：锁档不得越过硬地板。
    #   锁存分支在下方 hard_floor 检查之前就 return，若不加这一道，
    #   可用内存跌破 hard_floor 后仍会返回首次档位（可能含 allow_optional=True），
    #   等于把装配推到"内存耗尽"边缘，违反规则W（物理内存不可耗尽）。
    #   语义：锁档只锁"档位选择"，不锁"安全底线"。
    if _sticky and _resolved_tier_cache is not None:
        _floor_gb = float(ab.get("hard_floor_gb", 2.0))
        if bool(ab.get("reject_on_floor", False)) and avail < _floor_gb:
            _logger.warning(
                "[P1001] 锁档安全阀：可用 %.2fGB < 硬地板 %.2fGB → 放弃锁档并拒绝装配",
                avail, _floor_gb)
            return {
                "enabled": True, "tier": "floor", "scope": "none",
                "available_gb": avail, "preload_mode": "verify_only",
                "allow_service": False, "allow_optional": False,
                "whitelist_policy": "none", "rejected": True,
                "locked": False,
                "reason": "可用内存低于硬地板（锁档安全阀），拒绝装配",
            }

    # [P1004] 锁存命中：返回首次判定档位，仅刷新 available_gb 供日志观察
    if _sticky and _resolved_tier_cache is not None:
        _cached = dict(_resolved_tier_cache)
        _cached["available_gb"] = avail
        _cached["locked"] = True
        _logger.info(
            "[P1001] 装配档位判定: tier=%s scope=%s 可用=%.2fGB "
            "总=%.2fGB 阈值=%.2fGB (%s) [locked]",
            _cached["tier"], _cached["scope"], avail,
            _cached.get("total_gb", 0.0), _cached.get("threshold_gb", 0.0),
            _cached.get("reason", ""))
        return _cached

    if not ab.get("enabled", False):
        return {
            "enabled": False, "tier": "disabled", "scope": "all",
            "available_gb": avail, "preload_mode": "verify_only",
            "allow_service": True, "allow_optional": True,
            "whitelist_policy": "p895_full", "rejected": False,
            "locked": False,
            "reason": "assembly_budget 未启用（回退静态分层）",
        }
    _floor = float(ab.get("hard_floor_gb", 2.0))
    if bool(ab.get("reject_on_floor", False)) and avail < _floor:
        _logger.warning(
            "[P1001] 可用内存 %.2fGB < 硬地板 %.2fGB → 拒绝装配", avail, _floor)
        return {
            "enabled": True, "tier": "floor", "scope": "none",
            "available_gb": avail, "preload_mode": "verify_only",
            "allow_service": False, "allow_optional": False,
            "whitelist_policy": "none", "rejected": True,
            "locked": False,
            "reason": "可用内存低于硬地板，拒绝装配",
        }
    _wl_map = ab.get("whitelist_policy", {}) or {}
    _total = get_total_ram_gb()

    # [P1004] 滞回判定：sticky=false 时，在已有档位基础上用滞回线决定是否切换
    # 升档线 up_ratio / 降档线 down_ratio，中间区间保持当前档位
    _hyst = _policy.get("hysteresis", {}) or {}
    _up_r = float(_hyst.get("up_ratio", 0.47) or 0.47)
    _down_r = float(_hyst.get("down_ratio", 0.42) or 0.42)

    # [VISION-WIRE] 配置驱动分阶段装配开关：force_scope 非空时强制锁定到指定档位
    # （minimal/standard/full），不再按可用 RAM 区间自动选档；空 = 原自动行为（零回归）。
    # 回退：assembly_budget.force_scope 置空即恢复 P1001 前自动选档。
    _force = (ab.get("force_scope") or "").strip()
    if _force:
        for t in (ab.get("tiers", []) or []):
            if t.get("scope") == _force or t.get("name") == _force:
                _scope = t.get("scope", "standard")
                _logger.info("[P1001] force_scope 覆盖: 强制 tier=%s scope=%s",
                             t.get("name"), _scope)
                return {
                    "enabled": True, "tier": t.get("name", "unknown"),
                    "scope": _scope, "available_gb": avail, "total_gb": round(_total, 2),
                    "threshold_gb": 0.0,
                    "preload_mode": t.get("preload_mode", "verify_only"),
                    "allow_service": bool(t.get("allow_service", True)),
                    "allow_optional": bool(t.get("allow_optional", False)),
                    "whitelist_policy": _wl_map.get(_scope, "p895_full"),
                    "reason": "force_scope 配置强制档位", "rejected": False, "locked": True,
                }
        _logger.warning("[P1001] force_scope=%s 未匹配任何档位，回退自动选档", _force)

    def _pick_tier(avail_gb: float) -> Optional[Dict[str, Any]]:
        """按 tiers 表区间匹配返回档位 dict（不含 locked 标记）。"""
        for t in (ab.get("tiers", []) or []):
            _min_r = float(t.get("min_avail_ratio", 0.0) or 0.0)
            _max_r = float(t.get("max_avail_ratio", 0.0) or 0.0)
            lo = _total * _min_r if _min_r > 0 else float(
                t.get("min_available_gb", 0.0))
            hi = _total * _max_r if _max_r > 0 else float(
                t.get("max_available_gb", 999.0))
            if lo <= avail_gb < hi:
                _scope = t.get("scope", "standard")
                return {
                    "enabled": True, "tier": t.get("name", "unknown"),
                    "scope": _scope, "available_gb": avail_gb,
                    "total_gb": round(_total, 2),
                    "threshold_gb": round(lo, 2),
                    "preload_mode": t.get("preload_mode", "verify_only"),
                    "allow_service": bool(t.get("allow_service", True)),
                    "allow_optional": bool(t.get("allow_optional", False)),
                    "whitelist_policy": _wl_map.get(_scope, "p895_full"),
                    "reason": t.get("reason", ""), "rejected": False,
                }
        return None

    # 首次判定或 sticky=false：用滞回逻辑
    if _resolved_tier_cache is not None and not _sticky:
        # 已有档位，用滞回线判断是否切换
        _cur_tier = _resolved_tier_cache.get("tier", "standard")
        _ratio = avail / _total if _total > 0 else 0.0
        if _cur_tier == "full" and _ratio < _down_r:
            # 从 full 降到 standard
            _res = _pick_tier(_total * _down_r)  # 取 standard 档配置
            if _res is None:
                _res = _pick_tier(avail)
        elif _cur_tier == "standard" and _ratio > _up_r:
            # 从 standard 升到 full
            _res = _pick_tier(_total * _up_r)
            if _res is None:
                _res = _pick_tier(avail)
        else:
            # 滞回区间内，保持当前档位
            _res = dict(_resolved_tier_cache)
            _res["available_gb"] = avail
    else:
        # 首次判定：直接区间匹配
        _res = _pick_tier(avail)

    if _res is not None:
        _res["locked"] = _sticky  # sticky=true 时本次即锁定
        # 写入缓存（无论 sticky 与否，缓存都更新；sticky=true 时后续返回缓存）
        _resolved_tier_cache = {k: v for k, v in _res.items() if k != "locked"}
        _logger.info(
            "[P1001] 装配档位判定: tier=%s scope=%s 可用=%.2fGB "
            "总=%.2fGB 阈值=%.2fGB (%s)%s",
            _res["tier"], _res["scope"], avail, _total,
            _res.get("threshold_gb", 0.0), _res.get("reason", ""),
            " [first_decision→locked]" if _sticky else "")
        return _res

    # 档位表无匹配（配置异常）→ 回退 standard，不阻断启动
    _logger.warning("[P1001] 档位表无匹配（可用 %.2fGB）→ 回退 standard", avail)
    return {
        "enabled": True, "tier": "fallback", "scope": "standard",
        "available_gb": avail, "preload_mode": "verify_only",
        "allow_service": True, "allow_optional": False,
        "whitelist_policy": _wl_map.get("standard", "p895_full"),
        "reason": "档位表无匹配，回退 standard", "rejected": False,
        "locked": False,
    }


def available_ram_status() -> Dict[str, Any]:
    """[P1001] 整机可用内存判据（修正 monitor 只看进程 RSS 的缺口）。

    判据与档位表对齐：可用 < 硬地板 → critical；可用 < minimal 档上界 → warn。
    """
    ab = _load_assembly_budget()
    avail = get_available_ram_gb()
    _floor = float(ab.get("hard_floor_gb", 2.0))
    _warn_bound = 6.0
    for t in (ab.get("tiers", []) or []):
        if t.get("name") == "minimal":
            _warn_bound = float(t.get("max_available_gb", 6.0))
            break
    if avail < _floor:
        status = "critical"
    elif avail < _warn_bound:
        status = "warn"
    else:
        status = "ok"
    return {"status": status, "available_gb": avail,
            "critical_below_gb": _floor, "warn_below_gb": _warn_bound}

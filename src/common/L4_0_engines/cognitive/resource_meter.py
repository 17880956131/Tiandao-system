# -*- coding: utf-8 -*-
"""
统一资源消耗计量与限额告警（P74）— 电能/流量/算力 三域合一

真实事故驱动（2026-08-10 用户反馈）：昨晚流量耗光导致整机断网，断网后无法
检查/控制。本模块：
  - 三域统一计量：电能（CPU 利用率×TDP + TokenMeter 累计 J + Ollama 进程）、
    流量（psutil.net_io_counters 系统级真实计数，覆盖第三方/所有出口）、
    算力（训练步/推理次/Ollama 调用/FLOPs 估算）
  - 限额告警：60%/80%/95% 阶梯 + 超 100% critical
  - 防断网护栏 network_gate：流量超日限额 → 停自主联网（本地控制永不停）

诚实标注：电能/算力为估算口径（无硬件电表），流量为系统级真实计数。
L8：psutil/TokenMeter/网关不可用 → 该域记 0 + 标记，不 crash。
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("ResourceMeter")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "resource_meter.yaml")
# P327: 优先走配置路由（配置文件已迁移到 configs/cognitive/）；
# 路由不可用时降级为根目录默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _routed = _get_cfg("resource_meter", required=False)
    if _routed:
        _DEFAULT_CONFIG_PATH = _routed
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("resource_meter 执行失败: %s", e)

# 阶梯告警等级（复用 TokenMeter WARN_RATIOS 思想）
_WARN_RATIOS = (0.6, 0.8, 0.95)


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_DEFAULT_CONFIG_PATH):
            with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("resource_meter", {}) or {})
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("资源计量配置加载失败（用缺省）: %s", e)
    return {}


class ResourceMeter(BaseSingleton):
    """统一资源消耗计量（三域合一，单例，L8 旁路）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self._cfg = cfg

        # 电能域
        en = cfg.get("energy") or {}
        self._tdp_watts = float(en.get("tdp_watts", 45) or 45)
        self._track_ollama = bool(en.get("track_ollama", True))
        # 流量域
        tr = cfg.get("traffic") or {}
        self._traffic_source = tr.get("source", "net_io_counters")
        self._track_web_gateway = bool(tr.get("track_web_gateway", True))
        # 算力域
        co = cfg.get("compute") or {}
        self._flops_per_step = float(co.get("flops_per_step_est", 9e8) or 9e8)
        self._track_ollama_calls = bool(co.get("track_ollama_calls", True))
        # 限额
        al = cfg.get("alarm") or {}
        self._warn_ratios = tuple(
            float(r) for r in (al.get("warn_ratios") or list(_WARN_RATIOS))
            if float(r) > 0) or _WARN_RATIOS
        self._energy_kwh_day = float(al.get("energy_kwh_day", 1.0) or 1.0)
        self._traffic_mb_day = float(al.get("traffic_mb_day", 50.0) or 50.0)
        self._compute_hours_day = float(al.get("compute_hours_day", 4.0) or 4.0)
        self._alarm_action = str(al.get("action", "warn") or "warn")
        # 防断网护栏
        ng = cfg.get("network_gate") or {}
        self._net_gate_enabled = bool(ng.get("enabled", False))
        self._net_gate_stop_web = bool(ng.get("stop_web_gateway", True))
        self._net_gate_stop_auto = bool(ng.get("stop_autonomous", True))
        self._net_gate_local_keep = bool(ng.get("local_control_keep", True))

        # 运行态
        self._psutil = None
        try:
            import psutil  # type: ignore
            self._psutil = psutil
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("psutil 不可用（流量/电能系统级计数降级 0）: %s", str(e)[:80])

        # 流量基线（会话起点系统网卡计数）
        self._netio_base: List[float] = [0.0, 0.0]
        self._netio_saved_total = 0.0       # ledger 恢复的会话外累计字节（系统级观测）
        self._self_traffic_bytes = 0.0      # 天道自身流量累计（护栏口径：gateway+record，不含其他应用）
        # 电能累计
        self._joule_accum = 0.0             # 会话内累计焦耳
        self._last_ts = time.time()
        # 算力计数
        self._steps = 0
        self._inferences = 0
        self._ollama_calls = 0
        # 告警
        self._alarm_events: List[Dict[str, Any]] = []
        self._call_stats: Dict[str, int] = {
            "snapshot": 0, "record": 0, "alarm": 0, "gate_blocked": 0,
        }
        # 落盘路径
        lp = cfg.get("ledger_path", "data/cache/resources_usage.jsonl")
        self._ledger_path = (lp if os.path.isabs(lp)
                             else os.path.join(_PROJECT_ROOT, lp))
        self._alarm_path = os.path.join(
            os.path.dirname(self._ledger_path), "alarm_events.jsonl")

        self._load_ledger()
        self._reset_netio_base()
        self.ok = True
        logger.info("资源计量激活: TDP=%.0fW 流量=%s 网络门控=%s",
                    self._tdp_watts, self._traffic_source,
                    "开" if self._net_gate_enabled else "关")

    # ── 持久化 ──

    def _load_ledger(self) -> None:
        """恢复会话外累计（跨会话流量/电量可见）"""
        try:
            if not os.path.exists(self._ledger_path):
                return
            with open(self._ledger_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                    except json.JSONDecodeError as e:
                        logger.warning("_load_ledger 执行失败: %s", e)
                        continue
                    if isinstance(e, dict):
                        self._netio_saved_total = float(
                            e.get("netio_total", self._netio_saved_total))
                        self._self_traffic_bytes = float(
                            e.get("self_traffic_bytes", self._self_traffic_bytes))
                        self._joule_accum = float(
                            e.get("joule_accum", self._joule_accum))
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("资源账本加载失败（从零起算）: %s", str(e)[:80])

    def _append_ledger(self, entry: Dict[str, Any]) -> None:
        try:
            os.makedirs(os.path.dirname(self._ledger_path), exist_ok=True)
            with open(self._ledger_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("资源账本写入失败: %s", str(e)[:80])

    def _append_alarm(self, ev: Dict[str, Any]) -> None:
        try:
            os.makedirs(os.path.dirname(self._alarm_path), exist_ok=True)
            with open(self._alarm_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("告警事件写入失败: %s", str(e)[:80])

    # ── 流量基线 ──

    def _reset_netio_base(self) -> None:
        if self._psutil is None:
            self._netio_base = [0.0, 0.0]
            return
        if os.name == "nt":
            # [P515 修复] Windows 去 psutil.net_io_counters（Job Object 下可触发
            # 静默退出/崩溃）；网络非进程/内存类，保守基线 0。
            self._netio_base = [0.0, 0.0]
            return
        try:
            io = self._psutil.net_io_counters()
            self._netio_base = [float(io.bytes_recv), float(io.bytes_sent)]
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("net_io 基线获取失败: %s", str(e)[:80])
            self._netio_base = [0.0, 0.0]

    # ── 三域快照 ──

    def energy_snapshot(self) -> Dict[str, Any]:
        """电能快照：实时功率 W（估算）+ 累计 kWh"""
        self._call_stats["snapshot"] += 1
        now = time.time()
        try:
            if os.name == "nt":
                # [P515 修复] Windows 去 psutil.cpu_percent（Job Object 下可触发
                # 静默退出/崩溃）；CPU 非进程/内存类，保守按 0 计。
                cpu = 0.0
            elif self._psutil is not None:
                cpu = float(self._psutil.cpu_percent(interval=None) or 0.0)
            else:
                cpu = 0.0
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("energy_snapshot 执行失败: %s", e)
            cpu = 0.0
        w = cpu / 100.0 * self._tdp_watts
        # 时间积分：上次快照至今平均按当前功率计（无功率计，诚实估算）
        dt = now - self._last_ts
        self._last_ts = now
        if dt > 0:
            self._joule_accum += w * dt
        # Ollama 进程 CPU 占用（第三方电能可见）
        ollama_cpu = 0.0
        if self._track_ollama:
            try:
                if os.name == "nt":
                    # [P515 修复] 去 psutil process_iter 枚举（Job Object 下
                    # 可触发静默退出，P490 实证）：Windows 用 WMI 检测 ollama
                    # 进程存在性；CPU 占比需两次采样，此处保守按 0 计。
                    import subprocess as _sp
                    _r = _sp.run(
                        ["powershell", "-NoProfile", "-Command",
                         "@(Get-CimInstance Win32_Process -Filter \"Name like '%ollama%'\").Count"],
                        capture_output=True, timeout=5)
                    _cnt = int((_r.stdout or b"0").decode(errors="ignore").strip() or 0)
                    if _cnt > 0:
                        ollama_cpu = 1.0  # 存在即按最小 1% 计，避免完全不可见
                elif self._psutil is not None:
                    for p in self._psutil.process_iter(["name"]):
                        n = (p.info.get("name") or "").lower()
                        if "ollama" in n:
                            try:
                                ollama_cpu += float(p.cpu_percent(interval=None) or 0.0)
                            except Exception as e:  # noqa: BLE001
                                logger.warning("energy_snapshot 执行失败: %s", e)
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("energy_snapshot 执行失败: %s", e)
        w_total = min(100.0 * self._tdp_watts, w + ollama_cpu / 100.0 * self._tdp_watts)
        return {
            "w_now": round(w_total, 2),          # 实时功率估算（W）
            "w_system": round(w, 2),
            "w_ollama": round(ollama_cpu / 100.0 * self._tdp_watts, 2),
            "kwh": round(self._joule_accum / 3.6e6, 6),  # 累计 kWh（估算）
            "joule": round(self._joule_accum, 2),
            "estimated": True,
            "note": "估算口径：CPU 利用率×TDP（无硬件电表）",
        }

    def traffic_snapshot(self) -> Dict[str, Any]:
        """流量快照：系统级 net_io 收发字节（覆盖第三方/所有出口）"""
        self._call_stats["snapshot"] += 1
        recv = sent = 0.0
        if os.name == "nt":
            # [P515 修复] Windows 去 psutil.net_io_counters（Job Object 下可触发
            # 静默退出/崩溃）；网络非进程/内存类，保守 0。
            pass
        elif self._psutil is not None:
            try:
                io = self._psutil.net_io_counters()
                recv = float(io.bytes_recv) - self._netio_base[0]
                sent = float(io.bytes_sent) - self._netio_base[1]
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("net_io 读取失败: %s", str(e)[:80])
        bytes_total = max(0.0, recv + sent)
        mb_total = bytes_total / 1e6
        # WebFetchGateway 子计数分解（自主联网 vs 其他）
        wg_mb = 0.0
        if self._track_web_gateway:
            try:
                # [修复 2026-08-21] 原 import 路径双重错误：real 模块无 WebFetchGateway
                # （类在 gateway 模块），ImportError 被 L8 吞掉 → mb_web_gateway 恒 0
                from common.L3_0_base.models_cognitive.web_fetcher.gateway import (
                    WebFetchGateway)
                gw = WebFetchGateway.get_instance()
                st = gw.get_statistics() if hasattr(gw, "get_statistics") else {}
                wg_mb = float((st.get("total_bytes_received")
                               or st.get("bytes_received") or 0) or 0) / 1e6
            except Exception as e:  # noqa: BLE001 — L8 降级
                logger.debug("traffic_snapshot 执行失败: %s", e)
        return {
            "mb": round(mb_total, 4),                 # 会话内系统级流量（MB，观测，含其他应用）
            "bytes": int(bytes_total),
            "mb_cumulative": round(self._netio_saved_total / 1e6 + mb_total, 4),
            "mb_self": round(self._self_traffic_bytes / 1e6, 4),  # 天道自身流量（护栏口径）
            "mb_web_gateway": round(wg_mb, 4),        # 自主联网子计数
            "source": self._traffic_source,
            "note": "系统级 net_io 为观测（含其他应用）；护栏用 mb_self（天道自身）",
        }

    def compute_snapshot(self) -> Dict[str, Any]:
        """算力快照：训练步/推理次/Ollama 调用 + FLOPs 估算"""
        self._call_stats["snapshot"] += 1
        flops = self._steps * self._flops_per_step
        return {
            "steps": self._steps,
            "inferences": self._inferences,
            "ollama_calls": self._ollama_calls,
            "flops_est": round(flops, 2),
            "hours": round(self._steps * 1.0 / 3600.0, 4),  # 粗略（训练小时估算）
            "estimated": True,
            "note": "FLOPs/训练小时为估算口径",
        }

    # ── 记账 ──

    def record(self, source: str = "compute", **kv: Any) -> None:
        """统一记账（旁路注入）：record("compute", step=1) / record("inference") / record("ollama_call")"""
        if not self.enabled:
            return
        self._call_stats["record"] += 1
        if source == "compute":
            self._steps += int(kv.get("step", 1) or 1)
        elif source == "inference":
            self._inferences += 1
        elif source == "ollama_call":
            self._ollama_calls += 1
        elif source == "traffic":
            # 天道自身流量（护栏口径）：下载/联网调用处显式记账（bytes 必填）
            self._self_traffic_bytes += float(kv.get("bytes", 0) or 0)
        # 轻量累计；落盘在 summary（每次监控页刷新持久化一次）

    def _snapshot_ledger(self) -> None:
        """落盘当前快照账本（跨会话恢复用）"""
        try:
            tr = self.traffic_snapshot()
            en = self.energy_snapshot()
            self._append_ledger({
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "netio_total": self._netio_saved_total + tr["bytes"],
                "self_traffic_bytes": self._self_traffic_bytes,
                "joule_accum": en["joule"],
                "steps": self._steps,
                "inferences": self._inferences,
                "ollama_calls": self._ollama_calls,
            })
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("资源账本快照失败: %s", str(e)[:80])

    # ── 限额告警 + 防断网护栏 ──

    def check_alarms(self) -> List[Dict[str, Any]]:
        """三域阶梯告警（60/80/95% → warn，100% → critical）"""
        if not self.enabled:
            return []
        self._call_stats["alarm"] += 1
        tr = self.traffic_snapshot()
        en = self.energy_snapshot()
        co = self.compute_snapshot()
        events: List[Dict[str, Any]] = []
        checks = [
            ("traffic", tr["mb_cumulative"], self._traffic_mb_day),
            ("energy", en["kwh"], self._energy_kwh_day),
            ("compute", co["hours"], self._compute_hours_day),
        ]
        for domain, used, limit in checks:
            if limit <= 0:
                continue
            ratio = used / limit
            for wr in self._warn_ratios:
                if ratio >= wr and not self._has_alarm(domain, wr):
                    ev = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                          "domain": domain, "level": f"warn_{int(wr*100)}",
                          "ratio": round(ratio, 3), "used": round(used, 4),
                          "limit": limit}
                    events.append(ev)
                    self._alarm_events.append(ev)
                    self._append_alarm(ev)
            if ratio >= 1.0 and not self._has_alarm(domain, 100):
                ev = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                      "domain": domain, "level": "critical",
                      "ratio": round(ratio, 3), "used": round(used, 4),
                      "limit": limit,
                      "action": self._alarm_action}
                events.append(ev)
                self._alarm_events.append(ev)
                self._append_alarm(ev)
        return events

    def _has_alarm(self, domain: str, level: Any) -> bool:
        target = f"warn_{level}" if isinstance(level, int) else str(level)
        for ev in self._alarm_events[-100:]:
            if ev.get("domain") == domain and ev.get("level") == target:
                return True
        return False

    def network_gate_blocked(self) -> Dict[str, Any]:
        """防断网护栏查询：流量超日限额 → 停自主联网（本地控制永不停）"""
        self._call_stats["gate_blocked"] += 1
        base = {"enabled": self._net_gate_enabled,
                "stop_web_gateway": self._net_gate_stop_web,
                "stop_autonomous": self._net_gate_stop_auto,
                "local_control_keep": self._net_gate_local_keep,
                "blocked": False, "reason": ""}
        if not self._net_gate_enabled:
            return base
        try:
            # 护栏用天道自身流量（mb_self），不含其他应用（用户：50G 总量分给其他应用）
            used_mb = self._self_traffic_bytes / 1e6
            if self._traffic_mb_day <= 0:
                return base
            if used_mb >= self._traffic_mb_day:
                base["blocked"] = True
                base["reason"] = (f"天道自身流量 {used_mb:.1f}MB ≥ 日限额 {self._traffic_mb_day:.1f}MB"
                                  f"（本地控制保留，断网前已拦截）")
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("网络门控判定失败: %s", str(e)[:80])
        return base

    # ── 汇总视图（监控页数据源） ──

    def summary(self) -> Dict[str, Any]:
        """三域统一汇总（/api/resources 数据源）"""
        tr = self.traffic_snapshot()
        en = self.energy_snapshot()
        co = self.compute_snapshot()
        alarms = self.check_alarms()
        gate = self.network_gate_blocked()
        # 落盘快照（监控页每次刷新持久化，跨会话恢复用）
        try:
            self._snapshot_ledger()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("summary 执行失败: %s", e)
        return {
            "ok": True,
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "estimated": True,
            "energy": en,
            "traffic": tr,
            "compute": co,
            "limits": {"energy_kwh_day": self._energy_kwh_day,
                       "traffic_mb_day": self._traffic_mb_day,
                       "compute_hours_day": self._compute_hours_day},
            "alarms": alarms,
            "network_gate": gate,
            "note": "电能/算力为估算口径；流量为系统级真实计数（含第三方）",
        }

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        try:
            s = self.summary()
        except Exception as e:  # noqa: BLE001
            logger.warning("get_activation_report 执行失败: %s", e)
            s = {}
        return {
            "module": "ResourceMeter (P74 资源消耗计量, L8 旁路)",
            "ok": self.ok,
            "enabled": self.enabled,
            "failed_reason": self.failed_reason,
            "call_stats": dict(self._call_stats),
            "traffic_mb_day": self._traffic_mb_day,
            "network_gate_enabled": self._net_gate_enabled,
            "summary": s,
        }


__all__ = ["ResourceMeter"]


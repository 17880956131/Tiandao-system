# -*- coding: utf-8 -*-
"""
系统级健康监测与自动诊断服务（[P437B-优化点4]）

自我优化的"发现端"：周期性采样系统资源水位（CPU/内存/显存）、
接口延迟/错误率、组件错误统计，写入环形缓冲；按 health_rules.yaml
配置化规则判定异常 → 触发处置动作（告警/自愈/降级/热切换）。

设计约束（项目铁律）：
- 配置驱动：阈值/处置动作/冷却期全在 configs/common/runtime/health_rules.yaml
- 复用不重造：资源水位=psutil，接口统计=SystemMonitor（L2_0_tools），
  组件错误=ModuleHealthReporter（L3_0_base），处置=WeightHotSwitcher(P274)/healing
- L8 降级：任一环节失败只记录不阻断
- 不建独立模块：作为服务经 service_registry 懒加载注册（lazy import）
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional

logger = logging.getLogger("SystemHealthMonitor")


class SystemHealthMonitor:
    """系统级健康监测（单例）"""

    _instance: Optional["SystemHealthMonitor"] = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True
        self._rules: Dict[str, Any] = {}
        self._window: deque = deque(maxlen=60)
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._last_action_ts: Dict[str, float] = {}
        self._alerts: deque = deque(maxlen=100)
        # [P1053] 周期巡检器（L2 health_inspector）；由装配层注入，缺省不采集探测指标
        self._inspector: Optional[Any] = None

    # ── 配置 ──

    def load_rules(self, config_name: str = "common_runtime_health_rules") -> bool:
        """从配置路由加载诊断规则（P327）

        配置名 = 路径转换（configs/common/runtime/health_rules.yaml
        → common_runtime_health_rules）；备选短名 health_rules 兜底。
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config(config_name, required=False)
            if not cfg:
                cfg = load_yaml_config("health_rules", required=False)
            if not cfg:
                return False
            self._rules = cfg
            sampling = cfg.get("sampling", {})
            self._window = deque(maxlen=int(sampling.get("window_size", 60)))
            logger.info(
                "[健康监测] 规则已加载: interval=%ss, window=%d",
                sampling.get("interval_s", 5),
                self._window.maxlen,
            )
            return True
        except Exception as e:
            logger.warning("[健康监测] 规则加载失败(L8): %s", str(e)[:100])
            return False

    # ── 巡检器接入 ──

    def bind_inspector(self, inspector: Any) -> None:
        """接入周期巡检器（[P1053]）：复用其快照中的探测延迟/连续失败指标。

        由装配层（bootstrap_core）注入，缺省 None 时探测指标整段跳过。
        """
        self._inspector = inspector
        logger.info("[健康监测] 已接入巡检器探测指标")

    def _sample_probes(self) -> Dict[str, Any]:
        """从巡检器最新快照提取探测指标；无巡检器/无快照/异常时返回空（L8）。"""
        inspector = self._inspector
        if inspector is None:
            return {}
        try:
            store = inspector.snapshot_store()
            versions = store.versions()
            if not versions:
                return {}
            record = store.read(max(versions)) or {}
            targets = record.get("targets") or {}
            worst_latency = 0.0
            max_streak = 0
            for rec in targets.values():
                if not isinstance(rec, dict):
                    continue
                metrics = rec.get("metrics") or {}
                try:
                    worst_latency = max(
                        worst_latency, float(metrics.get("probe_latency_ms") or 0.0))
                except (TypeError, ValueError):
                    pass
                try:
                    max_streak = max(
                        max_streak, int(metrics.get("consecutive_failures") or 0))
                except (TypeError, ValueError):
                    pass
            return {
                "probe_latency_ms": round(worst_latency, 3),
                "consecutive_failures": max_streak,
                "probe_targets": len(targets),
            }
        except Exception as e:  # noqa: BLE001 — 采集失败不阻断主循环
            logger.debug("[健康监测] 探测指标采集失败: %s", str(e)[:60])
            return {}

    # ── 采样 ──

    def _sample_resources(self) -> Dict[str, Any]:
        """采样资源水位（psutil 跨平台；显存用 torch 时才有）"""
        sample: Dict[str, Any] = {"ts": time.time()}
        try:
            import os
            if os.name == "nt":
                # [P515 修复] Windows ctypes 直读（去 psutil）
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                sample["cpu_percent"] = 0.0
                sample["memory_percent"] = float(_st[2]) if _st else 0.0
            else:
                import psutil
                sample["cpu_percent"] = psutil.cpu_percent(interval=None)
                mem = psutil.virtual_memory()
                sample["memory_percent"] = mem.percent
        except Exception as e:
            logger.debug("[健康监测] 资源采样失败: %s", str(e)[:60])
        try:
            import torch
            if torch.cuda.is_available():
                sample["gpu_memory_percent"] = float(
                    torch.cuda.memory_allocated() / max(1, torch.cuda.max_memory_allocated()) * 100
                )
        except Exception as e:
            logger.debug("_sample_resources 操作失败: %s", e)
        return sample

    def _sample_interfaces(self) -> Dict[str, Any]:
        """采样接口统计（SystemMonitor）"""
        try:
            from common.L2_0_tools.system_monitor import SystemMonitor
            m = SystemMonitor()
            return {
                "error_rate": m.get_error_rate(),
                "latency_p99_ms": m.get_latency_p99(),
                "throughput_rps": m.get_throughput(),
            }
        except Exception as e:
            logger.debug("[健康监测] 接口采样失败: %s", str(e)[:60])
            return {}

    def _sample_components(self) -> Dict[str, Any]:
        """采样组件错误（ModuleHealthReporter）"""
        try:
            from common.L3_0_base.base.health.tracker import get_health_reporter
            hr = get_health_reporter()
            report = hr.get_health_report()
            return {
                "total_errors": report.get("total_errors", 0),
                "total_silent": report.get("total_silent", 0),
                "modules_over_threshold": len(report.get("modules_over_threshold", [])),
            }
        except Exception as e:
            logger.debug("[健康监测] 组件采样失败: %s", str(e)[:60])
            return {}

    def collect(self) -> Dict[str, Any]:
        """采集一次完整健康快照（环形缓冲写入）"""
        snap: Dict[str, Any] = {"ts": time.time()}
        snap.update(self._sample_resources())
        snap.update(self._sample_interfaces())
        snap.update(self._sample_components())
        snap.update(self._sample_probes())
        with self._lock:
            self._window.append(snap)
        return snap

    # ── 诊断（规则判定） ──

    def diagnose(self, snap: Dict[str, Any]) -> List[Dict[str, Any]]:
        """按 health_rules.yaml 判定异常 → 返回处置动作列表"""
        findings: List[Dict[str, Any]] = []
        resource_rules = self._rules.get("resource_rules", {})
        now = time.time()

        # 资源水位
        for res, rule in resource_rules.items():
            if not isinstance(rule, dict):
                continue
            key = {"cpu": "cpu_percent", "memory": "memory_percent",
                   "gpu_memory": "gpu_memory_percent"}.get(res)
            val = snap.get(key)
            if val is None:
                continue
            if val >= float(rule.get("critical", 95)):
                level = "critical"
            elif val >= float(rule.get("warn", 80)):
                level = "warn"
            else:
                continue
            findings.append(self._make_finding(
                f"resource.{res}", level, val, rule, now))

        # 接口异常率 / 延迟
        lat_rules = self._rules.get("latency_rules", {})
        er = snap.get("error_rate")
        if er is not None and isinstance(lat_rules.get("error_rate"), dict):
            rule = lat_rules["error_rate"]
            if er >= float(rule.get("critical", 0.2)):
                findings.append(self._make_finding(
                    "latency.error_rate", "critical", er, rule, now))
            elif er >= float(rule.get("warn", 0.05)):
                findings.append(self._make_finding(
                    "latency.error_rate", "warn", er, rule, now))

        # 接口延迟 p99（[P1053] 补齐此前只声明未判定的规则）
        p99 = snap.get("latency_p99_ms")
        p99_rule = lat_rules.get("latency_p99_ms")
        if p99 is not None and isinstance(p99_rule, dict):
            if p99 >= float(p99_rule.get("critical", 5000)):
                findings.append(self._make_finding(
                    "latency.latency_p99_ms", "critical", p99, p99_rule, now))
            elif p99 >= float(p99_rule.get("warn", 2000)):
                findings.append(self._make_finding(
                    "latency.latency_p99_ms", "warn", p99, p99_rule, now))

        # 巡检探测指标（[P1053]：探测延迟 / 连续失败 → probe_rules）
        probe_rules = self._rules.get("probe_rules", {})
        for name in ("consecutive_failures", "probe_latency_ms"):
            rule = probe_rules.get(name)
            val = snap.get(name)
            if not isinstance(rule, dict) or val is None:
                continue
            critical = float(rule.get("critical", float("inf")))
            warn = float(rule.get("warn", float("inf")))
            if val >= critical:
                findings.append(self._make_finding(
                    f"probe.{name}", "critical", val, rule, now))
            elif val >= warn:
                findings.append(self._make_finding(
                    f"probe.{name}", "warn", val, rule, now))

        # 组件错误
        comp_rules = self._rules.get("component_rules", {})
        silent = snap.get("total_silent", 0)
        if silent and isinstance(comp_rules.get("silent_errors"), dict):
            rule = comp_rules["silent_errors"]
            if silent >= int(rule.get("critical", 30)):
                findings.append(self._make_finding(
                    "component.silent_errors", "critical", silent, rule, now))
            elif silent >= int(rule.get("warn", 10)):
                findings.append(self._make_finding(
                    "component.silent_errors", "warn", silent, rule, now))

        return findings

    def _make_finding(self, name: str, level: str, value: float,
                      rule: Dict[str, Any], now: float) -> Dict[str, Any]:
        return {
            "name": name,
            "level": level,
            "value": round(float(value), 4),
            "threshold": rule.get("critical" if level == "critical" else "warn"),
            "action": rule.get("action", "alert"),
            "ts": now,
        }

    # ── 处置 ──

    def _in_cooldown(self, action: str, now: float) -> bool:
        cooldowns = self._rules.get("cooldown_s", {})
        cd = float(cooldowns.get(action, 60))
        last = self._last_action_ts.get(action, 0.0)
        return (now - last) < cd

    def act(self, finding: Dict[str, Any]) -> Dict[str, Any]:
        """执行处置动作（冷却期 + 开关闸门 + L8 降级）"""
        action = finding.get("action", "alert")
        now = time.time()
        actions_enabled = self._rules.get("actions_enabled", {})
        if not actions_enabled.get(action, False):
            return {"action": action, "executed": False,
                    "reason": "action_disabled"}

        if self._in_cooldown(action, now):
            return {"action": action, "executed": False,
                    "reason": "cooldown"}

        self._last_action_ts[action] = now
        result: Dict[str, Any] = {"action": action, "executed": False}
        try:
            if action == "alert":
                self._alerts.append(finding)
                result.update({"executed": True, "detail": "告警已记录"})
                logger.warning("[健康监测] 告警: %s level=%s value=%s",
                               finding["name"], finding["level"], finding["value"])
            elif action == "heal":
                from common.L3_0_base.base.health.tracker import get_health_reporter
                get_health_reporter().print_health()
                result.update({"executed": True, "detail": "健康报告已输出"})
            elif action == "hot_switch":
                from common.L4_0_engines.cognitive.weight_hot_switch import WeightHotSwitcher
                sw = WeightHotSwitcher.get_instance()
                r = sw.check_and_switch(force=True)
                result.update({"executed": True, "detail": str(r)[:120]})
            elif action == "degrade":
                # 降级：记录待人工确认（默认关闭）
                result.update({"executed": True, "detail": "降级已记录（需人工确认）"})
        except Exception as e:
            result.update({"executed": False, "error": str(e)[:100]})
            logger.debug("[健康监测] 处置失败(L8): %s", str(e)[:100])
        return result

    # ── 主循环 ──

    def _loop(self) -> None:
        interval = float(self._rules.get("sampling", {}).get("interval_s", 5))
        while self._running:
            try:
                snap = self.collect()
                findings = self.diagnose(snap)
                for f in findings:
                    self.act(f)
            except Exception as e:
                logger.debug("[健康监测] 循环错误(L8): %s", str(e)[:100])
            time.sleep(interval)

    def start(self) -> bool:
        if self._running:
            return False
        self.load_rules()
        if not self._rules:
            logger.warning("[健康监测] 无规则，不启动")
            return False
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info("[健康监测] 已启动（%ss 采样）",
                    self._rules.get("sampling", {}).get("interval_s", 5))
        return True

    def start_if_enabled(self) -> bool:
        """[P1053] 按 sampling.enabled 配置决定是否起采样线程（装配层调用）。"""
        if not self._rules and not self.load_rules():
            return False
        if not bool(self._rules.get("sampling", {}).get("enabled", True)):
            logger.info("[健康监测] sampling.enabled=false，不启动采样线程")
            return False
        return self.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    # ── 查询 ──

    def get_snapshot(self) -> Optional[Dict[str, Any]]:
        """最近一次健康快照"""
        with self._lock:
            if not self._window:
                return None
            return self._window[-1]

    def get_history(self, n: int = 10) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._window)[-n:]

    def get_alerts(self, n: int = 20) -> List[Dict[str, Any]]:
        return list(self._alerts)[-n:]

    def get_health_report(self) -> Dict[str, Any]:
        """完整健康报告（供 runtime_health_report / 控制台）"""
        snap = self.get_snapshot() or {}
        return {
            "running": self._running,
            "rules_loaded": bool(self._rules),
            "latest_snapshot": snap,
            "history_len": len(self._window),
            "alerts": self.get_alerts(10),
        }


def get_health_monitor() -> SystemHealthMonitor:
    """获取健康监测单例"""
    return SystemHealthMonitor()


__all__ = ["SystemHealthMonitor", "get_health_monitor"]

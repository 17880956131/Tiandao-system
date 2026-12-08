# -*- coding: utf-8 -*-
"""
降级计数告警 — Phase 10-规则修复 P0-A（修复残缺规则 R-L8）

断点产生机制审计（2026-08-05）：
  L8 优雅降级规则本意是"单组件失败不 crash"，但降级信号被静默吞掉——
  B5 认知闭环 pass 占位被 5 处生产调用、`.imagine()` 必 AttributeError，
  被 L8 接住后系统照常运行，断点从"崩溃"变成"静默失效"可长期存活。
  降级次数就是"断裂仪表盘"，而这表是空的。

本模块：把 L8 升级为 L8+——
  - record(module, reason, severity)：每次降级必须记录（计数+原因+最近时间）
  - 超阈值 → logger.warning 告警 + alert 计数（不 crash，但必报告）
  - get_report()：按模块聚合（total/alerted/明细）——断裂仪表盘可读
  - L13：get_activation_report 激活报告
  - L8 自护：monitor 本身不可用 → 静默 pass，不阻断调用方

补丁方法论：本文件为新补丁模块；原文件接线 ≤5 行/点
（cognitive_loop_backend / memory_recall 等降级点 record）。
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("DegradationMonitor")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "cognitive",
                                    "degradation_monitor.yaml")

# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("degradation_monitor", required=False) \
        or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("degradation_monitor 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("degradation_monitor", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("降级监控配置加载失败（用缺省）: %s", e)
    return {}


class DegradationMonitor(BaseSingleton):
    """降级计数告警（单例）— L8 降级不静默：记录 + 聚合 + 阈值告警"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self.alert_threshold = int(cfg.get("alert_threshold", 3))
        self.alert_log_enabled = bool(cfg.get("alert_log_enabled", True))
        # 按模块聚合：{module: {"count": n, "reasons": {reason: n}, "last_ts": f}}
        self._stats: Dict[str, Dict[str, Any]] = {}
        self._alerted: Dict[str, int] = {}
        self.ok = self.enabled
        if not self.enabled:
            self.failed_reason = "enabled=false（配置关闭）"

    # ── 降级记录 ──

    def record(self, module: str, reason: str = "",
               severity: str = "warn") -> None:
        """每次 L8 降级必须调用本方法（记录 + 聚合 + 阈值告警）

        L8 自护：monitor 未启用/异常 → 静默返回，不阻断调用方。
        """
        try:
            if not self.ok:
                return
            now = time.strftime("%H:%M:%S")
            st = self._stats.setdefault(module, {
                "count": 0, "reasons": {}, "last_ts": ""})
            st["count"] += 1
            st["last_ts"] = now
            if reason:
                st["reasons"][reason] = st["reasons"].get(reason, 0) + 1
            # 阈值告警：达到阈值的那次告警一次（后续计数不刷屏）
            # alert_log_enabled 只控制日志输出；告警计数始终累加
            if st["count"] == self.alert_threshold:
                if self.alert_log_enabled:
                    logger.warning(
                        "⚠ 降级告警[%s] 已达阈值 %d 次，最近: %s（%s）——"
                        "断裂信号，请检查该模块是否真实在岗",
                        module, self.alert_threshold, reason or "-", severity)
                self._alerted[module] = self._alerted.get(module, 0) + 1
        except Exception as e:  # noqa: BLE001 — L8 自护
            logger.debug("降级监控自身异常（静默）: %s", str(e)[:60])

    # ── 报告 ──

    def get_report(self) -> Dict[str, Any]:
        """断裂仪表盘：total + 告警模块 + 逐模块明细"""
        if not self.ok:
            return {"enabled": False, "total": 0, "modules": [],
                    "alerted": [], "failed_reason": self.failed_reason}
        modules = []
        for m, st in sorted(self._stats.items()):
            modules.append({
                "module": m,
                "count": st["count"],
                "reasons": dict(st["reasons"]),
                "last_ts": st["last_ts"],
                "alerted": self._alerted.get(m, 0),
            })
        return {
            "enabled": True,
            "total": sum(st["count"] for st in self._stats.values()),
            "alert_threshold": self.alert_threshold,
            "alerted_count": len(self._alerted),
            "modules": modules,
            "alerted": sorted(self._alerted.keys()),
        }

    def get_activation_report(self) -> Dict[str, Any]:
        """L13 激活报告"""
        r = self.get_report()
        r["name"] = "degradation_monitor"
        r["ok"] = self.ok
        return r


__all__ = ["DegradationMonitor"]

# -*- coding: utf-8 -*-
"""
消费审计 — Phase 10-规则修复 P0-B（修复缺失规则 R-缺1）

断点产生机制审计（2026-08-05）：
  "存在 ≠ 在岗"——注册表/激活报告只报"加载成功"，不报"被生产消费"。
  B14 天书图谱存在但 memory_recall 只接反思源；B17 "收编"≠"训练"；
  补丁15 伪激活（映射 7 个、31 个实例化后悬挂）——游离组件不报警。

本模块：把"在岗"变成可度量——
  - register(component_id, note)：登记待审计组件（配置预登记）
  - hit(component_id, caller)：生产消费计数（在岗证据，caller=调用方/接口）
  - get_report()：in_service（count>0，在岗）/ idle（count=0，游离）分类
  - L13：get_activation_report 激活报告
  - L8 自护：audit 本身不可用 → 静默 pass，不阻断调用方

补丁方法论：本文件为新补丁模块；原文件接线 ≤5 行/点
（CognitiveLoopBackend 三接口 imagine/align_step/check 开头 hit）。
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("ConsumptionAudit")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "cognitive",
                                    "consumption_audit.yaml")

# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("consumption_audit", required=False) \
        or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("consumption_audit 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("consumption_audit", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("消费审计配置加载失败（用缺省）: %s", e)
    return {}


class ConsumptionAudit(BaseSingleton):
    """消费审计（单例）— 注册组件"在岗/游离"可度量"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self.ok = self.enabled
        if not self.enabled:
            self.failed_reason = "enabled=false（配置关闭）"
        # 登记表：{component_id: {"note": str, "count": int, "callers": {}, "last_ts": str}}
        self._registry: Dict[str, Dict[str, Any]] = {}
        self._registered: List[str] = []
        for item in cfg.get("components", []) or []:
            if isinstance(item, dict) and item.get("id"):
                self.register(str(item["id"]), str(item.get("note", "")))

    # ── 登记 ──

    def register(self, component_id: str, note: str = "") -> None:
        """登记待审计组件（幂等，配置预登记 + 运行时扩展）"""
        if not self.ok:
            return
        if component_id not in self._registry:
            self._registry[component_id] = {
                "note": note, "count": 0, "callers": {}, "last_ts": ""}
            self._registered.append(component_id)

    # ── 消费计数 ──

    def hit(self, component_id: str, caller: str = "unknown") -> None:
        """生产消费计数（在岗证据）— L8 自护：audit 不可用静默返回"""
        try:
            if not self.ok:
                return
            if component_id not in self._registry:
                self.register(component_id, note="(运行时登记)")
            st = self._registry[component_id]
            st["count"] += 1
            st["last_ts"] = time.strftime("%H:%M:%S")
            st["callers"][caller] = st["callers"].get(caller, 0) + 1
        except Exception as e:  # noqa: BLE001 — L8 自护
            logger.debug("消费审计自身异常（静默）: %s", str(e)[:60])

    # ── 报告 ──

    def get_report(self) -> Dict[str, Any]:
        """在岗/游离分类：in_service=被消费（count>0），idle=登记未消费"""
        if not self.ok:
            return {"enabled": False, "in_service": [], "idle": [],
                    "unregistered_hits": [], "failed_reason": self.failed_reason}
        in_service, idle = [], []
        for cid, st in sorted(self._registry.items()):
            entry = {"component": cid, "count": st["count"],
                     "note": st["note"], "callers": dict(st["callers"]),
                     "last_ts": st["last_ts"]}
            (in_service if st["count"] > 0 else idle).append(entry)
        return {
            "enabled": True,
            "registered_count": len(self._registry),
            "in_service": in_service,
            "idle": idle,
            "idle_count": len(idle),
        }

    def get_activation_report(self) -> Dict[str, Any]:
        """L13 激活报告"""
        r = self.get_report()
        r["name"] = "consumption_audit"
        r["ok"] = self.ok
        return r


__all__ = ["ConsumptionAudit"]

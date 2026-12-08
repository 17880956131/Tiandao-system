# -*- coding: utf-8 -*-
"""
配置驱动工具注册表（魄侧动作通道抽象）— Phase 10-补丁 P0-1

参考第三方 agent 工具注册抽象（OpenManus / Anthropic tool use / CAMEL）：
  工具 = 名称 + handler + 白名单权限 + 安全标记 + 节流，配置驱动，禁止硬编码。

安全边界：
  - 白名单工具才能被自发决策调用（whitelist: true）
  - 不含任何网络工具（流量控制 L12）
  - L8：注册表不可用 → execute 返回失败，不 crash

扩展点：新动作 = configs/common/registries/action_registry.yaml 加条目 + _register_builtins 加 handler 类型。
复用不重造：probe 复用 ActionLoopback.execute_action；look 复用
           VirtualScreenReaderHud.read_if_requested。
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("ActionRegistry")

# P327: 通过配置路由加载，不再硬编码路径
_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))),
    "configs", "registries", "action_registry.yaml",
)

# 尝试用路由查询
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _routed = _get_cfg("action_registry", required=False)
    _CONFIG_PATH = _routed if _routed else _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("action_registry 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("action_registry", {}) or {})
    except Exception as e:
        logger.warning("工具注册表配置加载失败（用缺省）: %s", e)
    return {}


class ActionRegistry(BaseSingleton):
    """配置驱动工具注册表（单例，魄侧动作通道抽象）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self._defs: Dict[str, Dict[str, Any]] = {}
        self._handlers: Dict[str, Callable] = {}
        self._last_called: Dict[str, float] = {}
        self._call_stats: Dict[str, int] = {
            "execute": 0, "ok": 0, "fail": 0,
            "throttled": 0, "disabled": 0,
        }
        if not self.enabled:
            self.failed_reason = "action_registry.enabled=false（L8 降级）"
            logger.warning("工具注册表未启用（配置关闭）")
            return
        # 加载配置工具定义
        tools = cfg.get("tools", {}) or {}
        for name, meta in tools.items():
            if isinstance(meta, dict) and meta.get("enabled", True):
                self._defs[name] = dict(meta)
        # 注册内置白名单安全动作（复用不重造）
        self._register_builtins()
        if not self._defs:
            self.failed_reason = "无可用工具定义（L8 停用）"
            logger.warning("工具注册表: %s", self.failed_reason)
            return
        self.ok = True
        logger.info("工具注册表激活: %s", list(self._defs.keys()))

    # ── 内置白名单动作（无网络，L12 合规） ──

    def _register_builtins(self) -> None:
        for name, meta in self._defs.items():
            htype = meta.get("handler", "")
            if htype == "action_loopback":
                self._handlers[name] = self._make_probe_handler()
            elif htype == "virtual_screen":
                self._handlers[name] = self._make_look_handler()
            # 未知 handler 类型：保留定义但无 handler（execute 返回失败，不 crash）

    def _make_probe_handler(self) -> Callable:
        def _handler(_args: Dict[str, Any]) -> Dict[str, Any]:
            from common.L4_0_engines.cognitive.action_loopback import ActionLoopback
            action = ActionLoopback.get_instance()
            if action is None:
                return {"ok": False, "error": "动作闭环不可用"}
            ar = action.execute_action({"name": "probe_file", "backend": "physical"})
            return {
                "ok": bool(ar.get("ok")),
                "env_changed": ar.get("env_changed"),
                "env": ar.get("env"),
                "detail": ar.get("outcome"),
            }
        return _handler

    def _make_look_handler(self) -> Callable:
        def _handler(args: Dict[str, Any]) -> Dict[str, Any]:
            from common.L4_0_engines.cognitive.virtual_screen_hud import (
                VirtualScreenReaderHud,
            )
            vs = VirtualScreenReaderHud.get_instance()
            if vs is None:
                return {"ok": False, "error": "虚拟屏不可用"}
            perception = (args or {}).get("perception")
            if not isinstance(perception, dict):
                perception = {}
            perception["_read_request"] = {"source": "consciousness_spontaneous"}
            try:
                meta = vs.read_if_requested(perception)
                return {
                    "ok": bool(meta.get("ok")),
                    "mode": meta.get("mode"),
                    "source": meta.get("source"),
                    "meta": meta,
                    "vision": perception.get("vision"),
                }
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("自发看失败(降级): %s", e)
                return {"ok": False, "error": str(e)[:80]}
        return _handler

    # ── 分发执行 ──

    def execute(self, name: str,
                args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._call_stats["execute"] += 1
        if not self.ok:
            return {"ok": False, "error": self.failed_reason or "注册表不可用"}
        meta = self._defs.get(name)
        if meta is None:
            return {"ok": False, "error": f"未知工具: {name}"}
        if not meta.get("enabled", True):
            self._call_stats["disabled"] += 1
            return {"ok": False, "error": f"工具已禁用: {name}"}
        # 节流
        throttle_ms = float(meta.get("throttle_ms", 0))
        if throttle_ms > 0:
            now = time.time()
            last = self._last_called.get(name, 0.0)
            if (now - last) * 1000 < throttle_ms:
                self._call_stats["throttled"] += 1
                return {"ok": False, "error": "节流中", "throttled": True}
            self._last_called[name] = now
        handler = self._handlers.get(name)
        if handler is None:
            return {"ok": False, "error": f"工具无 handler: {name}"}
        try:
            result = dict(handler(args or {}) or {})
            result["tool"] = name
            self._call_stats["ok" if result.get("ok") else "fail"] += 1
            return result
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("工具 %s 执行失败(降级): %s", name, e)
            self._call_stats["fail"] += 1
            return {"ok": False, "error": str(e)[:80]}

    def register(self, name: str, handler: Callable, **meta) -> None:
        """运行时动态注册（扩展点；配置驱动优先）"""
        self._defs[name] = {
            "handler": "custom",
            "whitelist": bool(meta.get("whitelist", False)),
            "safe": bool(meta.get("safe", False)),
            "enabled": True,
            "throttle_ms": float(meta.get("throttle_ms", 0)),
        }
        self._handlers[name] = handler
        if not self.ok:
            self.ok = True
            self.failed_reason = None
        logger.info("工具注册表动态注册: %s", name)

    # ── 查询 ──

    def is_whitelisted(self, name: str) -> bool:
        meta = self._defs.get(name)
        return bool(meta and meta.get("whitelist", False))

    def tools(self) -> List[str]:
        return [n for n, m in self._defs.items() if m.get("enabled", True)]

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "ActionRegistry (Phase 10-补丁 P0-1)",
            "ok": self.ok,
            "enabled": self.enabled,
            "tools": {
                n: {k: m.get(k) for k in (
                    "handler", "whitelist", "safe", "enabled", "throttle_ms",
                )}
                for n, m in self._defs.items()
            },
            "failed_reason": self.failed_reason,
            "call_stats": dict(self._call_stats),
        }


__all__ = ["ActionRegistry"]

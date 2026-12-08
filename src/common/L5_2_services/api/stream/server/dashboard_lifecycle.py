# -*- coding: utf-8 -*-
"""dashboard_lifecycle — P990 统一组件生命周期管理器受控管理路由

沿本项目既有路由多模块模式：从 stream_server_core import app 并在
import 时注册 @app.route，dashboard.py 顶部 import 本模块完成装载。

配置化启用（P363）：configs/systems/lifecycle.yaml 的 lifecycle.enabled=false
时本模块不注册任何路由（import 即跳过注册）。

路由：
  GET  /api/lifecycle/status              管理器构造状态/快照/内存闸门事件
  POST /api/lifecycle/acquire/<component> 受控 acquire（返回前后 entry 状态）
  POST /api/lifecycle/release/<component>  受控 release（返回前后 entry 状态）
"""
import logging

from flask import jsonify

from common.L4_0_engines.api.core_modules.stream_server_core import (
    _get_orchestrator, app)
from common.L1_0_definitions.brand import get_logger

logger = get_logger("dashboard_lifecycle")

# ── 配置化启用闸门（P363）────────────────────────────────────────
_enabled = False
_prefix = "/api/lifecycle"
try:
    from common.L3_0_base.config.config_router import load_yaml_config
    _lcfg = load_yaml_config("lifecycle") or {}
    _lifecycle = _lcfg.get("lifecycle", _lcfg)
    _enabled = bool(_lifecycle.get("enabled", False))
except Exception as e:  # noqa: BLE001
    logger.error("[P990] lifecycle 配置加载失败，HTTP API 不注册: %s", e)


def _mgr():
    """取运行中管理器实例；未构造返回 None。"""
    orch = _get_orchestrator()
    if orch is None:
        return None
    try:
        return orch.get_lifecycle_manager()
    except Exception:  # noqa: BLE001
        return None


def _entry_snapshot(mgr, component: str) -> dict:
    """从管理器内部 entries 表取单个组件状态。"""
    try:
        entries = getattr(mgr, "_entries", {})
        e = entries.get(component)
        if e is None:
            return {"known": False}
        return {
            "known": True,
            "state": e.state,
            "ref_count": e.ref_count,
            "instance_id": e.instance_id,
            "policy": e.policy,
            "pinned": e.pinned,
            "bytes_estimate": e.bytes_estimate,
        }
    except Exception:  # noqa: BLE001
        return {"known": False, "error": "read_failed"}


if _enabled:

    @app.route(f"{_prefix}/status", methods=["GET"])
    def p990_lifecycle_status():
        """管理器构造状态 + snapshot + 内存闸门事件计数。"""
        try:
            mgr = _mgr()
            if mgr is None:
                # 未构造也返回 200（不要 500）
                return jsonify({
                    "constructed": False,
                    "enabled": _enabled,
                    "note": "orchestrator run_forever 未触发水位块，管理器尚未懒构造",
                }), 200
            snap = mgr.snapshot()
            return jsonify({
                "constructed": True,
                "enabled": mgr.is_enabled(),
                "offloader_present": mgr.get_offloader() is not None,
                "snapshot": snap,
            }), 200
        except Exception as e:  # noqa: BLE001
            logger.exception("[P990] lifecycle status 异常")
            return jsonify({"error": str(e)}), 500

    @app.route(f"{_prefix}/acquire/<component>", methods=["POST"])
    def p990_lifecycle_acquire(component: str):
        """受控 acquire：返回动作前后 entry 状态。"""
        try:
            mgr = _mgr()
            if mgr is None:
                return jsonify({"error": "lifecycle_manager 未初始化"}), 503
            before = _entry_snapshot(mgr, component)
            inst = mgr.acquire(component)
            after = _entry_snapshot(mgr, component)
            return jsonify({
                "status": "ok",
                "component": component,
                "before": before,
                "after": after,
                "instance_type": type(inst).__name__ if inst is not None else None,
            }), 200
        except Exception as e:  # noqa: BLE001
            logger.exception("[P990] lifecycle acquire 异常")
            return jsonify({"error": str(e), "component": component}), 500

    @app.route(f"{_prefix}/release/<component>", methods=["POST"])
    def p990_lifecycle_release(component: str):
        """受控 release：返回动作前后 entry 状态。"""
        try:
            mgr = _mgr()
            if mgr is None:
                return jsonify({"error": "lifecycle_manager 未初始化"}), 503
            before = _entry_snapshot(mgr, component)
            mgr.release(component)
            after = _entry_snapshot(mgr, component)
            return jsonify({
                "status": "ok",
                "component": component,
                "before": before,
                "after": after,
            }), 200
        except Exception as e:  # noqa: BLE001
            logger.exception("[P990] lifecycle release 异常")
            return jsonify({"error": str(e), "component": component}), 500

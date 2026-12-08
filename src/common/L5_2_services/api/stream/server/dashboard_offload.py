# -*- coding: utf-8 -*-
from __future__ import annotations
"""dashboard_offload — P777 offload 磁盘换出/换入受控管理路由

沿本项目既有路由多模块模式：本模块从 stream_server_core import app 并在
import 时注册 @app.route，dashboard.py 顶部 import 本模块完成装载。

配置化启用（P363）：configs/systems/offload_scheduler.yaml 的
http_api.enabled=false 时本模块不注册任何路由（import 即跳过注册）。

路由：
  POST /api/offload/swap_out/<component>   受控换出（pinned/已换出/未知校验）
  POST /api/offload/swap_in/<component>    受控换入（未换出拒绝）
  GET  /api/offload/status                 水位/已换出/pinned 数/候选池/累计次数
"""
import logging

from flask import jsonify

from common.L4_0_engines.api.core_modules.stream_server_core import (
    _get_orchestrator, app)
from common.L1_0_definitions.brand import get_logger

logger = get_logger("dashboard_offload")

# ── 配置化启用闸门（P363）────────────────────────────────────────
_enabled = False
_prefix = "/api/offload"
try:
    from common.L3_0_base.config.config_router import load_yaml_config
    _ocfg = load_yaml_config("offload_scheduler") or {}
    _http = (_ocfg.get("offload_scheduler") or {}).get("http_api") or {}
    _enabled = bool(_http.get("enabled", False))
    _prefix = _http.get("prefix", _prefix)
except Exception as e:  # noqa: BLE001
    logger.error("[P777] offload_scheduler 配置加载失败，HTTP API 不注册: %s", e)


def _scheduler():
    """取运行中调度器实例；未构造返回 None。"""
    orch = _get_orchestrator()
    if orch is None:
        return None
    try:
        return orch.get_offload_scheduler()
    except Exception:  # noqa: BLE001
        return None


def _now_iso() -> str:
    import datetime
    return datetime.datetime.now().isoformat(timespec="seconds")


def _swap_out_eligible(s, component: str):
    """[P1038] 换出前置只读判定，返回 (eligible: bool, reason: str|None)。

    未注册 / 无可解析实例 / 非 nn.Module 在进入调度器换出处理前直接拒绝，
    避免内部抛 AttributeError 再兜底 409 产生无效异常日志。全部只读、异常降级。
    """
    inst = None
    registered = False
    try:
        inst = s._resolve_instance(component)
    except Exception:  # noqa: BLE001
        inst = None
    try:
        registry_get = getattr(s._registry, "get", None)
        if callable(registry_get):
            registered = registry_get(component) is not None
    except Exception:  # noqa: BLE001
        registered = False
    cands: set = set()
    try:
        cands = s._collect_candidate_names()
    except Exception:  # noqa: BLE001
        cands = set()
    if inst is None and not registered and component not in cands:
        return False, "组件未注册/未知"
    if inst is not None and not hasattr(inst, "named_parameters"):
        return False, "非 nn.Module，不可换出"
    return True, None


if _enabled:

    @app.route(f"{_prefix}/swap_out/<component>", methods=["POST"])
    def p777_offload_swap_out(component: str):
        """受控换出。校验：非 pinned、非已换出、存在可实例化。"""
        try:
            s = _scheduler()
            if s is None:
                # [P1038-D2] 未装配属可预期前置条件，非服务端故障 → 409 显式空态
                return jsonify({"phase": "building", "ready": False,
                                "error": "offload_scheduler 未初始化（启动装配窗口）",
                                "component": component}), 409
            if component in getattr(s, "_pinned", set()):
                return jsonify({"error": "组件在 pinned 名单，禁止换出",
                                "component": component}), 409
            off = s.offloaded_components()
            if component in off:
                return jsonify({"error": "组件已换出（幂等）",
                                "component": component,
                                "offloaded": list(off)}), 200
            # [P1038] 前置短路：未注册/无实例/非 nn.Module 直接 409，不进入换出处理
            eligible, reject_reason = _swap_out_eligible(s, component)
            if not eligible:
                return jsonify({"error": f"swap_out 未执行（{reject_reason}）",
                                "component": component}), 409
            import psutil
            avail_mb = psutil.virtual_memory().available / (1024 * 1024)
            n = s.swap_out(component, tick=0, avail_mb=avail_mb)
            if not n:
                return jsonify({"error": "swap_out 未执行（无可抽取参数/降级保留驻留）",
                                "component": component}), 409
            return jsonify({"status": "ok", "component": component,
                            "bytes": n}), 200
        except Exception as e:  # noqa: BLE001
            logger.exception("[P777] swap_out 受控调用异常")
            return jsonify({"error": str(e)}), 500

    @app.route(f"{_prefix}/swap_in/<component>", methods=["POST"])
    def p777_offload_swap_in(component: str):
        """[P794] 受控换入（异步化：校验通过立即 202，后台线程执行）。

        幂等语义：未换出/活跃 → 409；换入进行中 → 409。
        同步 handler 不适用大组件（4.29GB 反量化+copy_ ~180s 会超时断开）。"""
        import threading
        try:
            s = _scheduler()
            if s is None:
                # [P1038-D2] 未装配属可预期前置条件，非服务端故障 → 409 显式空态
                return jsonify({"phase": "building", "ready": False,
                                "error": "offload_scheduler 未初始化（启动装配窗口）",
                                "component": component}), 409
            off = s.offloaded_components()
            if component not in off:
                return jsonify({"error": "组件未换出（活跃或未知）",
                                "component": component,
                                "offloaded": list(off)}), 409
            # pending 生命周期
            pend = getattr(s, "_swap_in_pending", None)
            if pend:
                return jsonify({"error": "换入进行中",
                                "pending": pend}), 409

            def _run():
                try:
                    s._swap_in_pending = component
                    ok = s.swap_in(component, tick=0)
                    s._swap_in_last = {
                        "component": component,
                        "ok": bool(ok),
                        "bytes": None if not ok else "done",
                        "error": None if ok else "swap_in returned False",
                        "at": _now_iso(),
                    }
                except Exception as e:  # noqa: BLE001
                    s._swap_in_last = {
                        "component": component, "ok": False, "bytes": None,
                        "error": str(e), "at": _now_iso(),
                    }
                    logger.exception("[P794] 后台 swap_in 异常")
                finally:
                    s._swap_in_pending = None

            t = threading.Thread(target=_run, daemon=True, name="p794_swap_in")
            t.start()
            return jsonify({"status": "accepted", "component": component,
                            "pending": True}), 202
        except Exception as e:  # noqa: BLE001
            logger.exception("[P777] swap_in 受控调用异常")
            return jsonify({"error": str(e)}), 500

    @app.route(f"{_prefix}/status", methods=["GET"])
    def p777_offload_status():
        """水位/已换出/pinned 数/候选池/累计次数。

        三态契约（[P1038-D2]，对齐 ping vs_phase building/ready 口径）：
          ready/disabled/unavailable/building 均为可预期空态或就绪态，HTTP 200，
          由 phase + ready + enabled + reason 显式披露；仅 handler 内部未捕获异常才 500。
          未装配/已禁用/目录缺失不再返回无意义 503。
        """
        try:
            orch = _get_orchestrator()
            body = {
                "phase": "building", "ready": False, "enabled": False,
                "reason": "orchestrator not wired yet",
                "watermark_gb": None, "avail_gb": None, "offloaded": [],
                "pinned_count": 0, "candidate_pool_size": 0,
                "swap_out_count": 0, "swap_in_count": 0,
                "swap_in_pending": None, "swap_in_last": None,
            }
            if orch is None:
                return jsonify(body), 200

            view_fn = getattr(orch, "get_offload_status_view", None)
            if callable(view_fn):
                view = view_fn()
            else:  # 兼容未带视图方法的替代编排器：回退只读访问
                s = _scheduler()
                view = {"phase": "ready" if s is not None else "building",
                        "ready": s is not None,
                        "enabled": bool(getattr(s, "enabled", False)),
                        "reason": None, "scheduler": s}
            s = view.get("scheduler")
            body.update({
                "phase": view.get("phase", "building"),
                "ready": bool(view.get("ready", False)),
                "enabled": bool(view.get("enabled", False)),
                "reason": view.get("reason"),
            })
            if view.get("phase") == "ready" and s is not None:
                import psutil
                avail_gb = round(psutil.virtual_memory().available / (1024 ** 3), 2)
                cands = []
                try:
                    cands = s._collect_candidate_names()
                except Exception as e:
                    logger.debug("p777_offload_status 操作失败: %s", e)
                body.update({
                    "watermark_gb": getattr(s, "watermark_gb", None),
                    "avail_gb": avail_gb,
                    "offloaded": list(s.offloaded_components()),
                    "pinned_count": len(getattr(s, "_pinned", set())),
                    "candidate_pool_size": len(cands),
                    "swap_out_count": len(getattr(s, "swap_out_events", [])),
                    "swap_in_count": len(getattr(s, "swap_in_events", [])),
                    "swap_in_pending": getattr(s, "_swap_in_pending", None),
                    "swap_in_last": getattr(s, "_swap_in_last", None),
                })
            return jsonify(body), 200
        except Exception as e:  # noqa: BLE001
            logger.exception("[P777] offload status 异常")
            return jsonify({"error": str(e)}), 500

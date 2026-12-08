# -*- coding: utf-8 -*-
"""
热更新 API 路由注册（Flask 版，P488 打通）

背景：hot-reload 原实现为 FastAPI APIRouter（common/L4_0_engines/infra/hot_reload/hot/update/api.py），
而系统 web 服务是 Flask（stream 壳 + _start_flask），两套不兼容 → /api/hot-reload/* 从未在 Flask 上可用
（运行实测 404，规则 P"enabled 存在≠真实装配"案例）。

本模块在 Flask app 上注册 /api/hot-reload/* 端点，复用 HotUpdateAPIService 的方法（不重复造轮子）。
"""
import logging

logger = logging.getLogger(__name__)


def _get_hot_service():
    """惰性获取热更新服务实例（未初始化则初始化，失败降级）"""
    try:
        from common.L4_0_engines.infra.hot_reload.hot.update.api import (
            hot_update_api_service,
            initialize_hot_update_api,
        )
        if not hot_update_api_service.is_initialized:
            initialize_hot_update_api()
        return hot_update_api_service
    except Exception as e:  # noqa: BLE001 — L8 旁路：初始化失败仅降级，不阻断 web 启动
        logger.warning("[P488] 热更新服务初始化失败(降级，/api/hot-reload 返回未就绪): %s", e)
        return None


def register_hot_reload_routes(app):
    """将 /api/hot-reload/* 路由注册到 Flask app（复用 HotUpdateAPIService 方法）"""
    from flask import jsonify

    @app.route("/api/hot-reload/status", methods=["GET"])
    def hr_status():
        svc = _get_hot_service()
        if svc is None:
            return jsonify({"initialized": False, "error": "热更新服务未就绪"}), 503
        try:
            return jsonify(svc.get_status())
        except Exception as e:  # noqa: BLE001
            return jsonify({"initialized": True, "error": f"状态读取失败: {e}"}), 200

    @app.route("/api/hot-reload/module/<module_name>", methods=["POST"])
    def hr_reload_module(module_name):
        svc = _get_hot_service()
        if svc is None:
            return jsonify({"success": False, "error": "热更新服务未就绪"}), 503
        r = svc.reload_module(module_name)
        return jsonify(r), (400 if not r.get("success") else 200)

    @app.route("/api/hot-reload/all", methods=["POST"])
    def hr_reload_all():
        svc = _get_hot_service()
        if svc is None:
            return jsonify({"success": False, "error": "热更新服务未就绪"}), 503
        r = svc.reload_all_modules()
        return jsonify(r), (400 if not r.get("success") else 200)

    @app.route("/api/hot-reload/rollback/<module_name>", methods=["POST"])
    def hr_rollback(module_name):
        svc = _get_hot_service()
        if svc is None:
            return jsonify({"success": False, "error": "热更新服务未就绪"}), 503
        r = svc.rollback_module(module_name)
        return jsonify(r), (400 if not r.get("success") else 200)

    @app.route("/api/hot-reload/monitor/<module_name>", methods=["POST"])
    def hr_monitor(module_name):
        svc = _get_hot_service()
        if svc is None:
            return jsonify({"success": False, "error": "热更新服务未就绪"}), 503
        r = svc.monitor_module(module_name)
        return jsonify(r), (400 if not r.get("success") else 200)

    @app.route("/api/hot-reload/history", methods=["GET"])
    def hr_history():
        svc = _get_hot_service()
        if svc is None:
            return jsonify({"history": []}), 503
        try:
            status = svc.get_status()
            history = status.get("module_reloader", {}).get("reload_history", [])
            return jsonify({"history": history})
        except Exception as e:  # noqa: BLE001
            return jsonify({"history": [], "error": f"历史读取失败: {e}"}), 200

    logger.info("[P488] 热更新 API 路由已注册: /api/hot-reload/status, /module/<name>, /all, /rollback/<name>, /monitor/<name>, /history")
    return app

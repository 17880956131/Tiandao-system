# -*- coding: utf-8 -*-
"""
天道聊天后端 — Worker 路由 Blueprint
================================================
worker_routes: 分布式 Worker 相关 API 路由

提取自 chat.py（P168 长文件拆分，2026-09-19）
"""
import logging
import time
from flask import Blueprint, request, jsonify

from common.L2_0_tools.path.canon import path_canon

_logger = logging.getLogger(__name__)

worker_bp = Blueprint("worker", __name__)

# [P557] P168 拆分时丢失的模块级会话表（原 chat.py 全局），注册/心跳/状态共用
_WORKER_SESSIONS: dict = {}

@worker_bp.route("/api/worker/register", methods=["POST"])
def api_worker_register():
    """Worker 注册（跨网 HTTP 模式）"""
    try:
        data = request.get_json(force=True)
        node_id = data.get("node_id", "unknown")
        device = data.get("device", {})
        capabilities = data.get("capabilities", [])

        _WORKER_SESSIONS[node_id] = {
            "device": device,
            "capabilities": capabilities,
            "last_seen": time.time(),
            "transport": "http",
        }

        logging.getLogger(__name__).info("Worker HTTP 注册: %s", node_id)
        return jsonify({
            "ok": True,
            "node_id": node_id,
            "message": "registered",
            "timestamp": int(time.time() * 1000),
        })
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/worker/register 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "register failed"}), 500


@worker_bp.route("/api/worker/heartbeat", methods=["POST"])
def api_worker_heartbeat():
    """Worker 心跳（跨网 HTTP 模式）"""
    try:
        data = request.get_json(force=True)
        node_id = data.get("node_id")
        if node_id in _WORKER_SESSIONS:
            _WORKER_SESSIONS[node_id]["last_seen"] = time.time()

        pending = []
        return jsonify({
            "ok": True,
            "node_id": node_id,
            "pending_tasks": pending,
            "timestamp": int(time.time() * 1000),
        })
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/worker/heartbeat 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "heartbeat failed"}), 500


@worker_bp.route("/api/worker/result", methods=["POST"])
def api_worker_result():
    """Worker 上报任务结果（跨网 HTTP 模式）"""
    try:
        data = request.get_json(force=True)
        node_id = data.get("node_id")
        task_id = data.get("task_id")
        result = data.get("result", {})

        logging.getLogger(__name__).info("Worker HTTP 结果: %s task=%s", node_id, task_id)
        return jsonify({"ok": True, "received": True})
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/worker/result 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "result failed"}), 500


@worker_bp.route("/api/worker/status", methods=["GET"])
def api_worker_status():
    """查看当前在线 Worker 列表"""
    workers = []
    now = time.time()
    for node_id, info in _WORKER_SESSIONS.items():
        if now - info["last_seen"] < 60:
            workers.append({
                "node_id": node_id,
                "transport": info.get("transport", "unknown"),
                "capabilities": info.get("capabilities", []),
                "last_seen": int(info["last_seen"]),
            })
    return jsonify({"ok": True, "workers": workers, "count": len(workers)})


# ═══════════════════════════════════════════
# 模型仓库（手机智能体框架专项 2026-08-20，HF 模型卡模式）
#   GET /api/models              → 模型目录（含算力需求 compute_req）
#   GET /api/models/<id>/manifest → 单模型文件清单（SHA256）
#   GET /api/models/<id>/download?file=xx → 模型文件下载（白名单防穿越）
# 仓库：data/model_repo/<model_id>/manifest.json + files/<file>
# 硬约束：L8（缺失如实 404）/ 白名单 / 全本地零公网（L12）
# ═══════════════════════════════════════════
_MODEL_REPO_DIR = str(path_canon.project_root / "data" / "model_repo")


def _model_manifest_path(model_id: str) -> str:
    """模型 manifest 路径（id 白名单：字母数字下划线横线点号，禁止 .. 与路径分隔符，防穿越）"""
    if not model_id or not all(c.isalnum() or c in "_-." for c in model_id):
        return ""
    if ".." in model_id or "/" in model_id or "\\" in model_id:
        return ""
    return os.path.join(_MODEL_REPO_DIR, model_id, "manifest.json")



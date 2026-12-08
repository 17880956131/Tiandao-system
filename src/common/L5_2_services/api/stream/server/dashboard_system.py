# -*- coding: utf-8 -*-
"""dashboard_system — 系统能力清单 + 目录审批动作路由组（[P561 2026-10-07 审计修复]）

批 2 审计新增：/api/system/capabilities、/api/approve/<id>、/api/reject/<id>、
/api/restore/<version>。
遵循既有拆分模式（dashboard_extended / dashboard_camera）：import app 后模块级
@app.route 注册，dashboard.py 顶部 import 本模块完成装载；本模块不反向 import
dashboard（避免循环依赖）。
"""
from __future__ import annotations
import logging

from flask import jsonify, request

from common.L4_0_engines.api.core_modules.stream_server_core import app

logger = logging.getLogger("dashboard_system")


@app.route('/api/system/capabilities')
def system_capabilities():
    """SystemBridge 能力清单（system_bridge.js 动态拉取 action 映射）

    动作以现有 system 端点为限，不编造未实现动作。
    """
    actions = {
        "ping": "系统心跳",
        "status": "系统状态",
        "overview": "系统总览",
        "verify": "集成验证",
        "topology": "拓扑视图",
        "pipeline": "流水线诊断",
        "camera": "摄像头状态",
    }
    return jsonify({"ok": True, "data": actions})


@app.route('/api/approve/<approval_id>', methods=['POST'])
def approval_approve(approval_id):
    """目录审批通过（directory_management.html 批准动作）"""
    return _approval_action(approval_id, "approved")


@app.route('/api/reject/<approval_id>', methods=['POST'])
def approval_reject(approval_id):
    """目录审批拒绝（directory_management.html 拒绝动作）"""
    return _approval_action(approval_id, "rejected")


@app.route('/api/restore/<version>', methods=['POST'])
def directory_restore(version):
    """目录版本恢复（directory_management.html 恢复动作）

    说明：后端目录版本管理当前无持久化存储，动作仅受理并记录，不假装已恢复。
    """
    logger.info("[directory] restore 受理 version=%s", version)
    return jsonify({
        "ok": True,
        "message": "恢复请求已受理（后端暂无目录版本持久化）",
    })


def _approval_action(approval_id, action):
    """统一审批动作处理：记录 + 受理；审批持久化后端缺失时如实说明"""
    payload = request.get_json(silent=True) or {}
    approver = payload.get("approver", "unknown")
    logger.info("[approval] %s id=%s approver=%s", action, approval_id, approver)
    return jsonify({
        "ok": True,
        "message": f"审批已受理（{action}；后端暂无审批持久化存储）",
    })


# ─── 批 3：如实占位路由（避免前端 404；功能后端未实现时返回明确状态，不编造） ───

@app.route('/api/update/apk_manifest')
def apk_manifest_placeholder():
    """APK 更新清单（mobile apk_update_service.dart 调用）

    说明：后端从未实现 OTA 更新能力，如实返回未启用状态。
    """
    return jsonify({
        "ok": True,
        "enabled": False,
        "message": "OTA 更新未启用（后端无更新服务）",
        "version": None,
    })


@app.route('/api/update/apk_download')
def apk_download_placeholder():
    """APK 下载（mobile apk_update_service.dart 调用）

    说明：后端无 OTA 更新服务，如实返回未启用状态。
    """
    return jsonify({
        "ok": False,
        "enabled": False,
        "message": "OTA 更新未启用（后端无更新服务）",
    })


@app.route('/api/cognitive/execute', methods=['POST'])
def cognitive_execute_placeholder():
    """认知执行（hud_monitor.html 调用）

    说明：认知执行引擎未完善，如实返回未启用状态。
    """
    return jsonify({
        "ok": False,
        "reason": "认知执行引擎未启用",
    })


@app.route('/api/learn/clarify', methods=['POST'])
def learn_clarify_placeholder():
    """学习澄清（前端学习组件调用）

    说明：学习引擎未完善，如实返回未启用状态。
    """
    return jsonify({
        "ok": False,
        "reason": "学习引擎未启用",
    })


# ─── 批 4：统一 UI 数据源（审计任务 #67：一套图形界面数据，三端拉取渲染） ───

@app.route('/api/ui/config')
def ui_config():
    """统一 UI 配置数据源（mobile/web/desktop 启动时拉取）

    一套设计 token（颜色/圆角）+ 三端模块清单与状态。
    三端统一从本端点取参渲染界面；未接线端如实标注进度，不冒充已生效。
    """
    colors = {
        "primary": "#4F6BFF",
        "primary_hover": "#3B55E0",
        "bg": "#0F1420",
        "panel": "#171E2E",
        "text": "#E8ECF4",
        "text_dim": "#8A94A8",
        "success": "#2ECC71",
        "warning": "#F5B041",
        "danger": "#E74C3C",
        "accent": "#00E5FF",
        "radius": "8px",
    }
    modules = {
        "mobile": {
            "home": {"enabled": True, "status": "active"},
            "workspace": {"enabled": True, "status": "partial",
                          "note": "2 个占位（让核心干活/精炼上传）"},
            "perception": {"enabled": True, "status": "active"},
            "profile": {"enabled": True, "status": "active"},
            "update": {"enabled": False, "status": "unavailable",
                       "note": "后端无 OTA 更新服务"},
        },
        "web": {
            "console": {"enabled": True, "status": "active"},
            "camera": {"enabled": True, "status": "active"},
            "hud": {"enabled": True, "status": "partial", "note": "认知执行未启用"},
            "training_dashboard": {"enabled": True, "status": "active"},
            "perception_dashboard": {"enabled": True, "status": "active"},
            "directory": {"enabled": True, "status": "partial", "note": "审批无持久化"},
            "sysdash": {"enabled": True, "status": "active"},
        },
        "desktop": {
            "shell": {"enabled": True, "status": "active", "note": "Electron 壳复用 web"},
            "pet": {"enabled": True, "status": "active"},
        },
    }
    return jsonify({
        "ok": True,
        "colors": colors,
        "modules": modules,
        "updated": "2026-10-07",
        "note": "web 已接线 CSS 变量；mobile/desktop 需 Flutter 主题/Electron 壳接入（待办）",
    })

# -*- coding: utf-8 -*-
r"""用户账号 REST 端点 — 手机端账号注册/登录/找回密码

复用 common.L5_2_services.api.user_auth 的 UserAuth（SQLite 实名账号体系）。

端点（2026-08-21 重构：手机号=账号 + 身份证=唯一标识）：
  POST /api/user/register        phone + id_card + password (+nickname) → 创建账号 + 用户 token
                                  身份证已存在账号 + 密码一致 → 追加新手机号到原账号（合并通话内容）
  POST /api/user/login           phone + password → 用户 token
  POST /api/user/reset_password  id_card + phone + new_password → 重置 + 注销全部会话
  POST /api/user/logout          Bearer 用户token → 注销当前会话
  GET  /api/user/me              Bearer 用户token → 返回当前用户信息

手机端流程：注册/登录拿用户token → 再调 /api/device/register 换设备token
（设备 token 用于念头协议，用户 token 用于账号体系，两级分离。）
"""
from __future__ import annotations

from flask import request, jsonify

from common.L5_2_services.api.stream.server_core import app, _server_logger
from common.L5_2_services.api.user_auth import UserAuth

logger = _server_logger


def _extract_bearer() -> str:
    auth = request.headers.get("Authorization", "")
    return auth[7:] if auth.startswith("Bearer ") else auth


@app.route("/api/user/register", methods=["POST"])
def user_register():
    """注册账号：phone + id_card + password (+nickname) → 用户 token

    换号合并：身份证号已存在账号 + 密码一致 → 追加新手机号到原账号
    （通话内容按 user_id 聚合，自动合并）。
    """
    data = request.get_json(silent=True) or {}
    phone = str(data.get("phone") or "").strip()
    id_card = str(data.get("id_card") or "").strip()
    password = str(data.get("password") or "")
    nickname = str(data.get("nickname") or "").strip()

    if not phone or not id_card or not password:
        return jsonify({"ok": False, "error": "手机号、身份证号、密码均为必填"}), 400

    result = UserAuth.register(phone, id_card, password, nickname)
    if not result.get("ok"):
        return jsonify({"ok": False, "error": result.get("error", "注册失败")}), 409

    return jsonify({
        "ok": True,
        "user": result["user"],
        "token": result["token"],
        "cognitive": result.get("cognitive", {}),
        "merged": result.get("merged", False),
        "new_account": result.get("new_account", False),
    })


@app.route("/api/user/login", methods=["POST"])
def user_login():
    """登录账号：phone + password → 用户 token"""
    data = request.get_json(silent=True) or {}
    phone = str(data.get("phone") or "").strip()
    password = str(data.get("password") or "")
    device_type = str(data.get("device_type") or "mobile")

    if not phone or not password:
        return jsonify({"ok": False, "error": "手机号和密码为必填"}), 400

    result = UserAuth.login(phone, password, device_type=device_type)
    if not result.get("ok"):
        return jsonify({"ok": False, "error": result.get("error", "登录失败")}), 401

    return jsonify({
        "ok": True,
        "user": result["user"],
        "token": result["token"],
        "cognitive": result.get("cognitive", {}),
    })


@app.route("/api/user/reset_password", methods=["POST"])
def user_reset_password():
    """忘记密码：身份证号 + 任一已绑手机号 + 新密码 → 重置 + 注销全部会话"""
    data = request.get_json(silent=True) or {}
    id_card = str(data.get("id_card") or "").strip()
    phone = str(data.get("phone") or "").strip()
    new_password = str(data.get("new_password") or "")

    if not id_card or not phone or not new_password:
        return jsonify({"ok": False, "error": "身份证号、手机号、新密码均为必填"}), 400

    result = UserAuth.reset_password(id_card, phone, new_password)
    if not result.get("ok"):
        return jsonify({"ok": False, "error": result.get("error", "重置失败")}), 409

    return jsonify({"ok": True})


@app.route("/api/user/logout", methods=["POST"])
def user_logout():
    """注销当前会话"""
    token = _extract_bearer()
    if not token:
        return jsonify({"ok": False, "error": "缺少 token"}), 401
    UserAuth.logout(token)
    return jsonify({"ok": True})


@app.route("/api/user/me", methods=["GET"])
def user_me():
    """当前用户信息（token 有效性校验）"""
    token = _extract_bearer()
    if not token:
        return jsonify({"ok": False, "error": "缺少 token"}), 401
    user = UserAuth.verify_token(token)
    if not user:
        return jsonify({"ok": False, "error": "token 无效或已过期"}), 401
    return jsonify({"ok": True, "user": user})


# ═══════════════════════════════════════════════════════════════
# [P557] 统一 API 网关 — /api/auth/* 兼容别名
# ---------------------------------------------------------------
# web 端历史路径（auth_ui.js 调用 /api/auth/login|register|logout|logout_all|me）
# 与 /api/user/* 指向同一 UserAuth 逻辑，使 7860 成为唯一认证入口，
# 不再依赖 5050 chat app 的 /api/auth/*（5050 已退役）。
# 注：Flask @app.route 为静态装饰注册，别名固定启用；
#     如需摘除请删除下方路由装饰（unified_gateway.yaml auth_aliases.enabled
#     为文档性标记，用于记录该能力的启用意图）。
# ═══════════════════════════════════════════════════════════════


@app.route("/api/auth/register", methods=["POST"])
def auth_register_alias():
    """[P557] /api/auth/register → 同 user_register（web 历史路径兼容）"""
    return user_register()


@app.route("/api/auth/login", methods=["POST"])
def auth_login_alias():
    """[P557] /api/auth/login → 同 user_login（web 历史路径兼容）"""
    return user_login()


@app.route("/api/auth/logout", methods=["POST"])
def auth_logout_alias():
    """[P557] /api/auth/logout → 同 user_logout（web 历史路径兼容）"""
    return user_logout()


@app.route("/api/auth/logout_all", methods=["POST"])
def auth_logout_all_alias():
    """[P557] 注销全部会话（chat.py api_logout_all 收敛：UserAuth.logout_all）"""
    token = _extract_bearer()
    if not token:
        return jsonify({"ok": False, "error": "缺少 token"}), 401
    return jsonify(UserAuth.logout_all(token))


@app.route("/api/auth/me", methods=["GET"])
def auth_me_alias():
    """[P557] /api/auth/me → 同 user_me（web 历史路径兼容）"""
    return user_me()

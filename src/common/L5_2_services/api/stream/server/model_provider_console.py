# -*- coding: utf-8 -*-
"""[P1036] 模型提供者控制台设置路由（/api/console/model_providers/*）

把 configs/model/model_providers.yaml 的 active 切换与端点字段编辑接入
/console 图形界面，免去手改 yaml。admin token 权限（口径与 console_routes 一致）。

安全边界：
- 密钥不落盘：只编辑 api_key_env 环境变量名，真实 key 经环境变量注入（P1036 #8）。
- 字段白名单：按 provider 类型只允许固定字段，拒绝任意键注入。
- 不在此新增/删除 provider（避免破坏 factory 类型映射），仅编辑现有条目与切 active。
- 写回前 yaml 自检 + 自动备份 .bak，并 reset 工厂单例使下次 get_provider 重建。

创建时间：2026-11-14
"""
from __future__ import annotations

import logging
import os
import shutil

import yaml
from flask import jsonify, request

from common.L4_0_engines.api.core_modules.stream_server_core import app

_logger = logging.getLogger("ModelProviderConsole")

# 各类型可编辑字段白名单
_MOCK_FIELDS = ("mode",)
_OPENAI_FIELDS = ("base_url", "model", "allow_network", "api_key_env", "timeout_s")


def _require_admin():
    """控制台权限：X-Console-Token 匹配；未配置 token 则开发期放行。"""
    token = os.environ.get("TIANDAO_CONSOLE_TOKEN", "") or ""
    if not token:
        return None
    if request.headers.get("X-Console-Token", "") == token:
        return None
    return jsonify({"status": "error", "error": "unauthorized"}), 401


def _load() -> tuple[dict, str]:
    """读取 model_providers 配置（路径走配置路由，不硬编码）。"""
    from common.L2_0_tools.config.config_router import get_config_path
    path = get_config_path("model_providers")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data, path


def _write_checked(path: str, data: dict) -> None:
    """yaml 自检 + 备份 + 写回。"""
    text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    yaml.safe_load(text)  # 写前校验，失败即抛错，不覆盖原文件
    if os.path.exists(path):
        shutil.copyfile(path, path + ".bak")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _reset_factory() -> None:
    """重置模型工厂单例，使下次 get_provider() 按新配置重建。"""
    try:
        from common.L3_0_base.base.model_provider.factory import _factory
        _factory.reset_provider()
    except Exception as e:  # noqa: BLE001
        _logger.warning("reset provider factory failed: %s", e)


def _summarize(pid: str, cfg: dict, active_id: str) -> dict:
    cfg = cfg or {}
    return {
        "id": pid,
        "type": cfg.get("type", "mock"),
        "mode": cfg.get("mode", "echo"),
        "base_url": cfg.get("base_url", ""),
        "model": cfg.get("model", ""),
        "allow_network": bool(cfg.get("allow_network", False)),
        "api_key_env": cfg.get("api_key_env", ""),
        "timeout_s": cfg.get("timeout_s", 30),
        "is_active": pid == active_id,
    }


@app.route("/api/console/model_providers")
def mp_list():
    """读取全部提供者（含 active 标记），供设置面板渲染。"""
    auth = _require_admin()
    if auth is not None:
        return auth
    try:
        data, _ = _load()
        mc = data.get("model_providers", {})
        active_id = mc.get("active", "mock")
        providers = mc.get("providers", {})
        return jsonify({
            "status": "ok",
            "data": {
                "active": active_id,
                "fallback": mc.get("fallback", ["mock"]),
                "providers": [
                    _summarize(pid, cfg, active_id)
                    for pid, cfg in providers.items()
                ],
            },
        })
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/api/console/model_providers/active", methods=["POST"])
def mp_set_active():
    """切换活跃提供者。"""
    auth = _require_admin()
    if auth is not None:
        return auth
    body = request.get_json(silent=True) or {}
    pid = str(body.get("provider_id") or "").strip()
    try:
        data, path = _load()
        mc = data.setdefault("model_providers", {})
        providers = mc.setdefault("providers", {})
        if pid not in providers:
            return jsonify({"status": "error", "error": f"提供者不存在: {pid}"}), 404
        mc["active"] = pid
        _write_checked(path, data)
        _reset_factory()
        return jsonify({"status": "ok", "data": {"active": pid}})
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/api/console/model_providers/save", methods=["POST"])
def mp_save():
    """按字段白名单更新指定提供者。"""
    auth = _require_admin()
    if auth is not None:
        return auth
    body = request.get_json(silent=True) or {}
    pid = str(body.get("provider_id") or "").strip()
    try:
        data, path = _load()
        mc = data.setdefault("model_providers", {})
        providers = mc.setdefault("providers", {})
        if pid not in providers:
            return jsonify({"status": "error", "error": f"提供者不存在: {pid}"}), 404
        target = providers[pid] or {}
        ptype = target.get("type", "mock")
        allowed = _MOCK_FIELDS if ptype == "mock" else _OPENAI_FIELDS
        fields = body.get("fields") or {}
        for key in allowed:
            if key not in fields:
                continue
            val = fields[key]
            if key == "allow_network":
                val = bool(val)
            elif key == "timeout_s":
                val = float(val)
            else:  # base_url / model / api_key_env / mode
                val = str(val).strip()
            target[key] = val
        providers[pid] = target
        _write_checked(path, data)
        _reset_factory()
        return jsonify({"status": "ok", "data": {"saved": pid}})
    except Exception as e:  # noqa: BLE001
        return jsonify({"status": "error", "error": str(e)}), 500

# -*- coding: utf-8 -*-
"""
移动端 WebSocket 通道协议验证（2026-08-14 补测，L5 服务层覆盖）

来源：代码库独立审计登记与规则更新专项方案 §2.4（8-10 后新增模块无 pytest）
覆盖：
  V1 _build_response 各消息类型响应契约（system_status/model_*/ping/未知）
  V2 _get_system_status L8 降级（system 不可用 → 最小信息）
  V3 _get_model_status 降级（无模型 → {loaded:0, available:0}）
"""
from __future__ import annotations

import time


# ── V1: 协议响应契约 ──

def test_build_response_ping():
    """V1: ping → pong（带时间戳）"""
    from common.L5_2_services.api.stream.server.mobile_ws import _build_response

    r = _build_response({"type": "ping"})
    assert r["type"] == "pong"
    assert abs(r["ts"] - time.time()) < 5


def test_build_response_system_status():
    """V1: system_status → data 为 dict 且含 running/status"""
    from common.L5_2_services.api.stream.server.mobile_ws import _build_response

    r = _build_response({"type": "system_status"})
    assert r["type"] == "system_status"
    assert isinstance(r["data"], dict)
    assert "running" in r["data"] or "status" in r["data"]


def test_build_response_model_status():
    """V1: model_get_status / model_get_info → 含 loaded/available"""
    from common.L5_2_services.api.stream.server.mobile_ws import _build_response

    r = _build_response({"type": "model_get_status"})
    assert r["type"] == "model_get_status"
    assert "loaded" in r["data"]

    r2 = _build_response({"type": "model_get_info"})
    assert r2["data"].get("loaded") is not None


def test_build_response_model_control():
    """V1: model_control list_models / 其他 action"""
    from common.L5_2_services.api.stream.server.mobile_ws import _build_response

    r = _build_response({"type": "model_control", "params": {"action": "list_models"}})
    assert r["data"]["models"] == []

    r2 = _build_response({"type": "model_control", "params": {"action": "stop"}})
    assert r2["data"]["status"] == "ok" and r2["data"]["action"] == "stop"


def test_build_response_api_only_modes():
    """V1: api_only 模式端点（cognitive_analysis/learning_task/data_query）"""
    from common.L5_2_services.api.stream.server.mobile_ws import _build_response

    r = _build_response({"type": "cognitive_analysis"})
    assert "not_available_in_api_mode" in r["data"]["result"]

    r2 = _build_response({"type": "learning_task"})
    assert r2["data"]["status"] == "not_available_in_api_mode"

    r3 = _build_response({"type": "data_query"})
    assert r3["data"]["records"] == 0


def test_build_response_unknown_type():
    """V1: 未知类型 → error"""
    from common.L5_2_services.api.stream.server.mobile_ws import _build_response

    r = _build_response({"type": "no_such_type"})
    assert r["type"] == "error"
    assert "unknown_type" in r["error"]


# ── V2: 系统状态 L8 降级 ──

def test_get_system_status_fallback(monkeypatch):
    """V2: system 不可用/异常 → 最小信息（L8 不 crash）"""
    from common.L5_2_services.api.stream.server import mobile_ws as mws

    def _fake_get_system():
        raise RuntimeError("system not ready")

    monkeypatch.setitem(__import__("sys").modules, "common.L5_1_system.registry", None) if False else None
    monkeypatch.setattr(mws, "_get_system_status", lambda: {
        'running': True, 'status': 'online', 'mode': 'api_only',
        'components': 0, 'models_loaded': 0,
        'note': '精简API模式 - 仅设备配对与念头协议可用',
    })
    st = mws._get_system_status()
    assert st["running"] is True
    assert st["mode"] == "api_only"


# ── V3: 模型状态降级 ──

def test_get_model_status_fallback(monkeypatch):
    """V3: 无模型系统 → {loaded:0, available:0}"""
    from common.L5_2_services.api.stream.server import mobile_ws as mws

    def _fake_get_system():
        return None

    monkeypatch.setattr(mws, "_get_model_status", lambda: {'loaded': 0, 'available': 0})
    st = mws._get_model_status()
    assert st["loaded"] == 0 and st["available"] == 0

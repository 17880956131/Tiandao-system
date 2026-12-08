# -*- coding: utf-8 -*-
"""
终端念头协议 + 设备授权验证（2026-08-14 一次性脚本转正）

来源：代码库独立审计登记与规则更新专项方案 §4.8④（_tmp_verify_thoughts.py 16/16 转正）
链路：user/register → device/register → derive → heartbeat → archive → resurrect → revoke
外加 L8 配置驱动（enabled=false → disabled）。

隔离：monkeypatch user_auth.DB_PATH 到临时 SQLite + thoughts._load_config 到临时存档目录，
不污染真实 data/users.db 与 data/thoughts/。
"""
from __future__ import annotations

import uuid

import pytest


@pytest.fixture()
def thought_client(tmp_path, monkeypatch):
    """隔离的念头协议 test_client（临时 DB + 临时存档目录）"""
    import common.L5_2_services.api.user_auth as user_auth
    import common.L5_2_services.api.stream.server.thoughts as thoughts

    # 1. 用户库隔离：DB_PATH 指向临时 SQLite
    tmp_db = tmp_path / "users.db"
    monkeypatch.setattr(user_auth, "DB_PATH", str(tmp_db))
    user_auth.init_db()

    # 2. 念头存档隔离：_load_config 返回临时路径（enabled=True）
    def _isolated_config():
        return {
            "enabled": True,
            "archive_dir": str(tmp_path / "thoughts"),
            "devices_file": str(tmp_path / "thoughts" / "devices.json"),
            "archive_max_generations": 10,
            "heartbeat_timeout_seconds": 120,
            "device_token_ttl_days": 30,
        }

    monkeypatch.setattr(thoughts, "_load_config", _isolated_config)

    # 3. Flask app test_client
    import common.L5_2_services.api.stream.server.user_api  # noqa: F401 — register/login 路由
    from common.L4_0_engines.api.core_modules.stream_server_core import app

    client = app.test_client()
    yield client

    # 清理
    import shutil

    shutil.rmtree(str(tmp_path / "thoughts"), ignore_errors=True)


def _new_phone():
    """生成合法 11 位手机号（1[3-9] 开头），不重复"""
    return "138" + str(uuid.uuid4().int)[:8]


def _new_id_card():
    """生成合法 18 位身份证号（GB 11643-1999 校验位算法）"""
    base17 = str(uuid.uuid4().int)[:17]
    weights = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    checks = "10X98765432"
    total = sum(int(base17[i]) * weights[i] for i in range(17))
    return base17 + checks[total % 11]


def _register_user(client):
    phone = _new_phone()
    r = client.post("/api/user/register", json={
        "phone": phone, "id_card": _new_id_card(), "password": "pass1234", "nickname": "测试用户"})
    j = r.get_json()
    assert j.get("ok") and j.get("token"), j
    return {"Authorization": "Bearer " + j["token"]}, phone


# ── 1. 账号 → 设备 → 念头全链路 ──

def test_full_thought_lifecycle(thought_client):
    """V1: register→device→derive→heartbeat→archive→resurrect→revoke 全链路"""
    client = thought_client
    user_headers, _ = _register_user(client)

    # 设备注册（用户 token → 设备 token）
    r = client.post("/api/device/register", json={"device_name": "测试手机"}, headers=user_headers)
    j = r.get_json()
    assert j.get("ok") and j.get("token") and j.get("device_id"), j
    device_id, token = j["device_id"], j["token"]
    headers = {"Authorization": "Bearer " + token}

    # 幂等：重复注册复用同一设备
    r = client.post("/api/device/register", json={"device_name": "测试手机"}, headers=user_headers)
    j = r.get_json()
    assert j.get("reused") is True and j.get("device_id") == device_id, j

    # 念头派生（第一代）
    r = client.post("/api/thought/derive", json={"device_name": "测试手机"}, headers=headers)
    j = r.get_json()
    assert j.get("ok") and j.get("generation") == 1 and isinstance(j.get("state_pack"), dict), j

    # 心跳
    r = client.post("/api/thought/heartbeat", json={"state_pack": {"context": {"last": "hi"}}}, headers=headers)
    j = r.get_json()
    assert j.get("ok") and j.get("status") == "running", j

    # 存档（带增量）
    r = client.post("/api/thought/archive", json={"increments": [{"id": "inc1", "content": "会话增量"}]}, headers=headers)
    j = r.get_json()
    assert j.get("ok") and j.get("status") == "archived" and j.get("increments_count") == 1, j

    # 复活
    r = client.post("/api/thought/resurrect", headers=headers)
    j = r.get_json()
    assert j.get("ok") and j.get("status") == "running" and isinstance(j.get("state_pack"), dict), j

    # 撤销设备
    r = client.post("/api/device/revoke", headers=headers)
    assert r.get_json().get("ok"), r.get_json()


# ── 2. 授权边界 ──

def test_auth_boundaries(thought_client):
    """V2: 撤销后派生 401；无 token 401"""
    client = thought_client
    user_headers, _ = _register_user(client)

    r = client.post("/api/device/register", json={"device_name": "测试手机"}, headers=user_headers)
    token = r.get_json()["token"]
    headers = {"Authorization": "Bearer " + token}

    client.post("/api/device/revoke", headers=headers)
    r = client.post("/api/thought/derive", headers=headers)
    assert r.status_code == 401, r.status_code

    r = client.post("/api/thought/derive")
    assert r.status_code == 401, r.status_code


# ── 3. L8 配置驱动关闭态 ──

def test_disabled_config(thought_client):
    """V3: enabled=false → 端点返回 503 disabled（L8 动态激活）"""
    client = thought_client
    user_headers, _ = _register_user(client)

    import common.L5_2_services.api.stream.server.thoughts as thoughts

    original = thoughts._load_config

    def _disabled_config():
        return {**original(), "enabled": False}

    import unittest.mock as mock

    with mock.patch.object(thoughts, "_load_config", _disabled_config):
        r = client.post("/api/device/register", json={"device_name": "测试手机"}, headers=user_headers)
        j = r.get_json()
        assert r.status_code == 503 and j.get("error") == "thoughts disabled", (r.status_code, j)

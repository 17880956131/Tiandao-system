# -*- coding: utf-8 -*-
"""
用户账号 REST 端点验证（2026-08-14 补测，L5 服务层覆盖）

来源：代码库独立审计登记与规则更新专项方案 §2.4（user_api 无 pytest）
覆盖：
  V1 注册成功（手机号+身份证号+密码） → 用户 token + 用户信息
  V2 注册参数校验（缺手机号/身份证号/密码 → 400）
  V3 手机号被他账号绑定 → 409；同身份证号换号 → merged
  V4 登录成功/密码错误 → 401
  V5 /api/user/me token 校验（有效/无效/缺失）
  V6 登出后 token 失效

隔离：monkeypatch user_auth.DB_PATH 到临时 SQLite（不污染真实 data/users.db）。
"""
from __future__ import annotations

import uuid

import pytest


@pytest.fixture()
def user_client(tmp_path, monkeypatch):
    """隔离的 user_api test_client（临时 DB）"""
    import common.L5_2_services.api.user_auth as user_auth

    tmp_db = tmp_path / "users.db"
    monkeypatch.setattr(user_auth, "DB_PATH", str(tmp_db))
    user_auth.init_db()

    import common.L5_2_services.api.stream.server.user_api  # noqa: F401
    from common.L4_0_engines.api.core_modules.stream_server_core import app

    return app.test_client()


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


def _new_user():
    return _new_phone(), _new_id_card(), "pass1234"


# ── V1: 注册成功 ──

def test_register_ok(user_client):
    """V1: 注册 → ok + token + user（手机号 + 身份证号 + 密码）"""
    c = user_client
    phone, id_card, password = _new_user()
    r = c.post("/api/user/register", json={"phone": phone, "id_card": id_card, "password": password, "nickname": "测试"})
    j = r.get_json()
    assert r.status_code == 200
    assert j["ok"] is True
    assert j["token"]
    assert j["user"]["nickname"] == "测试"
    assert j["new_account"] is True


# ── V2: 参数校验 ──

def test_register_missing_fields(user_client):
    """V2: 缺用户名/密码/密码过短 → 400"""
    c = user_client
    assert c.post("/api/user/register", json={}).status_code == 400
    assert c.post("/api/user/register", json={"username": "x"}).status_code == 400
    assert c.post("/api/user/register", json={"username": "x", "password": "123"}).status_code == 400  # <4位


# ── V3: 冲突 / 换号合并 ──

def test_register_phone_conflict(user_client):
    """V3: 同一手机号已被他账号绑定 → 409（一手机号一号）"""
    c = user_client
    phone, id_card, password = _new_user()
    assert c.post("/api/user/register", json={"phone": phone, "id_card": id_card, "password": password}).status_code == 200
    r = c.post("/api/user/register", json={"phone": phone, "id_card": _new_id_card(), "password": password})
    j = r.get_json()
    assert r.status_code == 409
    assert j["ok"] is False


def test_register_merge_same_id_card(user_client):
    """V3b: 同一身份证号 + 密码一致 → 追加新手机号到原账号（merged=True）"""
    c = user_client
    phone, id_card, password = _new_user()
    assert c.post("/api/user/register", json={"phone": phone, "id_card": id_card, "password": password}).status_code == 200
    r = c.post("/api/user/register", json={"phone": _new_phone(), "id_card": id_card, "password": password})
    j = r.get_json()
    assert r.status_code == 200
    assert j["ok"] is True
    assert j["merged"] is True


# ── V4: 登录 ──

def test_login_ok_and_wrong_password(user_client):
    """V4: 正确密码登录 OK；错误密码 401"""
    c = user_client
    phone, id_card, password = _new_user()
    c.post("/api/user/register", json={"phone": phone, "id_card": id_card, "password": password})

    r = c.post("/api/user/login", json={"phone": phone, "password": password})
    j = r.get_json()
    assert r.status_code == 200 and j["ok"] is True and j["token"]

    r = c.post("/api/user/login", json={"phone": phone, "password": "wrong!"})
    assert r.status_code == 401


# ── V5: /me token 校验 ──

def test_me_token_validity(user_client):
    """V5: 有效 token → 用户信息；无效/缺失 → 401"""
    c = user_client
    phone, id_card, password = _new_user()
    reg = c.post("/api/user/register", json={"phone": phone, "id_card": id_card, "password": password}).get_json()
    token = reg["token"]

    r = c.get("/api/user/me", headers={"Authorization": "Bearer " + token})
    j = r.get_json()
    assert r.status_code == 200 and j["ok"] is True and j["user"]["id"]

    assert c.get("/api/user/me").status_code == 401  # 无 token
    assert c.get("/api/user/me", headers={"Authorization": "Bearer invalid"}).status_code == 401


# ── V6: 登出 ──

def test_logout_invalidates_token(user_client):
    """V6: 登出后 token 失效（/me 401）"""
    c = user_client
    phone, id_card, password = _new_user()
    token = c.post("/api/user/register", json={"phone": phone, "id_card": id_card, "password": password}).get_json()["token"]
    headers = {"Authorization": "Bearer " + token}

    assert c.post("/api/user/logout", headers=headers).get_json()["ok"] is True
    assert c.get("/api/user/me", headers=headers).status_code == 401

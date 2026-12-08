# -*- coding: utf-8 -*-
"""
服务发现模块验证（2026-08-14 补测，L5 服务层新端点覆盖）

来源：代码库独立审计登记与规则更新专项方案 §2.4（8-10 后新增模块无 pytest）
覆盖：
  V1 _same_subnet 同网段判定（前 3 段）
  V2 _pick_local_ip_for 同网段优先 / 回退
  V3 _load_config L8 降级（配置缺失 → 默认值）
  V4 start_discovery L8 动态激活（enabled=false → 直接返回不启动）
"""
from __future__ import annotations

import pytest


# ── V1: 同网段判定 ──

def test_same_subnet():
    """V1: 前 3 段一致即同网段"""
    from common.L5_2_services.api.stream.server.server_discovery import _same_subnet

    assert _same_subnet("192.168.1.10", "192.168.1.200") is True
    assert _same_subnet("192.168.1.10", "192.168.2.10") is False
    assert _same_subnet("10.0.0.1", "10.0.0.99") is True
    # 非法输入降级 False（L8）
    assert _same_subnet("", "192.168.1.1") is False
    assert _same_subnet(None, "x") is False


# ── V2: 按探测者选可达 IP ──

def test_pick_local_ip_same_subnet(monkeypatch):
    """V2: 探测者同网段 IP 优先"""
    from common.L5_2_services.api.stream.server import server_discovery as sd

    fake_ifaces = ["192.168.1.5", "192.168.0.5"]

    class _FakeUdpSocket:
        def __init__(self, *a, **k):
            pass

        def connect(self, *a, **k):
            raise OSError("unroutable")  # 强制落空，走接口遍历逻辑

        def close(self):
            pass

    monkeypatch.setattr(sd.socket, "socket", _FakeUdpSocket)
    monkeypatch.setattr(sd, "_local_ipv4s", lambda: fake_ifaces)
    # 探测者 192.168.1.x → 应选 192.168.1.5
    assert sd._pick_local_ip_for("192.168.1.99", 7861) == "192.168.1.5"


def test_pick_local_ip_fallback(monkeypatch):
    """V2b: 无同网段时回退候选第一个 / 最终 _detect_local_ip"""
    from common.L5_2_services.api.stream.server import server_discovery as sd

    class _FakeUdpSocket:
        def __init__(self, *a, **k):
            pass

        def connect(self, *a, **k):
            raise OSError("unroutable")  # 强制落空，走接口遍历逻辑

        def close(self):
            pass

    monkeypatch.setattr(sd.socket, "socket", _FakeUdpSocket)
    monkeypatch.setattr(sd, "_local_ipv4s", lambda: ["10.0.0.5"])
    # 探测者 172.16.x 与候选 10.0.0.5 不同网段 → 回退候选[0]
    assert sd._pick_local_ip_for("172.16.0.9", 7861) == "10.0.0.5"


# ── V3: 配置加载 L8 降级 ──

def test_load_config_defaults(monkeypatch, tmp_path):
    """V3: 配置缺失 → 默认值（enabled=False / udp_port=7861 / magic）"""
    from common.L5_2_services.api.stream.server import server_discovery as sd

    monkeypatch.setattr(sd, "_CONFIG_PATH", tmp_path / "nonexistent.yaml")
    cfg = sd._load_config()
    assert cfg["enabled"] is False
    assert cfg["udp_port"] == 7861
    assert cfg["magic"] == "TIANDAO_DISCOVER"


# ── V4: 动态激活 L8 ──

def test_start_discovery_disabled(monkeypatch):
    """V4: enabled=false → 直接返回不启动线程（L8 动态激活）"""
    from common.L5_2_services.api.stream.server import server_discovery as sd

    started = []

    def _fake_start():
        started.append(True)

    monkeypatch.setattr(sd._load_config.__module__ + "._load_config",
                        lambda: {"enabled": False})
    monkeypatch.setattr(sd.threading.Thread, "start", _fake_start)

    sd.start_discovery(http_port=7860)
    assert started == []  # 未启动


def test_start_discovery_enabled_starts(monkeypatch):
    """V4b: enabled=true → 启动 daemon 线程"""
    from common.L5_2_services.api.stream.server import server_discovery as sd

    started = []

    class _FakeThread:
        def __init__(self, *a, **k):
            pass

        def start(self):
            started.append(True)

    monkeypatch.setattr(sd, "_load_config",
                        lambda: {"enabled": True, "udp_port": 7861, "magic": "TIANDAO_DISCOVER"})
    monkeypatch.setattr(sd.threading, "Thread", _FakeThread)

    sd.start_discovery(http_port=7860)
    assert started == [True]

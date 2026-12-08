# -*- coding: utf-8 -*-
"""三槽路由 + Vidu 实时后端 characterization（#72 外部能力接入）。

不发起任何真实网络/付费请求：云端槽用 duck-type 假对象，密钥用 monkeypatch
临时注入，测完即还原。测试内不使用绝对路径（规则T）。
"""
import importlib

import pytest

from common.L3_0_base.base.external_backend import (
    BudgetExceededError,
    ASYNC_SLOT,
    LOCAL_SLOT,
    REALTIME_SLOT,
    VideoBackendRouter,
    registered_kinds,
)


class FakeSlot:
    """最小 ExternalBackend 鸭子类型：仅可用性 + 成本记录。"""

    def __init__(self, available=True):
        self._available = available
        self.shutdown_called = 0

    def is_available(self):
        return self._available

    def shutdown(self):
        self.shutdown_called += 1


def _load(dotted):
    module_name, _, class_name = dotted.rpartition(".")
    return getattr(importlib.import_module(module_name), class_name)


# ── 槽位登记 ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("kind", ["vidu_realtime_avatar", "video_backend_router"])
def test_new_kinds_registered(kind):
    assert kind in registered_kinds()


# ── ViduRealtimeBackend：能力/鉴权/WS，不触网 ──────────────────────────────

def test_realtime_backend_unavailable_without_key(monkeypatch):
    monkeypatch.delenv("VIDU_API_KEY", raising=False)
    cls = _load(
        "common.L2_0_tools.communication.networking.vidu_connector.ViduRealtimeBackend")
    backend = cls()
    assert backend.is_available() is False
    caps = backend.get_capabilities()
    assert caps["realtime"] is True and caps["streaming"] is True
    assert caps["default_model"] == "vidu-s2"
    assert "vidu-s3" in caps["models"]


def test_realtime_backend_auth_and_ws_url(monkeypatch):
    cls = _load(
        "common.L2_0_tools.communication.networking.vidu_connector.ViduRealtimeBackend")
    backend = cls(api_key="vda_fake_key", base_url="https://api.vidu.cn")
    assert backend.is_available() is True
    assert backend.auth_headers()["Authorization"] == "Token vda_fake_key"
    url = backend.build_ws_url("123", "abc")
    assert url.startswith("wss://api.vidu.cn/live/ws/live/connect?")
    assert "live_id=123" in url and "conn_id=abc" in url
    # 凭证不得出现在 query。
    assert "vda_fake_key" not in url


# ── 路由决策 ────────────────────────────────────────────────────────────────

def _router(budget=0.0, rates=None, local=True, realtime_avail=True, async_avail=True):
    return VideoBackendRouter(
        slots={REALTIME_SLOT: FakeSlot(realtime_avail),
               ASYNC_SLOT: FakeSlot(async_avail)},
        budget=budget,
        cost_rates=rates or {"realtime_per_minute": 4.32, "async_per_task": 1.0},
        local_available=local,
    )


def test_realtime_defaults_to_local_zero_cost():
    router = _router(budget=0.0)
    assert router.route({"realtime": True}) == LOCAL_SLOT
    assert router.remaining_budget == 0.0


def test_cloud_avatar_blocked_without_budget():
    router = _router(budget=0.0)
    with pytest.raises(BudgetExceededError):
        router.route({"realtime": True, "cloud_avatar": True,
                      "duration_minutes": 1})


def test_cloud_avatar_falls_back_to_local_when_allowed():
    router = _router(budget=0.0)
    assert router.route({"realtime": True, "cloud_avatar": True,
                         "duration_minutes": 1,
                         "allow_local_fallback": True}) == LOCAL_SLOT


def test_cloud_avatar_selected_within_budget():
    router = _router(budget=10.0)
    assert router.route({"realtime": True, "cloud_avatar": True,
                         "duration_minutes": 1}) == REALTIME_SLOT


def test_async_generation_uses_async_slot_within_budget():
    router = _router(budget=10.0)
    assert router.route({"realtime": False}) == ASYNC_SLOT


def test_async_blocked_when_budget_insufficient():
    router = _Router_with_cheap_async_budget_zero()
    with pytest.raises(BudgetExceededError):
        router.route({"realtime": False, "allow_local_fallback": False})


def _Router_with_cheap_async_budget_zero():
    return VideoBackendRouter(
        slots={ASYNC_SLOT: FakeSlot(True), REALTIME_SLOT: FakeSlot(True)},
        budget=0.0,
        cost_rates={"realtime_per_minute": 4.32, "async_per_task": 1.0},
        local_available=True,
    )


def test_unavailable_cloud_slot_degrades_to_local():
    router = _router(budget=10.0, realtime_avail=False)
    assert router.route({"realtime": True, "cloud_avatar": True,
                         "duration_minutes": 1}) == LOCAL_SLOT


def test_spend_recording_and_remaining_budget():
    router = _router(budget=10.0)
    router.record_spend(4.32)
    assert router.remaining_budget == pytest.approx(5.68)
    # 再选 2 分钟实时（8.64）超剩余 5.68 → 硬闸。
    with pytest.raises(BudgetExceededError):
        router.route({"realtime": True, "cloud_avatar": True,
                      "duration_minutes": 2})


def test_capabilities_list_three_slots():
    router = _router(budget=5.0)
    caps = router.get_capabilities()
    assert set(caps["slots"].keys()) == {LOCAL_SLOT, ASYNC_SLOT, REALTIME_SLOT}
    assert caps["budget_total"] == 5.0


def test_shutdown_closes_cloud_slots():
    realtime_slot = FakeSlot(True)
    async_slot = FakeSlot(True)
    router = VideoBackendRouter(
        slots={REALTIME_SLOT: realtime_slot, ASYNC_SLOT: async_slot},
        budget=1.0)
    router.shutdown()
    assert realtime_slot.shutdown_called == 1
    assert async_slot.shutdown_called == 1

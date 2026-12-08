# -*- coding: utf-8 -*-
"""RecoveryOrchestrator 热重建 — 空闲时无损重载隔离组件 (对齐 FreeToken rebuild_cache)"""
import sys
import os

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "..", "src"))

from common.L4_0_engines.safety.guard.recovery import RecoveryOrchestrator


class _FakeWeightGuard:
    def needs_rollback(self):
        return False

    def get_stats(self):
        return {"consecutive_anomalies": 0}

    def reset_anomaly_counter(self):
        pass


class _FakeCheckpoint:
    def __init__(self, latest="step_000001_ts"):
        self._latest = latest
        self.loaded = None

    def get_latest_snapshot_id(self):
        return self._latest

    def load(self, snapshot_id):
        self.loaded = snapshot_id
        return {"w1": "snapshot"}

    def list_snapshots(self):
        return [{"snapshot_id": self._latest}]

    def get_stats(self):
        return {"snapshots": 1}


def _orchestrator():
    return RecoveryOrchestrator(_FakeWeightGuard(), _FakeCheckpoint())


def test_rebuild_skipped_when_busy():
    ro = _orchestrator()
    out = ro.rebuild_if_idle(idle=False)
    assert out["success"] is False
    assert out["action"] == "skipped_busy"


def test_rebuild_no_isolated_is_noop():
    ro = _orchestrator()
    out = ro.rebuild_if_idle(idle=True)
    assert out["success"] is True
    assert out["action"] == "no_rebuild_needed"


def test_rebuild_reactivates_isolated_components():
    ro = _orchestrator()
    ro.isolate("plugin_a")
    ro.isolate("plugin_b")
    out = ro.rebuild_if_idle(idle=True)
    assert out["success"] is True
    assert out["action"] == "hot_rebuild"
    assert set(out["components"]) == {"plugin_a", "plugin_b"}
    assert ro.list_isolated() == []
    assert out["snapshot"] == "step_000001_ts"


def test_rebuild_targets_specific_component():
    ro = _orchestrator()
    ro.isolate("a")
    ro.isolate("b")
    out = ro.rebuild_if_idle(idle=True, component_name="a")
    assert out["components"] == ["a"]
    assert "b" in ro.list_isolated()


def test_rebuild_logs_entry():
    ro = _orchestrator()
    ro.isolate("plugin_a")
    ro.rebuild_if_idle(idle=True)
    log = ro.get_recovery_log(n=5)
    assert any(entry["action"] == "hot_rebuild" for entry in log)

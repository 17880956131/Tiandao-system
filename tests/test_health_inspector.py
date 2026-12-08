# -*- coding: utf-8 -*-
"""健康巡检闭环 — characterization 安全网。

覆盖：
  - 到点 / 未到点由配置 interval_steps 决定；
  - 能发现降级后端与缺失模块（含静默掉出活跃集合）；
  - 探测自身抛错被捕获为该目标失败，巡检不炸主循环；
  - 快照 append-only：read(version) 与 diff(v1,v2) 识别新增/移除/状态变化；
  - 配置指纹稳定（同配置同指纹、键序无关；异配置异指纹）；
  - 注入捕获型 sink 断言真实 emit 调用，区分 urgent 即时与 summary 汇总；
  - 结构化日志字段齐全；
  - 常驻快照结构有界（max_versions 淘汰）。

测试内不使用绝对路径（规则T）；快照路径走 pytest tmp_path。
"""
import logging
from types import SimpleNamespace

import pytest

from common.L2_0_tools.connectors.health_inspector import (
    HealthInspector,
    HealthSnapshotStore,
    stable_config_fingerprint,
    unwrap_inspector_config,
)


# ──────────────────────────────────────────────────────────────────────────
# 测试替身
# ──────────────────────────────────────────────────────────────────────────

class _OkBackend:
    def __init__(self, kind="ok"):
        self._kind = kind

    def is_available(self):
        return True

    def get_status(self):
        return {"available": True, "degraded": False,
                "degraded_reason": "", "capabilities": {"domain": "y"},
                "backend_kind": self._kind}

    def get_capabilities(self):
        return {"domain": "y"}

    def degraded_reason(self):
        return ""


class _BadBackend:
    def __init__(self, reason="no weights", kind="bad"):
        self._reason = reason
        self._kind = kind

    def is_available(self):
        return False

    def get_status(self):
        return {"available": False, "degraded": True,
                "degraded_reason": self._reason, "capabilities": {"domain": "x"},
                "backend_kind": self._kind}

    def get_capabilities(self):
        return {"domain": "x"}

    def degraded_reason(self):
        return self._reason


class _ExplodingBackend:
    def is_available(self):
        raise RuntimeError("availability probe boom")

    def get_status(self):
        raise RuntimeError("status probe boom")

    def get_capabilities(self):
        return {}

    def degraded_reason(self):
        return ""


class _CollectorSink:
    """捕获型 sink：记录每次 emit 调用，不写文件、不发网络。"""

    def __init__(self):
        self.records: list = []

    def emit(self, *, stage, module, method, step, value):
        self.records.append({
            "stage": stage, "module": module, "method": method,
            "step": step, "value": value,
        })
        return self.records[-1]


def _make_orch(health, active):
    health_map = dict(health)
    active_map = dict(active)
    return SimpleNamespace(
        get_module_health_view=lambda: dict(health_map),
        is_module_active=lambda key: key in active_map,
        get_report_sink=lambda: None,
    )


# ──────────────────────────────────────────────────────────────────────────
# 周期判定：到点 / 未到点由 interval_steps 决定
# ──────────────────────────────────────────────────────────────────────────

def test_tick_runs_only_when_due(tmp_path):
    orch = _make_orch({"mod_a": (True, "正常")}, {"mod_a": object()})
    sink = _CollectorSink()
    inspector = HealthInspector(
        config={"interval_steps": 3, "probe_backends": False,
                "snapshot_path": str(tmp_path / "snap.jsonl")},
        orchestrator=orch, sink=sink, backends={})

    first = inspector.tick(0)
    assert first is not None and first["version"] == 1
    # 未到点：step 1 / 2 不触发
    assert inspector.tick(1) is None
    assert inspector.tick(2) is None
    # 到点：step 3 再次触发
    third = inspector.tick(3)
    assert third is not None and third["version"] == 2
    inspector.close()


def test_disabled_inspector_never_due(tmp_path):
    inspector = HealthInspector(
        config={"enabled": False, "interval_steps": 1,
                "snapshot_path": str(tmp_path / "snap.jsonl")})
    assert inspector.run_if_due(0) is False
    assert inspector.tick(5) is None
    inspector.close()


# ──────────────────────────────────────────────────────────────────────────
# 探测发现：缺失模块 / 降级后端 / 静默掉出
# ──────────────────────────────────────────────────────────────────────────

def test_detects_missing_module_and_degraded_backend(tmp_path):
    orch = _make_orch(
        {"mod_ok": (True, "正常"), "mod_missing": (False, "模块不存在")},
        {"mod_ok": object()})
    sink = _CollectorSink()
    inspector = HealthInspector(
        config={"interval_steps": 1, "backend_kinds": ["bad"],
                "snapshot_path": str(tmp_path / "snap.jsonl")},
        orchestrator=orch, sink=sink,
        backends={"bad": _BadBackend()})

    report = inspector.inspect(0)
    targets = report["targets"]

    assert targets["mod_ok"]["available"] is True
    assert targets["mod_missing"]["available"] is False
    assert targets["mod_missing"]["degraded"] is True
    assert "模块不存在" in targets["mod_missing"]["degraded_reason"]

    bad = targets["backend:bad"]
    assert bad["available"] is False
    assert bad["degraded"] is True
    assert bad["degraded_reason"] == "no weights"
    assert bad["capabilities"] == {"domain": "x"}
    inspector.close()


def test_silent_drop_from_active_set_flagged(tmp_path):
    # 健康登记为可用，但已从 _active_modules 掉出 → 判为静默失效
    orch = _make_orch({"mod_lost": (True, "正常")}, {})
    inspector = HealthInspector(
        config={"interval_steps": 1, "probe_backends": False,
                "snapshot_path": str(tmp_path / "snap.jsonl")},
        orchestrator=orch, sink=_CollectorSink(), backends={})
    report = inspector.inspect(0)
    rec = report["targets"]["mod_lost"]
    assert rec["available"] is False
    assert rec["degraded"] is True
    assert "静默失效" in rec["degraded_reason"]
    inspector.close()


# ──────────────────────────────────────────────────────────────────────────
# 探测异常被捕获：记为该目标失败，巡检不抛
# ──────────────────────────────────────────────────────────────────────────

def test_probe_exception_captured_not_raised(tmp_path):
    sink = _CollectorSink()
    inspector = HealthInspector(
        config={"interval_steps": 1, "backend_kinds": ["boom"],
                "snapshot_path": str(tmp_path / "snap.jsonl")},
        sink=sink, backends={"boom": _ExplodingBackend()})

    report = inspector.inspect(0)  # 不抛异常
    rec = report["targets"]["backend:boom"]
    assert rec["probe_error"] is True
    assert rec["available"] is False
    assert rec["degraded"] is True
    assert "RuntimeError" in rec["reason"]
    inspector.close()


# ──────────────────────────────────────────────────────────────────────────
# 快照：read / diff / 指纹稳定 / 有界
# ──────────────────────────────────────────────────────────────────────────

def test_snapshot_read_and_diff_detects_added_removed_changed(tmp_path):
    orch = _make_orch({"mod_a": (True, "正常")}, {"mod_a": object()})
    sink = _CollectorSink()
    inspector = HealthInspector(
        config={"interval_steps": 1, "backend_kinds": ["bad"],
                "snapshot_path": str(tmp_path / "snap.jsonl")},
        orchestrator=orch, sink=sink,
        backends={"bad": _BadBackend(), "ok": _OkBackend()})

    v1 = inspector.inspect(0)
    assert v1["version"] == 1
    assert inspector.snapshot_store().read(1)["version"] == 1

    # 状态变化：bad 恢复；移除 ok；新增 new（直接改注入字典，探测集合随之变化）
    injected = inspector._explicit_backends
    injected["bad"] = _OkBackend(kind="bad")
    del injected["ok"]
    injected["new"] = _OkBackend(kind="new")
    v2 = inspector.inspect(1)
    assert v2["version"] == 2

    diff = inspector.snapshot_store().diff(1, 2)
    assert "backend:new" in diff["added"]
    assert "backend:ok" in diff["removed"]
    changed_targets = [c["target"] for c in diff["changed"]]
    assert "backend:bad" in changed_targets
    bad_change = next(c for c in diff["changed"] if c["target"] == "backend:bad")
    assert bad_change["before"]["available"] is False
    assert bad_change["after"]["available"] is True
    inspector.close()


def test_config_fingerprint_stable_and_config_sensitive(tmp_path):
    fp1 = stable_config_fingerprint({"a": 1, "b": [1, 2], "c": {"x": 1}})
    fp2 = stable_config_fingerprint({"c": {"x": 1}, "b": [1, 2], "a": 1})
    assert fp1 == fp2  # 键序无关、稳定

    inspector_a = HealthInspector(
        config={"interval_steps": 3, "snapshot_path": str(tmp_path / "a.jsonl")})
    inspector_b = HealthInspector(
        config={"interval_steps": 7, "snapshot_path": str(tmp_path / "b.jsonl")})
    assert inspector_a.config_fingerprint() != inspector_b.config_fingerprint()
    inspector_a.close()
    inspector_b.close()


def test_snapshot_store_bounded(tmp_path):
    store = HealthSnapshotStore(path=tmp_path / "ring.jsonl", max_versions=3)
    for version in range(1, 7):
        store.append({"version": version, "targets": {"t": {"available": True}}})
    # 内存环形只保留最近 max_versions 条（规则W 有界）；超期版本走磁盘回读（见专用测试）
    assert store.versions() == [4, 5, 6]
    assert store.stats()["retained_versions"] == 3
    assert store.read(6)["version"] == 6
    store.close()


# ──────────────────────────────────────────────────────────────────────────
# 上报：真实 emit，区分 urgent 即时与 summary 汇总
# ──────────────────────────────────────────────────────────────────────────

def test_emit_urgent_for_degraded_and_summary_per_tick(tmp_path):
    orch = _make_orch({"mod_ok": (True, "正常")}, {"mod_ok": object()})
    sink = _CollectorSink()
    inspector = HealthInspector(
        config={"interval_steps": 1, "backend_kinds": ["bad"],
                "snapshot_path": str(tmp_path / "snap.jsonl")},
        orchestrator=orch, sink=sink,
        backends={"bad": _BadBackend()})

    inspector.inspect(0)

    urgent = [r for r in sink.records if r["value"]["urgency"] == "urgent"]
    summary = [r for r in sink.records if r["value"]["urgency"] == "summary"]

    # 降级后端即时上报；正常模块不产生 urgent
    assert len(urgent) == 1
    assert urgent[0]["method"] == "degraded"
    assert urgent[0]["value"]["target"] == "backend:bad"
    assert urgent[0]["value"]["available"] is False
    assert urgent[0]["value"]["repair_hint"]  # 可执行指向非空

    # 每轮一条汇总
    assert len(summary) == 1
    assert summary[0]["method"] == "summary"
    assert summary[0]["value"]["summary"]["degraded"] == 1
    inspector.close()


def test_no_sink_still_inspects_without_raising(tmp_path):
    # 无注入 sink、orchestrator 也不提供 sink → 懒构造默认 sink，巡检不炸
    inspector = HealthInspector(
        config={"interval_steps": 1, "probe_backends": False,
                "snapshot_path": str(tmp_path / "snap.jsonl")},
        orchestrator=_make_orch({"mod_a": (True, "正常")}, {"mod_a": object()}))
    report = inspector.inspect(0)
    assert report["summary"]["total"] == 1
    inspector.close()


# ──────────────────────────────────────────────────────────────────────────
# 结构化日志字段齐全
# ──────────────────────────────────────────────────────────────────────────

def test_structured_log_fields_present(tmp_path):
    inspector = HealthInspector(
        config={"interval_steps": 1, "backend_kinds": ["bad"],
                "snapshot_path": str(tmp_path / "snap.jsonl")},
        sink=_CollectorSink(), backends={"bad": _BadBackend()})

    records: list = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    logger = logging.getLogger("common.L2_0_tools.connectors.health_inspector")
    handler = _Capture()
    logger.addHandler(handler)
    try:
        inspector.inspect(0)
    finally:
        logger.removeHandler(handler)
        inspector.close()

    def _fields(rec):
        if isinstance(rec.msg, dict):
            return rec.msg
        if isinstance(rec.args, dict):
            return rec.args
        if rec.args:
            return rec.args[0]
        return {}

    degraded = [r for r in records if _fields(r).get("event") in ("degraded", "probe_error")]
    assert degraded, "应有降级日志记录"
    fields = {"event", "target", "severity", "available",
              "degraded_reason", "repair_hint", "version", "ts"}
    msg = _fields(degraded[0])
    assert fields <= set(msg.keys())
    assert msg["target"] == "backend:bad"
    assert msg["available"] is False
    assert msg["repair_hint"]


# ──────────────────────────────────────────────────────────────────────────
# 配置解包
# ──────────────────────────────────────────────────────────────────────────

def test_unwrap_inspector_config_nested_and_flat():
    nested = {"inspector": {"interval_steps": 5, "enabled": True}}
    assert unwrap_inspector_config(nested) == {"interval_steps": 5, "enabled": True}
    flat = {"interval_steps": 5, "enabled": True}
    assert unwrap_inspector_config(flat) == flat
    assert unwrap_inspector_config(None) == {}
    assert unwrap_inspector_config("not-a-dict") == {}


# ──────────────────────────────────────────────────────────────────────────
# 磁盘回放：环形淘汰后仍可从 JSONL 取回旧版本
# ──────────────────────────────────────────────────────────────────────────

def test_disk_replay_recovers_evicted_version(tmp_path):
    store = HealthSnapshotStore(path=tmp_path / "ring.jsonl", max_versions=3)
    for version in range(1, 7):
        store.append({"version": version, "targets": {"t": {"available": True}}})
    # 内存只剩最近 3 条
    assert store.versions() == [4, 5, 6]
    # v1 / v2 已被环形挤出，从磁盘流式回读
    v1 = store.read(1)
    v2 = store.read(2)
    assert v1 is not None and v1["version"] == 1
    assert v2 is not None and v2["version"] == 2
    # 不存在的版本返回 None
    assert store.read(99) is None
    store.close()


# ──────────────────────────────────────────────────────────────────────────
# 数值指标门控：探测延迟 / 连续失败计数
# ──────────────────────────────────────────────────────────────────────────

def test_latency_metric_gated_on_and_off(tmp_path):
    orch = _make_orch({"m": (True, "正常")}, {"m": object()})

    on = HealthInspector(
        config={"track_probe_latency": True, "probe_backends": False,
                "snapshot_path": str(tmp_path / "on.jsonl")},
        orchestrator=orch, sink=_CollectorSink())
    rec_on = on.inspect(0)["targets"]["m"]
    assert "probe_latency_ms" in rec_on["metrics"]
    assert isinstance(rec_on["metrics"]["probe_latency_ms"], float)
    on.close()

    off = HealthInspector(
        config={"track_probe_latency": False, "probe_backends": False,
                "snapshot_path": str(tmp_path / "off.jsonl")},
        orchestrator=orch, sink=_CollectorSink())
    rec_off = off.inspect(0)["targets"]["m"]
    assert "probe_latency_ms" not in rec_off["metrics"]
    off.close()


def test_failure_streak_increments_and_resets(tmp_path):
    sink = _CollectorSink()
    inspector = HealthInspector(
        config={"track_failure_streak": True, "backend_kinds": ["bad", "ok"],
                "snapshot_path": str(tmp_path / "streak.jsonl")},
        sink=sink, backends={"bad": _BadBackend(), "ok": _OkBackend()})

    r1 = inspector.inspect(0)
    assert r1["targets"]["backend:bad"]["metrics"]["consecutive_failures"] == 1
    assert r1["targets"]["backend:ok"]["metrics"]["consecutive_failures"] == 0

    r2 = inspector.inspect(1)
    # 连续两轮失败 → 计数累加到 2；健康目标仍清零
    assert r2["targets"]["backend:bad"]["metrics"]["consecutive_failures"] == 2
    assert r2["targets"]["backend:ok"]["metrics"]["consecutive_failures"] == 0
    inspector.close()

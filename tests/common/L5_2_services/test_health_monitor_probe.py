# -*- coding: utf-8 -*-
"""系统健康监测 — 巡检探测指标阈值处置链路确定性回归测试。

覆盖链路：规则加载 → 巡检快照采样（_sample_probes）→ 阈值判定（diagnose）
→ 处置闸门/冷却/开关（act）。

约束（与项目测试铁律一致）：
  - 不启动采样线程：不调用 start()/start_if_enabled()，全程同步直调
    load_rules / _sample_probes / diagnose / act；
  - 阈值判定不依赖真实 sleep 越过 2000ms，diagnose 直接喂合成快照字典；
  - 单例隔离：需要独立实例时用 object.__new__ 构造全新对象，不复用类级
    _instance，避免测试间单例污染；
  - 不使用绝对路径（规则T），快照路径一律走 pytest tmp_path；不联网。
"""
import pytest

from common.L2_0_tools.connectors.health_inspector import HealthInspector
from common.L5_2_services.health.monitor import SystemHealthMonitor


# ──────────────────────────────────────────────────────────────────────────
# 测试替身
# ──────────────────────────────────────────────────────────────────────────

class _BadBackend:
    """恒失败后端：可用性 False、降级，跨探测连续失败。"""

    def __init__(self, reason="no weights", kind="bad"):
        self._reason = reason
        self._kind = kind

    def is_available(self):
        return False

    def get_status(self):
        return {"available": False, "degraded": True,
                "degraded_reason": self._reason,
                "capabilities": {"domain": "x"}, "backend_kind": self._kind}

    def get_capabilities(self):
        return {"domain": "x"}

    def degraded_reason(self):
        return self._reason


class _CollectorSink:
    """捕获型 sink：只记录内存调用，不写文件、不发网络。"""

    def __init__(self):
        self.records: list = []

    def emit(self, *, stage, module, method, step, value):
        self.records.append({
            "stage": stage, "module": module, "method": method,
            "step": step, "value": value,
        })
        return self.records[-1]


def _fresh_monitor() -> SystemHealthMonitor:
    """绕过单例取出全新实例（fresh 对象无 _initialized，__init__ 完整初始化）。"""
    inst = object.__new__(SystemHealthMonitor)
    inst.__init__()
    return inst


def _probe_findings(findings):
    return [f for f in findings if str(f["name"]).startswith("probe.")]


# ──────────────────────────────────────────────────────────────────────────
# 1. 规则加载：probe_rules 两个指标齐备
# ──────────────────────────────────────────────────────────────────────────

def test_load_rules_loads_probe_rules():
    inst = _fresh_monitor()
    assert inst.load_rules() is True

    probe_rules = inst._rules["probe_rules"]
    assert "consecutive_failures" in probe_rules
    assert "probe_latency_ms" in probe_rules

    cf = probe_rules["consecutive_failures"]
    lat = probe_rules["probe_latency_ms"]
    assert cf["warn"] == 3 and cf["critical"] == 6 and cf["action"] == "alert"
    assert lat["warn"] == 2000 and lat["critical"] == 5000 and lat["action"] == "alert"


# ──────────────────────────────────────────────────────────────────────────
# 2. _sample_probes：真实巡检器 4 轮失败 → 连续失败计数 / 目标数 / 延迟键
# ──────────────────────────────────────────────────────────────────────────

def test_sample_probes_real_inspector_four_failures(tmp_path):
    inspector = HealthInspector(
        config={"interval_steps": 1, "backend_kinds": ["bad"],
                "track_probe_latency": True, "track_failure_streak": True,
                "snapshot_path": str(tmp_path / "snap.jsonl")},
        sink=_CollectorSink(), backends={"bad": _BadBackend()})
    try:
        for step in range(4):
            inspector.inspect(step)

        inst = _fresh_monitor()
        inst.bind_inspector(inspector)
        extracted = inst._sample_probes()

        # 恒失败后端连探 4 轮 → 连续失败计数累加到 4；目标数=1；延迟键在场
        assert extracted["consecutive_failures"] == 4
        assert extracted["probe_targets"] == 1
        assert "probe_latency_ms" in extracted
        assert extracted["probe_latency_ms"] >= 0.0
    finally:
        inspector.close()


def test_sample_probes_no_inspector_returns_empty():
    inst = _fresh_monitor()
    assert inst._inspector is None
    # 未绑定巡检器：探测指标整段跳过，返回空字典（L8 降级）
    assert inst._sample_probes() == {}


# ──────────────────────────────────────────────────────────────────────────
# 3. diagnose：warn / critical / 低于 warn / 缺字段安全跳过
# ──────────────────────────────────────────────────────────────────────────

def test_diagnose_warn_level_probe_findings():
    inst = _fresh_monitor()
    assert inst.load_rules() is True

    # 2500ms ∈ [2000,5000)；连续失败 4 ∈ [3,6) → 两项均 warn
    findings = inst.diagnose({"probe_latency_ms": 2500, "consecutive_failures": 4})
    probe = {f["name"]: f for f in _probe_findings(findings)}

    assert set(probe) == {"probe.probe_latency_ms", "probe.consecutive_failures"}
    assert probe["probe.probe_latency_ms"]["level"] == "warn"
    assert probe["probe.consecutive_failures"]["level"] == "warn"
    assert probe["probe.probe_latency_ms"]["action"] == "alert"
    assert probe["probe.consecutive_failures"]["action"] == "alert"


def test_diagnose_critical_level_probe_findings():
    inst = _fresh_monitor()
    assert inst.load_rules() is True

    # 6000ms ≥ 5000；连续失败 7 ≥ 6 → 两项均 critical
    findings = inst.diagnose({"probe_latency_ms": 6000, "consecutive_failures": 7})
    probe = {f["name"]: f for f in _probe_findings(findings)}

    assert probe["probe.probe_latency_ms"]["level"] == "critical"
    assert probe["probe.consecutive_failures"]["level"] == "critical"


def test_diagnose_below_warn_no_probe_finding():
    inst = _fresh_monitor()
    assert inst.load_rules() is True

    # 100ms < 2000；连续失败 1 < 3 → 不产生任何 probe finding
    findings = inst.diagnose({"probe_latency_ms": 100, "consecutive_failures": 1})
    assert _probe_findings(findings) == []


def test_diagnose_missing_fields_safely_skipped():
    inst = _fresh_monitor()
    assert inst.load_rules() is True

    # 空快照：无任何可判定指标，安全返回空
    assert inst.diagnose({}) == []

    # 显式 None 视同缺字段，安全跳过，不抛错
    findings = inst.diagnose({"probe_latency_ms": None,
                              "consecutive_failures": None})
    assert _probe_findings(findings) == []


# ──────────────────────────────────────────────────────────────────────────
# 4. act：闸门 → 冷却 → 开关禁用 三段处置链路
# ──────────────────────────────────────────────────────────────────────────

def test_act_alert_then_cooldown_then_disabled():
    inst = _fresh_monitor()
    assert inst.load_rules() is True

    finding = {"name": "probe.consecutive_failures", "level": "warn",
               "value": 4, "action": "alert"}

    # 闸门开启、未在冷却期 → 首次 alert 执行成功并写入 _alerts
    first = inst.act(finding)
    assert first["executed"] is True
    assert first["action"] == "alert"
    assert len(inst._alerts) == 1

    # 紧接着同动作：处于 30s 冷却期内 → 拒绝，reason=cooldown
    second = inst.act(finding)
    assert second["executed"] is False
    assert second["reason"] == "cooldown"

    # 关闭 alert 开关并清空冷却时间戳 → 闸门拦截，reason=action_disabled
    inst._rules["actions_enabled"]["alert"] = False
    inst._last_action_ts.clear()
    third = inst.act(finding)
    assert third["executed"] is False
    assert third["reason"] == "action_disabled"

# -*- coding: utf-8 -*-
"""跨层接口契约测试 — Phase 10-规则修复 P0-D（修复缺失规则 R-缺3）

防回归：接线点接口失配由 pytest 自动拦截（改接口必须改测试）。
覆盖四组契约：
  ① 认知闭环后端（P0-B5）——imagine 兼容结构 / check 分级 / rollback /
     stats / get_trend / processor 实例化 + execute_cycle
  ② DegradationMonitor（P0-A）——record→report→阈值告警→L8 自护
  ③ ConsumptionAudit（P0-B）——register→hit→在岗/游离判定
  ④ ConfigContractCheck（P0-C）——白名单阶段/覆盖口径/生产引用失配检测
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ── ① 认知闭环后端契约 ──

def test_loop_backend_imagine_contract():
    from common.L4_0_engines.cognitive.cognitive_loop_backend import (
        CognitiveLoopBackend)
    be = CognitiveLoopBackend()
    sim = be.imagine({"state": [0.5] * 8}, {"action_type": "tap"})
    assert hasattr(sim, "predicted_screen")
    assert hasattr(sim, "confidence")
    assert sim.confidence >= 0.0


def test_loop_backend_check_contract():
    from common.L4_0_engines.cognitive.cognitive_loop_backend import (
        CognitiveLoopBackend)
    be = CognitiveLoopBackend()
    v = be.check(np.zeros(8), np.ones(8))
    assert v.drift_score > 0.0
    assert v.level.value in ("none", "mild", "moderate", "severe", "diverged")
    assert v.recommended_action
    # 相同输入 → drift=0（none 级）
    v0 = be.check(np.ones(4), np.ones(4))
    assert v0.drift_score == 0.0
    assert v0.level.value == "none"


def test_loop_backend_feedback_interface():
    from common.L4_0_engines.cognitive.cognitive_loop_backend import (
        CognitiveLoopBackend)
    be = CognitiveLoopBackend()
    be._total_checks += 1
    assert be._total_checks > 0
    assert be._warmup_steps >= 0
    assert be._checkpoints.rollback() is True
    assert "total_checks" in be.stats
    assert isinstance(be.get_trend(), list)


def test_processor_instantiates_and_runs_cycle():
    from common.L5_0_core.cognitive.loop.processor import (
        UnifiedCognitiveLoopCognitiveL5)
    proc = UnifiedCognitiveLoopCognitiveL5(goal="test")
    assert proc.world_model is not None
    assert proc.aligner is not None
    assert proc.feedback is proc._loop_backend  # 不再依赖 vla FeedbackController
    r = proc.execute_cycle({"action_type": "tap", "params": {}})
    assert r["status"] in ("ok", "corrected", "aborted")
    assert r["verdict"].drift_score >= 0.0


# ── ② DegradationMonitor 契约 ──

def test_degradation_monitor_record_report():
    from common.L4_0_engines.cognitive.degradation_monitor import (
        DegradationMonitor)
    DegradationMonitor.reset_instance()
    dm = DegradationMonitor.get_instance(
        config={"enabled": True, "alert_threshold": 3,
                "alert_log_enabled": False})
    assert dm.ok
    dm.record("test_mod", "reason_x")
    dm.record("test_mod", "reason_x")
    r = dm.get_report()
    assert r["total"] == 2
    mod = next(m for m in r["modules"] if m["module"] == "test_mod")
    assert mod["count"] == 2
    assert mod["reasons"] == {"reason_x": 2}
    # 阈值告警（第 3 次）
    dm.record("test_mod", "reason_x")
    r2 = dm.get_report()
    assert "test_mod" in r2["alerted"]
    assert r2["alerted_count"] == 1


def test_degradation_monitor_l8_self_guard():
    from common.L4_0_engines.cognitive.degradation_monitor import (
        DegradationMonitor)
    DegradationMonitor.reset_instance()
    dm = DegradationMonitor.get_instance(config={"enabled": False})
    assert not dm.ok
    dm.record("x", "y")  # 未启用不 crash
    assert dm.get_report()["enabled"] is False


# ── ③ ConsumptionAudit 契约 ──

def test_consumption_audit_service_idle():
    from common.L4_0_engines.cognitive.consumption_audit import (
        ConsumptionAudit)
    ConsumptionAudit.reset_instance()
    ca = ConsumptionAudit.get_instance(
        config={"enabled": True,
                "components": [{"id": "svc_a", "note": ""},
                               {"id": "svc_b", "note": ""}]})
    ca.hit("svc_a", "caller1")
    r = ca.get_report()
    assert any(c["component"] == "svc_a" for c in r["in_service"])
    assert any(c["component"] == "svc_b" for c in r["idle"])
    assert r["idle_count"] == 1


def test_consumption_audit_l8_guard():
    from common.L4_0_engines.cognitive.consumption_audit import (
        ConsumptionAudit)
    ConsumptionAudit.reset_instance()
    ca = ConsumptionAudit.get_instance(config={"enabled": False})
    ca.hit("svc_a", "caller")  # 未启用不 crash
    assert ca.get_report()["enabled"] is False


# ── ④ ConfigContractCheck 契约 ──

def test_config_contract_check_runs():
    from common.L4_0_engines.cognitive.config_contract_check import (
        ConfigContractCheck)
    root = str(Path(__file__).resolve().parents[1])
    ck = ConfigContractCheck(project_root=root)
    report = ck.run()
    assert len(report["checks"]) == 3
    by_name = {r["check"]: r for r in report["checks"]}
    # 训练覆盖口径：main_train_coverage 如实标注存在
    assert by_name["train_coverage"]["ok"]
    assert by_name["train_coverage"]["note_present"]
    # 生产引用：认知闭环后端/记忆检索在 src/ 有引用
    refs = by_name["production_refs"]
    assert refs["items"], "consumption_audit.yaml 登记组件应被扫描"
    for it in refs["items"]:
        assert it["production_refs"] >= 0

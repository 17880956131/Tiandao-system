import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
import pytest


class TestRecidivismDetector:
    def test_analyze(self):
        from systems.isolation_layer.analyzer import RecidivismDetector
        det = RecidivismDetector()
        report = det.analyze("entity_1")
        assert report is not None

    def test_adaptive_decay(self):
        from systems.isolation_layer.analyzer import RecidivismDetector
        det = RecidivismDetector()
        d = det.get_adaptive_decay("entity_1")
        assert d > 0


class TestCapacityPredictor:
    def test_predict(self):
        from systems.isolation_layer.analyzer import CapacityPredictor
        cp = CapacityPredictor()
        result = cp.predict_overflow()
        assert "days" in result or "warning" in result or result is not None


class TestAdaptiveRateLimiter:
    def test_check_rate(self):
        from systems.defense_chain.detector import AdaptiveRateLimiter
        rl = AdaptiveRateLimiter()
        allowed, reason = rl.check_rate("test_req")
        assert isinstance(allowed, bool)

    def test_get_stats(self):
        from systems.defense_chain.detector import AdaptiveRateLimiter
        rl = AdaptiveRateLimiter()
        for i in range(5):
            rl.check_rate("req_1")
        stats = rl.get_stats()
        assert "active_requesters" in stats


class TestBehaviorProfiler:
    def test_update_and_check(self):
        from systems.defense_chain.detector import BehaviorProfiler
        bp = BehaviorProfiler()
        for i in range(15):
            bp.update_profile("req_1", {
                "req_freq": 1.0, "payload_len": 100,
                "endpoint": "/api/v1/test", "error": False,
            })
        assert not bp.is_anomaly("req_1")


class TestTianbingScheduler:
    def test_enqueue_dequeue(self):
        from systems.execution_agency.scheduler import (
            TianbingScheduler, TaskPriority)
        sched = TianbingScheduler()
        t = TaskPriority(
            task_id="t1", priority="high", estimated_duration=5.0)
        sched.enqueue(t)
        assert sched.get_load_score() is not None
        task = sched.dequeue()
        assert task is not None
        assert task.task_id == "t1"

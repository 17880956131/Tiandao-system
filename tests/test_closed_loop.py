import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
import pytest


class TestFeedbackCollector:
    def test_collect_and_aggregate(self):
        from tiandao.foundation.closed_loop_orchestrator import (
            FeedbackCollector, FeedbackSignal)
        fc = FeedbackCollector(window_size=50)
        for i in range(20):
            fc.collect(FeedbackSignal(
                step=i, loss=1.0 / (i + 1), accuracy=0.5 + i * 0.02,
                throughput=10.0, latency_ms=5.0, rejection_rate=0.01,
                custom_metrics={"energy": 0.5 + i * 0.01}))
        agg = fc.aggregate(window=10)
        assert "mean_loss" in agg
        assert "mean_throughput" in agg
        assert 0 < agg["mean_accuracy"] < 1

    def test_improvement_score(self):
        from tiandao.foundation.closed_loop_orchestrator import (
            FeedbackCollector, FeedbackSignal)
        fc = FeedbackCollector(window_size=50)
        for i in range(30):
            loss = 2.0 if i < 15 else 1.0
            fc.collect(FeedbackSignal(step=i, loss=loss))
        score = fc.get_improvement_score(window=10)
        assert score > 0

    def test_reset(self):
        from tiandao.foundation.closed_loop_orchestrator import FeedbackCollector, FeedbackSignal
        fc = FeedbackCollector(window_size=10)
        fc.collect(FeedbackSignal(step=0, loss=0.5))
        fc.reset()
        assert fc.aggregate() == {}


class TestClosedLoopOrchestrator:
    def test_bind_and_status(self):
        from tiandao.foundation.closed_loop_orchestrator import ClosedLoopOrchestrator
        import torch.nn as nn

        model = nn.Linear(4, 2)
        orch = ClosedLoopOrchestrator(max_epochs=5)

        def dummy_train(batch):
            return model(batch).sum(), {"accuracy": 0.8}

        orch.bind_train(model, dummy_train)
        orch.bind_infer(model, model.forward)

        status = orch.get_status()
        assert status["epoch"] == 0
        assert not status["running"]
        assert not status["converged"]
        assert status["train_loss"] == 0.0

import sys, os, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import pytest


class TestHealthCheck:
    def test_check_returns_report(self):
        from tiandao.toolkit.system_health import HealthCheck
        hc = HealthCheck()
        report = hc.check()
        assert report.status in ("healthy", "warning", "critical")
        assert report.memory_percent >= 0
        assert report.cpu_count >= 1
        assert report.python_version != ""

    def test_quick_status(self):
        from tiandao.toolkit.system_health import HealthCheck
        hc = HealthCheck()
        status = hc.quick_status()
        assert "system" in status
        assert "model" in status
        assert "uptime_sec" in status


class TestSystemMonitor:
    def test_record_and_metrics(self):
        from tiandao.toolkit.system_health import SystemMonitor
        sm = SystemMonitor(window_size=50)
        for i in range(20):
            sm.record_request(latency_ms=5.0 + i * 0.1)
        metrics = sm.get_metrics()
        assert metrics["throughput_rps"] >= 0
        assert metrics["latency_p50_ms"] > 0
        assert metrics["error_rate"] >= 0

    def test_error_rate(self):
        from tiandao.toolkit.system_health import SystemMonitor
        sm = SystemMonitor(window_size=50)
        sm.record_request(latency_ms=5.0, is_error=True)
        sm.record_request(latency_ms=5.0)
        sm.record_request(latency_ms=5.0)
        sm.record_request(latency_ms=5.0, is_error=True)
        rate = sm.get_error_rate()
        assert 0.4 < rate < 0.6


class TestStructuredLogger:
    def test_log_and_read(self):
        from tiandao.toolkit.system_health import (
            StructuredLogger, HealthReport)
        tmp = tempfile.mkdtemp()
        slog = StructuredLogger(log_dir=tmp)
        slog.log_event("test", {"value": 42})
        slog.log_audit("test_action", "actor_1")
        stats = slog.get_stats()
        assert stats["log_files"] >= 1

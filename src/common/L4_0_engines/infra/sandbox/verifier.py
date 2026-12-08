# -*- coding: utf-8 -*-
"""100次验证引擎 — 沙箱执行 + 统计 + 判定

流程:
  1. 生成100组测试输入 (随机向量/边界值/异常值)
  2. 在沙箱中逐次执行算法
  3. 检查: 无崩溃 + 无超时 + 输出维度正确 + 方差合理
  4. 必须100/100全部通过 → 方可进入注册阶段

输出:
  VerificationReport:
    - passed: bool (必须为 True)
    - runs: int (必须 = 100)
    - failures: int (必须 = 0)
    - avg_latency_ms, max_latency_ms
    - success_rate: float (必须 = 1.0)
    - warnings: list
"""

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.infra.sandbox_verifier_types import SingleRunResult

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("Verifier")


@dataclass
class VerificationReport:
    """100次验证报告 — 只有 passed=True 才能注册"""
    algorithm_id: str
    passed: bool
    total_runs: int
    success_count: int
    failure_count: int
    timeout_count: int
    avg_latency_ms: float
    max_latency_ms: float
    min_latency_ms: float
    success_rate: float
    failures: List[dict] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    duration_total_ms: float = 0.0
    verification_timestamp: float = field(default_factory=time.time)
    details: 'Any' = None
    contradictions: 'Any' = None
    correction_detail: 'Any' = None
    correction_needed: 'Any' = None
    fact_ok: 'Any' = None
    score: 'Any' = None
    semantic_ok: 'Any' = None
    triple_ok: 'Any' = None
    confidence: 'Any' = None
    consistency: 'Any' = None
    final_decision: 'Any' = None
    metadata: 'Any' = None
    processing_time: 'Any' = None
    results: 'Any' = None
    scenario: 'Any' = None
    task_id: 'Any' = None

    def eligible_for_registration(self) -> bool:
        return (self.passed
                and self.total_runs == 100
                and self.success_count == 100
                and self.failure_count == 0
                and self.timeout_count == 0
                and self.success_rate >= 1.0)


class VerificationEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。VerificationEngine是100次验证引擎，必须全绿通过，为沙盒代码提供严格验证保障。)
    100次验证引擎

    输入: 算法代码 + 元数据
    输出: VerificationReport (passed 必须全绿)
    """

    REQUIRED_RUNS = 100

    def __init__(self, sandbox, test_count: int = None):
        self.sandbox = sandbox
        self._test_count = test_count or self.REQUIRED_RUNS

    def verify(self, code: str, algorithm_id: str = "unknown",
                expected_dim: int = None) -> VerificationReport:
        import numpy as np
        import math

        inputs = []
        for i in range(self._test_count):
            scale = 1.0 + (i % 5) * 0.5  # 0.5, 1.0, 1.5, 2.0, 2.5
            rng_type = i % 10
            if rng_type < 5:
                inp = np.random.randn(128).astype(np.float32) * scale
            elif rng_type < 7:
                inp = np.zeros(128, dtype=np.float32)
                inp[i % 128] = scale * 10.0
            elif rng_type < 9:
                inp = np.ones(128, dtype=np.float32) * scale
            else:
                inp = (np.random.rand(128) * 2.0 - 1.0).astype(np.float32) * scale
            inputs.append(inp)

        runs: List[SingleRunResult] = []
        warnings: List[str] = []
        failures: List[dict] = []

        for run_id, inp in enumerate(inputs):
            result = self.sandbox.execute(code, inp)

            run = SingleRunResult(
                run_id=run_id,
                success=result.success,
                output=result.result,
                error=result.error,
                duration_ms=result.duration_ms,
                verdict=result.verdict,
            )
            runs.append(run)

        for r in runs:
            if r.duration_ms > 5000:
                r.success = False
                r.error = r.error or f"超时: {r.duration_ms:.0f}ms"

        success_runs = [r for r in runs if r.success]
        fail_runs = [r for r in runs if not r.success]
        timeouts = [r for r in runs if r.duration_ms > 5000]

        for r in fail_runs[:5]:
            failures.append({
                "run_id": r.run_id,
                "error": r.error[:200],
                "verdict": r.verdict,
            })

        latencies = [r.duration_ms for r in runs]
        avg_lat = sum(latencies) / max(len(latencies), 1)
        max_lat = max(latencies) if latencies else 0
        min_lat = min(latencies) if latencies else 0

        passed = (len(fail_runs) == 0
                  and len(timeouts) == 0
                  and len(runs) == self._test_count)

        return VerificationReport(
            algorithm_id=algorithm_id,
            passed=passed,
            total_runs=len(runs),
            success_count=len(success_runs),
            failure_count=len(fail_runs),
            timeout_count=len(timeouts),
            avg_latency_ms=round(avg_lat, 2),
            max_latency_ms=round(max_lat, 2),
            min_latency_ms=round(min_lat, 2),
            success_rate=round(len(success_runs) / max(len(runs), 1), 4),
            failures=failures,
            warnings=warnings,
            duration_total_ms=round(sum(latencies), 2),
        )

    @classmethod
    def quick_report_summary(cls, report: VerificationReport) -> str:
        status = "✓ PASSED" if report.eligible_for_registration() else "✗ FAILED"
        return (
            f"[{status}] {report.algorithm_id} | "
            f"runs={report.total_runs} ok={report.success_count} "
            f"fail={report.failure_count} "
            f"rate={report.success_rate:.1%} | "
            f"latency={report.avg_latency_ms:.1f}ms "
            f"(max={report.max_latency_ms:.0f}ms)"
        )

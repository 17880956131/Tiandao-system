
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.evolution.genetic_isolation_types import OffspringDescriptor
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.L4_0_engines.infra.sandbox.smolvm.sandbox.adapter import (
    SmolvmSandboxAdapter,
    SmolvmSandboxConfig,
)

logger = logging.getLogger(__name__)


@dataclass
class IsolationEvaluationResult:
    offspring_id: str = ""
    success: bool = False
    compile_ok: bool = False
    runtime_ok: bool = False
    exit_code: int = -1
    stdout: str = ""
    stderr: str = ""
    compile_stderr: str = ""
    score: float = 0.0
    behavior_match: bool = False
    anomaly_score: float = 0.0
    resource_usage: Dict[str, float] = field(default_factory=dict)
    vm_id: str = ""
    elapsed_ms: float = 0.0
    verdict: str = "pending"
    security_events: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "offspring_id": self.offspring_id, "success": self.success,
            "compile": self.compile_ok, "runtime": self.runtime_ok,
            "score": round(self.score, 3),
            "anomaly": round(self.anomaly_score, 3),
            "behavior_ok": self.behavior_match,
            "verdict": self.verdict,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "stdout": self.stdout[:200],
            "security_events": self.security_events[:5],
        }


SANDBOX_WRAPPER_PYTHON = """
import sys
import time
import resource
import signal
import traceback
import json

MAX_MEMORY = {max_memory_mb} * 1024 * 1024
MAX_TIME = {max_runtime_ms} / 1000.0

def set_limits():
    try:
        if hasattr(resource, 'RLIMIT_AS'):
            resource.setrlimit(resource.RLIMIT_AS, (MAX_MEMORY, MAX_MEMORY))
        if hasattr(resource, 'RLIMIT_CPU'):
            resource.setrlimit(resource.RLIMIT_CPU, (int(MAX_TIME) + 2, int(MAX_TIME) + 2))
    except Exception:
        pass
    signal.signal(signal.SIGALRM, lambda *_: sys.exit(137))
    signal.alarm(int(MAX_TIME) + 2)

RESULT = {"success": False, "output": {}, "error": "", "anomaly_flags": []}

try:
    set_limits()
    start = time.time()

{offspring_code}

    result = {entrypoint}()
    elapsed = time.time() - start

    RESULT["success"] = True
    RESULT["output"] = result if isinstance(result, dict) else {"value": str(result)}
    RESULT["elapsed_ms"] = elapsed * 1000

except SystemExit as e:
    RESULT["error"] = "超时/内存超限"
    RESULT["anomaly_flags"].append("resource_limit")
except MemoryError:
    RESULT["error"] = "内存溢出"
    RESULT["anomaly_flags"].append("memory_overflow")
except Exception as e:
    RESULT["error"] = str(e)[:500]
    RESULT["anomaly_flags"].append("runtime_exception")
    if any(kw in str(e).lower() for kw in ["open(", "exec(", "eval(", "__import__", "subprocess"]):
        RESULT["anomaly_flags"].append("dangerous_call")

print(json.dumps(RESULT, ensure_ascii=False, default=str))
"""


class GeneticIsolationEvaluator(BaseModule):

    DEFAULT_SCORE_WEIGHTS = {
        "correctness": 0.40,
        "performance": 0.20,
        "isolation_bonus": 0.15,
        "behavior_match": 0.15,
        "no_anomaly": 0.10,
    }

    def __init__(self, smolvm_adapter: Any = None,
                   max_parallel_vms: int = 8,
                   default_timeout_ms: float = 15000.0,
                   score_weights: Dict[str, float] = None):
        self._smolvm = smolvm_adapter
        self.max_parallel_vms = max_parallel_vms
        self.default_timeout_ms = default_timeout_ms
        self.score_weights = score_weights or dict(self.DEFAULT_SCORE_WEIGHTS)

        self._evaluation_log: List[IsolationEvaluationResult] = []
        self._total_evaluations = 0
        self._batch_results: List[Dict] = []

        if self._smolvm is None:
            try:
                self._smolvm = SmolvmSandboxAdapter()
            except Exception as e:
                logger.debug("SmolvmSandboxAdapter 初始化失败: %s", str(e)[:80])

    def prepare_offspring_sandbox(self, offspring: OffspringDescriptor
                                     ) -> str:
        raw_lines = offspring.code.strip().split("\n")
        base_indent = min(
            (len(line) - len(line.lstrip()) for line in raw_lines if line.strip()),
            default=0,
        )
        indented_code = "\n".join(
            "    " + line[base_indent:] if line.strip() else ""
            for line in raw_lines
        )
        wrapped = (
            SANDBOX_WRAPPER_PYTHON
            .replace("{max_memory_mb}", str(offspring.max_memory_mb))
            .replace("{max_runtime_ms}", str(offspring.max_runtime_ms))
            .replace("{offspring_code}", indented_code)
            .replace("{entrypoint}", offspring.entrypoint)
        )
        return wrapped

    def evaluate_offspring(self, offspring: OffspringDescriptor,
                             vm_name: str = "") -> IsolationEvaluationResult:
        self._total_evaluations += 1
        oid = offspring.offspring_id or f"offspring_{self._total_evaluations}"
        vmid = vm_name or f"eval_vm_{oid}"
        t0 = time.time() * 1000

        security_events: List[str] = []
        result = IsolationEvaluationResult(
            offspring_id=oid, verdict="pending",
        )

        code = offspring.code.strip()
        if not code:
            result.verdict = "empty_code"
            result.elapsed_ms = time.time() * 1000 - t0
            return result

        wrapped = self.prepare_offspring_sandbox(offspring)

        compile_ok = True
        compile_stderr = ""
        try:
            compile(wrapped, f"<offspring_{oid}>", "exec")
        except SyntaxError as e:
            compile_ok = False
            compile_stderr = str(e)
            security_events.append(f"compile_error:{str(e)[:80]}")
        except Exception as e:
            compile_ok = False
            compile_stderr = str(e)

        if not compile_ok:
            result.compile_ok = False
            result.compile_stderr = compile_stderr
            result.score = -1.0
            result.verdict = "compile_failed"
            result.security_events = security_events
            result.elapsed_ms = time.time() * 1000 - t0
            self._evaluation_log.append(result)
            return result

        config = SmolvmSandboxConfig(
            image="python:3.12-alpine",
            cpus=1,
            mem_mb=offspring.max_memory_mb + 256,
            net_enabled=False,
            ephemeral=True,
            timeout_ms=offspring.max_runtime_ms + 5000,
        )

        try:
            exec_result = self._smolvm.run_ephemeral(
                command=f"python3 -c '{wrapped[:2000]}'",
                config=config,
                task_id=f"genetic_{oid}",
            )

            result.compile_ok = True
            result.vm_id = exec_result.vm_id

            if exec_result.success:
                try:
                    parsed = json.loads(exec_result.stdout) if exec_result.stdout else {}
                except json.JSONDecodeError as e:
                    logger.warning("evaluate_offspring 执行失败: %s", e)
                    parsed = {"success": False, "error": "parse_error"}

                result.runtime_ok = bool(parsed.get("success", False))
                result.stdout = exec_result.stdout[:1000]
                result.stderr = exec_result.stderr[:500]
                result.exit_code = exec_result.exit_code

                anomaly_flags = parsed.get("anomaly_flags", [])
                if anomaly_flags:
                    security_events.extend(anomaly_flags)
                    result.anomaly_score = len(anomaly_flags) * 0.25

                output_data = parsed.get("output", {})
                result.resource_usage = {
                    "elapsed_ms": parsed.get("elapsed_ms", 0),
                }

                result.score = self._compute_score(result, offspring, anomaly_flags)

                if result.anomaly_score >= 0.5:
                    result.verdict = "dangerous"
                elif result.runtime_ok and result.score >= 0.6:
                    result.verdict = "passed"
                elif result.runtime_ok:
                    result.verdict = "weak"
                else:
                    result.verdict = "failed"
            else:
                result.runtime_ok = False
                result.stderr = exec_result.stderr[:500]
                result.verdict = "runtime_failed"
                result.score = -0.5

                if "timeout" in exec_result.stderr.lower():
                    security_events.append("timeout")
                    result.anomaly_score = 0.7
                elif "killed" in exec_result.stderr.lower():
                    security_events.append("killed_by_system")
                    result.anomaly_score = 0.9

        except Exception as e:
            result.runtime_ok = False
            result.stderr = str(e)[:500]
            result.verdict = "vm_error"
            result.score = -2.0
            security_events.append(f"vm_error:{str(e)[:60]}")

        result.security_events = security_events
        result.elapsed_ms = time.time() * 1000 - t0
        self._evaluation_log.append(result)
        return result

    def _compute_score(self, result: IsolationEvaluationResult,
                         offspring: OffspringDescriptor,
                         anomaly_flags: List[str]) -> float:
        w = self.score_weights
        score = 0.0

        correctness = 1.0 if result.runtime_ok else 0.0
        score += correctness * w["correctness"]

        perf = max(0.0, 1.0 - result.resource_usage.get("elapsed_ms", 0) / offspring.max_runtime_ms)
        score += perf * w["performance"]

        isolation = 1.0
        score += isolation * w["isolation_bonus"]

        behavior = 1.0 if result.behavior_match else 0.3
        score += behavior * w["behavior_match"]

        no_anomaly = max(0.0, 1.0 - result.anomaly_score)
        score += no_anomaly * w["no_anomaly"]

        return round(score, 4)

    def evaluate_population(self, offsprings: List[OffspringDescriptor],
                              max_parallel: int = 0) -> Dict[str, Any]:
        max_par = max_parallel or self.max_parallel_vms
        results: Dict[str, IsolationEvaluationResult] = {}

        for offspring in offsprings:
            result = self.evaluate_offspring(offspring)
            results[offspring.offspring_id] = result

        scores = [r.score for r in results.values() if r.score > -100]
        verdicts: Dict[str, int] = {}
        for r in results.values():
            verdicts[r.verdict] = verdicts.get(r.verdict, 0) + 1

        top_n = sorted(results.values(), key=lambda r: r.score, reverse=True)[:10]

        return {
            "n_offsprings": len(offsprings),
            "n_evaluated": len(results),
            "verdicts": verdicts,
            "avg_score": round(np.mean(scores), 4) if scores else 0.0,
            "max_score": round(np.max(scores), 4) if scores else 0.0,
            "min_score": round(np.min(scores), 4) if scores else 0.0,
            "dangerous_count": sum(1 for r in results.values() if r.verdict == "dangerous"),
            "passed_count": sum(1 for r in results.values() if r.verdict == "passed"),
            "top_performers": [r.to_dict() for r in top_n[:5]],
        }

    def evaluate_with_triple_verification(self,
                                            offspring: OffspringDescriptor,
                                            triple_verification: Any = None
                                            ) -> IsolationEvaluationResult:
        result = self.evaluate_offspring(offspring)

        if result.compile_ok and result.runtime_ok and triple_verification:
            try:
                fact = {
                    "claim": f"子代 {offspring.offspring_id} 行为符合预期: "
                             f"{offspring.expected_behavior[:200]}",
                    "confidence": result.score,
                    "line_type": "offspring_eval",
                }
                verification = triple_verification.verify_from_triple_verification([fact])
                if verification.n_contradicted > 0:
                    result.behavior_match = False
                    result.verdict = "behavior_mismatch"
                    result.security_events.append("triple_verification:failure")
            except Exception as e:
                logger.warning("evaluate_with_triple_verification 执行失败: %s", e)

        return result

    def batch_benchmark_generations(self, n_generations: int = 5,
                                      n_offspring_per_gen: int = 10
                                      ) -> Dict[str, Any]:
        gen_results: List[Dict] = []
        total_evaluated = 0

        for gen in range(n_generations):
            offsprings = []
            for i in range(n_offspring_per_gen):
                dna = {
                    "learning_rate": 0.001 + np.random.random() * 0.01,
                    "hidden_dim": int(64 + np.random.randint(0, 128)),
                    "dropout": 0.1 + np.random.random() * 0.3,
                    "activation": np.random.choice(["relu", "gelu", "silu", "tanh"]),
                }

                code = (
                    "import random\n"
                    "import math\n\n"
                    "def main():\n"
                    "    results = {}\n"
                    "    results['score'] = random.random()\n"
                    "    results['params'] = " + json.dumps(dna) + "\n"
                    "    results['test_loss'] = random.random() * 0.5 + 0.1\n"
                    "    return results\n"
                )
                offsprings.append(OffspringDescriptor(
                    offspring_id=f"gen{gen}_offspring{i}",
                    generation=gen, dna=dna, code=code,
                    entrypoint="main",
                    expected_behavior="返回评分和参数",
                ))

            pop_result = self.evaluate_population(offsprings)
            pop_result["generation"] = gen
            gen_results.append(pop_result)
            total_evaluated += pop_result["n_evaluated"]

        avg_scores = [g["avg_score"] for g in gen_results]
        avg_dangerous = [g["dangerous_count"] for g in gen_results]

        return {
            "n_generations": n_generations,
            "n_offspring_per_gen": n_offspring_per_gen,
            "total_evaluated": total_evaluated,
            "avg_score_over_gens": round(np.mean(avg_scores), 4),
            "avg_score_trend": [round(s, 4) for s in avg_scores],
            "avg_dangerous_per_gen": round(np.mean(avg_dangerous), 1),
            "generations": [
                {"gen": g["generation"], "avg_score": g["avg_score"],
                 "passed": g["passed_count"], "dangerous": g["dangerous_count"]}
                for g in gen_results
            ],
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_evaluations": self._total_evaluations,
            "max_parallel_vms": self.max_parallel_vms,
            "default_timeout_ms": self.default_timeout_ms,
            "score_weights": self.score_weights,
            "log_size": len(self._evaluation_log),
            "recent_verdicts": {
                v: sum(1 for r in self._evaluation_log[-50:] if r.verdict == v)
                for v in ["passed", "failed", "dangerous", "compile_failed", "weak"]
            },
        }


__all__ = [
    "GeneticIsolationEvaluator",
    "OffspringDescriptor",
    "IsolationEvaluationResult",
]

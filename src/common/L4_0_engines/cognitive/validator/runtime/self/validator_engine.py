import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .runtime_self_validator_comparator import OutputComparator
from .runtime_self_validator_types import DiffReport, DiffSeverity, ModuleTrack
from common.L3_0_base import BaseModule

_logger = logging.getLogger("RuntimeSelfValidator")

PROJECT_ROOT = Path(__file__).resolve().parents[7]


class RuntimeSelfValidator(BaseModule):
    """
    运行时自检验证器。

    用法:
      validator = RuntimeSelfValidator()
      validator.register_module(
          "consciousness_encode",
          prod_fn=lambda x: hilbert.encode(x),
          test_fn=lambda x: hilbert.encode_v2(x),
      )
      report = validator.validate("consciousness_encode", sensory_input)
      if not report.passed:
          validator._handle_failure(report)
    """

    def __init__(
        self,
        report_dir: str = "logs/self_validation/",
        validate_every_n: int = 1,
        max_history: int = 1000,
    ):
        self._tracks: Dict[str, ModuleTrack] = {}
        self._comparator = OutputComparator()
        self._history: List[DiffReport] = []
        self._failure_count: Dict[str, int] = {}
        self._total_count: Dict[str, int] = {}
        self._lock = threading.Lock()
        self._validate_every_n = validate_every_n
        self._step_counter: Dict[str, int] = {}
        self._max_history = max_history

        self._report_dir = Path(PROJECT_ROOT) / report_dir
        self._report_dir.mkdir(parents=True, exist_ok=True)

        self._telemetry_callback: Optional[Callable] = None
        self._auto_correct_callback: Optional[Callable] = None

    def register_module(
        self,
        name: str,
        prod_fn: Callable,
        test_fn: Optional[Callable] = None,
        golden_fn: Optional[Callable] = None,
        min_diff_severity: DiffSeverity = DiffSeverity.MINOR,
    ):
        with self._lock:
            self._tracks[name] = ModuleTrack(
                name=name,
                prod_fn=prod_fn,
                test_fn=test_fn or prod_fn,
                golden_fn=golden_fn,
                enabled=True,
                min_diff_severity=min_diff_severity,
            )
            self._failure_count[name] = 0
            self._total_count[name] = 0
            self._step_counter[name] = 0
        _logger.info("[自检] 注册双轨模块: %s", name)

    def unregister_module(self, name: str):
        with self._lock:
            self._tracks.pop(name, None)

    def set_telemetry_callback(self, callback: Callable[[DiffReport], None]):
        self._telemetry_callback = callback

    def set_auto_correct_callback(self, callback: Callable[[DiffReport], Any]):
        self._auto_correct_callback = callback

    def validate(self, name: str, *args, **kwargs) -> DiffReport:
        if name not in self._tracks:
            return DiffReport(
                module_name=name,
                passed=False,
                severity=DiffSeverity.CRITICAL,
                error=f"模块未注册: {name}",
            )

        track = self._tracks[name]
        if not track.enabled:
            return DiffReport(module_name=name, passed=True)

        with self._lock:
            self._step_counter[name] += 1
        step = self._step_counter[name]

        if step % self._validate_every_n != 0:
            return DiffReport(
                module_name=name,
                passed=True,
                details={"skipped": True, "step": step},
            )

        t0 = time.time()
        try:
            prod_output = track.prod_fn(*args, **kwargs)
            prod_ok = True
            prod_err = ""
        except Exception as e:
            prod_output = None
            prod_ok = False
            prod_err = f"{type(e).__name__}: {str(e)[:200]}"
        prod_ms = (time.time() - t0) * 1000

        t0 = time.time()
        try:
            test_output = track.test_fn(*args, **kwargs)
            test_ok = True
            test_err = ""
        except Exception as e:
            test_output = None
            test_ok = False
            test_err = f"{type(e).__name__}: {str(e)[:200]}"
        test_ms = (time.time() - t0) * 1000

        golden_output = None
        if track.golden_fn:
            try:
                golden_output = track.golden_fn(*args, **kwargs)
            except Exception as e:
                _logger.warning("validate 执行失败: %s", e)

        report = self._comparator.compare(
            prod_output, test_output, golden_output
        )
        report.module_name = name

        report.details["prod_ms"] = prod_ms
        report.details["test_ms"] = test_ms
        report.details["prod_ok"] = prod_ok
        report.details["test_ok"] = test_ok
        if prod_err:
            report.details["prod_error"] = prod_err
        if test_err:
            report.details["test_error"] = test_err
        if golden_output is not None:
            report.details["has_golden"] = True

        if not prod_ok and test_ok:
            report.passed = False
            report.severity = DiffSeverity.CRITICAL
            report.error = f"生产模块异常: {prod_err}"

        with self._lock:
            self._total_count[name] = self._total_count.get(name, 0) + 1
            if not report.passed:
                self._failure_count[name] = (
                    self._failure_count.get(name, 0) + 1
                )
            self._history.append(report)
            if len(self._history) > self._max_history:
                self._history = self._history[-self._max_history :]

        if not report.passed:
            self._on_failure(report)

        if self._telemetry_callback:
            try:
                self._telemetry_callback(report)
            except Exception as e:
                _logger.warning("validate 执行失败: %s", e)

        return report

    def _on_failure(self, report: DiffReport):
        level = "WARN"
        if report.severity in (DiffSeverity.MAJOR, DiffSeverity.CRITICAL):
            level = "ERROR"

        _logger.log(
            logging.WARNING if level == "WARN" else logging.ERROR,
            "[自检] %s 验证失败 [%s]: cos=%.3f l2=%.4f diff=%.1f%%",
            report.module_name,
            report.severity.value,
            report.cosine_sim,
            report.l2_distance,
            report.element_diff_pct * 100,
        )

        if self._auto_correct_callback and report.severity == DiffSeverity.CRITICAL:
            try:
                self._auto_correct_callback(report)
                _logger.info("[自检] 已触发自动修正: %s", report.module_name)
            except Exception as e:
                _logger.error("[自检] 自动修正失败: %s", e)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            per_module = {}
            for name in self._tracks:
                total = self._total_count.get(name, 0)
                failures = self._failure_count.get(name, 0)
                rate = failures / max(total, 1)
                per_module[name] = {
                    "total": total,
                    "failures": failures,
                    "failure_rate": round(rate, 4),
                    "enabled": self._tracks[name].enabled,
                }

            total_all = sum(v["total"] for v in per_module.values())
            fail_all = sum(v["failures"] for v in per_module.values())

            return {
                "modules_registered": len(self._tracks),
                "total_validations": total_all,
                "total_failures": fail_all,
                "failure_rate": round(fail_all / max(total_all, 1), 4),
                "per_module": per_module,
                "recent_failures": [
                    {
                        "module": r.module_name,
                        "severity": r.severity.value,
                        "cos_sim": round(r.cosine_sim, 4),
                        "timestamp": r.timestamp,
                    }
                    for r in self._history[-20:]
                    if not r.passed
                ],
            }

    def save_report(self):
        stats = self.get_stats()
        path = (
            self._report_dir
            / f"self_check_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        with open(path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        _logger.info("[自检] 报告已保存: %s", path)
        return str(path)

    def disable_module(self, name: str):
        if name in self._tracks:
            self._tracks[name].enabled = False

    def enable_module(self, name: str):
        if name in self._tracks:
            self._tracks[name].enabled = True


_validator_instance: Optional[RuntimeSelfValidator] = None


def get_validator() -> RuntimeSelfValidator:
    global _validator_instance
    if _validator_instance is None:
        _validator_instance = RuntimeSelfValidator()
    return _validator_instance


def register_consciousness_pipeline(hilbert, hub, nlg_model):
    validator = get_validator()

    def prod_encode(sensory_input):
        cpu_n = sensory_input.get("cpu_percent", 50) / 100.0
        psi = hilbert._state_vec
        self_p = float(np.abs(psi[0]) ** 2) if len(psi) > 0 else 0
        return {
            "self_p": self_p,
            "coherence": hilbert.coherence(),
            "entropy": hilbert.entropy(),
            "purity": hilbert.purity(),
        }

    def test_encode(sensory_input):
        hub.tick(sensory_input)
        psi = hilbert._state_vec
        return {
            "self_p": float(np.abs(psi[0]) ** 2) if len(psi) > 0 else 0,
            "coherence": hilbert.coherence(),
            "entropy": hilbert.entropy(),
            "purity": hilbert.purity(),
        }

    validator.register_module(
        "consciousness_encode",
        prod_fn=prod_encode,
        test_fn=test_encode,
    )

    _logger.info("[自检] 意识管道已注册双轨验证")


class RuntimeSelfValidatorEngine:
    """(P37 审计：项目共约100个Engine类。RuntimeSelfValidatorEngine当前仅pass存根，未实现。)
    [2026-08-28] 明确标注为未实现，调用即报错，避免空壳静默失败。
    注意：同文件中的 RuntimeSelfValidator 是有真实实现的类，不要混淆。
    """
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "RuntimeSelfValidatorEngine is a stub and not implemented. "
            "Use RuntimeSelfValidator (same module) instead, which has full implementation."
        )
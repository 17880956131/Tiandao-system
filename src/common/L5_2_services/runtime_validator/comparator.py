from datetime import datetime
from typing import Any, Optional

import numpy as np

from common.L3_0_base.validator.base import OutputComparatorBase
from common.L5_2_services.runtime_validator.runtime.self.validator_types import (
    DiffReport,
    DiffSeverity
)


from .base import RuntimeValidatorBase
class OutputComparator(OutputComparatorBase):
    """
    通用输出比较器。支持 NumPy、float、dict、str 等多种类型。

    比较策略:
      NumPy 数组 → cosine_sim + L2 + max_abs
      标量       → 相对误差
      Dict       → 逐key递归比较
      str        → 编辑距离
      None       → 总是通过
    """

    def __init__(
        self,
        cos_threshold: float = 0.95,
        l2_threshold: float = 0.1,
        max_abs_threshold: float = 0.01,
        elem_pct_threshold: float = 0.05,
    ):
        self.cos_threshold = cos_threshold
        self.l2_threshold = l2_threshold
        self.max_abs_threshold = max_abs_threshold
        self.elem_pct_threshold = elem_pct_threshold

    def compare(self, prod: Any, test: Any, golden: Any = None) -> DiffReport:
        report = DiffReport(
            module_name="unknown",
            timestamp=datetime.now().isoformat(),
            passed=True,
        )

        if prod is None and test is None:
            report.passed = True
            report.severity = DiffSeverity.NONE
            return report
        if prod is None or test is None:
            report.passed = False
            report.severity = DiffSeverity.CRITICAL
            report.error = "一侧输出为 None"
            report.prod_output = str(prod)[:100]
            report.test_output = str(test)[:100]
            return report

        report.type_match = type(prod) == type(test)
        if not report.type_match:
            report.passed = False
            report.severity = DiffSeverity.MAJOR
            report.error = (
                f"类型不匹配: {type(prod).__name__} vs {type(test).__name__}"
            )
            report.prod_output = str(prod)[:100]
            report.test_output = str(test)[:100]
            return report

        if isinstance(prod, np.ndarray):
            self._compare_ndarray(prod, test, golden, report)
        elif isinstance(prod, (int, float, complex)):
            self._compare_scalar(prod, test, golden, report)
        elif isinstance(prod, dict):
            self._compare_dict(prod, test, golden, report)
        elif isinstance(prod, (list, tuple)):
            self._compare_sequence(prod, test, golden, report)
        elif isinstance(prod, str):
            self._compare_string(prod, test, golden, report)
        else:
            self._compare_string(
                str(prod),
                str(test),
                str(golden) if golden else None,
                report,
            )

        return self._classify(report)

    def _compare_ndarray(
        self,
        prod: np.ndarray,
        test: np.ndarray,
        golden: Optional[np.ndarray],
        report: DiffReport,
    ):
        report.shape_match = prod.shape == test.shape
        report.dtype_match = prod.dtype == test.dtype
        report.prod_output = str(prod.shape)
        report.test_output = str(test.shape)

        p = prod.flatten().astype(np.float64)
        t = test.flatten().astype(np.float64)

        min_len = min(len(p), len(t))
        p = p[:min_len]
        t = t[:min_len]

        p_norm = np.linalg.norm(p) or 1e-12
        t_norm = np.linalg.norm(t) or 1e-12
        report.cosine_sim = float(np.dot(p, t) / (p_norm * t_norm))
        report.cosine_sim = max(-1.0, min(1.0, report.cosine_sim))

        report.l2_distance = float(np.linalg.norm(p - t) / min_len)

        abs_diff = np.abs(p - t)
        report.max_abs_diff = float(np.max(abs_diff))
        report.mean_abs_diff = float(np.mean(abs_diff))
        report.element_diff_pct = float(
            np.sum(abs_diff > self.max_abs_threshold) / len(abs_diff)
        )

        if golden is not None:
            g = golden.flatten().astype(np.float64)[:min_len]
            report.golden_output = str(golden.shape)
            report.details["golden_cos_sim"] = float(
                np.dot(p, g) / (np.linalg.norm(p) * np.linalg.norm(g) + 1e-12)
            )
            report.details["golden_l2"] = float(
                np.linalg.norm(p - g) / min_len
            )

    def _compare_scalar(self, prod, test, golden, report: DiffReport):
        report.prod_output = str(prod)
        report.test_output = str(test)
        p, t = float(prod), float(test)
        report.l2_distance = abs(p - t)
        report.max_abs_diff = abs(p - t)
        report.mean_abs_diff = abs(p - t)
        report.element_diff_pct = (
            1.0 if abs(p - t) > self.max_abs_threshold else 0.0
        )
        report.cosine_sim = 1.0 - min(1.0, abs(p - t) / (abs(p) + 1e-12))

    def _compare_dict(self, prod: dict, test: dict, golden, report: DiffReport):
        all_keys = set(prod.keys()) | set(test.keys())
        missing_prod = all_keys - set(prod.keys())
        missing_test = all_keys - set(test.keys())
        common = set(prod.keys()) & set(test.keys())

        diffs = 0
        total = len(common) or 1
        max_rel_error = 0.0

        for k in common:
            try:
                pv, tv = float(prod[k]), float(test[k])
                err = abs(pv - tv) / (abs(pv) + 1e-12)
                max_rel_error = max(max_rel_error, err)
                if err > self.max_abs_threshold:
                    diffs += 1
            except (ValueError, TypeError):
                if str(prod[k]) != str(test[k]):
                    diffs += 1

        report.element_diff_pct = diffs / total
        report.max_abs_diff = max_rel_error
        report.l2_distance = float(len(missing_prod) + len(missing_test))
        report.cosine_sim = 1.0 - report.element_diff_pct
        report.details["missing_in_prod"] = list(missing_prod)
        report.details["missing_in_test"] = list(missing_test)

    def _compare_sequence(self, prod, test, golden, report: DiffReport):
        p_arr = np.array(
            [float(x) if isinstance(x, (int, float)) else 0 for x in prod]
        )
        t_arr = np.array(
            [float(x) if isinstance(x, (int, float)) else 0 for x in test]
        )
        self._compare_ndarray(p_arr, t_arr, None, report)

    def _compare_string(
        self, prod: str, test: str, golden: Optional[str], report: DiffReport
    ):
        report.prod_output = prod[:100]
        report.test_output = test[:100]

        if prod == test:
            report.cosine_sim = 1.0
            report.l2_distance = 0.0
            return

        n = max(len(prod), len(test), 1)
        matches = sum(1 for a, b in zip(prod, test) if a == b)
        report.cosine_sim = matches / n
        report.l2_distance = 1.0 - matches / n
        report.element_diff_pct = 1.0 - matches / n
        report.max_abs_diff = 1.0 if prod != test else 0.0

    def _classify(self, report: DiffReport) -> DiffReport:
        cos_passed = report.cosine_sim >= self.cos_threshold
        l2_passed = report.l2_distance <= self.l2_threshold
        elem_passed = report.element_diff_pct <= self.elem_pct_threshold

        if cos_passed and l2_passed and elem_passed:
            report.passed = True
            report.severity = DiffSeverity.NONE
        elif cos_passed or l2_passed:
            report.passed = True
            report.severity = DiffSeverity.TOLERABLE
        elif report.element_diff_pct < 0.15:
            report.passed = False
            report.severity = DiffSeverity.MINOR
        elif report.element_diff_pct < 0.30:
            report.passed = False
            report.severity = DiffSeverity.MAJOR
        else:
            report.passed = False
            report.severity = DiffSeverity.CRITICAL

        return report

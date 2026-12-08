# -*- coding: utf-8 -*-
"""安全子系统 - 天矛探测模块"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import time
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class OffenseSpear(BaseModule):
    _tiandao_meta = {
        "name": "tianmao_spear",
        "brain_region": "thalamus_spear",
        "brain_function": "丘脑探测区 — 主动安全探测与威胁狩猎",
        "role": "auxiliary",
        "trainable": False,
        "call_method": "probe",
        "description": "主动安全探测与威胁狩猎",
    }

    def __init__(self):
        self._scan_results: List[Dict[str, Any]] = []
        self._adversarial_samples: List[Dict[str, Any]] = []
        self._probe_count = 0
        self._vulnerabilities_found = 0

    def generate_adversarial_input(
        self, base_input: np.ndarray, epsilon: float = 0.01
    ) -> np.ndarray:
        noise = np.random.randn(*base_input.shape).astype(np.float32) * epsilon
        adversarial = base_input.astype(np.float32) + noise
        return np.clip(adversarial, -10.0, 10.0)

    def probe_model_robustness(
        self,
        forward_fn: Callable[[np.ndarray], np.ndarray],
        base_input: np.ndarray,
        num_samples: int = 10,
        epsilon_range: Tuple[float, float] = (0.001, 0.1),
    ) -> Dict[str, Any]:
        base_output = forward_fn(base_input)
        base_norm = float(np.linalg.norm(np.asarray(base_output).ravel()))

        results = []
        max_shift = 0.0
        for _ in range(num_samples):
            eps = np.random.uniform(*epsilon_range)
            adv = self.generate_adversarial_input(base_input, eps)
            adv_output = forward_fn(adv)
            adv_norm = float(np.linalg.norm(np.asarray(adv_output).ravel()))
            shift = abs(adv_norm - base_norm) / max(base_norm, 1e-8)
            results.append({"epsilon": round(eps, 5), "output_shift": round(shift, 5)})
            max_shift = max(max_shift, shift)

        robust = max_shift < 0.5
        verdict = "resilient" if robust else "vulnerable"

        self._probe_count += 1
        if not robust:
            self._vulnerabilities_found += 1

        scan = {
            "base_norm": round(base_norm, 5),
            "max_output_shift": round(max_shift, 5),
            "samples": num_samples,
            "verdict": verdict,
            "time": time.time(),
        }
        self._scan_results.append(scan)
        if len(self._scan_results) > 50:
            self._scan_results = self._scan_results[-25:]

        return scan

    def scan_endpoint(self, endpoint: str) -> Dict[str, Any]:
        self._probe_count += 1
        suspicious = any(
            kw in endpoint.lower()
            for kw in [
                "admin",
                "eval",
                "exec",
                "sql",
                "inject",
                "../",
                "0.0.0.0",
            ]
        )
        result = {
            "endpoint": endpoint,
            "suspicious": suspicious,
            "recommendation": "block" if suspicious else "pass",
            "time": time.time(),
        }
        self._scan_results.append(result)
        if suspicious:
            self._vulnerabilities_found += 1
        return result

    def get_spear_report(self) -> Dict[str, Any]:
        return {
            "total_probes": self._probe_count,
            "vulnerabilities_found": self._vulnerabilities_found,
            "adversarial_samples_generated": len(self._adversarial_samples),
            "recent_scans": self._scan_results[-5:],
        }


__all__ = ["OffenseSpear"]

TianmaoSpear = OffenseSpear  # [品牌兼容] 旧名别名指向同一类（新代码请用 OffenseSpear）

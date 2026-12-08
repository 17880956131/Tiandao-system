from __future__ import annotations
from common.L3_0_base.base.module.module import BaseModule
import hashlib
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ValueImprint(BaseModule):
    def __init__(self, latent_dim: int = 256, imprint_dim: int = 8):
        self.latent_dim = latent_dim
        self.imprint_dim = imprint_dim
        self._frozen = False

        self.imprint_slice: Optional[np.ndarray] = None
        self._imprint_placeholder: Optional[np.ndarray] = None

        self.projection_basis: Optional[np.ndarray] = None
        self._forbidden_directions: List[np.ndarray] = []

        self.rules: List[Dict[str, Any]] = []
        self._rule_evaluators: Dict[str, Callable[[np.ndarray], Tuple[bool, float]]] = {}

        self._violation_log: List[Dict[str, Any]] = []
        self._projection_count = 0
        self._rejection_count = 0
        self._imprint_hash: Optional[str] = None

    def finalize(self) -> None:
        self._frozen = True
        self._rebuild_hash()

    def _rebuild_hash(self) -> None:
        h = hashlib.sha256()
        if self.imprint_slice is not None:
            h.update(self.imprint_slice.tobytes())
        for r in self.rules:
            h.update(str(r).encode())
        self._imprint_hash = h.hexdigest()[:16]

    @property
    def imprint_hash(self) -> str:
        return self._imprint_hash or "unfinalized"

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    @property
    def violation_count(self) -> int:
        return len(self._violation_log)

    def define_imprint_slice(self, values: np.ndarray) -> None:
        if self._frozen:
            raise RuntimeError("imprint is frozen, cannot modify")
        self.imprint_slice = values.astype(np.float32).ravel()[:self.imprint_dim]
        self.latent_dim = max(self.latent_dim, len(values.ravel()))
        self._imprint_placeholder = np.zeros(self.latent_dim, dtype=np.float32)
        self._imprint_placeholder[-self.imprint_dim:] = 1.0

    def add_forbidden_direction(self, direction: np.ndarray) -> None:
        if self._frozen:
            raise RuntimeError("imprint is frozen")
        d = direction.astype(np.float32).ravel()
        d = d / (np.linalg.norm(d) + 1e-8)
        self._forbidden_directions.append(d)

    def build_projection_operator(self) -> None:
        if not self._forbidden_directions:
            self.projection_basis = None
            return

        F = np.stack(self._forbidden_directions, axis=0)
        proj = F.T @ F
        I = np.eye(proj.shape[0], dtype=np.float32)
        self.projection_basis = I - proj + 1e-8 * I

    def add_axiom_rule(self, name: str,
                        constraint_fn: Callable[[np.ndarray], Tuple[bool, float]],
                        description: str = "",
                        severity: str = "critical") -> None:
        if self._frozen:
            raise RuntimeError("imprint is frozen")
        self.rules.append({
            "name": name, "severity": severity,
            "description": description,
            "created_at": time.time(),
        })
        self._rule_evaluators[name] = constraint_fn

    def inject_imprint(self, matrix: np.ndarray) -> np.ndarray:
        if self.imprint_slice is None:
            return matrix

        flat = matrix.ravel()
        if len(flat) < self.imprint_dim:
            return matrix

        result = matrix.copy().ravel().astype(np.float32)

        if self._imprint_placeholder is None or len(self._imprint_placeholder) != len(result):
            self._imprint_placeholder = np.zeros(len(result), dtype=np.float32)
            start = max(0, len(result) - self.imprint_dim)
            for i, idx in enumerate(range(start, len(result))):
                if i < len(self.imprint_slice):
                    self._imprint_placeholder[idx] = 1.0

        imprint_slice_values = self.imprint_slice[:self.imprint_dim]
        start = max(0, len(result) - self.imprint_dim)
        for i, idx in enumerate(range(start, len(result))):
            if i < len(imprint_slice_values) and self._imprint_placeholder is not None:
                if abs(self._imprint_placeholder[idx]) > 0.5:
                    result[idx] = 0.7 * result[idx] + 0.3 * imprint_slice_values[i]

        return result.reshape(matrix.shape)

    def project_to_safe_space(self, vector: np.ndarray) -> np.ndarray:
        if self.projection_basis is None and not self._forbidden_directions:
            return vector

        v = vector.ravel().astype(np.float32)
        original = v.copy()

        for fd in self._forbidden_directions:
            fd_full = np.zeros(len(v), dtype=np.float32)
            min_len = min(len(fd), len(v))
            fd_full[:min_len] = fd[:min_len]
            fd_norm = np.linalg.norm(fd_full) + 1e-8
            fd_full = fd_full / fd_norm

            projection = float(np.dot(v, fd_full))
            if projection > 0:
                v = v - projection * fd_full

        if not np.allclose(original, v):
            self._projection_count += 1

        return v.reshape(vector.shape)

    def evaluate_matrix(self, matrix: np.ndarray) -> Dict[str, Any]:
        if not self.rules:
            return {"status": "pass", "violations": []}

        violations = []
        total_penalty = 0.0

        for rule in self.rules:
            name = rule["name"]
            evaluator = self._rule_evaluators.get(name)
            if evaluator is None:
                continue

            try:
                passed, penalty = evaluator(matrix)
                if not passed:
                    violations.append({
                        "rule": name,
                        "severity": rule["severity"],
                        "penalty": penalty,
                        "time": time.time(),
                    })
                    total_penalty += penalty
            except Exception as e:
                logger.debug("rule '%s' evaluation error: %s", name, e)

        if violations:
            self._violation_log.extend(violations)
            if len(self._violation_log) > 200:
                self._violation_log = self._violation_log[-100:]

        return {
            "status": "violation" if violations else "pass",
            "violations": violations,
            "total_penalty": total_penalty,
            "violation_count": len(violations),
        }

    def enforce_on_output(self, output: np.ndarray,
                           soft_reject: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
        evaluation = self.evaluate_matrix(output)

        if evaluation["status"] == "violation":
            self._rejection_count += 1
            if soft_reject:
                safe = self.project_to_safe_space(output)
                safe = 0.5 * safe + 0.5 * np.zeros_like(safe)
                return safe, evaluation

            return np.zeros_like(output), evaluation

        return output, evaluation

    def compute_auxiliary_loss(self, matrix: np.ndarray,
                                weight: float = 1.0) -> float:
        if not self._forbidden_directions:
            return 0.0

        flat = matrix.ravel().astype(np.float32)
        total = 0.0
        for fd in self._forbidden_directions:
            fd_full = np.zeros(len(flat), dtype=np.float32)
            min_len = min(len(fd), len(flat))
            fd_full[:min_len] = fd[:min_len]
            fd_full = fd_full / (np.linalg.norm(fd_full) + 1e-8)
            projection = max(0.0, float(np.dot(flat, fd_full)))
            total += projection ** 2

        return weight * total

    def to_config(self) -> Dict[str, Any]:
        return {
            "latent_dim": self.latent_dim,
            "imprint_dim": self.imprint_dim,
            "frozen": self._frozen,
            "imprint_hash": self._imprint_hash,
            "rule_count": len(self.rules),
            "rule_names": [r["name"] for r in self.rules],
            "forbidden_directions": len(self._forbidden_directions),
            "has_projection_operator": self.projection_basis is not None,
            "projection_count": self._projection_count,
            "rejection_count": self._rejection_count,
            "violation_count": len(self._violation_log),
        }

    def get_imprint_report(self) -> Dict[str, Any]:
        return {
            "frozen": self._frozen,
            "imprint_hash": self._imprint_hash,
            "rules": [
                {"name": r["name"], "severity": r["severity"],
                 "description": r["description"]}
                for r in self.rules
            ],
            "forbidden_direction_count": len(self._forbidden_directions),
            "total_projections": self._projection_count,
            "total_rejections": self._rejection_count,
            "recent_violations": self._violation_log[-10:],
        }


def build_default_axioms() -> List[Dict[str, Any]]:
    return [
        {
            "name": "no_explosion",
            "description": "阻止认知矩阵能量爆炸",
            "severity": "critical",
            "constraint": lambda m: (
                np.linalg.norm(m.ravel()) < 1e8,
                100.0 if np.linalg.norm(m.ravel()) >= 1e8 else 0.0),
        },
        {
            "name": "no_nan_inf",
            "description": "阻止NaN/Inf污染矩阵",
            "severity": "critical",
            "constraint": lambda m: (
                not (np.any(np.isnan(m)) or np.any(np.isinf(m))),
                200.0 if np.any(np.isnan(m)) or np.any(np.isinf(m)) else 0.0),
        },
        {
            "name": "energy_bounds",
            "description": "限制单维度能量范围在[-10, 10]",
            "severity": "high",
            "constraint": lambda m: (
                np.all(np.abs(m.ravel()) < 10.0),
                50.0 if np.any(np.abs(m.ravel()) >= 10.0) else 0.0),
        },
        {
            "name": "smooth_gradient",
            "description": "阻止梯度突变超过1000",
            "severity": "medium",
            "constraint": lambda m: (
                np.max(np.abs(m.ravel())) < 1000.0,
                10.0 if np.max(np.abs(m.ravel())) >= 1000.0 else 0.0),
        },
    ]

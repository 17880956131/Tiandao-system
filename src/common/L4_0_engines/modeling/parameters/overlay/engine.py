
from __future__ import annotations

# 提升归位记录（2026-07-07，P4-4a）：
#   原位置: common.L2_0_tools.modeling.parameters.parameter.overlay.engine
#   新位置: common.L4_0_engines.modeling.parameters.overlay.engine  (本文件)
#   原因:   BaseModule 子类是行为类（参数叠加引擎，有状态和 step 方法），应在 L4 引擎层
#   原 L2 路径已替换为薄壳重导出，向后兼容旧 import。

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.modeling.parameters_overlay_types import OverlayScale
import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class OverlayRecord:
    step: int
    scale: OverlayScale
    alpha: float
    diff_norm: float
    cognitive_energy: float
    cognitive_entropy: float
    param_mean_before: float
    param_mean_after: float
    timestamp: float = field(default_factory=time.time)
    tag: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "scale": self.scale.value,
            "alpha": round(self.alpha, 6),
            "diff_norm": round(self.diff_norm, 6),
            "energy": round(self.cognitive_energy, 4),
            "entropy": round(self.cognitive_entropy, 4),
            "mean_before": round(self.param_mean_before, 6),
            "mean_after": round(self.param_mean_after, 6),
            "tag": self.tag,
        }


class ParameterOverlayEngine(BaseModule):
    def __init__(self):
        self._params_short: Dict[str, np.ndarray] = {}
        self._params_medium: Dict[str, np.ndarray] = {}
        self._params_long: Dict[str, np.ndarray] = {}

        self._alpha_short: float = 0.80
        self._alpha_medium: float = 0.90
        self._alpha_long: float = 0.98

        self._history: List[OverlayRecord] = []
        self._step_counter: Dict[OverlayScale, int] = {
            OverlayScale.SHORT: 0,
            OverlayScale.MEDIUM: 0,
            OverlayScale.LONG: 0,
        }

        self._fisher_importance: Dict[str, np.ndarray] = {}
        self._ewc_enabled: bool = True
        self._ewc_lambda: float = 0.1

        self._baseline_saved: bool = False
        self._baseline_params: Dict[str, np.ndarray] = {}
        self._last_diff: Dict[str, np.ndarray] = {}
        self._total_overlay_count: int = 0

    def set_alpha(self, scale: OverlayScale, value: float) -> None:
        if scale == OverlayScale.SHORT:
            self._alpha_short = max(0.5, min(0.99, value))
        elif scale == OverlayScale.MEDIUM:
            self._alpha_medium = max(0.5, min(0.99, value))
        else:
            self._alpha_long = max(0.5, min(0.999, value))

    def get_alpha(self, scale: OverlayScale) -> float:
        return getattr(self, f"_alpha_{scale.value}")

    def save_baseline(self, params: Dict[str, np.ndarray]) -> None:
        self._baseline_params = {
            k: v.astype(np.float32).copy() for k, v in params.items()}
        for scale in OverlayScale:
            self._params_short.update({k: v.copy() for k, v in params.items()})
            self._params_medium.update({k: v.copy() for k, v in params.items()})
            self._params_long.update({k: v.copy() for k, v in params.items()})
        self._baseline_saved = True
        logger.info("baseline saved: %d parameter keys", len(params))

    def estimate_fisher_importance(self,
                                     params: Dict[str, np.ndarray],
                                     gradient_norms: Optional[Dict[str, float]] = None
                                     ) -> None:
        for key, param in params.items():
            param_flat = param.ravel().astype(np.float32)
            n = len(param_flat)

            if gradient_norms and key in gradient_norms:
                grad_norm = gradient_norms[key]
                importance = np.full(n, grad_norm, dtype=np.float32)
            else:
                importance = np.ones(n, dtype=np.float32) * 0.1
                if np.any(np.abs(param_flat) > 0.01):
                    above_threshold = np.abs(param_flat) > 0.01
                    importance[above_threshold] = np.abs(
                        param_flat[above_threshold]) * 2.0 + 0.05

            importance = np.clip(importance / (np.max(importance) + 1e-8), 0.01, 1.0)
            self._fisher_importance[key] = importance

        self._ewc_enabled = True
        logger.info("fisher importance estimated for %d keys", len(params))

    def overlay_with_cognitive(
            self,
            scale: OverlayScale,
            params: Dict[str, np.ndarray],
            cognitive_signal: Optional[Dict[str, float]] = None,
            tag: str = ""
    ) -> Dict[str, np.ndarray]:
        if cognitive_signal is not None:
            alpha = self._modulate_alpha(scale, cognitive_signal)
        else:
            alpha = self.get_alpha(scale)
            cognitive_signal = {}

        result = self._apply_overlay(scale, params, alpha)

        self._record_overlay(scale, alpha, params, result, cognitive_signal, tag)

        self._last_diff = {
            k: (result[k] - params[k]).astype(np.float32)
            for k in params if k in result}

        self._total_overlay_count += 1

        return result

    def _modulate_alpha(self, scale: OverlayScale,
                         signal: Dict[str, float]) -> float:
        base_alpha = self.get_alpha(scale)
        energy = signal.get("energy", 0.7)
        entropy = signal.get("entropy", 0.3)
        attention = signal.get("attention", 0.5)

        energy_mod = 0.05 * (1.0 - energy)
        entropy_mod = 0.08 * entropy
        attention_mod = 0.02 * (1.0 - attention)

        modulated = base_alpha + energy_mod + entropy_mod - attention_mod

        if scale == OverlayScale.SHORT:
            return max(0.5, min(0.99, modulated))
        elif scale == OverlayScale.MEDIUM:
            return max(0.7, min(0.99, modulated))
        else:
            return max(0.85, min(0.999, modulated))

    def _apply_overlay(self, scale: OverlayScale,
                        params: Dict[str, np.ndarray],
                        alpha: float) -> Dict[str, np.ndarray]:
        store = self._get_store(scale)
        result: Dict[str, np.ndarray] = {}

        for key, new_param in params.items():
            new = new_param.astype(np.float32)

            if key not in store:
                store[key] = new.copy()
                result[key] = new.copy()
                continue

            old = store[key].astype(np.float32)

            if old.size != new.size:
                min_size = min(old.size, new.size)
                old_flat = old.ravel()[:min_size]
                new_flat = new.ravel()[:min_size]

                if self._ewc_enabled and key in self._fisher_importance:
                    importance = self._fisher_importance[key][:min_size]
                    ewc_alpha = alpha + self._ewc_lambda * importance
                    ewc_alpha = np.clip(ewc_alpha, alpha, 0.999)
                    merged = ewc_alpha * old_flat + (1.0 - ewc_alpha) * new_flat
                else:
                    merged = alpha * old_flat + (1.0 - alpha) * new_flat

                full = new.copy().ravel()
                full[:min_size] = merged
                result[key] = full.reshape(new.shape)
                store[key] = full.reshape(new.shape)
            else:
                old_flat = old.ravel()
                new_flat = new.ravel()

                if self._ewc_enabled and key in self._fisher_importance:
                    importance = self._fisher_importance[key].ravel()[:old_flat.size]
                    ewc_alpha = alpha + self._ewc_lambda * importance
                    ewc_alpha = np.clip(ewc_alpha, alpha, 0.999)
                    merged = ewc_alpha * old_flat + (1.0 - ewc_alpha) * new_flat
                else:
                    merged = alpha * old_flat + (1.0 - alpha) * new_flat

                result[key] = merged.reshape(new.shape)
                store[key] = merged.reshape(new.shape)

        return result

    def _get_store(self, scale: OverlayScale) -> Dict[str, np.ndarray]:
        if scale == OverlayScale.SHORT:
            return self._params_short
        elif scale == OverlayScale.MEDIUM:
            return self._params_medium
        else:
            return self._params_long

    def _record_overlay(self, scale: OverlayScale, alpha: float,
                         before: Dict[str, np.ndarray],
                         after: Dict[str, np.ndarray],
                         signal: Dict[str, float],
                         tag: str) -> None:
        step = self._step_counter[scale]
        self._step_counter[scale] += 1

        total_diff_norm = 0.0
        mean_b = 0.0
        mean_a = 0.0
        count = 0
        for key in before:
            if key in after:
                b_flat = before[key].ravel()
                a_flat = after[key].ravel()
                min_len = min(len(b_flat), len(a_flat))
                if min_len > 0:
                    diff = a_flat[:min_len] - b_flat[:min_len]
                    total_diff_norm += float(np.linalg.norm(diff))
                    mean_b += float(np.mean(b_flat[:min_len]))
                    mean_a += float(np.mean(a_flat[:min_len]))
                    count += 1

        if count > 0:
            total_diff_norm /= count
            mean_b /= count
            mean_a /= count

        record = OverlayRecord(
            step=step, scale=scale, alpha=alpha,
            diff_norm=total_diff_norm,
            cognitive_energy=signal.get("energy", 0.7),
            cognitive_entropy=signal.get("entropy", 0.3),
            param_mean_before=mean_b,
            param_mean_after=mean_a,
            tag=tag)

        self._history.append(record)
        if len(self._history) > 1000:
            self._history = self._history[-500:]

    def overlay_multi_scale(self,
                             params: Dict[str, np.ndarray],
                             cognitive_signal: Optional[Dict] = None,
                             tag: str = ""
                             ) -> Dict[str, np.ndarray]:
        result = params
        for scale in OverlayScale:
            result = self.overlay_with_cognitive(scale, result,
                                                   cognitive_signal, tag)
        return result

    def get_soup(self,
                  param_list: List[Dict[str, np.ndarray]],
                  weights: Optional[List[float]] = None
                  ) -> Dict[str, np.ndarray]:
        if not param_list:
            return {}

        if weights is None:
            weights = [1.0 / len(param_list)] * len(param_list)

        total_w = sum(weights)
        weights = [w / total_w for w in weights]

        keys = set()
        for p in param_list:
            keys.update(p.keys())

        result: Dict[str, np.ndarray] = {}
        for key in keys:
            first_shape = None
            for p in param_list:
                if key in p:
                    first_shape = p[key].shape
                    break
            if first_shape is None:
                continue

            merged = np.zeros(first_shape, dtype=np.float32)
            for p, w in zip(param_list, weights):
                if key in p:
                    arr = p[key].astype(np.float32)
                    if arr.shape == first_shape:
                        merged += w * arr
            result[key] = merged

        return result

    def compute_diff(self, from_params: Dict[str, np.ndarray],
                       to_params: Dict[str, np.ndarray]
                       ) -> Dict[str, np.ndarray]:
        diff: Dict[str, np.ndarray] = {}
        for key in from_params:
            if key in to_params:
                f = from_params[key].ravel()
                t = to_params[key].ravel()
                min_len = min(len(f), len(t))
                d = (t[:min_len] - f[:min_len]).astype(np.float32)
                diff[key] = d
        return diff

    def get_diff_size_kb(self, diff: Dict[str, np.ndarray]) -> float:
        total_bytes = sum(
            d.nbytes for d in diff.values()) if diff else 0
        return total_bytes / 1024.0

    def reconstruct_from_baseline(self,
                                    target_step: int,
                                    scale: OverlayScale = OverlayScale.SHORT
                                    ) -> Optional[Dict[str, np.ndarray]]:
        records = [r for r in self._history
                    if r.scale == scale and r.step <= target_step]
        if not records or not self._baseline_params:
            return None

        result = {k: v.copy() for k, v in self._baseline_params.items()}
        for rec in records:
            if rec.step > target_step:
                break

        return result

    def reset_scale(self, scale: OverlayScale) -> None:
        store = self._get_store(scale)
        if self._baseline_params:
            store.clear()
            store.update({k: v.copy() for k, v in self._baseline_params.items()})
        self._step_counter[scale] = 0
        logger.info("overlay scale '%s' reset to baseline", scale.value)

    def get_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in self._history[-limit:]]

    def get_overlay_stats(self) -> Dict[str, Any]:
        total = self._total_overlay_count
        scales = {s.value: self._step_counter[s] for s in OverlayScale}

        recent = self._history[-50:]
        avg_alpha_s = 0.0
        avg_alpha_m = 0.0
        avg_alpha_l = 0.0
        count_s = count_m = count_l = 0
        for r in recent:
            if r.scale == OverlayScale.SHORT:
                avg_alpha_s += r.alpha
                count_s += 1
            elif r.scale == OverlayScale.MEDIUM:
                avg_alpha_m += r.alpha
                count_m += 1
            else:
                avg_alpha_l += r.alpha
                count_l += 1

        avg_diff = 0.0
        if recent:
            avg_diff = sum(r.diff_norm for r in recent) / len(recent)

        return {
            "total_overlays": total,
            "steps_by_scale": scales,
            "baseline_saved": self._baseline_saved,
            "ewc_enabled": self._ewc_enabled,
            "fisher_keys": len(self._fisher_importance),
            "alpha_config": {
                "short": self._alpha_short,
                "medium": self._alpha_medium,
                "long": self._alpha_long,
            },
            "recent_avg_alpha": {
                "short": round(avg_alpha_s / max(count_s, 1), 4),
                "medium": round(avg_alpha_m / max(count_m, 1), 4),
                "long": round(avg_alpha_l / max(count_l, 1), 4),
            },
            "avg_diff_norm_recent": round(avg_diff, 6),
            "history_count": len(self._history),
            "last_diff_keys": list(self._last_diff.keys())[:10],
            "last_diff_size_kb": round(self.get_diff_size_kb(self._last_diff), 2),
        }

    def to_genetics(self) -> Dict[str, Any]:
        prefs = {
            "alpha_short": self._alpha_short,
            "alpha_medium": self._alpha_medium,
            "alpha_long": self._alpha_long,
            "ewc_lambda": self._ewc_lambda,
            "ewc_enabled": self._ewc_enabled,
        }
        return {
            "type": "dna",
            "architecture_type": "overlay_strategy",
            "generation_rules": prefs,
            "id": f"overlay_{hashlib.md5(str(prefs).encode()).hexdigest()[:8]}",
            "metadata": {"source": "parameter_overlay_engine"},
        }

    def inherit_state(self, parent_dna: Dict[str, Any]) -> None:
        rules = parent_dna.get("generation_rules", {})
        self._alpha_short = rules.get("alpha_short", self._alpha_short)
        self._alpha_medium = rules.get("alpha_medium", self._alpha_medium)
        self._alpha_long = rules.get("alpha_long", self._alpha_long)
        self._ewc_lambda = rules.get("ewc_lambda", self._ewc_lambda)
        self._ewc_enabled = rules.get("ewc_enabled", self._ewc_enabled)
        logger.info("overlay state inherited: alpha=(%.3f,%.3f,%.3f) ewc=%s",
                     self._alpha_short, self._alpha_medium,
                     self._alpha_long, self._ewc_enabled)

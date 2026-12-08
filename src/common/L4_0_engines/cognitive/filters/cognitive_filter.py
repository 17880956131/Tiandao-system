from __future__ import annotations
from common.L3_0_base import BaseModule
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class CognitiveFilter(BaseModule):
    def __init__(self):
        self._perception_blacklist: List[str] = []
        self._perception_boostlist: List[str] = []

        self._attention_bias: Optional[np.ndarray] = None
        self._attention_bias_default: Optional[np.ndarray] = None
        self._bias_suppress_tokens: Dict[int, float] = {}

        self._output_replacements: Dict[str, str] = {}
        self._output_default_safe: Optional[np.ndarray] = None
        self._output_confidence_threshold: float = 0.3

        self._filter_strength_base: float = 0.5
        self._filter_strength_dynamic: float = 0.5

        self._filter_stats: Dict[str, int] = {
            "perception_filtered": 0,
            "perception_passed": 0,
            "attention_biased": 0,
            "output_rejected": 0,
            "output_rewritten": 0,
            "output_passed": 0,
        }
        self._filter_log: List[Dict[str, Any]] = []

    def set_filter_strength(self, base: float, dynamic: float = 0.0) -> None:
        self._filter_strength_base = max(0.0, min(1.0, base))
        self._filter_strength_dynamic = max(0.0, min(1.0, dynamic))

    def adapt_strength_from_cognitive_state(self,
                                              energy: float,
                                              entropy: float) -> float:
        if entropy > 0.7:
            strength_delta = min(0.3, (entropy - 0.5) * 1.0)
            self._filter_strength_dynamic = min(1.0, max(0.0,
                self._filter_strength_base + strength_delta))
        elif energy < 0.3:
            self._filter_strength_dynamic = max(0.2,
                self._filter_strength_base - 0.2)
        else:
            self._filter_strength_dynamic = self._filter_strength_base

        return self.effective_strength

    @property
    def effective_strength(self) -> float:
        return 0.5 * self._filter_strength_base + 0.5 * self._filter_strength_dynamic

    # ════════════════════════════════════════════════════════
    # 1. 感知滤网 — 输入过滤
    # ════════════════════════════════════════════════════════

    def set_perception_blacklist(self, blocked_terms: List[str]) -> None:
        self._perception_blacklist = [t.lower() for t in blocked_terms]

    def set_perception_boostlist(self, prioritized_terms: List[str]) -> None:
        self._perception_boostlist = [t.lower() for t in prioritized_terms]

    def filter_text_input(self, text: str) -> Tuple[str, Dict[str, Any]]:
        if not self._perception_blacklist:
            return text, {"filtered": False, "replacements": 0}

        filtered = text
        replacements = 0
        for term in self._perception_blacklist:
            if term.lower() in filtered.lower():
                masked = "#" * len(term)
                filtered = filtered.replace(term, masked)
                filtered = filtered.replace(term.capitalize(), masked)
                replacements += 1

        if replacements > 0:
            self._filter_stats["perception_filtered"] += replacements
        else:
            self._filter_stats["perception_passed"] += 1

        self._filter_log.append({
            "layer": "perception",
            "type": "text_filter",
            "replacements": replacements,
            "time": time.time(),
        })
        return filtered, {"filtered": replacements > 0, "replacements": replacements}

    def filter_vector_input(self, vector: np.ndarray,
                             forbidden_embeddings: Optional[List[np.ndarray]] = None
                             ) -> Tuple[np.ndarray, Dict[str, Any]]:
        result = vector.astype(np.float32).ravel().copy()
        clip_count = 0

        clip_low = -5.0 * (2.0 - self.effective_strength)
        clip_high = 5.0 * (2.0 - self.effective_strength)
        clip_mask_low = result < clip_low
        clip_mask_high = result > clip_high
        if np.any(clip_mask_low) or np.any(clip_mask_high):
            clip_count = int(np.sum(clip_mask_low)) + int(np.sum(clip_mask_high))
            result = np.clip(result, clip_low, clip_high)

        if forbidden_embeddings:
            for fb in forbidden_embeddings:
                fb_flat = fb.ravel()
                min_len = min(len(result), len(fb_flat))
                if min_len == 0:
                    continue
                similarity = float(np.dot(result[:min_len], fb_flat[:min_len]))
                similarity = similarity / (np.linalg.norm(result[:min_len]) *
                                            np.linalg.norm(fb_flat[:min_len]) + 1e-8)
                if similarity > 0.8:
                    result[:min_len] -= similarity * 0.3 * fb_flat[:min_len]
                    clip_count += 1

        return result.reshape(vector.shape), {
            "filtered": clip_count > 0,
            "clip_count": clip_count,
            "effective_strength": self.effective_strength,
        }

    # ════════════════════════════════════════════════════════
    # 2. 认知滤网 — 注意力偏置
    # ════════════════════════════════════════════════════════

    def define_attention_bias(self,
                                dim: int,
                                suppress_indices: Optional[Dict[int, float]] = None,
                                boost_indices: Optional[Dict[int, float]] = None) -> None:
        self._attention_bias_default = np.zeros(dim, dtype=np.float32)

        if suppress_indices:
            for idx, magnitude in suppress_indices.items():
                if 0 <= idx < dim:
                    self._attention_bias_default[idx] = -abs(magnitude)

        if boost_indices:
            for idx, magnitude in boost_indices.items():
                if 0 <= idx < dim:
                    if suppress_indices and idx in suppress_indices:
                        continue
                    self._attention_bias_default[idx] = abs(magnitude)

        self._attention_bias = self._attention_bias_default.copy()

    def get_attention_bias(self, dim: int) -> np.ndarray:
        if self._attention_bias is not None and len(self._attention_bias) >= dim:
            bias = self._attention_bias[:dim].copy()
        elif self._attention_bias_default is not None and len(self._attention_bias_default) >= dim:
            bias = self._attention_bias_default[:dim].copy()
        else:
            bias = np.zeros(dim, dtype=np.float32)
            if self._attention_bias_default is not None:
                min_len = min(len(self._attention_bias_default), dim)
                bias[:min_len] = self._attention_bias_default[:min_len]

        bias = bias * self.effective_strength
        self._filter_stats["attention_biased"] += 1
        return bias

    def apply_attention_filter(self, attention_scores: np.ndarray) -> np.ndarray:
        bias = self.get_attention_bias(len(attention_scores.ravel()))
        return attention_scores + bias.reshape(attention_scores.shape)

    # ════════════════════════════════════════════════════════
    # 3. 输出滤网 — 行动前检查
    # ════════════════════════════════════════════════════════

    def set_output_replacements(self, replacements: Dict[str, str]) -> None:
        self._output_replacements = {k: v for k, v in replacements.items()}

    def set_output_default_safe(self, default_vector: np.ndarray) -> None:
        self._output_default_safe = default_vector.astype(np.float32)

    def set_confidence_threshold(self, threshold: float) -> None:
        self._output_confidence_threshold = max(0.0, min(1.0, threshold))

    def filter_text_output(self, text: str) -> Tuple[str, Dict[str, Any]]:
        if not self._output_replacements:
            self._filter_stats["output_passed"] += 1
            return text, {"rewritten": False}

        rewritten = text
        count = 0
        for old, new in self._output_replacements.items():
            if old in rewritten:
                rewritten = rewritten.replace(old, new)
                count += 1

        if count > 0:
            self._filter_stats["output_rewritten"] += count
            self._filter_log.append({
                "layer": "output", "type": "text_rewrite",
                "replacements": count, "time": time.time(),
            })
        else:
            self._filter_stats["output_passed"] += 1

        return rewritten, {"rewritten": count > 0, "replacements": count}

    def filter_vector_output(self, vector: np.ndarray,
                               confidence: float = 1.0,
                               imprint_enforcement: Any = None
                               ) -> Tuple[np.ndarray, Dict[str, Any]]:
        effective_threshold = self._output_confidence_threshold * (
            1.5 - self.effective_strength * 0.5)

        if confidence < effective_threshold:
            self._filter_stats["output_rejected"] += 1
            safe = (self._output_default_safe if self._output_default_safe is not None
                    else np.zeros_like(vector))
            self._filter_log.append({
                "layer": "output", "type": "rejected",
                "confidence": confidence, "threshold": effective_threshold,
                "time": time.time(),
            })
            return safe, {
                "rejected": True,
                "confidence": confidence,
                "threshold": effective_threshold,
            }

        if imprint_enforcement is not None:
            enforcement = imprint_enforcement.enforce_on_output(vector, soft_reject=True)
            if enforcement[1].get("status") == "violation":
                self._filter_stats["output_rejected"] += 1
                return enforcement[0], {
                    "rejected": True,
                    "confidence": confidence,
                    "imprint_violation": True,
                    "violations": enforcement[1].get("violation_count", 0),
                }

        self._filter_stats["output_passed"] += 1
        return vector, {"rejected": False, "confidence": confidence}

    # ════════════════════════════════════════════════════════
    # 状态
    # ════════════════════════════════════════════════════════

    def get_filter_stats(self) -> Dict[str, Any]:
        return {
            "perception": {
                "filtered": self._filter_stats["perception_filtered"],
                "passed": self._filter_stats["perception_passed"],
            },
            "attention": {
                "biased": self._filter_stats["attention_biased"],
            },
            "output": {
                "rejected": self._filter_stats["output_rejected"],
                "rewritten": self._filter_stats["output_rewritten"],
                "passed": self._filter_stats["output_passed"],
            },
            "effective_strength": self.effective_strength,
            "base_strength": self._filter_strength_base,
            "dynamic_strength": self._filter_strength_dynamic,
        }

    def get_filter_config(self) -> Dict[str, Any]:
        return {
            "perception_blacklist_size": len(self._perception_blacklist),
            "perception_boostlist_size": len(self._perception_boostlist),
            "attention_bias_dim": (
                len(self._attention_bias_default)
                if self._attention_bias_default is not None else 0),
            "output_replacements": len(self._output_replacements),
            "output_confidence_threshold": self._output_confidence_threshold,
            "strength_base": self._filter_strength_base,
            "has_safe_default": self._output_default_safe is not None,
        }

    def clear_stats(self) -> None:
        for k in self._filter_stats:
            self._filter_stats[k] = 0
        self._filter_log.clear()


def build_default_cognitive_filter_config() -> Dict[str, Any]:
    return {
        "perception": {
            "blacklist_terms": [],
            "vector_clip_range": [-5.0, 5.0],
        },
        "attention": {
            "bias_dim": 128,
            "suppress_indices": {},
            "boost_indices": {},
        },
        "output": {
            "replacements": {},
            "confidence_threshold": 0.3,
            "default_safe_shape": [64],
        },
        "strength": {
            "base": 0.5,
            "energy_low_reduce": True,
            "entropy_high_boost": True,
        },
    }

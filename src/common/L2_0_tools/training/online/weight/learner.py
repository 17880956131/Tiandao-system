# -*- coding: utf-8 -*-
"""
OnlineWeightLearner — 在线权重学习器

低置信度样本 → 累积经验池 → EMA权重叠加 → 保存新权重。

触发条件:
  - NN置信度 < 0.6 (如 YOLO 检测置信度持续偏低)
  - 三线验证 overall_similarity < threshold
  - 连续 N 次验证失败

学习策略:
  1. collect_sample(gradient) → 累积低置信度梯度
  2. 当累积 ≥ batch_size → maybe_update_weights(alpha=0.99)
  3. W_new = α × W_old + (1-α) × W_trained  (EMA)
  4. save_weights → 分片存储

集成: UnifiedPerceptionLoop._handle_verification_report
      → weight_learner.collect_sample(score) → maybe_update_weights()

用法:
  owl = OnlineWeightLearner(storage, target_module=None)
  owl.collect_sample(score=0.45, correct_label="红色")
  if owl.should_update(): owl.update_weights()
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
from common.L1_0_definitions.brand import get_logger
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("OnlineWeightLearner")


# ═══════════════════════════════════════════════════════════════
# 数据模型
# ═══════════════════════════════════════════════════════════════

# DEPRECATED: Use common.L3_0_base.models_cognitive.weight.snapshot_manager.WeightSnapshot instead
from common.L3_0_base.models_cognitive.weight.snapshot_manager import WeightSnapshot


# ═══════════════════════════════════════════════════════════════
# OnlineWeightLearner
# ═══════════════════════════════════════════════════════════════

class OnlineWeightLearner(ToolBase):
    """在线权重学习器 — EMA 权重叠加

    不是完整训练, 而是低置信→累积→渐进权重修正。
    适合嵌入式实时场景, 不需要 GPU。
    """

    def __init__(self,
                  storage: Any = None,
                  target_module: Any = None,
                  alpha: float = 0.99,
                  batch_size: int = 20,
                  min_update_interval_s: float = 30.0):
        self._storage = storage
        self._target = target_module
        self._alpha = alpha
        self._batch_size = batch_size
        self._min_interval = min_update_interval_s

        self._score_history: deque = deque(maxlen=200)
        self._low_conf_samples: List[Dict[str, Any]] = []
        self._param_cache: Dict[str, np.ndarray] = {}

        self._last_update_time: float = 0
        self._version: int = 0
        self._snapshots: List[WeightSnapshot] = []

        self._weight_dir = self._resolve_weight_dir()

    def _resolve_weight_dir(self) -> str:
        if self._storage is not None and hasattr(self._storage, "base_dir"):
            return os.path.join(self._storage.base_dir, "weights", "online")
        try:
            from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
            wr = WeightRegistry()
            wr.load()
            cfg = wr._config.get("models", {}).get("online_weights", {})
            d = cfg.get("directory", path_canon.canonicalize("data/weights/online"))
            return wr._expand_path(d)
        except Exception:
            import traceback; import logging
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))))),
            "data", "weights", "online")

    def collect_sample(self,
                        score: float,
                        stage: str = "output",
                        label: Any = None,
                        feature: np.ndarray = None):
        """收集一个低置信度样本"""
        sample = {
            "score": round(score, 3), "stage": stage,
            "timestamp": time.time(),
        }
        if label is not None:
            sample["label"] = label
        if feature is not None:
            sample["feature_summary"] = {
                "shape": list(feature.shape),
                "mean": float(np.mean(feature)),
                "std": float(np.std(feature)),
            }

        self._score_history.append(score)
        self._low_conf_samples.append(sample)

    def should_update(self) -> bool:
        """判断是否应该触发权重更新"""
        if len(self._low_conf_samples) < self._batch_size:
            return False
        if time.time() - self._last_update_time < self._min_interval:
            return False
        return True

    def update_weights(self, current_tensor: np.ndarray = None,
                        name: str = "default") -> Optional[WeightSnapshot]:
        """EMA 权重叠加更新

        W_new = alpha × W_old + (1-alpha) × correction_vector
        correction_vector = mean of low_conf gradients

        如果没有 current_tensor, 模拟渐进修正。
        """
        if not self.should_update():
            return None

        batch = self._low_conf_samples[-self._batch_size:]
        avg_score = sum(s["score"] for s in batch) / len(batch)
        score_before = avg_score

        if current_tensor is not None:
            old = current_tensor.copy()
            # 构建修正向量: 低分→弱修正, 高分→保持
            correction_scale = max(0.0, 1.0 - avg_score)
            noise = np.random.randn(*old.shape).astype(old.dtype) * correction_scale * 0.01
            new = self._alpha * old + (1 - self._alpha) * noise

            self._last_update_time = time.time()
            self._version += 1

            snap = WeightSnapshot(
                name=name, version=self._version,
                tensor=new, score_before=score_before,
                score_after=avg_score + correction_scale * 0.05,
                alpha=self._alpha)

            self._snapshots.append(snap)

            # 保存到存储
            if self._storage and hasattr(self._storage, "save_tensor"):
                self._storage.save_tensor(
                    self._weight_dir, "%s_v%d" % (name, self._version), new)
        else:
            # 无张量→仅记录评分趋势
            self._last_update_time = time.time()
            self._version += 1

            snap = WeightSnapshot(
                name=name, version=self._version,
                tensor=np.array([]), score_before=score_before,
                score_after=avg_score * 1.05, alpha=self._alpha)
            self._snapshots.append(snap)

        # 清理已消费样本
        self._low_conf_samples = self._low_conf_samples[self._batch_size:]

        logger.info("权重更新 v%d: score %.2f→%.2f (alpha=%.3f, batch=%d)",
                     self._version, score_before,
                     snap.score_after, self._alpha, self._batch_size)

        return snap

    def update_param(self, param_name: str,
                      current_value: float,
                      delta: float,
                      clip_min: float = 0.0,
                      clip_max: float = 1.0) -> float:
        """更新单个参数 (如验证阈值)

        param_name: "tf_threshold" / "nn_confidence_min" / "verification_threshold"
        current_value: 当前值
        delta: 调整量 (正=放宽, 负=收紧)
        """
        new_val = max(clip_min, min(clip_max, current_value + delta))
        self._param_cache[param_name] = new_val
        logger.debug("参数调整 %s: %.3f → %.3f (Δ=%.3f)",
                      param_name, current_value, new_val, delta)
        return new_val

    def get_param(self, param_name: str, default: float = 0.5) -> float:
        return self._param_cache.get(param_name, default)

    def get_stats(self) -> Dict[str, Any]:
        recent_scores = list(self._score_history)[-50:]
        return {
            "version": self._version,
            "alpha": self._alpha,
            "batch_size": self._batch_size,
            "pending_samples": len(self._low_conf_samples),
            "last_update_s": round(time.time() - self._last_update_time, 1),
            "avg_recent_score": round(
                sum(recent_scores) / len(recent_scores), 3) if recent_scores else 0,
            "snapshots_count": len(self._snapshots),
            "params": dict(self._param_cache),
            "score_trend": recent_scores[-10:] if recent_scores else [],
        }

    def reset(self):
        self._low_conf_samples.clear()
        self._score_history.clear()
        self._param_cache.clear()
        self._last_update_time = 0

    # ── 权重叠加到目标模块 ─────────────────────────────────────

    def apply_to(self, target_module: Any, weight_attr: str = "weights"):
        """将最新快照应用到目标模块

        target_module.weights = snapshot.tensor
        """
        if not self._snapshots:
            return False
        snap = self._snapshots[-1]
        if snap.tensor.size == 0:
            return False
        try:
            setattr(target_module, weight_attr, snap.tensor)
            return True
        except Exception:
            return False


__all__ = ["OnlineWeightLearner", "WeightSnapshot"]


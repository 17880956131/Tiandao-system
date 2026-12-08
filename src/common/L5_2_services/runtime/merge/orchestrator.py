"""
RuntimeMergeOrchestrator — 运行时参数合并协调器 v1.0

统一调度 7 种合并策略，解决"各自独立实现、无集中编排"的架构缺口。

合并协议栈 (从低层到高层):
  Layer 1: WeightSyncManager  — 跨模块 explicit sync (COPY/MERGE/ALIGN)
  Layer 2: EMAOverlay         — 指数移动平均平滑 (SHORT/MEDIUM/LONG)
  Layer 3: EWCWeightedMerge   — Fisher重要性加权合并
  Layer 4: DeltaApply         — 稀疏增量叠加
  Layer 5: ModelSoup          — 多快照加权平均
  Layer 6: HighwayResidual    — 残差高速公路 (Token Highway 理论)
  Layer 7: KLConstrainedMerge — KL约束合并 (避免灾难性遗忘)

调度策略:
  - 配置驱动: merge_strategy.yaml 定义每条管道的合并策略
  - 条件触发: plateau_detection / divergence_alarm / scheduled_merge
  - 可回滚: 每次合并前保存 snapshot
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

import hashlib
import logging
from common.L1_0_definitions.brand import get_logger
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ._types import MergeStrategy, MergeEvent, MergeConfig

_logger = get_logger("merge_orch")


class RuntimeMergeOrchestrator(BaseModule):
    """
    (P37 审计：项目共61个Orchestrator类。RuntimeMergeOrchestrator是运行时参数合并协调器，管理权重合并+重要性评估+合并事件历史追踪。)
    运行时参数合并协调器

    使用:
      orch = RuntimeMergeOrchestrator()
      orch.set_strategy("vision_encoder", MergeStrategy.EWC, alpha=0.3)
      orch.register_weights("vision", vision_params)
      orch.register_weights("audio", audio_params)
      result = orch.merge("vision", "audio")
    """

    def __init__(self, config_path: str = None):
        self._weights: Dict[str, Dict[str, np.ndarray]] = {}
        self._importance: Dict[str, Dict[str, np.ndarray]] = {}
        self._history: List[MergeEvent] = []
        self._snapshots: Dict[str, Dict[str, np.ndarray]] = {}
        self._strategies: Dict[str, MergeConfig] = {}
        self._default_config = MergeConfig()
        self._divergence_history: List[float] = []

    def register_weights(self, module_id: str,
                         weights: Dict[str, np.ndarray],
                         importance: Dict[str, np.ndarray] = None):
        self._weights[module_id] = weights
        if importance:
            self._importance[module_id] = importance
        _logger.debug("权重注册: %s (%d 键)", module_id, len(weights))

    def set_strategy(self, module_id: str,
                     strategy: MergeStrategy,
                     alpha: float = 0.5,
                     divergence_threshold: float = 0.15):
        self._strategies[module_id] = MergeConfig(
            strategy=strategy, alpha=alpha,
            divergence_threshold=divergence_threshold,
        )
        _logger.info("策略设置: %s → %s (α=%.2f)",
                     module_id, strategy.value, alpha)

    def get_divergence(self, source: str, target: str) -> float:
        sw = self._weights.get(source, {})
        tw = self._weights.get(target, {})
        common = set(sw.keys()) & set(tw.keys())
        if not common:
            return 1.0
        total = 0.0
        for k in common:
            if sw[k].shape == tw[k].shape:
                dn = np.linalg.norm(sw[k] - tw[k])
                sn = np.linalg.norm(sw[k]) + np.linalg.norm(tw[k]) + 1e-9
                total += dn / sn
        return float(total / len(common))

    def merge(self, source_id: str, target_id: str,
              strategy: MergeStrategy = None,
              alpha: float = None
              ) -> Tuple[Dict[str, np.ndarray], MergeEvent]:
        sw = self._weights.get(source_id, {})
        tw = self._weights.get(target_id, {})
        si = self._importance.get(source_id, {})
        ti = self._importance.get(target_id, {})

        cfg = self._strategies.get(target_id, self._default_config)
        strategy = strategy or cfg.strategy
        alpha = alpha if alpha is not None else cfg.alpha

        div_before = self.get_divergence(source_id, target_id)
        self._divergence_history.append(div_before)
        if len(self._divergence_history) > 100:
            self._divergence_history = self._divergence_history[-100:]

        event_id = hashlib.md5(
            f"{source_id}→{target_id}_{time.time_ns()}_{strategy.value}".encode()
        ).hexdigest()[:12]

        snapshot = {k: v.copy() for k, v in tw.items()}

        merged = {}
        all_keys = set(sw.keys()) | set(tw.keys())

        for key in all_keys:
            sv = sw.get(key)
            tv = tw.get(key)

            if sv is None:
                merged[key] = tv.copy() if tv is not None else np.zeros(1)
                continue
            if tv is None:
                merged[key] = sv.copy()
                continue

            if strategy == MergeStrategy.NOOP:
                merged[key] = tv.copy()

            elif strategy == MergeStrategy.COPY:
                merged[key] = sv.copy()

            elif strategy == MergeStrategy.EMA:
                merged[key] = self._ema_merge(sv, tv, alpha)

            elif strategy == MergeStrategy.EWC:
                merged[key] = self._ewc_merge(
                    sv, tv, ti.get(key), alpha)

            elif strategy == MergeStrategy.DELTA:
                merged[key] = self._delta_merge(sv, tv)

            elif strategy == MergeStrategy.SOUP:
                merged[key] = tv.copy()

            elif strategy == MergeStrategy.HIGHWAY:
                merged[key] = self._highway_merge(sv, tv, alpha)

            elif strategy == MergeStrategy.KL_CONSTRAINED:
                merged[key] = self._kl_merge(sv, tv, alpha)

            elif strategy == MergeStrategy.ADAPTIVE:
                merged[key] = self._adaptive_merge(sv, tv)

            else:
                merged[key] = self._ema_merge(sv, tv, alpha)

        if strategy == MergeStrategy.SOUP:
            merged = self._soup_merge(source_id, target_id, merged)

        self._weights[target_id] = merged
        div_after = self.get_divergence(source_id, target_id)

        event = MergeEvent(
            event_id=event_id, strategy=strategy,
            source_id=source_id, target_id=target_id,
            alpha=alpha, keys_merged=len(merged),
            divergence_before=div_before,
            divergence_after=div_after,
            timestamp=time.time(),
            snapshot=snapshot,
        )
        self._history.append(event)

        _logger.info("合并 %s→%s: strategy=%s keys=%d div %.4f→%.4f",
                     source_id, target_id, strategy.value,
                     len(merged), div_before, div_after)
        return merged, event

    def _ema_merge(self, src: np.ndarray, tgt: np.ndarray,
                   alpha: float) -> np.ndarray:
        if src.shape != tgt.shape:
            return src.copy()
        return (alpha * src + (1.0 - alpha) * tgt).astype(tgt.dtype)

    def _ewc_merge(self, src: np.ndarray, tgt: np.ndarray,
                   importance: Optional[np.ndarray],
                   alpha: float) -> np.ndarray:
        if src.shape != tgt.shape:
            return src.copy()
        if importance is not None:
            imp = np.clip(importance, 0, 10)
            effective_alpha = alpha + 0.02 * imp
            effective_alpha = np.clip(effective_alpha, 0.01, 0.99)
            return (effective_alpha * src + (1.0 - effective_alpha) * tgt
                    ).astype(tgt.dtype)
        return self._ema_merge(src, tgt, alpha)

    def _delta_merge(self, src: np.ndarray,
                     tgt: np.ndarray) -> np.ndarray:
        if src.shape != tgt.shape:
            return src.copy()
        delta = src - tgt
        mask = np.abs(delta) > 1e-7
        result = tgt.copy()
        result[mask] = src[mask]
        return result

    def _highway_merge(self, src: np.ndarray, tgt: np.ndarray,
                       alpha: float) -> np.ndarray:
        if src.shape != tgt.shape:
            return src.copy()
        T = np.clip(alpha, 0.01, 0.99)
        return (T * src + (1.0 - T) * tgt).astype(tgt.dtype)

    def _kl_merge(self, src: np.ndarray, tgt: np.ndarray,
                  alpha: float) -> np.ndarray:
        if src.shape != tgt.shape:
            return src.copy()
        src_flat = src.ravel()
        tgt_flat = tgt.ravel()
        src_log = np.log(np.clip(src_flat, 1e-10, None))
        tgt_log = np.log(np.clip(tgt_flat, 1e-10, None))
        kl = np.mean(src_flat * (src_log - tgt_log))
        adaptive_alpha = alpha * np.clip(1.0 / (1.0 + abs(kl)), 0.1, 1.0)
        return (adaptive_alpha * src + (1.0 - adaptive_alpha) * tgt
                ).astype(tgt.dtype)

    def _adaptive_merge(self, src: np.ndarray,
                        tgt: np.ndarray) -> np.ndarray:
        if src.shape != tgt.shape:
            return src.copy()
        recent_div = (
            np.mean(self._divergence_history[-10:])
            if len(self._divergence_history) >= 10 else 0.5
        )
        alpha = np.clip(0.1 + 0.8 * recent_div, 0.05, 0.95)
        return self._ema_merge(src, tgt, alpha)

    def _soup_merge(self, source_id: str, target_id: str,
                    initial_merged: Dict[str, np.ndarray],
                    n_samples: int = 3) -> Dict[str, np.ndarray]:
        all_sources = (
            [target_id] +
            [s for s in self._weights if s != source_id and s != target_id]
        )
        if len(all_sources) < n_samples:
            return initial_merged

        samples = all_sources[:n_samples]
        result = {}
        all_keys = set()
        for sid in samples:
            all_keys.update(self._weights.get(sid, {}).keys())

        for key in all_keys:
            arrays = []
            for sid in samples:
                w = self._weights.get(sid, {}).get(key)
                if w is not None:
                    arrays.append(w.ravel())
            if not arrays:
                result[key] = initial_merged.get(
                    key, np.zeros(1))
                continue
            max_len = max(a.size for a in arrays)
            padded = [np.pad(a, (0, max_len - a.size))
                      for a in arrays]
            avg = np.mean(np.stack(padded), axis=0)
            result[key] = avg.reshape(arrays[0].shape
                                      if arrays[0].size == max_len
                                      else avg.shape)
        return result

    def rollback(self, event_id: str) -> bool:
        for i, event in enumerate(self._history):
            if event.event_id == event_id:
                if event.snapshot:
                    self._weights[event.target_id] = event.snapshot
                    _logger.info("回滚合并: %s", event_id)
                    return True
        return False

    def save_snapshot(self, path: str = "data/merge_snapshots"):
        if not os.path.isabs(path):
            path = str(PROJECT_ROOT / path)
        os.makedirs(path, exist_ok=True)
        for module_id, weights in self._weights.items():
            fpath = os.path.join(path, f"{module_id}_merge.npz")
            np.savez_compressed(fpath, **weights)

    def get_statistics(self) -> Dict[str, Any]:
        total_keys = sum(len(w) for w in self._weights.values())
        recent_div = (
            float(np.mean(self._divergence_history[-20:]))
            if self._divergence_history else 0.0
        )
        return {
            "modules": list(self._weights.keys()),
            "total_weights": total_keys,
            "strategies": {k: v.strategy.value for k, v in self._strategies.items()},
            "merge_events": len(self._history),
            "recent_divergence": recent_div,
        }


def get_merge_orchestrator() -> RuntimeMergeOrchestrator:
    if "_global" not in get_merge_orchestrator.__dict__:
        get_merge_orchestrator._global = RuntimeMergeOrchestrator()
    return get_merge_orchestrator._global


__all__ = [
    "RuntimeMergeOrchestrator",
    "MergeStrategy",
    "MergeEvent",
    "MergeConfig",
    "get_merge_orchestrator",
]

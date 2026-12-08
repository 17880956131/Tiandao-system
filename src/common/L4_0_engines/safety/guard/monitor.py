# -*- coding: utf-8 -*-
"""权重守卫 — EMA平滑 + NaN/Inf检测 + 范数监控 + 异常自动拒绝

对应风险: 参数熔断

三层防护:
  Layer 1: EMA 平滑        W = α·W_old + (1-α)·W_new   α=0.99 → 异常贡献仅1%
  Layer 2: NaN/Inf 检测    更新前检查 W_new → 有异常 → 拒绝本次更新
  Layer 3: 范数突变检测    更新前后比较 ‖W‖ → 突变 >10× → 拒绝

拒绝后触发:
  - increment anomaly counter
  - 若连续 N 次异常 → 触发回滚 (由 recovery 模块执行)
  - 记录日志
"""

import logging
from collections import deque
from dataclasses import field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.safety.guard_monitor_types import AnomalyReport

logger = logging.getLogger("WeightGuard")


class WeightGuard(BaseModule):
    """权重更新守卫

    每次权重更新前执行三层检查:
      guard.safe_update(W_old, W_new, step) → (W_safe, report)
    如果 report.anomaly → 返回 W_old (拒绝更新)
    """

    def __init__(self, ema_alpha: float = 0.99,
                 norm_ratio_threshold: float = 10.0,
                 anomaly_window: int = 100,
                 max_consecutive_anomalies: int = 5):
        self.ema_alpha = ema_alpha
        self.norm_ratio_threshold = norm_ratio_threshold
        self._anomaly_history = deque(maxlen=anomaly_window)
        self._max_consecutive = max_consecutive_anomalies
        self._consecutive_anomalies = 0
        self._total_updates = 0
        self._total_rejected = 0
        self._ema_cache: Dict[str, np.ndarray] = {}

    def safe_update(self, old_weight: np.ndarray,
                     new_weight: np.ndarray,
                     step: int = 0) -> Tuple[np.ndarray, AnomalyReport]:
        """安全更新 — 三层检查后返回安全权重 + 报告"""
        self._total_updates += 1

        # Layer 1: NaN/Inf 检测
        nan_count = int(np.sum(np.isnan(new_weight)))
        inf_count = int(np.sum(np.isinf(new_weight)))

        if nan_count > 0 or inf_count > 0:
            report = AnomalyReport(
                anomaly=True,
                reason=f"NaN={nan_count} Inf={inf_count}",
                nan_count=nan_count,
                inf_count=inf_count,
                step=step,
            )
            self._record_anomaly(report)
            return old_weight, report

        # Layer 2: 范数突变检测
        norm_before = float(np.linalg.norm(old_weight))
        norm_after = float(np.linalg.norm(new_weight))
        norm_ratio = norm_after / max(norm_before, 1e-8)

        if norm_ratio > self.norm_ratio_threshold or norm_ratio < (1.0 / self.norm_ratio_threshold):
            report = AnomalyReport(
                anomaly=True,
                reason=f"范数突变: {norm_before:.1f}→{norm_after:.1f} (×{norm_ratio:.1f})",
                norm_before=norm_before,
                norm_after=norm_after,
                norm_ratio=norm_ratio,
                step=step,
            )
            self._record_anomaly(report)
            return old_weight, report

        # Layer 3: EMA 平滑
        safe = self._ema_smooth(old_weight, new_weight)

        report = AnomalyReport(
            anomaly=False,
            norm_before=norm_before,
            norm_after=float(np.linalg.norm(safe)),
            norm_ratio=float(np.linalg.norm(safe)) / max(norm_before, 1e-8),
            step=step,
        )
        self._consecutive_anomalies = 0
        return safe, report

    def _ema_smooth(self, old: np.ndarray, new: np.ndarray) -> np.ndarray:
        """EMA: W_new = α·W_old + (1-α)·W_new"""
        alpha = self.ema_alpha
        smoothed = old.astype(np.float32) * alpha + new.astype(np.float32) * (1.0 - alpha)
        return smoothed.astype(old.dtype)

    def safe_update_dict(self, old_weights: Dict[str, np.ndarray],
                           new_weights: Dict[str, np.ndarray],
                           step: int = 0) -> Tuple[Dict[str, np.ndarray], List[AnomalyReport]]:
        """对权重字典执行批量安全更新"""
        safe_weights = {}
        reports = []
        for name in set(old_weights.keys()) | set(new_weights.keys()):
            ow = old_weights.get(name, np.zeros(1, dtype=np.float32))
            nw = new_weights.get(name, ow)
            safe, rep = self.safe_update(ow, nw, step)
            safe_weights[name] = safe
            if rep.anomaly:
                reports.append(rep)
                rep.reason = f"[{name}] {rep.reason}"
        return safe_weights, reports

    def _record_anomaly(self, report: AnomalyReport):
        self._anomaly_history.append(report)
        self._total_rejected += 1
        self._consecutive_anomalies += 1
        logger.warning("权重异常 #%d (连续=%d): %s",
                        self._total_rejected, self._consecutive_anomalies,
                        report.reason)

    def needs_rollback(self) -> bool:
        """连续异常数达阈值 → 需要回滚"""
        return self._consecutive_anomalies >= self._max_consecutive

    def get_stats(self) -> dict:
        recent_anomalies = sum(1 for a in self._anomaly_history if a.anomaly)
        return {
            "total_updates": self._total_updates,
            "total_rejected": self._total_rejected,
            "rejection_rate": round(
                self._total_rejected / max(self._total_updates, 1), 4),
            "consecutive_anomalies": self._consecutive_anomalies,
            "recent_anomalies": recent_anomalies,
            "needs_rollback": self.needs_rollback(),
            "ema_alpha": self.ema_alpha,
        }

    def reset_anomaly_counter(self):
        self._consecutive_anomalies = 0


class NormTracker(BaseModule):
    """权重的范数轨迹 — 用于早发现缓慢的参数退化"""

    def __init__(self, window: int = 50, warning_factor: float = 5.0):
        self._history: Dict[str, deque] = {}
        self._window = window
        self._warning_factor = warning_factor
        self._warnings: List[str] = []

    def track(self, weights: Dict[str, np.ndarray]):
        for name, w in weights.items():
            norm = float(np.linalg.norm(w))
            if name not in self._history:
                self._history[name] = deque(maxlen=self._window)
            hist = self._history[name]
            hist.append(norm)

            if len(hist) >= 10:
                avg = np.mean(list(hist)[:-1])
                if norm > avg * self._warning_factor:
                    msg = (f"范数漂移警告 [{name}]: current={norm:.1f} "
                           f"avg_history={avg:.1f} (×{norm/max(avg,1e-8):.1f})")
                    self._warnings.append(msg)
                    logger.warning(msg)

    def get_warnings(self) -> List[str]:
        return self._warnings[-20:]

    def clear_warnings(self):
        self._warnings.clear()

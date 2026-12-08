# -*- coding: utf-8 -*-
"""
TTT内训练动态监控探针 — 天眼效能监控
=======================================

对标 ViT³ 对天眼监控层的增强:

  ViT³ 的在线学习特性为天眼提供了全新的监控维度:

  传统监控指标:
    - 推理延迟 / 吞吐量 / 准确率 (纯性能指标)
    - 对"为什么慢""为什么错"缺乏内省能力

  TTT 新增监控维度:
    1. 梯度范数: 内训练的梯度大小 → "学习活跃度"
    2. 权重变化率: 每步权重变化的幅度 → "适应速度"
    3. 损失下降率: 内训练损失的收敛速度 → "学习效率"
    4. 梯度饱和检测: 梯度趋零 → "已充分学习"
    5. 异常学习检测: 梯度爆炸/NaN → "数据异常/模型受损"

  天眼对接:
    - TTTVisualPerceptionEncoder → TTTMonitoringProbe.probe()
    - → 学习活跃度报告
    - → 异常检测告警
    - → 三线验证触发 (当异常时)

用法:
  probe = TTTMonitoringProbe()
  status = probe.probe(ttt_encoder)
  # status: {learning_activity, anomaly_score, weight_health, ...}
"""

from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class TTTBlockMonitor(BaseModule):
    """单 TTT 块的内训练动态追踪器

    追踪指标:
      - gradient_norm: |g₁| + |g₂| — 当前学习的活跃度
      - weight_change: |w_new - w_old| / |w_old| — 权重的相对变化
      - swiglu_output_std: SwiGLU 输出的方差 — 响应多样性
    """

    def __init__(self, block_id: int, history_size: int = 200):
        self.block_id = block_id
        self._grad_norm_history: deque = deque(maxlen=history_size)
        self._weight_change_history: deque = deque(maxlen=history_size)

        self._prev_w1: Optional[np.ndarray] = None
        self._prev_w2: Optional[np.ndarray] = None

    def snapshot(self, ttt_attention) -> Dict[str, float]:
        """对 TTT 块的当前状态快照

        Args:
            ttt_attention: TTTAttention 实例

        Returns:
            {gradient_norm, weight_change, ...}
        """
        w1, w2 = ttt_attention.swiglu_weights

        # 权重变化
        if self._prev_w1 is not None:
            delta_w1 = w1 - self._prev_w1
            delta_w2 = w2 - self._prev_w2
            norm_w1 = np.linalg.norm(self._prev_w1) + 1e-10
            norm_w2 = np.linalg.norm(self._prev_w2) + 1e-10
            wc1 = float(np.linalg.norm(delta_w1) / norm_w1)
            wc2 = float(np.linalg.norm(delta_w2) / norm_w2)
            weight_change = (wc1 + wc2) / 2.0
        else:
            weight_change = 0.0

        self._prev_w1 = w1.copy()
        self._prev_w2 = w2.copy()

        # 梯度范数估计 (基于权重变化)
        grad_norm = weight_change / max(float(ttt_attention.inner_lr), 1e-6)

        self._grad_norm_history.append(grad_norm)
        self._weight_change_history.append(weight_change)

        # SwiGLU 输出统计
        swiglu_w1_norm = float(np.linalg.norm(w1))
        swiglu_w2_norm = float(np.linalg.norm(w2))

        return {
            "block_id": self.block_id,
            "gradient_norm": round(grad_norm, 6),
            "weight_change": round(weight_change, 6),
            "swiglu_w1_norm": round(swiglu_w1_norm, 4),
            "swiglu_w2_norm": round(swiglu_w2_norm, 4),
            "avg_grad_norm": round(
                float(np.mean(self._grad_norm_history)), 6
            ) if self._grad_norm_history else 0.0,
        }


class TTTMonitoringProbe(BaseModule):
    """TTT 内训练动态监控探针 — 天眼效能监控

    对标 ViT³ 与天眼的三重整合:
      1. 学习活跃度 → 认知状态报告
      2. 异常学习检测 → 触发三线验证
      3. 梯度饱和检测 → 适应学习率衰减
    """

    _ANOMALY_GRAD_THRESHOLD = 100.0   # 梯度 > 100 → 异常
    _STAGNATION_THRESHOLD = 1e-6       # 梯度 < 1e-6 → 停滞
    _HEALTHY_GRAD_RANGE = (1e-4, 10.0)  # 健康梯度范围

    def __init__(self):
        self._block_monitors: Dict[int, TTTBlockMonitor] = {}
        self._probe_count = 0
        self._anomaly_history: deque = deque(maxlen=50)
        self._activity_history: deque = deque(maxlen=500)

    def probe(self, ttt_encoder) -> Dict[str, Any]:
        """完整探针扫描 — 对标天眼监控

        Args:
            ttt_encoder: TTTVisualPerceptionEncoder 实例

        Returns:
            {
                learning_activity: 0-1 学习活跃度评分,
                anomaly_score: 0-1 异常检测评分,
                warning_level: "normal" | "elevated" | "critical",
                block_reports: [...],
                recommended_action: str,
                triggers_triple_verification: bool,
            }
        """
        self._probe_count += 1

        ttt_blocks = ttt_encoder.get_ttt_blocks()
        block_reports = []
        anomalies = []
        stag_count = 0
        total_grad = 0.0

        for i, block in enumerate(ttt_blocks):
            if i not in self._block_monitors:
                self._block_monitors[i] = TTTBlockMonitor(i)
            report = self._block_monitors[i].snapshot(block)
            block_reports.append(report)
            total_grad += report["gradient_norm"]

            if report["gradient_norm"] > self._ANOMALY_GRAD_THRESHOLD:
                anomalies.append(i)
            if report["gradient_norm"] < self._STAGNATION_THRESHOLD:
                stag_count += 1

        # 全局指标
        avg_grad = total_grad / max(len(ttt_blocks), 1)
        anomaly_score = min(1.0, len(anomalies) / max(len(ttt_blocks) * 0.3, 1))

        # 学习活跃度: 健康范围内 = 高, 太低 = 停滞, 太高 = 异常
        lo, hi = self._HEALTHY_GRAD_RANGE
        if lo <= avg_grad <= hi:
            learning_activity = 1.0
        elif avg_grad < lo:
            learning_activity = max(0.1, avg_grad / lo)
        else:
            learning_activity = max(0.1, hi / avg_grad)

        # 告警级别
        if anomaly_score > 0.5 or learning_activity < 0.1:
            warning_level = "critical"
        elif anomaly_score > 0.2 or learning_activity < 0.4:
            warning_level = "elevated"
        else:
            warning_level = "normal"

        # 推荐动作
        if warning_level == "critical":
            recommended = "trigger_triple_verification_and_reinitialize_weights"
        elif stag_count > len(ttt_blocks) * 0.5:
            recommended = "increase_inner_learning_rate"
        elif warning_level == "elevated":
            recommended = "monitor_closely_and_log"
        else:
            recommended = "normal_operation"

        # 触发三线验证的条件
        triggers_triple = (
            warning_level == "critical"
            or avg_grad > self._ANOMALY_GRAD_THRESHOLD
            or learning_activity < 0.2
        )

        self._anomaly_history.append(anomaly_score)
        self._activity_history.append(learning_activity)

        return {
            "learning_activity": round(learning_activity, 4),
            "anomaly_score": round(anomaly_score, 4),
            "avg_gradient_norm": round(avg_grad, 6),
            "stagnation_blocks": stag_count,
            "anomaly_blocks": len(anomalies),
            "warning_level": warning_level,
            "recommended_action": recommended,
            "triggers_triple_verification": triggers_triple,
            "block_reports": block_reports,
            "total_ttt_blocks": len(ttt_blocks),
            "probe_count": self._probe_count,
            "timestamp": float(np.finfo(np.float32).max),  # placeholder
        }

    def probe_lightweight(self, ttt_blocks: List) -> Dict[str, float]:
        """轻量级探针 — 仅返回核心指标 (高频调用)

        Returns:
            {learning_activity, anomaly_score, warning_level}
        """
        total_grad = 0.0
        anomalies = 0

        for i, block in enumerate(ttt_blocks):
            w1, w2 = block.swiglu_weights
            monitor = self._block_monitors.get(i)
            if monitor is not None and monitor._prev_w1 is not None:
                delta_w1 = w1 - monitor._prev_w1
                delta_w2 = w2 - monitor._prev_w2
                grad_norm = (
                    float(np.linalg.norm(delta_w1)) +
                    float(np.linalg.norm(delta_w2))
                ) / max(float(block.inner_lr), 1e-6)
                total_grad += grad_norm
                if grad_norm > self._ANOMALY_GRAD_THRESHOLD:
                    anomalies += 1
            # update prev
            if i not in self._block_monitors:
                self._block_monitors[i] = TTTBlockMonitor(i)
            self._block_monitors[i]._prev_w1 = w1.copy()
            self._block_monitors[i]._prev_w2 = w2.copy()

        avg_grad = total_grad / max(len(ttt_blocks), 1)
        anomaly_score = min(1.0, anomalies / max(len(ttt_blocks) * 0.3, 1))

        lo, hi = self._HEALTHY_GRAD_RANGE
        learning_activity = 1.0 if lo <= avg_grad <= hi else (
            max(0.1, avg_grad / lo) if avg_grad < lo else max(0.1, hi / avg_grad)
        )

        if anomaly_score > 0.5 or learning_activity < 0.1:
            warning_level = "critical"
        elif anomaly_score > 0.2 or learning_activity < 0.4:
            warning_level = "elevated"
        else:
            warning_level = "normal"

        return {
            "learning_activity": round(learning_activity, 4),
            "anomaly_score": round(anomaly_score, 4),
            "avg_gradient_norm": round(avg_grad, 6),
            "warning_level": warning_level,
        }

    def get_learning_trend(self, window: int = 50) -> Dict[str, Any]:
        """获取学习趋势分析

        Returns:
            {trend_direction, is_improving, is_stagnating, ...}
        """
        if len(self._activity_history) < window // 2:
            return {"trend_direction": "insufficient_data"}

        activities = list(self._activity_history)[-window:]
        x = np.arange(len(activities))
        slope = np.polyfit(x, activities, 1)[0]

        is_improving = slope > 0.01
        is_stagnating = abs(slope) < 0.001
        is_deteriorating = slope < -0.01

        return {
            "trend_slope": round(float(slope), 6),
            "is_improving": is_improving,
            "is_stagnating": is_stagnating,
            "is_deteriorating": is_deteriorating,
            "window_samples": len(activities),
            "current_activity": round(activities[-1], 4) if activities else 0,
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "probe_count": self._probe_count,
            "monitored_blocks": len(self._block_monitors),
            "anomaly_rate": round(
                float(np.mean(self._anomaly_history)), 4
            ) if self._anomaly_history else 0,
            "avg_activity": round(
                float(np.mean(self._activity_history)), 4
            ) if self._activity_history else 0,
        }


__all__ = ["TTTMonitoringProbe", "TTTBlockMonitor"]

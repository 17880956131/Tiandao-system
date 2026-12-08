# -*- coding: utf-8 -*-
"""绘画闭环收敛监控器 — 天眼: 差距分数追踪 + 异常告警 + 人工确认

作为绘画闭环的外部监控器, 负责:
  1. 差距分数实时追踪 — 记录每轮评估的KG/TF/NN三线分数及其变化率
  2. 收敛条件检查 — 连续N轮下降 + 低于阈值 + 趋势稳定 → 完成信号
  3. 异常告警 — 差距突然反弹 / 长期停滞 / 三线分数严重不一致 → 通知天眼
  4. 人工确认接口 — 到达收敛条件后等待用户最终确认(可选)
  5. 策略建议 — 当停滞时根据分析结果建议变更策略(调粗细/换颜色/加大力度)

状态机:
  idle → monitoring(每轮跟踪) → converging(检测到下降趋势) →
    converged(已收敛,等待确认) → confirmed_done / user_override
  idle → monitoring → stuck_alert → strategy_adjustment → monitoring...

与 painting_loop.py 的配合:
  painting_loop.step() 每轮调用 monitor.track(gap_result)
  painting_loop.run() 每轮检查 monitor.is_done()
  painting_loop 决策时参考 monitor.get_strategy_suggestion()

用法:
  monitor = ConvergenceMonitor(threshold=0.15, window=3)
  monitor.track(eval_result, round_idx=k)
  if monitor.is_done():
      final_canvas = monitor.confirm(user_accepts=True)
"""


from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.modeling.painting_convergence_types import ConvergenceState

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("ConvergenceMonitor")

EPS = 1e-8


@dataclass
class ConvergenceReport:
    state: ConvergenceState
    is_done: bool
    total_gap: float
    round_idx: int
    trend: str
    suggestion: str = ""
    alerts: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state.value,
            "done": self.is_done,
            "gap": round(self.total_gap, 4),
            "round": self.round_idx,
            "trend": self.trend,
            "suggestion": self.suggestion,
            "alerts": self.alerts,
            "stats": self.stats,
        }


class ConvergenceMonitor(BaseModule):
    """绘画闭环收敛监控器 — 天眼

    轨迹: 全程追踪差距分数, 自动判断收敛/停滞/异常,
           必要时建议策略变更, 最终等待人工确认。
    """

    def __init__(self, convergence_threshold: float = 0.15,
                 convergence_window: int = 3,
                 max_rounds: int = 30,
                 stagnation_window: int = 4,
                 stagnation_threshold: float = 0.008,
                 require_human_confirm: bool = False):
        self.threshold = convergence_threshold
        self.window = convergence_window
        self.max_rounds = max_rounds
        self.stagnation_window = stagnation_window
        self.stagnation_threshold = stagnation_threshold
        self.require_human_confirm = require_human_confirm

        self._state = ConvergenceState.IDLE
        self._gap_history: List[float] = []
        self._kg_history: List[float] = []
        self._tf_history: List[float] = []
        self._nn_history: List[float] = []
        self._round = 0

        self._changes: List[float] = []
        self._alerts: List[str] = []
        self._suggestions: List[str] = []
        self._stuck_rounds = 0
        self._best_gap = 1.0
        self._best_round = 0
        self._start_time = 0.0

        self._user_confirmed = False

    def track(self, total_gap: float,
              kg_gap: float = 0.0,
              tf_gap: float = 0.0,
              nn_gap: float = 0.0,
              round_idx: int = 0) -> ConvergenceReport:
        """每轮追踪差距分数

        Args:
            total_gap: 综合差距
            kg_gap: KG线差距
            tf_gap: TF线差距
            nn_gap: NN线差距
            round_idx: 当前轮次
        """
        self._round = round_idx

        if self._start_time == 0:
            self._start_time = time.time()
        if self._state == ConvergenceState.IDLE:
            self._state = ConvergenceState.MONITORING

        self._gap_history.append(total_gap)
        self._kg_history.append(kg_gap)
        self._tf_history.append(tf_gap)
        self._nn_history.append(nn_gap)

        # 记录最佳
        if total_gap < self._best_gap:
            self._best_gap = total_gap
            self._best_round = round_idx

        # 计算变化
        if len(self._gap_history) >= 2:
            delta = self._gap_history[-1] - self._gap_history[-2]
            self._changes.append(delta)

        alerts = []
        suggestions = []

        # 收敛检测
        convergence_reached = self._check_convergence()
        stagnation = self._check_stagnation()
        anomalies = self._check_anomalies()
        line_imbalance = self._check_line_imbalance()

        alerts.extend(anomalies)
        alerts.extend(line_imbalance)

        # 状态转换
        if convergence_reached:
            if self.require_human_confirm:
                self._state = ConvergenceState.CONVERGED
                suggestions.append("已达到收敛条件, 等待人工确认")
            else:
                self._state = ConvergenceState.DONE
                suggestions.append("绘画完成")
        elif stagnation:
            self._state = ConvergenceState.STUCK
            self._stuck_rounds += 1
            strategy = self._suggest_strategy()
            suggestions.extend(strategy)
        elif round_idx >= self.max_rounds:
            self._state = ConvergenceState.MAXED_OUT
            suggestions.append(f"达到最大轮次{self.max_rounds}")
        elif total_gap < self.threshold * 1.5:
            self._state = ConvergenceState.CONVERGING
            suggestions.append("正在收敛中, 继续微调")

        self._alerts = alerts
        self._suggestions = suggestions

        trend = self._compute_trend()

        return ConvergenceReport(
            state=self._state,
            is_done=self.is_done(),
            total_gap=round(total_gap, 4),
            round_idx=round_idx,
            trend=trend,
            suggestion=" | ".join(suggestions) if suggestions else "",
            alerts=alerts,
            stats=self._compute_stats(),
        )

    def is_done(self) -> bool:
        """判断绘画是否完成"""
        return self._state in (
            ConvergenceState.DONE,
            ConvergenceState.MAXED_OUT,
            ConvergenceState.USER_OVERRIDE,
        ) or (self._state == ConvergenceState.CONVERGED
              and self._user_confirmed)

    def confirm(self, user_accepts: bool = True) -> ConvergenceReport:
        """人工确认完成"""
        if user_accepts:
            self._state = ConvergenceState.DONE
        else:
            self._state = ConvergenceState.USER_OVERRIDE
        return ConvergenceReport(
            state=self._state,
            is_done=True,
            total_gap=self._gap_history[-1] if self._gap_history else 1.0,
            round_idx=self._round,
            trend=self._compute_trend(),
            suggestion="用户确认完成" if user_accepts else "用户强制终止",
        )

    def get_strategy_suggestion(self) -> List[str]:
        """获取策略调整建议"""
        return list(self._suggestions)

    def _check_convergence(self) -> bool:
        """收敛检查: 间隙<threshold + 窗口内下降"""
        n = len(self._gap_history)
        if n < self.window:
            return False

        window_gaps = self._gap_history[-self.window:]
        if window_gaps[-1] > self.threshold:
            return False

        # 检查单调下降 + 变化量递减
        monotonically_down = all(
            window_gaps[i] <= (window_gaps[i + 1] + EPS)
            for i in range(len(window_gaps) - 1))

        if not monotonically_down:
            return False

        # 变化幅度趋于0
        recent_deltas = self._changes[-min(3, len(self._changes)):]
        if not recent_deltas:
            return False
        avg_delta = np.mean(np.abs(recent_deltas))
        return avg_delta < 0.015

    def _check_stagnation(self) -> bool:
        """停滞检测: 连续多轮 gap 几乎不变"""
        n = len(self._gap_history)
        if n < self.stagnation_window:
            return False

        window_gaps = self._gap_history[-self.stagnation_window:]
        max_change = max(abs(window_gaps[i] - window_gaps[i + 1])
                          for i in range(len(window_gaps) - 1))
        return max_change < self.stagnation_threshold

    def _check_anomalies(self) -> List[str]:
        """异常检测: 差距突然反弹 / 三线不一致 / 差距震荡"""
        alerts = []
        n = len(self._gap_history)

        if n >= 3:
            recent = self._gap_history[-3:]
            if recent[-1] > recent[0] * 1.3:
                alerts.append(
                    "差距反弹: %.3f → %.3f (可能策略无效)"
                    % (recent[0], recent[-1]))

        if n >= 5:
            oscillations = sum(
                1 for i in range(1, len(self._gap_history) - 1)
                if (self._gap_history[i] - self._gap_history[i - 1]) *
                (self._gap_history[i + 1] - self._gap_history[i]) < 0)
            if oscillations >= 3:
                alerts.append("差距震荡: 修改可能来回摇摆, 建议固定策略")

        return alerts

    def _check_line_imbalance(self) -> List[str]:
        """三线不平衡检测"""
        alerts = []
        n = min(len(self._kg_history), len(self._tf_history),
                 len(self._nn_history))
        if n < 3:
            return alerts

        kg_mean = np.mean(self._kg_history[-3:])
        tf_mean = np.mean(self._tf_history[-3:])
        nn_mean = np.mean(self._nn_history[-3:])

        if max(kg_mean, tf_mean, nn_mean) > 0.6 and min(
            kg_mean, tf_mean, nn_mean) < 0.15:
            if kg_mean > 0.6:
                alerts.append("KG线差距大: 可能缺少关键物体, 建议检查物体组成")
            if tf_mean > 0.6:
                alerts.append("TF线差距大: 画面语义不匹配, 建议整体重构")
            if nn_mean > 0.6:
                alerts.append("NN线差距大: 低层特征差异大, 建议调整颜色和纹理")

        return alerts

    def _suggest_strategy(self) -> List[str]:
        """基于分析建议策略变更"""
        suggestions = []

        n = min(len(self._kg_history), len(self._tf_history),
                 len(self._nn_history))
        if n >= 2:
            kg_trend = self._kg_history[-1] - self._kg_history[-2]
            tf_trend = self._tf_history[-1] - self._tf_history[-2]
            nn_trend = self._nn_history[-1] - self._nn_history[-2]

            if nn_trend > 0.02 and tf_trend < 0:
                suggestions.append("建议加大笔触力度, 增加颜色密度 (NN线较差)")
            elif kg_trend > 0.02:
                suggestions.append("建议检查物体完整性, 完善缺失部分 (KG线较差)")
            elif tf_trend > 0.02:
                suggestions.append("建议从整体构图入手, 调整物体位置 (TF线较差)")

        if self._stuck_rounds >= 5:
            suggestions.append("长期停滞, 建议增大笔触粗细或切换颜色")

        return suggestions

    def _compute_trend(self) -> str:
        """计算当前趋势"""
        n = len(self._gap_history)
        if n < 2:
            return "insufficient_data"

        recent = self._gap_history[-min(5, n):]
        if len(recent) >= 2:
            slope = np.polyfit(range(len(recent)), recent, 1)[0]
            if slope < -0.01:
                return "下降" if slope > -0.05 else "快速下降"
            elif slope > 0.01:
                return "上升"
            else:
                return "稳定"
        return "未知"

    def _compute_stats(self) -> Dict[str, Any]:
        n = len(self._gap_history)
        return {
            "total_rounds": self._round,
            "current_gap": round(
                self._gap_history[-1], 4) if n > 0 else 1.0,
            "best_gap": round(self._best_gap, 4),
            "best_round": self._best_round,
            "improvement": round(
                (self._gap_history[0] - self._gap_history[-1])
                if n >= 2 else 0.0, 4),
            "stuck_rounds": self._stuck_rounds,
            "line_means": {
                "kg": round(float(np.mean(self._kg_history[-3:])), 4)
                if self._kg_history else 0.0,
                "tf": round(float(np.mean(self._tf_history[-3:])), 4)
                if self._tf_history else 1.0,
                "nn": round(float(np.mean(self._nn_history[-3:])), 4)
                if self._nn_history else 1.0,
            },
            "elapsed_s": round(time.time() - self._start_time, 1)
            if self._start_time > 0 else 0.0,
            "alerts": self._alerts[-3:],
        }

    def get_report(self) -> ConvergenceReport:
        return ConvergenceReport(
            state=self._state,
            is_done=self.is_done(),
            total_gap=self._gap_history[-1] if self._gap_history else 1.0,
            round_idx=self._round,
            trend=self._compute_trend(),
            alerts=self._alerts,
            stats=self._compute_stats(),
        )

    def reset(self):
        self._state = ConvergenceState.IDLE
        self._gap_history.clear()
        self._kg_history.clear()
        self._tf_history.clear()
        self._nn_history.clear()
        self._changes.clear()
        self._alerts.clear()
        self._suggestions.clear()
        self._round = 0
        self._stuck_rounds = 0
        self._best_gap = 1.0
        self._best_round = 0
        self._start_time = 0.0
        self._user_confirmed = False

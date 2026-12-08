# -*- coding: utf-8 -*-
# [P214] 系统侧观察者/验证器迁移
# 原位置: common.L4_0_engines.infra.training.meditation.optimizer (DMNMonitor 类)
# 新位置: common.L3_0_base.runtime.self.validator.dmn_monitor (本文件)
# 迁移原因: DMNMonitor 是纯 numpy 观察者 (无 torch 训练), 应在系统侧共享层 L3
# 原位置已改为薄壳重导出, 向后兼容
r"""
DMN (默认模式网络) 监控器 — 纯系统侧观察者

执我判定:
  self_p 持续在 [0.35, 0.75] 区间超过 clinging_window 轮
  → 触发"执我"标记 → 在元觉知叙事中加入警报

设计:
  无梯度, 无 torch 训练, 仅 numpy 状态记录
  被打坐模式 (MeditationMode) 调用, 监控 Born 分布中 self_p 的执我现象
"""
import numpy as np
from typing import List, Dict, Any

# 兼容旧引用路径 — types 仍保留在 L2_0_tools (后续可独立化为 L3 类型)
from common.L2_0_tools.training.meditation.optimizer.types import DMNCheckDict


class DMNMonitor:
    """
    DMN(默认模式网络)监控器。

    执我判定:
      self_p 持续在 [0.4, 0.7] 区间超过 clinging_window 轮
      → 触发"执我"标记 → 在元觉知叙事中加入警报
    """

    def __init__(self, clinging_window: int = 5, self_p_low: float = 0.35,
                 self_p_high: float = 0.75):
        self.clinging_window = clinging_window
        self.self_p_low = self_p_low
        self.self_p_high = self_p_high
        self._self_p_history: List[float] = []
        self.clinging_events: List[int] = []
        self.clinging_active = False

    def check(self, self_p: float, tick: int) -> DMNCheckDict:
        self._self_p_history.append(self_p)

        in_zone = self.self_p_low < self_p < self.self_p_high

        recent = self._self_p_history[-self.clinging_window:]
        if len(recent) >= self.clinging_window:
            all_in_zone = all(self.self_p_low < s < self.self_p_high for s in recent)
            if all_in_zone and not self.clinging_active:
                self.clinging_active = True
                self.clinging_events.append(tick)
            elif not all_in_zone:
                self.clinging_active = False

        dmn_activity = self._compute_dmn_activity()

        return {
            "clinging": self.clinging_active,
            "dmn_activity": dmn_activity,
            "in_zone": in_zone,
            "n_clinging_events": len(self.clinging_events),
        }

    def _compute_dmn_activity(self) -> float:
        if len(self._self_p_history) < 3:
            return 0
        recent = self._self_p_history[-10:]
        mean_sp = np.mean(recent)
        if 0.35 < mean_sp < 0.65:
            return min(1.0, float(np.std(recent)) * 4)
        return float(np.std(recent)) * 2

    def stats(self) -> Dict[str, Any]:
        return {
            "n_clinging_events": len(self.clinging_events),
            "clinging_ticks": self.clinging_events,
            "final_dmn_activity": self._compute_dmn_activity(),
        }

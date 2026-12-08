# -*- coding: utf-8 -*-
"""效用信号池（UtilitySignal）— 自然选择目标函数涌现专项（第一步）

原理（用户核心哲学问询"目标函数无法设置，如何让它通过自然选择找到目标函数"）：
  自然选择不需要器官级目标函数——眼睛从"看见→存活"效用压力涌现。
  系统同理：不为 22 脑区/39 组件人工设计目标函数，只聚合**环境效用信号**
  作为唯一外部判据，组件共享其梯度压力（target=环境效用）。

信号源（接入复用不重造）：
  - ExperienceRecorder.capture（P86 三元组）：自听一致 + 幻觉 verdict
  - 候选扩展：task_success（P86-R1）、action_loopback env_changed、用户反馈

训练接线：compute_batch_loss 的 spec.train_target_mode == "utility" →
  target = UtilitySignal.recent_mean()（组件学"输出反映环境效用"，
  功能从共享效用压力自然分化——能者上庸者下：对齐者保留，无关者淘汰）。
  L8：信号池为空 → 回退 spec.train_target/0.5（零回归）。
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger("utility_signal")


class UtilitySignal:
    """环境效用信号池（单例，懒加载）。

    聚合 0-1 效用值（一致性/任务成功/环境变化/反馈），供训练目标使用。
    """

    _instance: Optional["UtilitySignal"] = None

    @classmethod
    def get_instance(cls) -> "UtilitySignal":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """测试/重载用"""
        cls._instance = None

    def __init__(self, window: int = 50):
        self._window = max(10, int(window))
        # (source, value) 元组历史（source_mean 定向统计需要来源信息）
        self._history: List[tuple] = []
        self._stats: Dict[str, Any] = {
            "records": 0, "by_source": {}, "last_value": None, "last_ts": None}

    def record(self, signal: float, source: str = "generic") -> None:
        """记录一条效用值（0-1，越界钳制）。

        L8：异常只计数不影响调用方（推理链路）。
        """
        try:
            v = max(0.0, min(1.0, float(signal)))
            self._history.append((source, v))
            if len(self._history) > self._window * 2:
                self._history = self._history[-self._window * 2:]
            self._stats["records"] += 1
            by = self._stats.setdefault("by_source", {})
            by[source] = by.get(source, 0) + 1
            self._stats["last_value"] = v
            self._stats["last_ts"] = time.strftime("%H:%M:%S")
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("效用记录失败(忽略): %s", str(e)[:80])

    def recent_mean(self, window: Optional[int] = None) -> Optional[float]:
        """最近 window 条效用均值（训练目标源）；信号池空 → None。

        window 缺省用构造值（默认 50 条）。
        """
        if not self._history:
            return None
        w = max(1, int(window or self._window))
        recent = self._history[-w:]
        return float(sum(v for _, v in recent) / len(recent))

    def source_mean(self, source: str, window: Optional[int] = None) -> Optional[float]:
        """[2026-08-19 行动后果感知专项] 按来源统计均值（定向目标源）

        与 recent_mean 的区别：只统计指定 source 的信号（行动后果/一致性等），
        用于定向训练目标（如物理引擎学 action_outcome，不被其他源稀释）。
        该源无信号 → None（L8 调用方回退常数）。窗口按 source 记录数截取。
        """
        if not self._history:
            return None
        w = max(1, int(window or self._window))
        vals = [v for v in self._history if v[0] == source]
        if not vals:
            return None
        recent = vals[-w:]
        return float(sum(v for _, v in recent) / len(recent))

    def stats(self) -> Dict[str, Any]:
        """只读统计（供 runtime_health_report 聚合）"""
        s = dict(self._stats)
        s["history_len"] = len(self._history)
        s["recent_mean"] = self.recent_mean()
        s["by_source_means"] = {
            src: self.source_mean(src)
            for src in sorted(self._stats.get("by_source", {}))
        }
        return s


__all__ = ["UtilitySignal"]

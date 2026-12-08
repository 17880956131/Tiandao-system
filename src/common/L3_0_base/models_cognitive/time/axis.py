#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
时间轴系统（兼容桥接层）

DEPRECATED: 请使用 spatiotemporal_axis.py 中的新版 TimeAxis
本文件保留以向后兼容，内部委托给新版实现。

新版优势：线程安全、预测缓存、维度对齐、情景记忆集成
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any

from common.L3_0_base import BaseCognitiveAxis, BaseCognitiveAxisManager
from ..spatial.spatiotemporal_axis import TimeAxisL320 as _NewTimeAxis


class TimeAxisL320(BaseCognitiveAxis):
    """时间轴系统（兼容层 — 委托给新版实现）

    .. deprecated::
        请使用 ``common.L3_0_base.models_cognitive.spatial.spatiotemporal_axis.TimeAxis``
    """

    def __init__(self, max_frames: int = 1000, state_dim: int = 256, name: str = "time"):
        super().__init__(name=name)
        self._time = _NewTimeAxis(buffer_len=max_frames, state_dim=state_dim)
        self.max_frames = max_frames
        self.state_dim = state_dim

    def push(self, state: np.ndarray, label: str = None, metadata: dict = None):
        self._time.push(state, label=label, metadata=metadata)

    def get_weighted_history(self, window: int = 10, decay: float = 0.85) -> Optional[np.ndarray]:
        return self._time.get_weighted_history(window=window, decay=decay)

    def predict_next(self, steps: int = 4, window: int = 20) -> Optional[np.ndarray]:
        return self._time.predict(steps=steps, window=window)

    def recall(self, time_index: int) -> Optional[np.ndarray]:
        slot = self._time.get_slot(time_index)
        if slot is not None:
            return slot['state']
        return None

    def get_time_range(self) -> Optional[Tuple[int, int]]:
        rng = self._time.get_range()
        return rng

    def _analyze_patterns_core(self, time_index: int = -1, window: int = 30) -> Dict[str, Any]:
        change_rate = self._time.temporal_change_rate(window=window)
        current_tick = self._time.current_tick
        if current_tick == 0:
            return {
                'pattern_detected': False,
                'pattern_type': 'none',
                'confidence': 0.0
            }
        if change_rate < 0.1:
            pattern_type = 'stable'
        elif change_rate < 0.3:
            pattern_type = 'gradual'
        elif change_rate < 0.6:
            pattern_type = 'dynamic'
        else:
            pattern_type = 'volatile'
        confidence = min(1.0, change_rate + 0.2)
        return {
            'pattern_detected': True,
            'pattern_type': pattern_type,
            'confidence': confidence,
            'temporal_change_rate': change_rate,
        }

    def get_time_events(self, threshold: float = 0.5, window: int = 20) -> List[Dict[str, Any]]:
        events = []
        current_tick = self._time.current_tick
        if current_tick < 2:
            return events
        start = max(0, current_tick - window)
        prev_state = None
        for tick in range(start, current_tick):
            slot = self._time.get_slot(tick)
            if slot is None:
                continue
            state = slot['state']
            if prev_state is not None:
                diff = np.linalg.norm(state - prev_state)
                if diff > threshold:
                    events.append({
                        'time_index': tick,
                        'magnitude': float(diff),
                        'type': 'transition',
                        'label': slot.get('label'),
                    })
            prev_state = state
        return events

    def get_current_time(self) -> int:
        return self._time.current_tick

    def get_buffer_size(self) -> int:
        return self._time.buffer_len

    def get_status(self) -> Dict[str, Any]:
        stats = self._time.get_stats()
        return {
            'current_time': stats['current_tick'],
            'buffer_size': stats['buffer_len'],
            'filled_count': stats['total_pushes'],
            'state_dim': stats['state_dim'],
        }

    def reset(self) -> None:
        self._time._buffer.clear()
        self._time._tick = 0
        self._time._total_pushes = 0
        self._time._pred_cache_key = None
        self._time._cached_prediction = None


class TimeAxisManager(BaseCognitiveAxisManager):
    """时间轴管理器（兼容层）"""

    def _create_instance(self, name: str, **kwargs) -> TimeAxisL320:
        max_frames = kwargs.get('max_frames', 1000)
        state_dim = kwargs.get('state_dim', 256)
        return TimeAxisL320(max_frames=max_frames, state_dim=state_dim, name=name)

    def _get_axis_type_name(self) -> str:
        return "time_axis"

    def create_time_axis(self, name: str, max_frames: int = 1000, state_dim: int = 256) -> TimeAxisL320:
        return self.create(name, max_frames=max_frames, state_dim=state_dim)

    def get_time_axis(self, name: str) -> Optional[TimeAxisL320]:
        return self.get(name)

    def remove_time_axis(self, name: str) -> bool:
        return self.remove(name)

    def get_all_time_axes(self) -> Dict[str, TimeAxisL320]:
        return self.get_all()


time_axis_manager = TimeAxisManager()


def get_time_axis(name: str = "default", max_frames: int = 1000, state_dim: int = 256) -> TimeAxisL320:
    return time_axis_manager.get_or_create(name, max_frames=max_frames, state_dim=state_dim)


def create_time_axis(name: str, max_frames: int = 1000, state_dim: int = 256) -> TimeAxisL320:
    return time_axis_manager.create_time_axis(name, max_frames, state_dim)


if __name__ == "__main__":
    print("=== 测试时间轴系统（兼容层） ===")

    time_axis = get_time_axis("test", max_frames=100, state_dim=16)

    for i in range(20):
        state = np.sin(np.arange(16) * 0.1 + i * 0.5).astype(np.float32)
        time_axis.push(state, label=f"frame_{i}")

    print(f"\n当前时间: {time_axis.get_current_time()}")
    print(f"缓冲区大小: {time_axis.get_buffer_size()}")

    weighted = time_axis.get_weighted_history(window=10, decay=0.9)
    print(f"\n加权历史形状: {weighted.shape if weighted is not None else None}")

    prediction = time_axis.predict_next(steps=4, window=20)
    print(f"\n预测形状: {prediction.shape if prediction is not None else None}")

    recalled = time_axis.recall(10)
    print(f"\n回溯时间步10的状态形状: {recalled.shape if recalled is not None else None}")

    time_range = time_axis.get_time_range()
    print(f"\n时间范围: {time_range}")

    events = time_axis.get_time_events(threshold=0.5, window=15)
    print(f"\n检测到 {len(events)} 个时间事件")

    pattern = time_axis.analyze_patterns(time_index=-1, window=15)
    print(f"\n时间模式: pattern_type={pattern.get('pattern_type')}, confidence={pattern.get('confidence'):.2f}")

    status = time_axis.get_status()
    print(f"\n状态: {status}")

    time_axis.reset()
    print(f"重置后状态: {time_axis.get_status()}")

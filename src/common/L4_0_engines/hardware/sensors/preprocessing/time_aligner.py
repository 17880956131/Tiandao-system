# -*- coding: utf-8 -*-
"""
多传感器时间对齐器 — 按时间窗口同步多传感器数据
================================================

根据时间戳将不同传感器的帧对齐到同一时间窗口，支持：
- 线性插值填充缺失帧
- 滑动时间窗口
- 同步质量评估
"""

from __future__ import annotations

import numpy as np
from collections import defaultdict, deque
from typing import Optional, Dict, List, Any, Tuple
from .standardized_frame import StandardizedFrame


class MultiSensorTimeAligner:
    """
    多传感器时间对齐器。
    
    将来自不同传感器的帧按时间戳对齐到同一时间窗口。
    
    算法:
      1. 每个传感器维护一个时间有序的帧缓存
      2. 根据主传感器(如摄像头)的时间戳确定对齐窗口
      3. 对其他传感器在窗口内的帧进行插值
    """

    def __init__(
        self,
        window_size_ms: int = 33,
        max_cache_size: int = 100,
        primary_sensor: str = "camera",
    ):
        self.window_size_ms = window_size_ms
        self.max_cache_size = max_cache_size
        self.primary_sensor = primary_sensor
        self._sensor_buffers: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=max_cache_size)
        )
        self._last_aligned_timestamp = 0

    def add_frame(self, frame: StandardizedFrame) -> None:
        """添加一帧到缓冲区。"""
        self._sensor_buffers[frame.sensor_type].append(frame)

    def get_aligned_frames(
        self, target_timestamp_ns: Optional[int] = None
    ) -> Dict[str, StandardizedFrame]:
        """获取指定时间戳附近的对齐帧。
        
        Args:
            target_timestamp_ns: 目标时间戳(纳秒)，None则使用最新帧
            
        Returns:
            对齐后的帧字典 {sensor_type: StandardizedFrame}
        """
        if target_timestamp_ns is None:
            primary_buffer = self._sensor_buffers.get(self.primary_sensor)
            if primary_buffer:
                target_timestamp_ns = primary_buffer[-1].timestamp_ns
            else:
                return {}

        aligned = {}
        window_ns = self.window_size_ms * 1_000_000

        for sensor_type, buffer in self._sensor_buffers.items():
            if not buffer:
                continue

            frame = self._find_or_interpolate_frame(
                buffer, target_timestamp_ns, window_ns
            )
            if frame is not None:
                aligned[sensor_type] = frame

        self._last_aligned_timestamp = target_timestamp_ns
        return aligned

    def _find_or_interpolate_frame(
        self,
        buffer: deque,
        target_timestamp_ns: int,
        window_ns: int,
    ) -> Optional[StandardizedFrame]:
        """在缓冲区中查找或插值得到目标时间戳附近的帧。"""
        candidates = []
        for frame in buffer:
            diff = abs(frame.timestamp_ns - target_timestamp_ns)
            if diff <= window_ns:
                candidates.append((diff, frame))

        if not candidates:
            return None

        if len(candidates) == 1:
            return candidates[0][1]

        candidates.sort(key=lambda x: x[0])

        if candidates[0][0] < 0.3 * window_ns:
            return candidates[0][1]

        earlier = None
        later = None
        for _, frame in candidates:
            if frame.timestamp_ns <= target_timestamp_ns:
                earlier = frame
            else:
                later = frame
                break

        if earlier is not None and later is not None:
            return self._linear_interpolate(earlier, later, target_timestamp_ns)

        return candidates[0][1]

    def _linear_interpolate(
        self,
        earlier: StandardizedFrame,
        later: StandardizedFrame,
        target_timestamp_ns: int,
    ) -> StandardizedFrame:
        """线性插值两帧之间的数据。"""
        t_total = later.timestamp_ns - earlier.timestamp_ns
        if t_total == 0:
            return earlier

        t_alpha = (target_timestamp_ns - earlier.timestamp_ns) / t_total

        interpolated_data = (1 - t_alpha) * earlier.data + t_alpha * later.data

        return StandardizedFrame(
            sensor_type=earlier.sensor_type,
            data=interpolated_data,
            timestamp_ns=target_timestamp_ns,
            confidence=(1 - t_alpha) * earlier.confidence + t_alpha * later.confidence,
            quality_score=min(earlier.quality_score, later.quality_score),
            metadata={
                "interpolated": True,
                "alpha": float(t_alpha),
                "source_frames": [earlier.timestamp_ns, later.timestamp_ns],
            },
            raw_shape=interpolated_data.shape,
            source=f"{earlier.source}_interpolated",
        )

    def get_sync_quality(
        self, target_timestamp_ns: Optional[int] = None
    ) -> Dict[str, float]:
        """评估同步质量。"""
        if target_timestamp_ns is None:
            primary_buffer = self._sensor_buffers.get(self.primary_sensor)
            if primary_buffer:
                target_timestamp_ns = primary_buffer[-1].timestamp_ns
            else:
                return {}

        window_ns = self.window_size_ms * 1_000_000
        quality = {}

        for sensor_type, buffer in self._sensor_buffers.items():
            if not buffer:
                quality[sensor_type] = 0.0
                continue

            min_diff = float("inf")
            for frame in buffer:
                diff = abs(frame.timestamp_ns - target_timestamp_ns)
                min_diff = min(min_diff, diff)

            if min_diff <= window_ns:
                quality[sensor_type] = max(0.0, 1.0 - min_diff / window_ns)
            else:
                quality[sensor_type] = 0.0

        return quality

    def clear(self) -> None:
        """清空所有缓冲区。"""
        for buffer in self._sensor_buffers.values():
            buffer.clear()

    def get_stats(self) -> Dict[str, Any]:
        """获取缓冲区统计信息。"""
        stats = {}
        for sensor_type, buffer in self._sensor_buffers.items():
            timestamps = [f.timestamp_ns for f in buffer]
            if timestamps:
                rates = []
                for i in range(1, len(timestamps)):
                    diff_ms = (timestamps[i] - timestamps[i - 1]) / 1_000_000
                    if diff_ms > 0:
                        rates.append(1000.0 / diff_ms)
                stats[sensor_type] = {
                    "count": len(buffer),
                    "fps": np.mean(rates) if rates else 0,
                    "latest_timestamp": timestamps[-1] if timestamps else 0,
                }
            else:
                stats[sensor_type] = {"count": 0, "fps": 0, "latest_timestamp": 0}
        return stats


__all__ = ["MultiSensorTimeAligner"]

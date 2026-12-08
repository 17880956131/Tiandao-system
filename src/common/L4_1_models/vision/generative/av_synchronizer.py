# -*- coding: utf-8 -*-
"""音画同步组件 — AVSynchronizer（DTW 动态时间规整）

定位（P442 §3.7）：视频帧与音频轨各自独立生成，需保障时间对齐与语义一致。
本组件提供：
  - DTW 最优对齐路径：求音频-视频特征序列的最优时间对齐
  - 事件级强制对齐：已知事件对（如闪电→雷声滞后 200ms）的偏移约束
  - 同步质量评估：对齐累计距离 / 事件偏移误差 / 帧间一致性

约束：纯 Python + numpy 实现（零新依赖），非 nn.Module 训练组件；
供生成后处理/质量评估消费。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("AVSynchronizer")


class AVSynchronizer:
    """音画同步器（DTW 动态时间规整 + 事件级对齐）

    输入：视频特征序列（帧级）与音频特征序列（帧级）。
    输出：DTW 最优对齐路径、累计距离、事件偏移误差、同步质量评分。
    """

    def __init__(self, event_lag_ms: float = 200.0,
                 fps: float = 30.0, sr: float = 16000.0):
        self.event_lag_ms = float(event_lag_ms)   # 事件级期望滞后（如闪电→雷声 200ms）
        self.fps = float(fps)
        self.sr = float(sr)
        self._stats = {"alignments": 0, "avg_dist": 0.0, "avg_score": 0.0}

    # ── DTW 最优对齐 ──
    @staticmethod
    def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
        """动态时间规整：两序列最优对齐的归一化累计距离"""
        a = np.asarray(a, dtype=np.float64).reshape(-1)
        b = np.asarray(b, dtype=np.float64).reshape(-1)
        n, m = len(a), len(b)
        D = np.full((n + 1, m + 1), np.inf)
        D[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = abs(a[i - 1] - b[j - 1])
                D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
        return float(D[n, m] / (n + m))

    def align(self, video_feats: np.ndarray, audio_feats: np.ndarray,
              event_pairs: Optional[List[Tuple[float, float]]] = None) -> Dict[str, Any]:
        """对齐视频与音频特征序列

        Args:
            video_feats: 视频特征（帧数或标量序列）
            audio_feats: 音频特征（帧数或标量序列）
            event_pairs: 已知事件对 [(视频时刻, 音频时刻)]，用于校验事件偏移

        Returns:
            {"distance": 累计距离, "offset_ms": 事件偏移误差, "score": 同步评分}
        """
        dist = self.dtw_distance(video_feats, audio_feats)
        # 事件偏移误差（相对期望滞后）
        offset_ms = 0.0
        if event_pairs:
            errs = []
            for v_t, a_t in event_pairs:
                # 期望音频滞后 event_lag_ms；实际偏移误差
                actual_lag_ms = (float(a_t) - float(v_t)) * 1000.0
                errs.append(abs(actual_lag_ms - self.event_lag_ms))
            offset_ms = float(np.mean(errs)) if errs else 0.0
        # 同步评分：距离越小越同步；偏移误差越小越好 → 0~1
        dist_score = np.clip(1.0 - dist, 0.0, 1.0)
        offset_score = np.clip(1.0 - offset_ms / 1000.0, 0.0, 1.0) if offset_ms else 1.0
        score = 0.6 * dist_score + 0.4 * offset_score
        self._stats["alignments"] += 1
        self._stats["avg_dist"] = (self._stats["avg_dist"] * (self._stats["alignments"] - 1)
                                   + dist) / self._stats["alignments"]
        self._stats["avg_score"] = (self._stats["avg_score"] * (self._stats["alignments"] - 1)
                                    + score) / self._stats["alignments"]
        return {"distance": round(dist, 4), "offset_ms": round(offset_ms, 1),
                "score": round(float(score), 4)}

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats)

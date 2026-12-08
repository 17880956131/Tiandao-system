# -*- coding: utf-8 -*-
"""音频 RMS 能量包络：用 numpy / soundfile 计算张口度的真实能量锚点。

无重依赖；wav 读取失败或缺失时 L8 软失败返回静音包络，不抛异常。
包络按帧归一化到 [0,1]，``jaw_open`` 由该时刻真实能量调制（区别于纯规则口型）。
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EnvelopeResult:
    """单句 wav 的 RMS 包络结果（归一化后）。"""

    frame_ms: float
    times_ms: List[float] = field(default_factory=list)
    rms: List[float] = field(default_factory=list)
    raw_rms: List[float] = field(default_factory=list)
    sample_rate: int = 16000
    duration_ms: float = 0.0
    available: bool = True


class RmsEnvelopeExtractor:
    """把 wav 压成按帧 RMS 包络，供 jaw_open 能量调制。"""

    def __init__(
        self,
        frame_ms: float = 20.0,
        smoothing: int = 3,
        jaw_gain: float = 1.6,
        jaw_floor: float = 0.05,
        silence_threshold: float = 0.02,
    ) -> None:
        self.frame_ms = float(frame_ms)
        self.smoothing = max(1, int(smoothing))
        self.jaw_gain = float(jaw_gain)
        self.jaw_floor = float(jaw_floor)
        self.silence_threshold = float(silence_threshold)

    def load(self, wav_path: Optional[str]) -> EnvelopeResult:
        """读取 wav 并计算 RMS 包络；路径缺失/读取异常 → 静音包络(L8)。"""
        if not wav_path or not os.path.exists(wav_path):
            return self._empty()
        try:
            import soundfile as sf

            data, sr = sf.read(wav_path)
        except Exception as exc:  # noqa: BLE001 - L8 兜底：音频不可用按静音处理
            logger.debug("包络读取失败(按静音兜底): %s", exc)
            return self._empty()

        if data.ndim > 1:
            data = data.mean(axis=1)
        data = np.asarray(data, dtype=np.float32)
        if data.size == 0:
            return self._empty()

        frame_n = max(1, int(round(sr * self.frame_ms / 1000.0)))
        n_frames = int(np.ceil(data.size / frame_n))
        raw: List[float] = []
        for i in range(n_frames):
            chunk = data[i * frame_n : (i + 1) * frame_n]
            raw.append(float(np.sqrt(float(np.mean(chunk * chunk)))))

        raw_arr = np.asarray(raw, dtype=np.float32)
        peak = float(raw_arr.max()) if raw_arr.size else 0.0
        if peak > 1e-6:
            norm = raw_arr / peak
        else:
            norm = raw_arr

        if self.smoothing > 1 and norm.size >= self.smoothing:
            kernel = np.ones(self.smoothing) / self.smoothing
            norm = np.convolve(norm, kernel, mode="same")

        times = [i * self.frame_ms for i in range(norm.size)]
        return EnvelopeResult(
            frame_ms=self.frame_ms,
            times_ms=[float(t) for t in times],
            rms=[float(x) for x in norm],
            raw_rms=[float(x) for x in raw_arr],
            sample_rate=int(sr),
            duration_ms=float(data.size / sr * 1000.0),
            available=True,
        )

    def energy_at(self, env: EnvelopeResult, time_ms: float) -> float:
        """取指定时刻（毫秒）的归一化包络能量，线性落帧。"""
        if not env.available or not env.rms:
            return 0.0
        idx = int(round(time_ms / env.frame_ms))
        idx = max(0, min(len(env.rms) - 1, idx))
        return env.rms[idx]

    def modulate_jaw(self, viseme_jaw: float, energy: float) -> float:
        """包络能量调制张口度：jaw = floor + gain * energy * viseme_jaw。"""
        jaw = self.jaw_floor + self.jaw_gain * float(energy) * float(viseme_jaw)
        return max(0.0, min(1.0, jaw))

    def is_silent(self, energy: float) -> bool:
        """当前能量是否低于静默阈值。"""
        return float(energy) <= self.silence_threshold

    def _empty(self) -> EnvelopeResult:
        return EnvelopeResult(
            frame_ms=self.frame_ms,
            times_ms=[],
            rms=[],
            raw_rms=[],
            available=False,
        )


__all__ = ["RmsEnvelopeExtractor", "EnvelopeResult"]

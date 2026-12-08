# -*- coding: utf-8 -*-
"""线程安全的实时口型运行态：绑定播放起点，按当前时间取四通道 + 元音类。

- ``jaw_open``：由该时刻真实音频包络能量调制（能量锚点）；
- ``lip_round / lip_width / tongue``：来自按时间对齐的拼音 viseme 帧；
- 空闲/静默或超出句尾：向近休息态衰减（jaw≈rest_jaw）。

集成方时序：句子开始 ``begin(frames, envelope, start_ms)``；轮询 ``channels_at(now_ms)``；
停止 ``stop()`` 复位到休息态。
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from common.L4_1_models.cognitive.digital.human.lip.sync.envelope import (
    EnvelopeResult,
    RmsEnvelopeExtractor,
)
from common.L4_1_models.cognitive.digital.human.lip.sync.mapper import VisemeFrame
from common.L4_1_models.cognitive.digital.human.lip.sync.pinyin_viseme import (
    vowel_for_phoneme,
)

logger = logging.getLogger(__name__)


@dataclass
class _Utterance:
    frames: List[VisemeFrame]
    envelope: EnvelopeResult
    start_ms: float
    total_ms: float
    active: bool = True


class LipMotionRuntimeState:
    """线程安全口型状态；多线程轮询与句子切换互不竞争。"""

    REST_JAW = 0.05

    def __init__(
        self,
        extractor: Optional[RmsEnvelopeExtractor] = None,
        rest_jaw: float = REST_JAW,
        decay_ms: float = 150.0,
    ) -> None:
        self._lock = threading.RLock()
        self._extractor = extractor or RmsEnvelopeExtractor()
        self._rest_jaw = float(rest_jaw)
        self._decay_ms = float(decay_ms)
        self._utterance: Optional[_Utterance] = None
        self._last_channels: Dict[str, object] = self._rest_channels()

    def _rest_channels(self) -> Dict[str, object]:
        return {
            "jaw_open": self._rest_jaw,
            "lip_round": 0.0,
            "lip_width": 0.0,
            "tongue": 0.0,
            "vowel": None,
        }

    def begin(
        self,
        frames: List[VisemeFrame],
        envelope: EnvelopeResult,
        start_ms: float = 0.0,
    ) -> None:
        """句子开始：绑定 viseme 帧序列、音频包络与播放起点（毫秒）。"""
        with self._lock:
            total = 0.0
            if frames:
                total = frames[-1].timestamp_ms + frames[-1].duration_ms
            self._utterance = _Utterance(
                frames=list(frames),
                envelope=envelope,
                start_ms=float(start_ms),
                total_ms=total,
                active=True,
            )
            self._last_channels = self._rest_channels()

    def stop(self) -> None:
        """停止并复位到休息态。"""
        with self._lock:
            if self._utterance is not None:
                self._utterance.active = False
            self._last_channels = self._rest_channels()

    def is_active(self) -> bool:
        with self._lock:
            return self._utterance is not None and self._utterance.active

    def channels_at(self, now_ms: Optional[float] = None) -> Dict[str, object]:
        """轮询入口：返回当前四通道 + 元音类（线程安全拷贝）。"""
        with self._lock:
            utter = self._utterance
            if utter is None or not utter.active:
                return dict(self._last_channels)

            t = float(now_ms if now_ms is not None else self._clock_ms()) - utter.start_ms
            if t < 0:
                rest = self._rest_channels()
                self._last_channels = rest
                return dict(rest)

            frame = self._frame_at(utter.frames, t)
            energy = self._extractor.energy_at(utter.envelope, t)
            if frame is not None:
                jaw = self._extractor.modulate_jaw(frame.jaw_open, energy)
                channels: Dict[str, object] = {
                    "jaw_open": jaw,
                    "lip_round": frame.lip_round,
                    "lip_width": frame.lip_width,
                    "tongue": frame.tongue,
                    "vowel": vowel_for_phoneme(frame.phoneme),
                }
            else:
                channels = self._decay_channels(utter, t)

            self._last_channels = channels
            return dict(channels)

    @staticmethod
    def _frame_at(frames: List[VisemeFrame], t: float) -> Optional[VisemeFrame]:
        for frame in frames:
            if frame.timestamp_ms <= t <= frame.timestamp_ms + frame.duration_ms:
                return frame
        return None

    def _decay_channels(self, utter: _Utterance, t: float) -> Dict[str, object]:
        if utter.frames:
            last = utter.frames[-1]
            t_since = max(0.0, t - (last.timestamp_ms + last.duration_ms))
            decay = max(0.0, 1.0 - t_since / self._decay_ms)
            return {
                "jaw_open": last.jaw_open * decay + self._rest_jaw * (1 - decay),
                "lip_round": last.lip_round * decay,
                "lip_width": last.lip_width * decay,
                "tongue": last.tongue * decay,
                "vowel": vowel_for_phoneme(last.phoneme),
            }
        rest = self._rest_channels()
        rest["jaw_open"] = self._rest_jaw
        return rest

    @staticmethod
    def _clock_ms() -> float:
        return time.monotonic() * 1000.0


__all__ = ["LipMotionRuntimeState"]

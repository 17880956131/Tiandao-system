# -*- coding: utf-8 -*-
"""流式打断/半句检测器（SpeechInterruptDetector）

灵感来源：LiveKit Agents 实时语音框架的"话说一半停下来，AI 知道你没说完"。
全脑项目落地版：不依赖外部库，基于能量 + 时长的状态机，可在流式音频上
实时区分"未完停顿（用户还要继续说）"和"说完停顿（轮到 AI 说话）"。

状态机：
    IDLE --(有声)--> SPEAKING --(静音)--> PAUSE --(短停顿内有声)--> SPEAKING(续说)
                                         |--(长停顿)--> SENTENCE_END(说完, 触发响应)

事件回调：
    on_speech_start : 用户开始说话
    on_interrupt    : 检测到未完停顿（AI 不应抢话）
    on_resume       : 用户继续说话（打断确认）
    on_sentence_end : 用户说完了（AI 可以响应）

用法（流式）：
    det = SpeechInterruptDetector(sample_rate=16000)
    det.on_sentence_end = lambda: print("轮到AI说话")
    for chunk in audio_stream:  # chunk: np.float32 一维数组
        det.feed(chunk)

参数（配置化，构造时传入）：
    sample_rate:       采样率
    energy_threshold:  静音/有声判定阈值（RMS）
    short_pause_ms:    短停顿阈值——小于它视为"未完停顿"
    long_pause_ms:     长停顿阈值——超过它判定"说完了"
    min_speech_ms:     最短有效语音段（滤掉瞬时噪声）
    hangover_ms:       语音尾部保持（避免语音中间小停顿误切）

日期: 2026-09-29
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

import numpy as np

_logger = logging.getLogger("SpeechInterruptDetector")


@dataclass
class InterruptEvent:
    """打断事件"""
    type: str  # speech_start / interrupt / resume / sentence_end
    ts: float
    utterance_chars: Optional[str] = None  # 预留：流式STT部分结果接入
    duration_ms: float = 0.0


@dataclass
class SpeechInterruptDetector:
    """流式打断/半句检测器（配置化状态机）"""

    sample_rate: int = 16000
    energy_threshold: float = 0.012       # RMS 静音阈值（可配置）
    short_pause_ms: float = 400.0        # 未完停顿阈值（< 此值视为还要继续说）
    long_pause_ms: float = 1200.0        # 说完停顿阈值（> 此值视为说完了）
    min_speech_ms: float = 120.0         # 最短有效语音段
    hangover_ms: float = 150.0           # 语音尾部保持

    # 事件回调
    on_speech_start: Optional[Callable[[InterruptEvent], None]] = None
    on_interrupt: Optional[Callable[[InterruptEvent], None]] = None
    on_resume: Optional[Callable[[InterruptEvent], None]] = None
    on_sentence_end: Optional[Callable[[InterruptEvent], None]] = None

    # 内部状态
    _state: str = field(default="IDLE", init=False)
    _voice_until: float = field(default=0.0, init=False)     # 语音尾部保持截止
    _speech_started_at: Optional[float] = field(default=None, init=False)
    _pause_started_at: Optional[float] = field(default=None, init=False)
    _last_voice_ts: float = field(default=0.0, init=False)
    _speech_announced: bool = field(default=False, init=False)  # speech_start 已发
    _interrupt_fired: bool = field(default=False, init=False)   # interrupt 只发一次
    _stats: Dict[str, Any] = field(default_factory=dict, init=False)

    # ── 流式喂音频 ──────────────────────────────────────────────
    def feed(self, chunk: np.ndarray, ts: Optional[float] = None) -> Optional[InterruptEvent]:
        """喂入一帧音频，返回触发的最高优先级事件（无事件返回 None）

        Args:
            chunk: float32 一维音频块（16k 单声道）
            ts:   当前时间戳（秒），默认用单调时钟
        """
        if chunk is None or len(chunk) == 0:
            return None
        now = ts if ts is not None else time.monotonic()

        rms = float(np.sqrt(np.mean(np.square(chunk)))) if len(chunk) else 0.0
        is_voice = rms >= self.energy_threshold

        # 有声 → 刷新语音尾部
        if is_voice:
            self._last_voice_ts = now
            self._voice_until = now + self.hangover_ms / 1000.0

        # 用"语音尾部保持"判定当前时刻是否处于语音段
        in_voice = now <= self._voice_until

        event = None
        if self._state == "IDLE":
            if in_voice:
                # 进入说话段：先记录开始时间，等语音段足够长才 announce
                self._state = "SPEAKING"
                self._speech_started_at = now
        elif self._state == "SPEAKING":
            # 语音段首次超过 min_speech → 正式宣布"用户开始说话"
            if not self._speech_announced:
                speech_ms = (self._last_voice_ts - self._speech_started_at) * 1000.0
                if speech_ms >= self.min_speech_ms:
                    self._speech_announced = True
                    event = self._emit("speech_start", now)
            if not in_voice:
                # 进入静音 → PAUSE，计时短/长停顿
                self._state = "PAUSE"
                self._pause_started_at = now
        elif self._state == "PAUSE":
            if in_voice:
                # 未判说完前恢复有声 → 用户继续说（打断确认）
                self._state = "SPEAKING"
                self._interrupt_fired = False
                event = self._emit("resume", now)
            else:
                pause_ms = (now - self._pause_started_at) * 1000.0
                if self._speech_started_at is not None:
                    speech_ms = (self._last_voice_ts - self._speech_started_at) * 1000.0
                else:
                    speech_ms = 0.0
                # 语音段过短 → 视为噪声，回到 IDLE（不产生任何事件）
                if speech_ms < self.min_speech_ms and pause_ms > self.short_pause_ms:
                    self._reset_segment()
                    return None
                if pause_ms >= self.long_pause_ms:
                    # 长停顿 → 说完了
                    self._reset_segment()
                    event = self._emit("sentence_end", now)
                elif pause_ms >= self.short_pause_ms and not self._interrupt_fired:
                    # 超过短停顿仍无声音 → 未完停顿（AI 不应抢话），只发一次
                    self._interrupt_fired = True
                    event = self._emit("interrupt", now)

        self._stats["last_rms"] = rms
        self._stats["state"] = self._state
        return event

    def _reset_segment(self) -> None:
        """复位当前说话段"""
        self._state = "IDLE"
        self._speech_started_at = None
        self._pause_started_at = None
        self._speech_announced = False
        self._interrupt_fired = False

    # ── 事件 ─────────────────────────────────────────────────────
    def _emit(self, etype: str, now: float) -> InterruptEvent:
        ev = InterruptEvent(
            type=etype,
            ts=now,
            duration_ms=(now - (self._speech_started_at or now)) * 1000.0,
        )
        cb = {
            "speech_start": self.on_speech_start,
            "interrupt": self.on_interrupt,
            "resume": self.on_resume,
            "sentence_end": self.on_sentence_end,
        }.get(etype)
        if cb:
            try:
                cb(ev)
            except Exception as e:  # noqa: BLE001
                _logger.warning("事件回调失败[%s]: %s", etype, e)
        return ev

    # ── 工具 ─────────────────────────────────────────────────────
    def reset(self) -> None:
        """复位状态机"""
        self._state = "IDLE"
        self._voice_until = 0.0
        self._speech_started_at = None
        self._pause_started_at = None

    def get_state(self) -> str:
        return self._state

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats)

    # ── 合成测试音频（验证用）────────────────────────────────────
    @staticmethod
    def synth_speech(duration_s: float = 0.8, freq: float = 220.0,
                     sample_rate: int = 16000) -> np.ndarray:
        """合成一段"说话声"（正弦波，用于无麦克风环境验证）"""
        t = np.linspace(0, duration_s, int(duration_s * sample_rate), endpoint=False)
        return 0.05 * np.sin(2 * math.pi * freq * t)

    @staticmethod
    def synth_silence(duration_s: float, sample_rate: int = 16000) -> np.ndarray:
        return np.zeros(int(duration_s * sample_rate), dtype=np.float32)

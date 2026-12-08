# -*- coding: utf-8 -*-
"""实时语音对话闭环（VoiceConversationLoop）

把"耳朵和嘴"串起来（对齐 LiveKit Agents 的实时对话模式）：
    用户说话（音频流）
      → SpeechInterruptDetector 打断/半句检测
        ├─ interrupt（未完停顿）→ AI 不抢话，继续听
        └─ sentence_end（说完了）→ 触发一轮回复：
            累积音频 → ASR 转写 → responder 生成回复 → TTS 合成输出
      → resume（用户继续说）→ 继续累积

回复生成器（responder）可注入：项目接入时传全脑语言区 infer() 即可，
本类保持解耦，便于独立验证（LiveKit 的"LLM 插件"对应这里的 responder）。

用法：
    loop = VoiceConversationLoop(
        responder=lambda text: f"全脑回复：{text}",
    )
    for chunk in mic_stream:      # chunk: np.float32 16k 单声道
        loop.feed(chunk)

参数（配置化）：
    detector: 打断检测器（可用默认，参数见 SpeechInterruptDetector）
    asr:      ASR 后端（RealASR / local_stt_bridge）
    tts:      TTS 后端（RealTTS）
    responder: 回复生成器 Callable[[str], str]（接入全脑语言区 infer）
    respond_on_interrupt: 未完停顿时是否给"确认式"回应（默认 False=不抢话）

日期: 2026-09-29
"""
from __future__ import annotations

import logging
import os
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from common.L4_1_models.integrations.speech_interrupt_detector import (
    InterruptEvent,
    SpeechInterruptDetector,
)
from common.L4_1_models.integrations.real_asr_tts_loop import RealASR, RealTTS

logger = logging.getLogger("VoiceConversationLoop")


class VoiceConversationLoop:
    """实时语音对话闭环：检测打断 → ASR → 回复 → TTS"""

    def __init__(
        self,
        detector: Optional[SpeechInterruptDetector] = None,
        asr: Optional[RealASR] = None,
        tts: Optional[RealTTS] = None,
        responder: Optional[Callable[[str], str]] = None,
        respond_on_interrupt: bool = False,
        sample_rate: int = 16000,
    ):
        self.detector = detector or SpeechInterruptDetector(sample_rate=sample_rate)
        self.asr = asr or RealASR(model_size="tiny")
        self.tts = tts or RealTTS()
        self.responder = responder or (lambda text: f"（全脑）收到：{text}")
        self.respond_on_interrupt = respond_on_interrupt
        self.sample_rate = sample_rate

        # 当前轮累积音频
        self._audio_buf: List[np.ndarray] = []
        self._utterance_count = 0

        # 对话记录（可查）
        self.turns: List[Dict[str, Any]] = []
        self.interrupts: List[Dict[str, Any]] = []
        self.stats: Dict[str, Any] = {
            "speech_starts": 0,
            "interrupts": 0,
            "resumes": 0,
            "sentence_ends": 0,
            "responses": 0,
        }

        # 接线：打断检测器事件 → 对话逻辑
        self.detector.on_speech_start = self._on_speech_start
        self.detector.on_interrupt = self._on_interrupt
        self.detector.on_resume = self._on_resume
        self.detector.on_sentence_end = self._on_sentence_end

    # ── 流式入口 ────────────────────────────────────────────────
    def feed(self, chunk: np.ndarray, ts: Optional[float] = None) -> Optional[InterruptEvent]:
        """喂入音频帧；累积当前轮音频并交给检测器

        Returns:
            检测器触发的事件（无事件返回 None）
        """
        if chunk is None or len(chunk) == 0:
            return None
        self._audio_buf.append(np.asarray(chunk, dtype=np.float32).copy())
        return self.detector.feed(chunk, ts)

    # ── 检测器事件回调 ───────────────────────────────────────────
    def _on_speech_start(self, ev: InterruptEvent) -> None:
        self.stats["speech_starts"] += 1
        logger.info("[对话] 用户开始说话 @%.2fs", ev.ts)

    def _on_interrupt(self, ev: InterruptEvent) -> None:
        """未完停顿：AI 不应抢话（可选给确认式回应）"""
        self.stats["interrupts"] += 1
        self.interrupts.append({"ts": ev.ts, "utterance": self._utterance_count})
        logger.info("[对话] 未完停顿（AI不抢话）@%.2fs", ev.ts)

    def _on_resume(self, ev: InterruptEvent) -> None:
        self.stats["resumes"] += 1
        logger.info("[对话] 用户继续说话 @%.2fs", ev.ts)

    def _on_sentence_end(self, ev: InterruptEvent) -> None:
        """说完了 → 触发一轮回复（转写 → 回复 → 合成）"""
        self.stats["sentence_ends"] += 1
        self._utterance_count += 1
        logger.info("[对话] 用户说完了 @%.2fs，触发回复...", ev.ts)

        # 1. 取本轮累积音频
        audio = np.concatenate(self._audio_buf) if self._audio_buf else np.zeros(0, dtype=np.float32)
        self._audio_buf = []

        # 2. ASR 转写
        text = self._transcribe(audio)
        logger.info("[对话] ASR: %r", text)

        # 3. 生成回复
        t0 = time.time()
        reply = self.responder(text) if text else ""
        gen_time = time.time() - t0

        turn = {
            "turn": self._utterance_count,
            "user_text": text,
            "reply": reply,
            "generated_ms": round(gen_time * 1000, 1),
        }

        # 4. TTS 合成输出（回复非空时）
        if reply:
            t1 = time.time()
            wav = self.tts.synthesize(reply)
            turn["tts_ms"] = round((time.time() - t1) * 1000, 1)
            turn["tts_wav"] = wav
            turn["tts_ok"] = wav is not None
            self.stats["responses"] += 1
            logger.info("[对话] TTS 输出完成: %s", wav or "（TTS不可用，仅文本）")
        else:
            turn["tts_ok"] = False

        self.turns.append(turn)

    # ── 内部工具 ────────────────────────────────────────────────
    def _transcribe(self, audio: np.ndarray) -> str:
        """将累积音频转写为文本（写临时wav → RealASR）"""
        if len(audio) == 0 or not self.asr.available:
            return ""
        try:
            fd, tmp = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            import soundfile as sf
            sf.write(tmp, audio, self.sample_rate)
            try:
                result = self.asr.transcribe(tmp, language="zh")
                return result.get("text", "") or ""
            finally:
                try:
                    os.remove(tmp)
                except Exception as e:
                    logger.warning("_transcribe 执行失败: %s", e)
        except Exception as e:
            logger.warning("转写失败: %s", e)
            return ""

    # ── 状态 ────────────────────────────────────────────────────
    def reset(self) -> None:
        self.detector.reset()
        self._audio_buf = []
        self._utterance_count = 0

    def get_status(self) -> Dict[str, Any]:
        return {
            "turns": len(self.turns),
            "interrupts": len(self.interrupts),
            "stats": dict(self.stats),
            "detector_state": self.detector.get_state(),
            "tts_available": self.tts.available,
            "asr_available": self.asr.available,
        }


__all__ = ["VoiceConversationLoop"]

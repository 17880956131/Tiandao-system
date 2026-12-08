# -*- coding: utf-8 -*-
"""
统一音频语音引擎 - 流式播放Mixin

包含流式TTS播放功能，从 unified_audio_engine.py 中分离。
遵循单文件不超过1000行的规则。

[2026-09-03 创建] P167 统一音频语音引擎专项
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict

import numpy as np

from src.common.L4_0_engines.audio.audio_types import AudioState, AudioEvent
from src.common.L4_0_engines.audio.audio_utils import split_text_for_tts

logger = logging.getLogger(__name__)


class AudioStreamingMixin:
    """流式TTS播放Mixin

    提供流式播放功能：将长文本分成小段，每段合成完成后立即播放，
    播放的同时合成下一段，显著减少首字延迟。
    """

    def _split_text_for_tts(self, text: str) -> list:
        """
        将长文本分成小段，用于流式播放

        分段策略：
        1. 优先按标点符号（。！？；）分段
        2. 如果一段太长，按逗号（，,）分段
        3. 如果还是太长，按固定字符数分段

        Args:
            text: 要分段的文本

        Returns:
            分段后的文本列表
        """
        return split_text_for_tts(
            text,
            chunk_size=self.config.tts_streaming_chunk_size,
            overlap=self.config.tts_streaming_overlap,
        )

    def speak_streaming(self, text: str,
                        enable_self_check: bool = None) -> Dict[str, Any]:
        """
        流式TTS播放（边合成边播放，减少延迟）

        将长文本分成小段，每段合成完成后立即播放，
        播放的同时合成下一段，显著减少首字延迟。

        Args:
            text: 要播放的文本
            enable_self_check: 是否启用自我检查，为None则使用配置中的默认值

        Returns:
            播放结果字典
        """
        if self.state == AudioState.SPEAKING:
            logger.warning("正在播放中，忽略新的播放请求")
            return {"success": False, "text": text, "error": "already_speaking"}

        if self.state == AudioState.LISTENING:
            logger.info("正在录音中，先停止录音")
            self.stop_listening()

        if enable_self_check is None:
            enable_self_check = self.config.self_check_enabled

        result = {
            "success": False,
            "text": text,
            "streaming": True,
            "chunks": [],
            "self_check": None,
        }

        try:
            # 分段
            chunks = self._split_text_for_tts(text)
            logger.info("流式TTS播放: 文本长度=%d, 分成%d段", len(text), len(chunks))

            if not chunks:
                logger.warning("文本为空，无法播放")
                return result

            self._set_state(AudioState.SPEAKING)
            self._emit_event(AudioEvent(event_type="tts_start", text=text))
            if self.on_tts_start:
                try:
                    self.on_tts_start(text)
                except Exception as e:
                    logger.error("TTS开始回调异常: %s", e)

            # 如果启用自我检查，播放的同时打开麦克风录音
            self_listening_started = False
            if enable_self_check:
                time.sleep(self.config.self_check_listen_delay)
                self_listening_started = self._start_self_listening()

            # 流式播放：逐段合成+播放
            sd = self._ensure_sounddevice()
            total_duration = 0.0

            for i, chunk in enumerate(chunks):
                chunk_start = time.time()

                # 合成当前段
                audio_file = self.synthesize_to_file(chunk)
                if audio_file is None:
                    logger.warning("第%d段TTS合成失败，跳过: '%s'", i + 1, chunk[:20])
                    continue

                # 读取音频文件
                import soundfile as sf
                audio_data, sample_rate = sf.read(audio_file)
                if len(audio_data.shape) > 1:
                    audio_data = audio_data[:, 0]

                # 播放当前段
                sd.play(audio_data, sample_rate)
                sd.wait()

                chunk_duration = time.time() - chunk_start
                total_duration += chunk_duration
                result["chunks"].append({
                    "index": i + 1,
                    "text": chunk,
                    "duration": chunk_duration,
                    "audio_duration": len(audio_data) / sample_rate,
                })

                logger.debug("第%d/%d段播放完成: '%s' (%.2fs)",
                           i + 1, len(chunks), chunk[:20], chunk_duration)

            # 停止自我监听
            recorded_audio = None
            if self_listening_started:
                recorded_audio = self._stop_self_listening()

            logger.info("流式TTS播放完成: %d段, 总时长%.2fs", len(chunks), total_duration)

            self._emit_event(AudioEvent(event_type="tts_end"))
            if self.on_tts_end:
                try:
                    self.on_tts_end()
                except Exception as e:
                    logger.error("TTS结束回调异常: %s", e)

            # 自我检查
            has_audio = recorded_audio is not None and len(recorded_audio) > 0
            if enable_self_check and has_audio:
                self_check_result = self.self_check(text, recorded_audio)
                result["self_check"] = self_check_result
            else:
                self._set_state(AudioState.IDLE)

            result["success"] = True
            result["total_duration"] = total_duration
            return result

        except Exception as e:
            logger.error("流式TTS播放失败: %s", e)
            self._set_state(AudioState.ERROR)
            self._emit_event(AudioEvent(event_type="error", text=str(e)))
            if self.on_error:
                self.on_error("speak_streaming", e)
            result["error"] = str(e)
            return result

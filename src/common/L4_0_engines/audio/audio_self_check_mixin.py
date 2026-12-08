# -*- coding: utf-8 -*-
"""
统一音频语音引擎 - 自我检查Mixin

包含自我检查闭环功能（说的时候听自己的声音，判断有没有说错），
从 unified_audio_engine.py 中分离。
遵循单文件不超过1000行的规则。

[2026-09-03 创建] P167 统一音频语音引擎专项
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

from src.common.L4_0_engines.audio.audio_types import AudioState, AudioEvent
from src.common.L4_0_engines.audio.audio_utils import compute_text_similarity

logger = logging.getLogger(__name__)


class AudioSelfCheckMixin:
    """自我检查闭环Mixin

    提供自我检查功能：说的时候同时录音听自己的声音，
    播放结束后用STT识别自己说的话，与原始文本对比，判断有没有说错。
    """

    def _compute_text_similarity(self, text1: str, text2: str) -> float:
        """
        计算两个文本的相似度（基于字符级别的编辑距离）

        Args:
            text1: 文本1（原始TTS文本）
            text2: 文本2（STT识别出的自己说的话）

        Returns:
            相似度（0.0 ~ 1.0）
        """
        return compute_text_similarity(text1, text2)

    def self_check(self, original_text: str,
                   recorded_audio: np.ndarray) -> Dict[str, Any]:
        """
        自我检查：听自己说的话，判断有没有说错

        流程：
          1. 用STT识别录音中的自己的声音
          2. 与原始TTS文本对比，计算相似度
          3. 判断是否说错了
          4. 返回检查结果

        Args:
            original_text: 原始TTS文本（想说的话）
            recorded_audio: 录音数据（自己说的话的录音）

        Returns:
            检查结果字典：
            - original_text: 原始文本
            - recognized_text: STT识别出的文本
            - similarity: 相似度（0.0 ~ 1.0）
            - is_correct: 是否正确（相似度高于阈值）
            - need_retry: 是否需要重试
        """
        self._set_state(AudioState.SELF_CHECK)
        logger.info("开始自我检查，原始文本: '%s'", original_text[:30])

        result = {
            "original_text": original_text,
            "recognized_text": "",
            "similarity": 0.0,
            "is_correct": False,
            "need_retry": False,
        }

        try:
            # 1. STT识别自己说的话
            recognized_text = self.transcribe(recorded_audio)
            result["recognized_text"] = recognized_text
            logger.info("自我检查 - STT识别结果: '%s'", recognized_text[:30])

            # 2. 计算相似度
            similarity = self._compute_text_similarity(
                original_text, recognized_text
            )
            result["similarity"] = similarity
            logger.info("自我检查 - 相似度: %.2f (阈值: %.2f)",
                       similarity, self.config.self_check_similarity_threshold)

            # 3. 判断是否正确
            is_correct = similarity >= self.config.self_check_similarity_threshold
            result["is_correct"] = is_correct

            if is_correct:
                logger.info("自我检查通过，发音正确")
            else:
                logger.warning("自我检查未通过，可能说错了")
                result["need_retry"] = True

            # 4. 发出事件
            self._emit_event(AudioEvent(
                event_type="self_check_result",
                text=recognized_text,
                metadata=result
            ))

            # 回调
            if hasattr(self, 'on_self_check_result') and self.on_self_check_result:
                try:
                    self.on_self_check_result(result)
                except Exception as e:
                    logger.error("自我检查结果回调异常: %s", e)

        except Exception as e:
            logger.error("自我检查失败: %s", e)
            result["error"] = str(e)

        self._set_state(AudioState.IDLE)
        return result

    def _start_self_listening(self) -> bool:
        """
        开始听自己的声音（在SPEAKING状态下同时打开麦克风）

        注意：这不是VAD检测，只是简单地录音，录下自己说的话
        """
        try:
            sd = self._ensure_sounddevice()
            self._self_listening_frames = []

            def self_listen_callback(indata, frames, time_info, status):
                if status:
                    logger.debug("自我录音状态: %s", status)
                self._self_listening_frames.append(indata.flatten().copy())

            self._self_listen_stream = sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=self.config.channels,
                dtype=self.config.dtype,
                blocksize=self.config.block_size,
                callback=self_listen_callback
            )
            self._self_listen_stream.start()
            logger.debug("开始听自己的声音")
            return True
        except Exception as e:
            logger.error("开始听自己的声音失败: %s", e)
            return False

    def _stop_self_listening(self) -> Optional[np.ndarray]:
        """
        停止听自己的声音，返回录音数据
        """
        try:
            if hasattr(self, '_self_listen_stream') and self._self_listen_stream:
                self._self_listen_stream.stop()
                self._self_listen_stream.close()
                self._self_listen_stream = None

            if hasattr(self, '_self_listening_frames') and self._self_listening_frames:
                audio_data = np.concatenate(self._self_listening_frames)
                self._self_listening_frames = []
                logger.debug("停止听自己的声音，录音时长: %.2fs",
                           len(audio_data) / self.config.sample_rate)
                return audio_data
            return None
        except Exception as e:
            logger.error("停止听自己的声音失败: %s", e)
            return None

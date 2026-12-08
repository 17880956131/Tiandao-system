# -*- coding: utf-8 -*-
"""
统一音频语音引擎 - 自动交互循环Mixin

包含自动交互循环功能，从 unified_audio_engine.py 中分离。
遵循单文件不超过1000行的规则。

[2026-09-03 创建] P167 统一音频语音引擎专项
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from src.common.L4_0_engines.audio.audio_types import AudioState, AudioEvent

logger = logging.getLogger(__name__)


class AudioInteractionMixin:
    """自动交互循环Mixin

    提供自动交互循环功能：监听用户说话 → STT识别 → 模型回调 → TTS播放。
    """

    def start_auto_interaction(self, on_user_input: Callable[[str], str]):
        """
        启动自动交互循环（在独立线程中运行）

        流程：
          1. 进入IDLE，等待用户说话
          2. VAD检测到语音 → 录音
          3. 语音结束 → STT识别
          4. 调用on_user_input回调，获取模型回复
          5. TTS播放模型回复
          6. 回到IDLE，等待下一轮

        Args:
            on_user_input: 用户输入回调，输入STT识别文本，返回模型回复文本
        """
        if self._running:
            logger.warning("自动交互循环已在运行")
            return

        self._running = True
        self._stop_event.clear()

        def interaction_loop():
            logger.info("自动交互循环启动")

            while not self._stop_event.is_set():
                try:
                    # 1. 等待用户说话
                    self._set_state(AudioState.IDLE)
                    logger.info("等待用户说话...")

                    audio_data = self.wait_for_speech(timeout=60.0)
                    if audio_data is None:
                        if self._stop_event.is_set():
                            break
                        continue

                    # 2. STT识别
                    self._set_state(AudioState.PROCESSING)
                    user_text = self.transcribe(audio_data)
                    if not user_text:
                        logger.info("STT识别结果为空，跳过")
                        continue

                    logger.info("用户说: %s", user_text)
                    self._emit_event(AudioEvent(
                        event_type="stt_result", text=user_text
                    ))

                    # [P439 O3/O4] STT 字音规范化旁路（默认关，不改变主文本）
                    if getattr(self.config, "stt_pinyin_normalize", False):
                        norm = self.normalize_stt_text(user_text)
                        if norm:
                            logger.info("STT 字音规范化: %s", norm["norm"])
                            self._emit_event(AudioEvent(
                                event_type="stt_normalized",
                                text=user_text,
                                metadata=norm,
                            ))

                    # 3. 调用模型回调
                    try:
                        reply_text = on_user_input(user_text)
                    except Exception as e:
                        logger.error("模型回调异常: %s", e)
                        reply_text = "抱歉，我遇到了一些问题，请稍后再试。"

                    if not reply_text:
                        logger.info("模型回复为空，跳过TTS")
                        continue

                    logger.info("模型回复: %s", reply_text[:50])

                    # 4. TTS播放
                    self.speak(reply_text, wait=True)

                except Exception as e:
                    logger.error("交互循环异常: %s", e)
                    self._set_state(AudioState.ERROR)
                    time.sleep(1.0)
                    self._set_state(AudioState.IDLE)

            logger.info("自动交互循环停止")
            self._running = False

        self._engine_thread = threading.Thread(
            target=interaction_loop, daemon=True
        )
        self._engine_thread.start()
        logger.info("自动交互循环线程已启动")

    def stop_auto_interaction(self):
        """停止自动交互循环"""
        self._stop_event.set()
        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as e:
                logger.warning("stop_auto_interaction 执行失败: %s", e)
        self.stop_speaking()
        if self._engine_thread:
            self._engine_thread.join(timeout=5.0)
        self._running = False
        self._set_state(AudioState.IDLE)
        logger.info("自动交互循环已停止")

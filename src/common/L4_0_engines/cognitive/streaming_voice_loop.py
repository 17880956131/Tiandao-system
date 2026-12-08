# -*- coding: utf-8 -*-
"""流式语音交互闭环 — StreamingSTT + StreamingTTS + VoiceLoop

设计目标（2026-08-29 用户要求）：
  推理阶段实时交互必须的状态：听→想→说→回声过滤→继续听。
  训练阶段用预合成音频/文字，不需要流式。

TTS方案：PowerShell System.Speech独立进程合成wav（每次新进程，不卡住）
  + sounddevice播放wav + 持久化缓存
"""
from __future__ import annotations

import hashlib
import logging
import os
import queue
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from common.L4_0_engines.cognitive.streaming_voice_loop_vocal_mixin import (
    VocalMotorParamMixin,
)

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════
# StreamingSTT — 流式语音识别
# ═══════════════════════════════════════════════════════════════

class StreamingSTT:
    """流式语音识别：实时采集→VAD→增量识别→端点检测"""

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_duration: float = 0.05,
        vad_threshold: float = 0.01,
        vad_silence_duration: float = 0.8,
        recognition_interval: float = 0.5,
        context_duration: float = 3.0,
        on_partial_text: Optional[Callable[[str], None]] = None,
        on_sentence: Optional[Callable[[str], None]] = None,
        on_vad_change: Optional[Callable[[bool], None]] = None,
        echo_gate: bool = True,
    ):
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.vad_threshold = vad_threshold
        self.vad_silence_duration = vad_silence_duration
        self.recognition_interval = recognition_interval
        self.context_duration = context_duration
        self.on_partial_text = on_partial_text
        self.on_sentence = on_sentence
        self.on_vad_change = on_vad_change

        self._running = False
        self._stream = None
        self._audio_buffer: List[np.ndarray] = []
        self._last_recognition_time = 0.0
        self._silence_start_time: Optional[float] = None
        self._is_speaking = False
        self._partial_text = ""
        self._echo_gate_enabled = echo_gate
        self._echo_active = False

        self._model = None
        self._model_lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    try:
                        from faster_whisper import WhisperModel
                        self._model = WhisperModel("tiny", device="cpu", compute_type="int8")
                        logger.info("StreamingSTT: faster-whisper tiny加载成功")
                    except Exception as e:
                        logger.warning("StreamingSTT: faster-whisper加载失败: %s", e)
                        self._model = False
        return self._model if self._model is not False else None

    def set_echo_active(self, active: bool):
        self._echo_active = active

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            logger.debug("StreamingSTT音频状态: %s", status)
        if self._echo_active:
            return

        audio = indata[:, 0] if indata.ndim > 1 else indata
        audio = audio.astype(np.float32)

        energy = float(np.sqrt(np.mean(audio ** 2))) if len(audio) > 0 else 0.0
        is_speech = energy > self.vad_threshold

        if is_speech != self._is_speaking:
            self._is_speaking = is_speech
            if self.on_vad_change:
                self.on_vad_change(is_speech)
            if is_speech:
                self._silence_start_time = None
            else:
                self._silence_start_time = time.time()

        self._audio_buffer.append(audio.copy())
        max_chunks = int(self.context_duration / self.chunk_duration)
        if len(self._audio_buffer) > max_chunks:
            self._audio_buffer = self._audio_buffer[-max_chunks:]

        if (not is_speech and self._silence_start_time is not None
                and time.time() - self._silence_start_time > self.vad_silence_duration
                and self._partial_text):
            sentence = self._partial_text.strip()
            if sentence and len(sentence) > 1:
                logger.info("StreamingSTT: 完整句子: '%s'", sentence)
                if self.on_sentence:
                    self.on_sentence(sentence)
            self._partial_text = ""
            self._audio_buffer.clear()
            self._silence_start_time = None

        now = time.time()
        if is_speech and now - self._last_recognition_time > self.recognition_interval:
            self._last_recognition_time = now
            self._do_recognition()

    def _do_recognition(self):
        if not self._audio_buffer:
            return
        try:
            audio = np.concatenate(self._audio_buffer)
            model = self._get_model()
            if model is None:
                return
            segments, info = model.transcribe(
                audio, language='zh', beam_size=1,
                vad_filter=False, temperature=0.0,
                condition_on_previous_text=False,
            )
            text = "".join(s.text for s in segments).strip()
            if text:
                self._partial_text = text
                if self.on_partial_text:
                    self.on_partial_text(text)
        except Exception as e:
            logger.debug("StreamingSTT识别失败: %s", e)

    def start(self):
        if self._running:
            return
        try:
            import sounddevice as sd
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                blocksize=int(self.sample_rate * self.chunk_duration),
                callback=self._audio_callback,
            )
            self._stream.start()
            self._running = True
            logger.info("StreamingSTT: 已启动（%dHz, %.0fms块）",
                        self.sample_rate, self.chunk_duration * 1000)
        except Exception as e:
            logger.error("StreamingSTT启动失败: %s", e)
            self._running = False

    def stop(self):
        self._running = False
        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as e:
                logger.warning("stop 执行失败: %s", e)
            self._stream = None
        logger.info("StreamingSTT: 已停止")

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    def get_last_audio(self) -> Optional[np.ndarray]:
        """[P117] 获取最近一次句子的音频波形（用于SER情感识别）

        Returns:
            np.ndarray: 拼接后的音频波形，或None（无缓冲）
        """
        if not self._audio_buffer:
            return None
        return np.concatenate(self._audio_buffer).astype(np.float32)


# ═══════════════════════════════════════════════════════════════
# StreamingTTS — 流式语音合成（PowerShell SAPI独立进程合成wav）
# ═══════════════════════════════════════════════════════════════

class StreamingTTS(VocalMotorParamMixin):
    """流式语音合成：分句→PowerShell SAPI合成wav→sounddevice播放→排队

    用PowerShell System.Speech独立进程合成wav，每次都是新进程，
    避免pyttsx3多次调用runAndWait()卡住的问题。
    带持久化缓存，相同文本0ms返回。
    音色参数最高优先级来源为 MotorCortex 发音参数（P227，见 VocalMotorParamMixin）。
    """

    def __init__(
        self,
        rate: int = 150,
        volume: float = 1.0,
        cache_dir: Optional[str] = None,
        on_speak_start: Optional[Callable[[str], None]] = None,
        on_speak_end: Optional[Callable[[], None]] = None,
        on_sentence_start: Optional[Callable[[str], None]] = None,
        on_sentence_end: Optional[Callable[[str], None]] = None,
    ):
        self.rate = rate
        self.volume = volume
        self.on_speak_start = on_speak_start
        self.on_speak_end = on_speak_end
        self.on_sentence_start = on_sentence_start
        self.on_sentence_end = on_sentence_end

        self._cache_dir = cache_dir or os.path.join("data", "tts_cache")
        os.makedirs(self._cache_dir, exist_ok=True)
        self._cache_hits = 0
        self._cache_misses = 0

        self._available = self._check_sapi()
        self._playing = False
        self._play_queue: queue.Queue = queue.Queue()
        self._play_thread: Optional[threading.Thread] = None

        logger.info("StreamingTTS: 初始化完成（SAPI独立进程，缓存: %s）",
                    "可用" if self._available else "不可用")

    def _check_sapi(self) -> bool:
        """检查 TTS 可用性（[P398] 走 OSAL，跨平台探测）"""
        try:
            from common.L3_0_base.os_abstraction import get_os_adapter
            probe = os.path.join(tempfile.gettempdir(), "tts_sapi_probe.wav")
            ok = get_os_adapter().text_to_speech("测", probe)
            if ok and os.path.exists(probe):
                try:
                    os.remove(probe)
                except Exception as e:
                    logger.warning("_check_sapi 执行失败: %s", e)
            return ok
        except Exception as e:
            logger.warning("StreamingTTS: TTS 检查失败: %s", e)
            return False

    def _split_sentences(self, text: str) -> List[str]:
        import re
        sentences = re.split(r'[。！？!?；;，,\n]', text)
        return [s.strip() for s in sentences if s.strip()]

    def _get_voice_params(self) -> Dict[str, Any]:
        """获取合并后的音色参数（MotorCortex 发音参数 + 自调制 + 基础身份）

        优先级（高→低）：
          MotorCortex 发音参数（模型侧学习驱动，P227）> VoiceSelfModulation（动态，认知状态驱动）
          > SelfVoiceIdentity（基础，身份驱动）> 默认
        返回: {"rate": int, "volume": int, "voice": str, "pitch": float,
              "emotion": str, "source": str}
        """
        params = {
            "rate": self.rate,        # 默认语速
            "volume": int(self.volume * 100),  # 默认音量
            "voice": None,            # 默认语音（自动选中文）
            "pitch": 0.0,             # 音调偏移
            "emotion": "neutral",     # 情感标签
            "source": "default",      # 参数来源
        }

        # 1. 基础音色身份（SelfVoiceIdentity）
        try:
            from common.L4_0_engines.cognitive.self_voice_identity import SelfVoiceIdentity
            identity = SelfVoiceIdentity.get_instance()
            base_ctl = identity.get_voice_ctl()
            if base_ctl:
                params["rate"] = 150 + base_ctl.get("rate", 0)
                params["pitch"] = base_ctl.get("pitch", 0.0)
                params["source"] = "identity"
                logger.debug("StreamingTTS: 应用基础音色身份 rate=%d pitch=%.2f",
                             params["rate"], params["pitch"])
        except Exception as e:
            logger.debug("StreamingTTS: 基础音色身份不可用: %s", e)

        # 2. 动态音色自调制（VoiceSelfModulation，认知状态驱动）
        try:
            from common.L4_0_engines.cognitive.voice_self_modulation import VoiceSelfModulation
            mod = VoiceSelfModulation.get_instance()
            dyn_ctl = mod.derive_voice_ctl()
            if dyn_ctl:
                # 动态参数覆盖基础
                if "rate" in dyn_ctl:
                    params["rate"] = 150 + dyn_ctl["rate"]
                if "volume" in dyn_ctl:
                    params["volume"] = dyn_ctl["volume"]
                if "voice" in dyn_ctl and dyn_ctl["voice"]:
                    params["voice"] = dyn_ctl["voice"]
                if "pitch" in dyn_ctl:
                    params["pitch"] = dyn_ctl["pitch"]
                if "emotion" in dyn_ctl:
                    params["emotion"] = dyn_ctl["emotion"]
                params["source"] = "self_modulation"
                logger.debug("StreamingTTS: 应用动态音色自调制 emotion=%s rate=%d vol=%d",
                             params["emotion"], params["rate"], params["volume"])
        except Exception as e:
            logger.debug("StreamingTTS: 动态音色自调制不可用: %s", e)

        # 3. MotorCortex 发音参数（模型侧学习驱动，P227 — 最高优先级）
        #    消费训练好的 vocal_planner 输出，替代硬编码谱参数表；不可用则 L8 保持前序结果
        try:
            motor_ctl = self._derive_vocal_motor_params()
            if motor_ctl:
                params["rate"] = 150 + motor_ctl.get("rate", 0)
                if "volume" in motor_ctl:
                    params["volume"] = motor_ctl["volume"]
                if motor_ctl.get("voice"):
                    params["voice"] = motor_ctl["voice"]
                if "pitch" in motor_ctl:
                    params["pitch"] = motor_ctl["pitch"]
                if "emotion" in motor_ctl:
                    params["emotion"] = motor_ctl["emotion"]
                params["vocal_params"] = motor_ctl.get("vocal_params")
                params["source"] = "motor_cortex"
                logger.debug("StreamingTTS: 应用 MotorCortex 发音参数 emotion=%s rate=%d vol=%d",
                             params["emotion"], params["rate"], params["volume"])
        except Exception as e:
            logger.debug("StreamingTTS: MotorCortex 发音参数不可用: %s", e)

        return params

    def _synthesize_wav(self, sentence: str) -> Optional[str]:
        """用PowerShell SAPI合成wav文件（带持久化缓存 + 音色参数）

        音色参数来源（高→低）：
          1. MotorCortex 发音参数（模型侧学习驱动，P227）— 最高优先级
          2. VoiceSelfModulation（动态，认知状态驱动）
          3. SelfVoiceIdentity（基础，身份驱动）
          4. 默认参数
        合成后用SelfVoiceIdentity.apply_timbre()对波形应用音色DSP。
        """
        if not sentence:
            return None

        # 获取音色参数（影响缓存key）
        vparams = self._get_voice_params()

        # 查缓存（key包含音色参数，不同音色不同缓存）
        cache_key = f"{sentence}|{vparams['rate']}|{vparams['volume']}|{vparams.get('voice','')}|{vparams['pitch']:.2f}"
        text_hash = hashlib.md5(cache_key.encode('utf-8')).hexdigest()[:16]
        cached_path = os.path.join(self._cache_dir, f"{text_hash}.wav")
        if os.path.exists(cached_path) and os.path.getsize(cached_path) > 0:
            self._cache_hits += 1
            return cached_path

        # 构建 TTS 合成参数（应用音色参数；[P398] 走 OSAL 跨平台合成）
        rate_offset = vparams["rate"] - 150  # SAPI rate范围 -10~10
        rate_offset = max(-10, min(10, rate_offset))
        volume = max(0, min(100, vparams["volume"]))
        voice_name = vparams.get("voice") or None

        try:
            from common.L3_0_base.os_abstraction import get_os_adapter
            ok = get_os_adapter().text_to_speech(
                sentence, cached_path, voice=voice_name,
                rate=rate_offset, volume=volume)
            if ok and os.path.exists(cached_path) and os.path.getsize(cached_path) > 0:
                # 合成成功后，应用音色DSP（SelfVoiceIdentity.apply_timbre）
                self._apply_timbre_dsp(cached_path)
                self._cache_misses += 1
                return cached_path
            logger.warning("StreamingTTS: TTS合成失败")
            return None
        except Exception as e:
            logger.warning("StreamingTTS: TTS合成异常: %s", e)
            return None

    def _apply_timbre_dsp(self, wav_path: str):
        """对合成的wav应用自我音色DSP（基音偏移/明亮度/暖度/气声）

        用SelfVoiceIdentity.apply_timbre()处理波形，然后写回文件。
        任何失败都不影响原文件（L8降级）。
        """
        try:
            from common.L4_0_engines.cognitive.self_voice_identity import (
                SelfVoiceIdentity,
                self_voice_enabled
            )
            if not self_voice_enabled():
                return
            identity = SelfVoiceIdentity.get_instance()
            timbre = identity.get_timbre()
            if not timbre:
                return

            import soundfile as sf
            data, sr = sf.read(wav_path)
            if data.ndim > 1:
                data = data.mean(axis=1)

            # 应用音色DSP
            processed = identity.apply_timbre(data.astype(np.float32), sr)
            if processed is not None and len(processed) > 0:
                sf.write(wav_path, processed, sr)
                logger.debug("StreamingTTS: 音色DSP已应用 pitch_base=%.2f brightness=%.2f warmth=%.2f",
                             timbre.get("pitch_base", 0), timbre.get("brightness", 0),
                             timbre.get("warmth", 0))
        except Exception as e:
            logger.debug("StreamingTTS: 音色DSP应用失败(保留原音频): %s", e)

    def _play_wav(self, wav_path: str) -> bool:
        """用sounddevice播放wav文件"""
        try:
            import soundfile as sf
            import sounddevice as sd
            data, sr = sf.read(wav_path)
            if data.ndim > 1:
                data = data.mean(axis=1)
            sd.play(data, sr)
            sd.wait()
            return True
        except Exception as e:
            logger.warning("StreamingTTS播放失败: %s", e)
            return False

    def _play_worker(self):
        """播放工作线程：取句子→合成wav→播放→下一句"""
        idle_start = None
        while True:
            try:
                sentence = self._play_queue.get(timeout=0.3)
                idle_start = None  # 有新句子，重置空闲计时
            except queue.Empty as e:
                logger.warning("_play_worker 执行失败: %s", e)
                # 队列空了，开始空闲计时
                if idle_start is None:
                    idle_start = time.time()
                elif time.time() - idle_start > 1.0:
                    # 空闲超过1秒，认为播放完成
                    break
                continue

            if sentence is None:
                break

            if not self._available:
                continue

            try:
                self._playing = True
                if self.on_sentence_start:
                    self.on_sentence_start(sentence)
                logger.debug("StreamingTTS: 合成+播放: '%s'", sentence)

                wav_path = self._synthesize_wav(sentence)
                if wav_path and os.path.exists(wav_path):
                    self._play_wav(wav_path)

                if self.on_sentence_end:
                    self.on_sentence_end(sentence)
            except Exception as e:
                logger.warning("StreamingTTS播放失败: %s", e)

        self._playing = False
        if self.on_speak_end:
            self.on_speak_end()
        logger.debug("StreamingTTS: 播放结束")

    def speak(self, text: str, block: bool = False):
        if not text or not self._available:
            if self.on_speak_end:
                self.on_speak_end()
            return

        sentences = self._split_sentences(text)
        if not sentences:
            if self.on_speak_end:
                self.on_speak_end()
            return

        logger.info("StreamingTTS: 播放%d个句子: '%s...'", len(sentences), text[:20])

        if self.on_speak_start:
            self.on_speak_start(text)

        if self._play_thread is None or not self._play_thread.is_alive():
            self._playing = True
            self._play_thread = threading.Thread(
                target=self._play_worker, daemon=True, name="streaming_tts"
            )
            self._play_thread.start()

        for s in sentences:
            self._play_queue.put(s)

        if block:
            self.wait_until_done()

    def wait_until_done(self, timeout: float = 120.0):
        start = time.time()
        while self._playing and time.time() - start < timeout:
            time.sleep(0.1)

    def stop(self):
        while not self._play_queue.empty():
            try:
                self._play_queue.get_nowait()
            except queue.Empty as e:
                logger.warning("stop 执行失败: %s", e)
                break
        self._play_queue.put(None)
        self._playing = False
        try:
            import sounddevice as sd
            sd.stop()
        except Exception as e:
            logger.warning("stop 执行失败: %s", e)

    def cache_stats(self) -> Dict[str, int]:
        try:
            cache_files = [f for f in os.listdir(self._cache_dir) if f.endswith('.wav')]
        except Exception as e:
            logger.warning("cache_stats 执行失败: %s", e)
            cache_files = []
        return {
            'cache_size': len(cache_files),
            'cache_hits': self._cache_hits,
            'cache_misses': self._cache_misses,
        }

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def available(self) -> bool:
        return self._available


# ═══════════════════════════════════════════════════════════════
# VoiceLoop — 语音交互闭环
# ═══════════════════════════════════════════════════════════════

class VoiceLoop:
    """语音交互闭环：听→想→说→回声过滤→继续听

    神经网络循环的闭环：
      听觉输入（STT）→ 语言理解（认知系统）→ 语言生成（认知系统）→ 听觉输出（TTS）
      → 回声过滤（屏蔽自身声音）→ 继续听觉输入
    """

    def __init__(
        self,
        think_callback: Callable[[str], str],
        sample_rate: int = 16000,
        tts_rate: int = 150,
        echo_gate_delay: float = 0.5,
        on_state_change: Optional[Callable[[str], None]] = None,
        enable_ser: bool = True,
        ser_weight_path: Optional[str] = None,
    ):
        self.think_callback = think_callback
        self.echo_gate_delay = echo_gate_delay
        self.on_state_change = on_state_change
        self.enable_ser = enable_ser

        self._state = "idle"
        self._running = False

        # [P117] SER情感识别结果（think_callback可通过此属性读取）
        self.last_ser_result: Optional[Dict[str, Any]] = None
        self._ser_encoder = None
        self._ser_weight_path = ser_weight_path

        self.stt = StreamingSTT(
            sample_rate=sample_rate,
            on_sentence=self._on_sentence,
            on_vad_change=self._on_vad_change,
            echo_gate=True,
        )

        self.tts = StreamingTTS(
            rate=tts_rate,
            on_speak_start=self._on_speak_start,
            on_speak_end=self._on_speak_end,
        )

        logger.info("VoiceLoop: 语音交互闭环已初始化 (SER=%s)", enable_ser)

    def _get_ser_encoder(self):
        """[P117] 懒加载SER编码器（AudioEncoder+SER头）"""
        if self._ser_encoder is not None:
            return self._ser_encoder
        if not self.enable_ser:
            return None
        try:
            import torch
            from common.L4_1_models.sensory.variants.audio_models import AudioEncoder

            encoder = AudioEncoder(
                input_dim=80, hidden_dim=512, output_dim=256,
                sample_rate=16000, enable_ser=True
            )
            # 尝试加载训练好的权重
            weight_path = self._ser_weight_path
            if weight_path is None:
                # 默认路径
                import os
                default_path = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.dirname(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))),
                    "data", "ser", "audio_encoder_ser.pt"
                )
                if os.path.exists(default_path):
                    weight_path = default_path

            if weight_path and os.path.exists(weight_path):
                checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
                encoder.load_state_dict(checkpoint['encoder_state_dict'])
                logger.info("VoiceLoop: SER权重加载成功 (%s)", weight_path)
            else:
                logger.warning("VoiceLoop: SER权重未找到，使用随机初始化（识别结果不可靠）")

            encoder.eval()
            self._ser_encoder = encoder
            return encoder
        except Exception as e:
            logger.warning("VoiceLoop: SER编码器加载失败: %s", e)
            self._ser_encoder = False
            return None

    def _set_state(self, state: str):
        self._state = state
        logger.info("VoiceLoop: 状态 → %s", state)
        if self.on_state_change:
            self.on_state_change(state)

    def _on_vad_change(self, is_speaking: bool):
        pass

    def _on_sentence(self, sentence: str):
        if self._state != "listening":
            logger.debug("VoiceLoop: 非监听状态，忽略: '%s'", sentence)
            return

        logger.info("VoiceLoop: 听到: '%s'", sentence)

        # [P117] SER情感识别：从原始音频分析情感/语气
        ser_result = None
        if self.enable_ser:
            try:
                audio = self.stt.get_last_audio()
                if audio is not None and len(audio) > 1000:
                    encoder = self._get_ser_encoder()
                    if encoder is not None:
                        ser_result = encoder.predict_emotion(audio)
                        self.last_ser_result = ser_result
                        logger.info(
                            "VoiceLoop: SER识别 → 情感=%s(%.0f%%) 语气=%s(%.0f%%)",
                            ser_result['emotion'],
                            max(ser_result['emotion_probs'].values()) * 100,
                            ser_result['tone'],
                            max(ser_result['tone_probs'].values()) * 100,
                        )
            except Exception as e:
                logger.debug("VoiceLoop: SER识别失败: %s", e)

        self._set_state("thinking")

        def think_and_speak():
            try:
                # think_callback可通过 self.last_ser_result 读取情感信息
                reply = self.think_callback(sentence)
                if reply:
                    logger.info("VoiceLoop: 回复: '%s'", reply)
                    self._set_state("speaking")
                    self.stt.set_echo_active(True)
                    self.tts.speak(reply)
                else:
                    self._set_state("listening")
            except Exception as e:
                logger.error("VoiceLoop: 思考失败: %s", e)
                self._set_state("listening")

        threading.Thread(target=think_and_speak, daemon=True).start()

    def _on_speak_start(self, text: str):
        logger.debug("VoiceLoop: 开始说话")

    def _on_speak_end(self):
        logger.info("VoiceLoop: 说话结束")
        def resume_listening():
            time.sleep(self.echo_gate_delay)
            self.stt.set_echo_active(False)
            self._set_state("listening")
            logger.info("VoiceLoop: 恢复监听")
        threading.Thread(target=resume_listening, daemon=True).start()

    def start(self):
        if self._running:
            return
        self._running = True
        self.stt.start()
        self._set_state("listening")
        logger.info("VoiceLoop: 已启动（听→想→说→循环）")

    def stop(self):
        self._running = False
        self.stt.stop()
        self.tts.stop()
        self._set_state("idle")
        logger.info("VoiceLoop: 已停止")

    def speak_interrupt(self, text: str):
        self._set_state("speaking")
        self.stt.set_echo_active(True)
        self.tts.speak(text)

    @property
    def state(self) -> str:
        return self._state

    @property
    def is_running(self) -> bool:
        return self._running


def create_voice_loop(think_callback: Callable[[str], str], **kwargs) -> VoiceLoop:
    return VoiceLoop(think_callback=think_callback, **kwargs)


def simple_demo():
    def echo_think(text: str) -> str:
        return f"你刚才说的是，{text}"

    loop = create_voice_loop(
        think_callback=echo_think,
        on_state_change=lambda s: print(f"[状态] {s}"),
    )
    print("语音交互闭环演示已启动（Ctrl+C结束）")
    print("请说话，停顿后它会回复...")
    loop.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt as e:
        logger.warning("simple_demo 执行失败: %s", e)
        print("\n正在停止...")
        loop.stop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(name)s] %(message)s')
    simple_demo()

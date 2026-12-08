# -*- coding: utf-8 -*-
"""
统一音频语音引擎（Unified Audio Engine）

P167 专项：统一音频语音引擎，解决TTS/STT资源冲突问题。

设计原则：
1. 半双工状态机：同一时间只做一件事（听或说），避免资源冲突
2. 统一音频设备管理：单线程管理麦克风输入和扬声器输出
3. VAD语音活动检测：基于能量阈值判断用户是否在说话
4. 可插拔STT/TTS后端：支持faster-whisper、edge-tts、pyttsx3等
5. 回调接口：与全脑模型对接，STT结果传给模型，模型输出传给TTS

状态流转：
  IDLE（空闲）
    ↓ 检测到语音活动
  LISTENING（录音中）
    ↓ 语音结束（静音超时）
  PROCESSING（STT识别 + 模型推理）
    ↓ 模型返回文本
  SPEAKING（TTS播放中）
    ↓ 播放结束
  SELF_CHECK（自我检查）
    ↓ 检查完成
  IDLE（回到空闲）

[2026-09-03 创建] 解决P165训练中TTS线程与sounddevice资源冲突导致崩溃的问题。
"""
from __future__ import annotations

import logging
import os
import queue
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

# 从audio_types导入类型定义（遵循单文件不超过1000行的规则）
from src.common.L4_0_engines.audio.audio_types import (
    AudioState,
    AudioEngineConfig,
    AudioEvent,
)
# 从audio_utils导入辅助函数
from src.common.L4_0_engines.audio.audio_utils import (
    compute_text_similarity,
    split_text_for_tts,
    detect_stt_device,
    get_stt_compute_type,
)
# 从mixin导入功能模块
from src.common.L4_0_engines.audio.audio_streaming_mixin import AudioStreamingMixin
from src.common.L4_0_engines.audio.audio_self_check_mixin import AudioSelfCheckMixin
from src.common.L4_0_engines.audio.audio_interaction_mixin import AudioInteractionMixin

logger = logging.getLogger(__name__)


class UnifiedAudioEngine(AudioStreamingMixin, AudioSelfCheckMixin, AudioInteractionMixin):
    """
    统一音频语音引擎

    半双工设计：同一时间只做一件事（听或说），避免sounddevice资源冲突。
    单线程管理音频设备，所有音频操作通过状态机串行执行。

    使用方式：
        engine = UnifiedAudioEngine(config)
        engine.on_stt_result = lambda text: print(f"识别结果: {text}")
        engine.on_tts_request = lambda text: engine.speak(text)
        engine.start()  # 启动引擎，进入IDLE状态，自动监听用户说话

        # 或者手动控制
        engine.start_listening()  # 开始录音
        text = engine.wait_for_stt()  # 等待STT结果
        engine.speak("你好")  # 播放TTS
    """

    def __init__(self, config: Optional[AudioEngineConfig] = None):
        self.config = config or AudioEngineConfig()
        self._state = AudioState.IDLE
        self._state_lock = threading.Lock()

        # 音频设备
        self._sd = None  # sounddevice模块，延迟导入
        self._stream = None  # 当前音频流
        self._audio_queue = queue.Queue()  # 音频数据队列

        # 录音状态
        self._recording = False
        self._recorded_frames = []
        self._speech_start_time = None
        self._silence_start_time = None
        self._speech_detected = False

        # STT后端
        self._stt_model = None
        self._stt_available = False

        # TTS后端
        self._tts_engine = None
        self._tts_available = False
        self._tts_cache = {}

        # 事件回调
        self.on_state_changed: Optional[Callable[[AudioState, AudioState], None]] = None
        self.on_speech_start: Optional[Callable[[], None]] = None
        self.on_speech_end: Optional[Callable[[np.ndarray], None]] = None
        self.on_stt_result: Optional[Callable[[str], None]] = None
        self.on_tts_start: Optional[Callable[[str], None]] = None
        self.on_tts_end: Optional[Callable[[], None]] = None
        self.on_error: Optional[Callable[[str, Exception], None]] = None

        # 事件队列（用于外部轮询）
        self._event_queue = queue.Queue()

        # 运行状态
        self._running = False
        self._engine_thread = None
        self._stop_event = threading.Event()

        # 缓存目录
        if self.config.tts_cache_dir:
            os.makedirs(self.config.tts_cache_dir, exist_ok=True)
        if self.config.recordings_dir:
            os.makedirs(self.config.recordings_dir, exist_ok=True)

        logger.info("统一音频引擎初始化完成，配置: %s", self.config)

    # ── 状态管理 ──

    @property
    def state(self) -> AudioState:
        """当前状态"""
        with self._state_lock:
            return self._state

    def _set_state(self, new_state: AudioState):
        """设置状态（线程安全）"""
        with self._state_lock:
            old_state = self._state
            self._state = new_state

        if old_state != new_state:
            logger.info("音频引擎状态变化: %s → %s", old_state.value, new_state.value)
            self._emit_event(AudioEvent(
                event_type="state_changed",
                state=new_state,
                metadata={"old_state": old_state.value}
            ))
            if self.on_state_changed:
                try:
                    self.on_state_changed(old_state, new_state)
                except Exception as e:
                    logger.error("状态变化回调异常: %s", e)

    def _emit_event(self, event: AudioEvent):
        """发出事件"""
        self._event_queue.put(event)

    def get_event(self, timeout: float = 0.1) -> Optional[AudioEvent]:
        """获取事件（非阻塞）"""
        try:
            return self._event_queue.get(timeout=timeout)
        except queue.Empty as e:
            logger.warning("get_event 执行失败: %s", e)
            return None

    # ── 音频设备管理 ──

    def _ensure_sounddevice(self):
        """确保sounddevice已导入"""
        if self._sd is None:
            try:
                import sounddevice as sd
                self._sd = sd
                logger.info("sounddevice导入成功")
            except ImportError as _e:
                # [P608-native-gate] 主进程禁入名单含 sounddevice（P610 崩溃史：
                # portaudio 首帧流打开 0xc06d007f）——区分"未安装"与"被闸门拦截"。
                # [P865] 若 kill switch 开启——返回 worker 子进程适配器（真实音频
                # 经独立进程——崩溃隔离）——调用点零改动。
                _gate = "P608" in str(_e) or "禁入" in str(_e)
                if _gate and self._is_worker_enabled():
                    from common.L4_0_engines.audio.audio_worker_client import (
                        get_audio_worker_client,
                        WorkerSoundDeviceAdapter,
                    )
                    logger.info("[P865] audio worker 适配器已启用（主进程禁入——音频经 worker 子进程）")
                    return WorkerSoundDeviceAdapter(get_audio_worker_client())
                if _gate:
                    logger.warning(
                        "sounddevice 被 P608-native-gate 禁入（主进程保护性设计——"
                        "P610 崩溃史）——音频引擎降级，真实音频需 worker 子进程路径"
                    )
                else:
                    logger.error("sounddevice未安装，请运行: pip install sounddevice")
                raise
        return self._sd

    def _is_worker_enabled(self) -> bool:
        """[P865] audio worker kill switch（默认关——生产实测后评估开启）"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _cfg = load_yaml_config("unified_training") or {}
            return bool(_cfg.get("audio_worker", False))
        except Exception as e:  # noqa: BLE001
            logger.warning("_is_worker_enabled 执行失败: %s", e)
            return False

    def _check_device(self) -> bool:
        """检查音频设备是否可用"""
        try:
            sd = self._ensure_sounddevice()
            devices = sd.query_devices()
            input_device = sd.default.device[0]
            output_device = sd.default.device[1]
            logger.info("音频设备: 输入=%s, 输出=%s, 共%d个设备",
                       input_device, output_device, len(devices))
            return True
        except Exception as e:
            logger.error("音频设备检查失败: %s", e)
            return False

    def check_audio_devices(self) -> bool:
        """
        检查音频设备是否可用（公开方法）

        Returns:
            True表示音频设备可用，False表示不可用
        """
        return self._check_device()

    # ── VAD语音活动检测 ──

    def _compute_energy(self, audio_data: np.ndarray) -> float:
        """计算音频能量（RMS）"""
        if len(audio_data) == 0:
            return 0.0
        return float(np.sqrt(np.mean(audio_data ** 2)))

    def _is_speech(self, audio_data: np.ndarray) -> bool:
        """判断是否为语音活动"""
        energy = self._compute_energy(audio_data)
        return energy > self.config.vad_energy_threshold

    # ── 录音功能 ──

    def start_listening(self) -> bool:
        """
        开始录音（进入LISTENING状态）

        使用sounddevice.InputStream异步录音，VAD在回调中检测语音活动。
        当检测到静音超时时，自动停止录音并进入PROCESSING状态。
        """
        if self.state != AudioState.IDLE:
            logger.warning("当前状态不是IDLE，无法开始录音: %s", self.state.value)
            return False

        # [P607 依赖分层] L2 外围原生层默认不开 portaudio InputStream：
        # sounddevice/portaudio 原生流首次打开 → 0xc06d007f(KERNELBASE) 装配/首帧崩溃。
        # enable_native=false 时直接返回 False，音频感知走虚拟/合成数据，不开物理麦克。
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _lay = (load_yaml_config("component_registry") or {}).get("layering") or {}
            if bool(_lay.get("enabled", False)) and not bool(_lay.get("enable_native", False)):
                logger.info("[P607][L2] UnifiedAudioEngine 不开 portaudio 物理麦克 "
                            "(enable_native=false)，音频感知降级")
                return False
        except Exception as e:  # noqa: BLE001 — 配置不可读走现状
            logger.warning("start_listening 执行失败: %s", e)

        try:
            sd = self._ensure_sounddevice()

            self._recorded_frames = []
            self._speech_detected = False
            self._speech_start_time = None
            self._silence_start_time = None
            self._recording = True

            def audio_callback(indata, frames, time_info, status):
                """音频流回调"""
                if status:
                    logger.debug("音频流状态: %s", status)

                audio_data = indata.flatten()
                self._recorded_frames.append(audio_data.copy())

                # VAD检测
                if self._is_speech(audio_data):
                    if not self._speech_detected:
                        self._speech_detected = True
                        self._speech_start_time = time.time()
                        self._silence_start_time = None
                        logger.debug("检测到语音活动开始")
                        if self.on_speech_start:
                            try:
                                self.on_speech_start()
                            except Exception as e:
                                logger.error("语音开始回调异常: %s", e)
                    else:
                        self._silence_start_time = None  # 重置静音计时
                else:
                    if self._speech_detected:
                        if self._silence_start_time is None:
                            self._silence_start_time = time.time()
                        else:
                            silence_duration = time.time() - self._silence_start_time
                            if silence_duration >= self.config.vad_silence_duration:
                                # 语音结束，停止录音
                                logger.debug("检测到语音结束，静音时长: %.2fs", silence_duration)
                                self._recording = False

            # 打开输入流
            self._stream = sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=self.config.channels,
                dtype=self.config.dtype,
                blocksize=self.config.block_size,
                callback=audio_callback
            )
            self._stream.start()
            self._set_state(AudioState.LISTENING)
            logger.info("开始录音，等待语音活动...")
            return True

        except Exception as e:
            logger.error("开始录音失败: %s", e)
            self._set_state(AudioState.ERROR)
            self._emit_event(AudioEvent(event_type="error", text=str(e)))
            if self.on_error:
                self.on_error("start_listening", e)
            return False

    def stop_listening(self) -> Optional[np.ndarray]:
        """
        停止录音，返回录音数据

        如果检测到有效语音（时长超过最小值），返回合并后的音频数据。
        否则返回None。
        """
        if self.state != AudioState.LISTENING:
            logger.warning("当前状态不是LISTENING: %s", self.state.value)
            return None

        try:
            if self._stream:
                self._stream.stop()
                self._stream.close()
                self._stream = None

            self._recording = False

            if not self._recorded_frames:
                logger.warning("没有录音数据")
                self._set_state(AudioState.IDLE)
                return None

            # 合并录音数据
            audio_data = np.concatenate(self._recorded_frames)
            duration = len(audio_data) / self.config.sample_rate

            logger.info("录音结束，时长: %.2fs, 采样点数: %d", duration, len(audio_data))

            # 检查语音时长
            if duration < self.config.vad_min_speech_duration:
                logger.info("语音时长过短(%.2fs < %.2fs)，忽略",
                           duration, self.config.vad_min_speech_duration)
                self._set_state(AudioState.IDLE)
                return None

            # 保存录音（调试用）
            if self.config.save_recordings and self.config.recordings_dir:
                try:
                    import soundfile as sf
                    filename = f"recording_{int(time.time())}.wav"
                    filepath = os.path.join(self.config.recordings_dir, filename)
                    sf.write(filepath, audio_data, self.config.sample_rate)
                    logger.debug("录音已保存: %s", filepath)
                except Exception as e:
                    logger.warning("保存录音失败: %s", e)

            self._emit_event(AudioEvent(
                event_type="speech_end",
                audio_data=audio_data,
                metadata={"duration": duration}
            ))
            if self.on_speech_end:
                try:
                    self.on_speech_end(audio_data)
                except Exception as e:
                    logger.error("语音结束回调异常: %s", e)

            return audio_data

        except Exception as e:
            logger.error("停止录音失败: %s", e)
            self._set_state(AudioState.ERROR)
            return None

    def wait_for_speech(self, timeout: float = 30.0) -> Optional[np.ndarray]:
        """
        等待语音结束（阻塞调用）

        开始录音后，等待VAD检测到语音结束，返回录音数据。
        """
        if not self.start_listening():
            return None

        start_time = time.time()
        while self._recording and self.state == AudioState.LISTENING:
            if time.time() - start_time > timeout:
                logger.info("等待语音超时(%.0fs)，强制结束", timeout)
                break
            time.sleep(0.05)

        return self.stop_listening()

    def record_fixed_duration(self, duration: float = 1.0) -> Optional[np.ndarray]:
        """
        录制固定时长的音频（阻塞调用，用于训练阶段）

        不使用VAD检测，直接录制指定时长的音频，然后返回。
        适用于训练阶段需要固定长度音频特征的场景。

        Args:
            duration: 录音时长（秒）

        Returns:
            录音数据（numpy数组），失败返回None
        """
        if self.state != AudioState.IDLE:
            logger.warning("当前状态为%s，无法开始录音", self.state.value)
            return None

        try:
            sd = self._ensure_sounddevice()
            self._set_state(AudioState.LISTENING)

            # 直接录制固定时长
            num_samples = int(duration * self.config.sample_rate)
            audio_data = sd.rec(
                num_samples,
                samplerate=self.config.sample_rate,
                channels=self.config.channels,
                dtype=self.config.dtype
            )
            sd.wait()

            # 展平（如果是多声道）
            if len(audio_data.shape) > 1:
                audio_data = audio_data.flatten()

            self._set_state(AudioState.IDLE)
            logger.debug("固定时长录音完成: %.2fs, %d采样点", duration, len(audio_data))
            return audio_data

        except Exception as e:
            logger.error("固定时长录音失败: %s", e)
            self._set_state(AudioState.ERROR)
            return None

    # ── STT语音识别 ──

    def _detect_stt_device(self) -> str:
        """
        自动检测STT可用的最佳设备

        Returns:
            设备类型: "cuda" / "cpu"
        """
        # 1. 检查NVIDIA CUDA
        try:
            import torch
            if torch.cuda.is_available():
                device_name = torch.cuda.get_device_name(0)
                logger.info("STT检测到NVIDIA GPU: %s，使用CUDA加速", device_name)
                return "cuda"
        except Exception as e:
            logger.debug("_detect_stt_device 执行失败: %s", e)

        # 2. 检查Intel Arc GPU（通过IPEX）
        try:
            import torch
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                logger.info("STT检测到Intel Arc GPU (XPU)，但faster-whisper不直接支持XPU，回退到CPU")
                # 注意：faster-whisper基于CTranslate2，目前不支持Intel XPU
                # 未来可以通过OpenVINO或其他方式支持
                return "cpu"
        except Exception as e:
            logger.debug("_detect_stt_device 执行失败: %s", e)

        # 3. 回退到CPU
        logger.info("STT未检测到可用GPU，使用CPU")
        return "cpu"

    def _get_stt_compute_type(self, device: str) -> str:
        """
        根据设备选择最佳计算类型

        Args:
            device: 设备类型

        Returns:
            计算类型
        """
        if self.config.stt_compute_type != "auto":
            return self.config.stt_compute_type

        if device == "cuda":
            return "float16"  # GPU上使用float16更快
        else:
            return "int8"  # CPU上使用int8更快

    def _init_stt(self):
        """初始化STT后端"""
        if self._stt_available:
            return

        backend = self.config.stt_backend.lower()

        if backend == "none":
            logger.info("STT后端为none，不启用语音识别")
            self._stt_available = False
            return

        if backend == "faster_whisper":
            try:
                from faster_whisper import WhisperModel

                # 确定设备
                if self.config.stt_device == "auto":
                    device = self._detect_stt_device()
                else:
                    device = self.config.stt_device

                # 确定计算类型
                compute_type = self._get_stt_compute_type(device)

                logger.info(
                    "初始化faster-whisper STT: 模型=%s, 设备=%s, 计算类型=%s, CPU线程=%d",
                    self.config.stt_model_size, device, compute_type,
                    self.config.stt_cpu_threads
                )

                self._stt_model = WhisperModel(
                    self.config.stt_model_size,
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=self.config.stt_cpu_threads,
                )
                self._stt_available = True
                logger.info("faster-whisper STT初始化成功")
            except ImportError as e:
                logger.debug("_init_stt 执行失败: %s", e)
                logger.warning("faster-whisper未安装，STT不可用")
                self._stt_available = False
            except Exception as e:
                logger.warning("faster-whisper初始化失败: %s", e)
                self._stt_available = False

        elif backend == "whisper":
            try:
                import whisper
                self._stt_model = whisper.load_model(self.config.stt_model_size)
                self._stt_available = True
                logger.info("whisper STT初始化成功，模型: %s", self.config.stt_model_size)
            except ImportError as e:
                logger.debug("_init_stt 执行失败: %s", e)
                logger.warning("whisper未安装，STT不可用")
                self._stt_available = False
            except Exception as e:
                logger.warning("whisper初始化失败: %s", e)
                self._stt_available = False
        else:
            logger.warning("未知STT后端: %s", backend)
            self._stt_available = False

    def transcribe(self, audio_data: np.ndarray) -> str:
        """
        语音转文字

        Args:
            audio_data: 音频数据（numpy数组）

        Returns:
            识别出的文本
        """
        self._init_stt()

        if not self._stt_available:
            logger.warning("STT不可用，返回空文本")
            return ""

        try:
            backend = self.config.stt_backend.lower()

            if backend == "faster_whisper":
                # [P426] ASR 主路增强：beam_size/VAD/上下文条件全配置化
                transcribe_kwargs = {
                    "language": self.config.stt_language,
                    "beam_size": self.config.stt_beam_size,
                    "vad_filter": self.config.stt_vad_filter,
                    "condition_on_previous_text": self.config.stt_condition_on_previous_text,
                }
                segments, info = self._stt_model.transcribe(audio_data, **transcribe_kwargs)
                text = "".join([segment.text for segment in segments]).strip()
                logger.info("STT识别结果: '%s' (置信度: %.2f)", text, info.language_probability)
                return text

            elif backend == "whisper":
                # whisper需要wav文件或torch tensor
                import tempfile
                import soundfile as sf
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    sf.write(f.name, audio_data, self.config.sample_rate)
                    result = self._stt_model.transcribe(f.name, language=self.config.stt_language)
                    os.unlink(f.name)
                text = result["text"].strip()
                logger.info("STT识别结果: '%s'", text)
                return text

            else:
                return ""

        except Exception as e:
            logger.error("STT识别失败: %s", e)
            return ""

    def normalize_stt_text(self, text: str) -> Optional[Dict[str, Any]]:
        """[P439 O3/O4] STT 文本字音规范化（旁路，不改变主文本）

        调 pinyin.py：多音字按场景定音 + 带调标注；
        返回结构化结果供上层消费（日志/校验/学习），由 stt_pinyin_normalize 开关控制。
        """
        if not text:
            return None
        try:
            from common.L4_0_engines.language.pinyin import (
                annotate_tone, resolve_polyphone)
            scene = getattr(self.config, "stt_scene", "chat")
            tones = annotate_tone(text, scene=scene)
            poly = []
            for char in text:
                readings = resolve_polyphone(char, scene=scene)
                if readings:
                    poly.append({"char": char, "readings": readings})
            norm = " ".join(t["tone"] for t in tones if t["tone"])
            return {
                "text": text,
                "scene": scene,
                "tones": tones,
                "polyphone": poly,
                "norm": norm,
            }
        except Exception as e:
            logger.warning("STT 字音规范化失败: %s", e)
            return None

    def listen_and_transcribe(self, timeout: float = 30.0) -> str:
        """
        一键录音并识别（阻塞调用）

        流程：开始录音 → 等待语音结束 → STT识别 → 返回文本
        """
        self._set_state(AudioState.LISTENING)
        audio_data = self.wait_for_speech(timeout=timeout)

        if audio_data is None:
            self._set_state(AudioState.IDLE)
            return ""

        self._set_state(AudioState.PROCESSING)
        text = self.transcribe(audio_data)

        self._emit_event(AudioEvent(event_type="stt_result", text=text))
        if self.on_stt_result:
            try:
                self.on_stt_result(text)
            except Exception as e:
                logger.error("STT结果回调异常: %s", e)

        self._set_state(AudioState.IDLE)
        return text

    # ── TTS语音合成 ──

    def _init_tts(self):
        """初始化TTS后端"""
        if self._tts_available:
            return

        backend = self.config.tts_backend.lower()

        if backend == "none":
            logger.info("TTS后端为none，不启用语音合成")
            self._tts_available = False
            return

        if backend == "edge_tts":
            try:
                import edge_tts
                self._tts_available = True
                logger.info("edge-tts TTS初始化成功，语音: %s", self.config.tts_voice)
            except ImportError as e:
                logger.debug("_init_tts 执行失败: %s", e)
                logger.warning("edge-tts未安装，TTS不可用")
                self._tts_available = False

        elif backend == "pyttsx3":
            try:
                import pyttsx3
                self._tts_engine = pyttsx3.init()
                self._tts_engine.setProperty('rate', 150)
                self._tts_engine.setProperty('volume', 1.0)
                # 尝试设置中文语音
                voices = self._tts_engine.getProperty('voices')
                for v in voices:
                    if 'chinese' in v.id.lower() or 'zh' in v.id.lower():
                        self._tts_engine.setProperty('voice', v.id)
                        logger.info("pyttsx3使用中文语音: %s", v.name)
                        break
                self._tts_available = True
                logger.info("pyttsx3 TTS初始化成功")
            except ImportError as e:
                logger.debug("_init_tts 执行失败: %s", e)
                logger.warning("pyttsx3未安装，TTS不可用")
                self._tts_available = False
            except Exception as e:
                logger.warning("pyttsx3初始化失败: %s", e)
                self._tts_available = False
        else:
            logger.warning("未知TTS后端: %s", backend)
            self._tts_available = False

    def _get_tts_cache_path(self, text: str) -> Optional[str]:
        """获取TTS缓存文件路径"""
        if not self.config.tts_cache_dir:
            return None
        import hashlib
        text_hash = hashlib.md5(f"{text}_{self.config.tts_voice}".encode()).hexdigest()
        return os.path.join(self.config.tts_cache_dir, f"{text_hash}.mp3")

    def synthesize_to_file(self, text: str, output_path: Optional[str] = None) -> Optional[str]:
        """
        合成语音到文件

        Args:
            text: 要合成的文本
            output_path: 输出文件路径，为空则使用临时文件

        Returns:
            生成的音频文件路径，失败返回None
        """
        self._init_tts()

        if not self._tts_available:
            logger.warning("TTS不可用")
            return None

        if not text or not text.strip():
            logger.warning("TTS文本为空")
            return None

        try:
            backend = self.config.tts_backend.lower()

            if backend == "edge_tts":
                import asyncio
                import edge_tts
                import tempfile

                if output_path is None:
                    # 检查缓存
                    cache_path = self._get_tts_cache_path(text)
                    if cache_path and os.path.exists(cache_path):
                        logger.debug("TTS缓存命中: %s", text[:30])
                        return cache_path
                    output_path = cache_path or tempfile.mktemp(suffix=".mp3")

                async def synthesize():
                    communicate = edge_tts.Communicate(
                        text,
                        self.config.tts_voice,
                        rate=self.config.tts_rate,
                        volume=self.config.tts_volume
                    )
                    await communicate.save(output_path)

                asyncio.run(synthesize())

                if os.path.exists(output_path):
                    logger.info("TTS合成成功: %s → %s", text[:30], output_path)
                    return output_path
                else:
                    logger.error("TTS合成失败，文件未生成")
                    return None

            elif backend == "pyttsx3":
                import tempfile
                if output_path is None:
                    output_path = tempfile.mktemp(suffix=".wav")
                self._tts_engine.save_to_file(text, output_path)
                self._tts_engine.runAndWait()
                if os.path.exists(output_path):
                    logger.info("TTS合成成功: %s → %s", text[:30], output_path)
                    return output_path
                else:
                    return None
            else:
                return None

        except Exception as e:
            logger.error("TTS合成失败: %s", e)
            return None

    def speak(self, text: str, wait: bool = True, enable_self_check: bool = None,
              use_streaming: bool = None) -> Dict[str, Any]:
        """
        播放语音（进入SPEAKING状态）

        统一通过sounddevice播放音频文件，避免多线程资源冲突。
        如果启用自我检查，播放的同时会录音听自己的声音，
        播放结束后用STT识别自己说的话，与原始文本对比，判断有没有说错。

        如果配置中启用了流式播放且文本较长，自动使用流式播放（边合成边播放）。

        Args:
            text: 要播放的文本
            wait: 是否等待播放完成
            enable_self_check: 是否启用自我检查，为None则使用配置中的默认值
            use_streaming: 是否使用流式播放，为None则自动选择（长文本自动使用流式）

        Returns:
            播放结果字典：
            - success: 是否成功播放
            - text: 播放的文本
            - self_check: 自我检查结果（如果启用）
        """
        # 自动选择流式播放：如果配置启用且文本较长
        if use_streaming is None:
            is_long_text = len(text) > self.config.tts_streaming_chunk_size
            if self.config.tts_streaming_enabled and is_long_text:
                use_streaming = True
                logger.info("文本较长(%d字符)，自动使用流式TTS播放", len(text))

        # 使用流式播放
        if use_streaming:
            return self.speak_streaming(text, enable_self_check=enable_self_check)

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
            "self_check": None,
        }

        try:
            # 合成语音到文件
            audio_file = self.synthesize_to_file(text)
            if audio_file is None:
                logger.warning("TTS合成失败，无法播放")
                result["error"] = "tts_synthesis_failed"
                return result

            # 读取音频文件
            import soundfile as sf
            audio_data, sample_rate = sf.read(audio_file)
            if len(audio_data.shape) > 1:
                audio_data = audio_data[:, 0]  # 取左声道

            logger.info("开始播放TTS: '%s' (时长: %.2fs, 自我检查: %s)",
                       text[:30], len(audio_data) / sample_rate, enable_self_check)

            self._set_state(AudioState.SPEAKING)
            self._emit_event(AudioEvent(event_type="tts_start", text=text))
            if self.on_tts_start:
                try:
                    self.on_tts_start(text)
                except Exception as e:
                    logger.error("TTS开始回调异常: %s", e)

            # 如果启用自我检查，播放的同时打开麦克风录音听自己的声音
            self_listening_started = False
            if enable_self_check:
                # 延迟一小段时间再开始录音，避免播放开始时的爆音
                time.sleep(self.config.self_check_listen_delay)
                self_listening_started = self._start_self_listening()
                if self_listening_started:
                    logger.debug("自我监听已启动，正在听自己的声音")

            # 统一通过sounddevice播放（单线程，避免资源冲突）
            sd = self._ensure_sounddevice()
            sd.play(audio_data, sample_rate)

            if wait:
                sd.wait()
                logger.info("TTS播放完成")

                # 停止自我监听，获取录音数据
                recorded_audio = None
                if self_listening_started:
                    recorded_audio = self._stop_self_listening()
                    if recorded_audio is not None:
                        logger.debug("自我监听录音时长: %.2fs",
                                   len(recorded_audio) / self.config.sample_rate)

                self._emit_event(AudioEvent(event_type="tts_end"))
                if self.on_tts_end:
                    try:
                        self.on_tts_end()
                    except Exception as e:
                        logger.error("TTS结束回调异常: %s", e)

                # 进行自我检查
                if enable_self_check and recorded_audio is not None and len(recorded_audio) > 0:
                    self_check_result = self.self_check(text, recorded_audio)
                    result["self_check"] = self_check_result
                else:
                    self._set_state(AudioState.IDLE)

                result["success"] = True
                return result
            else:
                # 异步播放，启动监控线程
                def monitor_playback():
                    try:
                        sd.wait()
                        logger.info("TTS播放完成（异步）")

                        # 停止自我监听
                        recorded_audio = None
                        if self_listening_started:
                            recorded_audio = self._stop_self_listening()

                        if self.state == AudioState.SPEAKING:
                            self._emit_event(AudioEvent(event_type="tts_end"))
                            if self.on_tts_end:
                                try:
                                    self.on_tts_end()
                                except Exception as e:
                                    logger.error("TTS结束回调异常: %s", e)

                            # 进行自我检查
                            has_audio = recorded_audio is not None and len(recorded_audio) > 0
                            if enable_self_check and has_audio:
                                self.self_check(text, recorded_audio)
                            else:
                                self._set_state(AudioState.IDLE)
                    except Exception as e:
                        logger.error("TTS播放监控异常: %s", e)

                threading.Thread(target=monitor_playback, daemon=True).start()
                result["success"] = True
                return result

        except Exception as e:
            logger.error("TTS播放失败: %s", e)
            self._set_state(AudioState.ERROR)
            self._emit_event(AudioEvent(event_type="error", text=str(e)))
            if self.on_error:
                self.on_error("speak", e)
            result["error"] = str(e)
            return result

    def stop_speaking(self):
        """停止播放"""
        if self.state == AudioState.SPEAKING:
            try:
                sd = self._ensure_sounddevice()
                sd.stop()
                logger.info("TTS播放已停止")
                self._set_state(AudioState.IDLE)
            except Exception as e:
                logger.error("停止TTS播放失败: %s", e)

    # ── 流式播放与自我检查功能（已移至Mixin） ──
    # 流式播放: AudioStreamingMixin (audio_streaming_mixin.py)
    # 自我检查: AudioSelfCheckMixin (audio_self_check_mixin.py)

    # ── 自动交互循环 ──

    # ── 资源清理 ──

    def cleanup(self):
        """清理资源"""
        self.stop_auto_interaction()
        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
                self._stream = None
            except Exception as e:
                logger.error("关闭音频流失败: %s", e)

        try:
            sd = self._ensure_sounddevice()
            sd.stop()
        except Exception as e:
            logger.debug("cleanup 执行失败: %s", e)

        self._set_state(AudioState.IDLE)
        logger.info("统一音频引擎资源已清理")

    def __del__(self):
        try:
            self.cleanup()
        except Exception as e:
            logger.warning("__del__ 执行失败: %s", e)


__all__ = [
    'UnifiedAudioEngine',
    'AudioState',
    'AudioEngineConfig',
    'AudioEvent',
]


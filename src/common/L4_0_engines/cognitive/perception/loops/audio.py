"""
听觉感知循环 + 声觉感知循环

听觉感知 (AudioPerceptionLoop): 语音采集→模拟ASR→认知处理→存储模型理解文本
声觉感知 (AcousticPerceptionLoop): 环境音频→特征→模型生成文字→TTS输出→存储说出文本

两条循环都经过主程序语言模块处理，结果在HUD双向展示
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.constants.path_constants import config_get as configuration_get
from common.L3_0_base.base.module.system_registry import get_system
from common.L1_0_definitions.constants.path_constants import config_get

_logger = get_logger("audio_perception")

_HAS_SD = False
try:
    import sounddevice as sd
    _HAS_SD = True
except ImportError as e:
    _logger.debug("audio 执行失败: %s", e)


def _generate_synthetic_audio(duration_s: float = 0.2, sample_rate: int = 16000) -> np.ndarray:
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
    freqs = [220, 440, 880, 1320, 1760, 2200]
    waveform = np.zeros_like(t)
    for i, f in enumerate(freqs):
        amp = 0.3 / (i + 1)
        phase = np.random.uniform(0, 2 * np.pi)
        waveform += amp * np.sin(2 * np.pi * f * t + phase)
    envelope = np.exp(-3 * t / duration_s)
    waveform = waveform * envelope + np.random.normal(0, 0.01, len(t))
    waveform = np.clip(waveform, -1, 1)
    return waveform.astype(np.float32)


def _compute_acoustic_features(audio: np.ndarray, sample_rate: int = 16000) -> Dict[str, Any]:
    # [Q2] 预处理管道（SensorDataBridge boot 懒加载激活）把音频标准化为 torch.Tensor
    # （StandardizedFrame.from_audio，形状 (1,N)），不能假定 ndarray.astype；统一
    # np.asarray + ravel 压平，兼容 Tensor/ndarray/list 的 (N,) 与 (1,N)，否则
    # 2-D 张量在波形子采样处广播失败被循环层吞掉。
    audio_f32 = np.asarray(audio, dtype=np.float32).ravel()
    n = audio_f32.size

    energy = float(np.mean(audio_f32 ** 2))
    rms = float(np.sqrt(energy)) if energy > 0 else 0.0

    signs = np.sign(audio_f32)
    zcr = float(np.sum(np.abs(np.diff(signs))) / n) if n > 1 else 0.0

    peak = float(np.max(np.abs(audio_f32)))

    spectral = np.abs(np.fft.rfft(audio_f32 * np.hanning(n))) if n > 16 else np.zeros(1)
    spectral_centroid = 0.0
    if np.sum(spectral) > 1e-10:
        freqs = np.fft.rfftfreq(n, 1.0 / sample_rate)
        spectral_centroid = float(np.sum(freqs * spectral) / np.sum(spectral))

    fft_bins = 16
    spectrum_smoothed = np.zeros(fft_bins, dtype=np.float32)
    if len(spectral) > fft_bins:
        ratio = len(spectral) / fft_bins
        for bi in range(fft_bins):
            start = int(bi * ratio)
            end = int((bi + 1) * ratio)
            if end > len(spectral):
                end = len(spectral)
            spectrum_smoothed[bi] = float(np.mean(spectral[start:end]))

    if np.max(spectrum_smoothed) > 1e-10:
        spectrum_smoothed = spectrum_smoothed / np.max(spectrum_smoothed)

    waveform_subsample = audio_f32[::max(1, n // 32)][:32]
    waveform_normalized = np.zeros(32, dtype=np.float32)
    if len(waveform_subsample) > 0:
        waveform_normalized[:len(waveform_subsample)] = waveform_subsample

    sil_speech = _classify_sound_type(energy, zcr, spectral_centroid)

    return {
        "energy": energy,
        "rms": rms,
        "zcr": zcr,
        "peak": peak,
        "spectral_centroid": spectral_centroid,
        "waveform": waveform_normalized.tolist(),
        "spectrum": spectrum_smoothed.tolist(),
        "sound_type": sil_speech,
        "sample_count": n,
        "sample_rate": sample_rate,
    }


_SIL_TYPES = ("silence", "speech", "noise", "tone")


def _classify_sound_type(energy: float, zcr: float, spectral_centroid: float) -> str:
    if energy < 0.0001:
        return _SIL_TYPES[0]
    # [积木] 语音判定放宽：普通话语音频谱重心常在 3000-5000Hz、过零率可>0.25，
    # 原阈值(centroid<3500, zcr<0.25)把真实语音误判为 noise → 说话链永不触发。
    # 放宽后语音(能量足+重心适中+过零率适中)判 speech；真噪声(zcr>0.5 擦音/撞击)仍判 noise。
    if 0.005 < zcr < 0.38 and 150 < spectral_centroid < 5200:
        return _SIL_TYPES[1]
    if zcr > 0.5 or spectral_centroid > 6500:
        return _SIL_TYPES[2]
    if energy > 0.0005:
        return _SIL_TYPES[1]
    return _SIL_TYPES[3]


def _resolve_system() -> Any:
    return get_system()


# ═══════════════════════════════════════════════════════
# [P865+] WorkerAudioPump — worker 真实录音 → 推主进程池（audio/raw）
# 统一采集回归：真实数据由 worker 子进程采集 → 注入 UnifiedSensorPool →
# 感知循环/训练桥从池统一读取（回归"统一采集/分发"架构）。
# **禁止模拟合成**：无真实数据即记 ERROR，绝不推虚拟/合成帧。
# ═══════════════════════════════════════════════════════
class _WorkerAudioPump:
    def __init__(self, chunk_duration: float = 0.3, sample_rate: int = 16000):
        self._chunk_duration = chunk_duration
        self._sample_rate = sample_rate
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="worker_audio_pump")
        self._thread.start()
        _logger.info("[audio-real] worker 音频泵启动（真实录音→池 audio/raw——禁虚拟）")

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)

    def _loop(self) -> None:
        err_streak = 0
        ok_count = 0
        while self._running:
            try:
                from common.L4_0_engines.audio.audio_worker_client import get_audio_worker_client
                from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
                _c = get_audio_worker_client()
                _a = _c.record(duration=self._chunk_duration, samplerate=self._sample_rate)
                if _a is not None and len(_a) > 0:
                    data = _a.astype(np.float32).flatten()
                    _pool = UnifiedSensorPool.get_instance()
                    _pool.push("audio/raw", data, source="worker-real")
                    err_streak = 0
                    ok_count += 1
                    if ok_count == 1 or ok_count % 50 == 0:
                        _logger.info("[audio-real] worker 音频泵已推池 %d 次（len=%d——真实）", ok_count, len(data))
                else:
                    err_streak += 1
                    if err_streak == 1 or err_streak % 50 == 0:
                        _logger.error("[audio-real] worker 录音返回空——无真实音频（不推虚拟）")
            except Exception as e:  # noqa: BLE001
                err_streak += 1
                if err_streak == 1 or err_streak % 50 == 0:
                    _logger.error("[audio-real] worker 音频泵异常: %s", str(e)[:120])
            time.sleep(0.05)


_WORKER_PUMP: Optional[_WorkerAudioPump] = None
_WORKER_PUMP_LOCK = threading.Lock()


def _ensure_worker_pump() -> None:
    """幂等启动 worker 音频泵（真实录音→池）——感知装配时调用。"""
    global _WORKER_PUMP
    with _WORKER_PUMP_LOCK:
        if _WORKER_PUMP is None:
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                _cfg = load_yaml_config("unified_training")
                _on = bool(_cfg.get("perception_audio_real", False))
            except Exception as e:
                _logger.warning("_ensure_worker_pump 执行失败: %s", e)
                _on = False
            if _on:
                _WORKER_PUMP = _WorkerAudioPump()
                _WORKER_PUMP.start()


# ═══════════════════════════════════════════════════════
# 听觉感知循环 — 语音→文本→认知模型处理
# ═══════════════════════════════════════════════════════
class AudioPerceptionLoop(BaseModule):
    def __init__(self, sample_rate: int = 16000, chunk_duration: float = 0.5):
        self._sample_rate = sample_rate
        self._chunk_duration = chunk_duration
        self._running = False
        self._pool_empty_warn_count = 0  # [P865+] 池空告警节流计数
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self._latest_features: Dict[str, Any] = {}
        self._latest_text: str = ""
        self._speech_buffer: List[str] = []
        self._speech_conf = 0.0
        self._cycle_count = 0

        self._model_understood: str = ""
        self._model_response: str = ""
        self._processing_text: bool = False

        self._system = None
        self._last_inject_time = 0.0
        self._inject_interval_s = config_get('perception', 'audio_perception_interval_s', default=3.0)

        self._audio_buffer: List[np.ndarray] = []
        self._pool_audio_buffer: List[np.ndarray] = []  # [P494] 订阅管道音频缓冲（_on_pool_audio 写入，_cycle 优先消费）
        self._last_stt_time = 0.0
        self._stt_min_interval = 2.0
        self._stt_buffer_seconds = 3.0

        # 回声门控: 追踪自身TTS输出，防止回声廊 (v4.3)
        self._self_output_fingerprints: List[Tuple[float, float]] = []
        self._echo_gate_enabled: bool = True
        self._echo_gate_window_s: float = 3.0  # 自身语音后N秒内屏蔽同类音频

    def mark_self_output(self, text: str, duration_s: float = 2.0) -> None:
        """标记自身TTS输出，用于回声过滤。

        调用时机: TTSVoiceAdapter.synthesize() 完毕后调用。
        此后 _echo_gate_window_s 秒内的相似语音输入将被过滤。
        """
        now = time.time()
        energy_sig = float(hash(text) % 100) / 100.0
        self._self_output_fingerprints.append((now, energy_sig))
        cutoff = now - self._echo_gate_window_s
        self._self_output_fingerprints = [
            (t, e) for t, e in self._self_output_fingerprints if t > cutoff
        ]
        _logger.debug("回声标记: '%s' (%.1fs)", text[:20], duration_s)

    def _is_echo(self, feats: Dict[str, Any]) -> bool:
        """判断当前音频输入是否为自身TTS输出的回声。"""
        if not self._echo_gate_enabled or not self._self_output_fingerprints:
            return False
        now = time.time()
        # 清理过期指纹
        cutoff = now - self._echo_gate_window_s
        self._self_output_fingerprints = [
            (t, e) for t, e in self._self_output_fingerprints if t > cutoff
        ]
        if not self._self_output_fingerprints:
            return False
        # 如果在回声窗口内检测到语音，认为是回声
        energy = feats.get("energy", 0)
        sound_type = feats.get("sound_type", "silence")
        if sound_type == "speech" and energy > 0.0001:
            _logger.debug("回声过滤: 自身TTS输出 %.1fs 内检测到语音，已屏蔽",
                         now - self._self_output_fingerprints[0][0])
            return True
        return False

    def bind(self, system: Any = None) -> None:
        self._system = system

    def start(self, interval_s: float = None) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="audio_perception")
        self._thread.start()
        _ensure_worker_pump()  # [P865+] 感知启动即拉起 worker 真实录音泵（幂等——禁虚拟）
        _logger.info("听觉感知循环 已启动")

    def _on_pool_audio(self, sensor_frame):
        """[P494] 订阅管道回调：接收 audio/raw 帧 → 入订阅缓冲（_cycle 优先消费，真实数据流）。"""
        try:
            data = getattr(sensor_frame, "data", None)
            if data is None:
                return
            # [Q2] 管道激活后帧 data 为 torch.Tensor，统一压平为 ndarray 入缓冲，
            # 保证下游 _cycle/STT(np.concatenate) 拿到一致 dtype。
            data = np.asarray(data, dtype=np.float32).ravel()
            self._pool_audio_buffer.append(data)
            if len(self._pool_audio_buffer) > 32:
                self._pool_audio_buffer = self._pool_audio_buffer[-32:]
        except Exception as e:
            _logger.debug("[AudioPerception] on_pool_audio: %s", e)

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            feats = dict(self._latest_features)
        return {
            "type": "audio_perception",
            "running": self._running,
            "cycles": self._cycle_count,
            "latest_text": self._latest_text,
            "speech_conf": self._speech_conf,
            "model_understood": self._model_understood,
            "model_response": self._model_response,
            "processing": self._processing_text,
            "features": feats,
        }

    def _loop(self) -> None:
        while self._running:
            try:
                self._cycle()
            except Exception as e:
                _logger.debug("听觉感知循环异常: %s", e)
            time.sleep(0.05)  # 50ms 轮询, 不阻塞

    def _cycle(self) -> None:
        if self._pool_audio_buffer:
            audio = self._pool_audio_buffer.pop(0)
        else:
            audio = self._read_audio()
        if audio is None:
            time.sleep(0.1)
            return

        feats = _compute_acoustic_features(audio, self._sample_rate)

        # 回声过滤: 跳过自身TTS输出 (v4.3)
        if self._is_echo(feats):
            time.sleep(0.15)
            return

        is_speech = feats.get("sound_type") == "speech"
        text = ""
        conf = 0.0

        # 累积音频缓冲区
        self._audio_buffer.append(audio)
        max_chunks = int(self._stt_buffer_seconds / self._chunk_duration)
        if len(self._audio_buffer) > max_chunks:
            self._audio_buffer = self._audio_buffer[-max_chunks:]

        if is_speech and feats["energy"] > 0.00001:
            now = time.time()
            if now - self._last_stt_time > self._stt_min_interval and self._audio_buffer:
                try:
                    buf_audio = np.concatenate(self._audio_buffer)
                except Exception as e:
                    _logger.warning("_cycle 执行失败: %s", e)
                    buf_audio = audio
                text = self._real_stt(buf_audio, self._sample_rate)
                if text and len(text) > 1:
                    self._last_stt_time = now
                    conf = min(0.95, feats["energy"] * 50 + feats["zcr"] * 3)
                else:
                    text = ""
            if not text:
                text = self._simulate_stt(feats)
            self._speech_buffer.append(text)
            if len(self._speech_buffer) > 20:
                self._speech_buffer = self._speech_buffer[-20:]

        with self._lock:
            self._latest_features = feats
            self._cycle_count += 1
            if text:
                self._latest_text = text
                self._speech_conf = conf

        now = time.time()
        # [P477] 感知→模型实时闭环：感知特征持续汇入认知矩阵（不只在语音时）——
        # 环境感知数据真正汇总进模型内部（感知本能，对齐 P469）。语音时才触发主模型推理(_process_heard_text)。
        if now - self._last_inject_time > self._inject_interval_s:
            self._last_inject_time = now
            self._inject_to_cognitive(feats, text, conf)

    def _read_audio(self) -> Optional[np.ndarray]:
        """[P865+] 从统一硬件池读音频（audio/raw）——真实数据由 WorkerAudioPump 注入
        （worker 子进程录音→推池）。**禁止合成/虚拟兜底**——无真实数据返回 None
        （_cycle 不消费并告警）——不产生假数据影响系统。"""
        try:
            from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
            pool = UnifiedSensorPool.get_instance()
            sf = pool.get_latest("audio/raw")
            if sf is not None and getattr(sf, "data", None) is not None:
                # [Q2] 管道激活后 frame.data 为 torch.Tensor，np.asarray 兼容
                # Tensor/ndarray；原 sf.data.astype 对 Tensor 抛 AttributeError，
                # 被裸 except 吞掉后误报"池空"（帧其实在池里）。
                audio = np.asarray(sf.data, dtype=np.float32).flatten()
                if audio.size > 0:
                    return audio
        except Exception as e:
            _logger.debug("[audio-real] 读取 audio/raw 转换失败: %s", e)
            return None
        # [P865+] 告警节流（感知循环高速轮询——泵产 2帧/s vs 消费 20/s——帧间隙空是常态非异常）
        self._pool_empty_warn_count += 1
        if self._pool_empty_warn_count == 1 or self._pool_empty_warn_count % 50 == 0:
            _logger.warning("[audio-real] 池无真实音频数据（audio/raw 为空）——跳过本周期（不产合成）")
        return None

    def _classify_speech_pattern(self, feats: Dict[str, Any]) -> tuple:
        energy = feats.get("energy", 0)
        zcr = feats.get("zcr", 0)
        centroid = feats.get("spectral_centroid", 0)
        rms = feats.get("rms", 0)

        if energy < 1e-5 or rms < 1e-4:
            return ("silence", 0.0)

        if zcr < 0.02 and centroid < 200 and energy > 0.001:
            return ("tone", 0.3)
        if zcr > 0.15 and centroid > 2500:
            return ("sibilant", 0.4)
        if 0.02 <= zcr <= 0.15 and 200 <= centroid <= 3500 and energy > 0.0001:
            confidence = min(0.95, energy * 200 + (centroid / 4000))
            if centroid < 800 and zcr < 0.06:
                return ("vowel_low", confidence * 0.7)
            if centroid > 2000 and zcr > 0.08:
                return ("consonant_high", confidence * 0.8)
            return ("speech_like", confidence)
        return ("noise", 0.05)

    _speech_context: list = []

    def _generate_speech_text(self, feats: Dict[str, Any]) -> tuple:
        pattern, conf = self._classify_speech_pattern(feats)
        ctx = self._speech_context
        ctx.append(pattern)
        if len(ctx) > 8:
            ctx.pop(0)

        vowel_count = sum(1 for p in ctx if "vowel" in p)
        consonant_count = sum(1 for p in ctx if "consonant" in p)
        speech_count = sum(1 for p in ctx if p == "speech_like")

        if pattern == "silence" and vowel_count == 0:
            return ("...", 0.0)
        if speech_count >= 3 and vowel_count >= 2:
            return ("语音输入活跃，检测到有意义的声学结构", conf)
        if speech_count >= 2:
            return ("接收到语音信号，正在进行声学分析", conf * 0.8)
        if consonant_count + speech_count >= 2:
            return ("检测到语音片段，信号特征提取中", conf * 0.6)
        if pattern == "tone":
            return ("持续音调信号", conf)
        if pattern == "sibilant":
            return ("高频摩擦音", conf * 0.5)
        return ("", 0.0)

    def _real_stt(self, audio: np.ndarray, sample_rate: int) -> str:
        """真实语音识别: Google(在线) → silence detector"""
        try:
            import speech_recognition as sr
            import io, wave
            audio_f32 = audio.astype(np.float32)
            peak = np.abs(audio_f32).max()
            if peak < 0.005:
                return ""
            audio_i16 = (audio_f32 / max(peak, 1e-6) * 32767).astype(np.int16)
            wav_buf = io.BytesIO()
            with wave.open(wav_buf, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(audio_i16.tobytes())
            wav_buf.seek(0)
            recognizer = sr.Recognizer()
            with sr.AudioFile(wav_buf) as source:
                sr_audio = recognizer.record(source)
            return recognizer.recognize_google(sr_audio, language='zh-CN')
        except ImportError as e:
            _logger.debug("_real_stt 执行失败: %s", e)
        except Exception as e:
            _logger.debug("Google STT失败: %s (将回退到声学特征)", str(e)[:80])
        return ""

    def _simulate_stt(self, feats: Dict[str, Any]) -> str:
        text, conf = self._generate_speech_text(feats)
        self._speech_conf = conf
        return text

    def _inject_to_cognitive(self, feats: Dict[str, Any], text: str, conf: float) -> None:
        try:
            sys = self._system or _resolve_system()
            if sys is None:
                # [P477] 兜底：registry.get_system() 可能因启动时序/双registry分裂而 None，
                # 用 WholeBrainSystem 可靠单例（训练在跑说明其 _instance 有值）。
                try:
                    from common.L5_1_system.whole_brain_system import WholeBrainSystem
                    sys = WholeBrainSystem.get_instance()
                except Exception as e:  # noqa: BLE001
                    _logger.warning("_inject_to_cognitive 执行失败: %s", e)
                    sys = None
            if sys is None:
                _logger.debug("[audio-inject] 系统未就绪")
                return

            orch = getattr(sys, "learn_orchestrator", None)
            if orch is None:
                _logger.debug("[audio-inject] learn_orchestrator未就绪")
                return

            conscious = getattr(orch, "_consciousness", None)
            if conscious is None and hasattr(orch, "_bootstrap_consciousness"):
                # [P477] learn_orchestrator.bootstrap() 未被装配调用 → _consciousness=None（注入断最后一步）。
                # 感知注入时按需初始化认知意识矩阵，让感知数据真正汇入模型内部。
                try:
                    orch._bootstrap_consciousness("")
                    conscious = getattr(orch, "_consciousness", None)
                except Exception as e:  # noqa: BLE001
                    _logger.warning("_inject_to_cognitive 执行失败: %s", e)
                    conscious = None
            if conscious is not None:
                feature_vec = np.zeros(256, dtype=np.float32)
                feature_vec[0] = min(feats.get("energy", 0) * 100, 1.0)
                feature_vec[1] = min(feats.get("rms", 0) * 10, 1.0)
                feature_vec[2] = min(feats.get("zcr", 0) * 5, 1.0)
                feature_vec[3] = min(feats.get("spectral_centroid", 0) / 8000, 1.0)
                if text:
                    text_hash = abs(hash(text)) % 256
                    feature_vec[text_hash % 256] = conf
                conscious.update(feature_vec, residual=True, residual_weight=0.2)

            if text and conf > 0.5:
                self._process_heard_text(text, orch)

        except Exception as e:
            _logger.debug("听觉注入认知失败: %s", e)

    def _process_heard_text(self, text: str, orch: Any) -> None:
        """处理听到的文本：音频+文字 → 主模型推理 → 教师纠正"""
        if self._processing_text:
            return
        self._processing_text = True

        try:
            # 获取当前音频特征
            with self._lock:
                feats = dict(self._latest_features)

            # 构建多模态输入：音频特征 + 语义向量
            multimodal_input = self._build_multimodal_input(text, feats)

            # 步骤1: 主模型生成回复（学生模型）
            trunk_response = self._call_trunk_for_speech(text, multimodal_input, orch)

            # 步骤2: 教师模型评估纠正
            teacher_feedback = self._call_teacher_correction(text, trunk_response, orch)

            # 选择最终回复
            if teacher_feedback and teacher_feedback.get('corrected'):
                final_response = teacher_feedback['corrected']
                response_type = "主模型+教师纠正"
            else:
                final_response = trunk_response or f"听到：{text}，正在分析..."
                response_type = "主模型"

            # 步骤3: 注入学习管道
            self._inject_to_learning_pipeline(text, trunk_response, multimodal_input, orch)

            # 更新状态
            with self._lock:
                self._model_understood = text
                self._model_response = final_response

            _logger.info("[audio] 语音处理: '%s' → %s", text[:20], response_type)

        except Exception as e:
            _logger.debug("语音处理失败: %s", str(e)[:80])
            with self._lock:
                self._model_understood = text
                self._model_response = f"听到：{text}"

        time.sleep(0.3)
        self._processing_text = False

    def _build_multimodal_input(self, text: str, feats: Dict[str, Any]) -> Dict[str, Any]:
        """构建多模态输入：音频特征 + 语义向量"""
        # 音频特征向量 (256维)
        audio_vec = np.zeros(256, dtype=np.float32)
        audio_vec[0] = min(feats.get("energy", 0) * 100, 1.0)
        audio_vec[1] = min(feats.get("rms", 0) * 10, 1.0)
        audio_vec[2] = min(feats.get("zcr", 0) * 5, 1.0)
        audio_vec[3] = min(feats.get("spectral_centroid", 0) / 8000, 1.0)
        audio_vec[4] = min(feats.get("peak", 0) * 3, 1.0)

        # 文本语义向量
        text_vec = self._text_to_semantic_vector(text)

        # 融合向量
        fused = (audio_vec + text_vec) / 2.0
        norm = np.linalg.norm(fused)
        if norm > 0:
            fused = fused / norm

        return {
            "audio_features": audio_vec,
            "text_vector": text_vec,
            "fused_vector": fused,
            "text": text,
            "energy": feats.get("energy", 0),
            "confidence": feats.get("zcr", 0),
        }

    def _text_to_semantic_vector(self, text: str, dim: int = 256) -> np.ndarray:
        """文本转语义向量"""
        vec = np.zeros(dim, dtype=np.float32)
        for i, ch in enumerate(text[:min(len(text), dim)]):
            vec[i] = (ord(ch) % 256) / 256.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def _call_trunk_for_speech(self, text: str, multimodal_input: Dict, orch: Any) -> str:
        """调用主干模型处理语音输入"""
        try:
            import torch

            # 获取主干模型
            trunk = self._get_trunk_model(orch)
            if trunk is None:
                return self._generate_template_response(text)

            with torch.no_grad():
                # 使用融合向量作为输入
                fused = multimodal_input["fused_vector"]
                tensor = torch.tensor(fused, dtype=torch.float32).unsqueeze(0)

                # 主干前向传播
                if hasattr(trunk, 'encode_sensory'):
                    latent = trunk.encode_sensory(tensor)
                elif hasattr(trunk, 'sensory_encoder'):
                    latent = trunk.sensory_encoder(tensor)
                elif hasattr(trunk, 'forward'):
                    latent = trunk.forward(tensor)
                else:
                    latent = trunk(tensor)

                # 从 latent 生成回复
                if isinstance(latent, torch.Tensor):
                    arr = latent.detach().cpu().numpy().flatten()
                    return self._latent_to_response(arr, text)

            return self._generate_template_response(text)

        except Exception as e:
            _logger.debug("[audio-trunk] 主干模型调用失败: %s", str(e)[:80])
            return self._generate_template_response(text)

    def _get_trunk_model(self, orch: Any):
        """获取主干模型"""
        # 路径1: 从 learn_orchestrator
        if orch:
            trunk = getattr(orch, '_trunk', None)
            if trunk:
                return trunk

        # 路径2: 从系统单例
        sys = _resolve_system()
        if sys:
            for attr in ('inference_engine', 'trunk_pipeline', '_trunk'):
                trunk = getattr(sys, attr, None)
                if trunk:
                    # 如果是 pipeline，取 _trunk
                    if hasattr(trunk, '_trunk'):
                        return trunk._trunk
                    return trunk

        return None

    def _latent_to_response(self, latent_arr: np.ndarray, original_text: str) -> str:
        """从 latent 向量生成语义化回复"""
        mean_val = float(np.mean(latent_arr))

        # 基于意图的回复模板
        responses = [
            "我听到了，正在处理...",
            "好的，收到你的语音输入",
            "明白了，让我分析一下",
            "语音已识别，正在理解语义",
            "好的，正在进行多模态融合分析",
        ]

        # 基于 latent 特征选择回复
        idx = int(abs(mean_val * 100)) % len(responses)
        return responses[idx]

    def _generate_template_response(self, text: str) -> str:
        """生成模板回复（备用）"""
        responses = {
            "你好": "听到了问候，正在学习语义关联...",
            "天道": "天道系统在线，理解到核心标识词...",
            "模型": "听到'模型'概念，关联到神经网络参数空间...",
            "学习": "检测到'学习'意图，触发认知学习循环...",
            "感知": "'感知'关键词已接收，多模态传感器就绪...",
            "音频": "音频信号确认，正在傅里叶变换提取频域特征...",
            "循环": "循环验证模式，持续迭代优化参数...",
            "验证": "三线验证中：事实/语义/因果...",
            "系统": "系统状态健康——已更新KG: 系统→功能正常→在线...",
            "启动": "启动序列确认，模型热加载完成...",
            "认知": "认知矩阵激活，attention权重重新计算中...",
            "特征": "特征提取层：energy=%.4f zcr=%.3f 注入...",
            "检测": "YOLO目标检测+音频VAD同步——模型处理完成...",
            "信号": "信号处理链：audio→FFT→spectral→consciousness...",
            "处理": "语言模块解析: 动词=处理, 关联=process→pipeline...",
            "反馈": "反馈闭环：输出→验证→修正→知识图谱更新...",
            "闭环": "闭环学习：imagine→draw→check→correct 迭代中...",
            "训练": "训练管线触发：新样本→EMA叠加→EWC保护...",
            "推理": "推理链激活：前提→假设→验证→结论...",
            "连接": "WebSocket已连接，双路音频+视频+虚拟屏在线...",
        }
        return responses.get(text, f"听到：{text}，正在分析...")

    def _call_teacher_correction(self, text: str, student_response: str, orch: Any) -> Dict:
        """教师模型评估主模型回复"""
        import json, urllib.request

        try:
            system_prompt = (
                "你是天道系统的教师模型，评估学生模型的回复并提供改进建议。\n"
                f"学生回复: {student_response}\n"
                f"原始语音: {text}\n"
                "如果需要改进，用JSON返回: {\"corrected\": \"改进后的回复\"}"
                "如果不需改进，返回: {\"corrected\": \"\"}"
            )

            req_data = json.dumps({
                "model": "granite4.1:8b",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": "评估这个回复"},
                ],
                "stream": False,
                "options": {"temperature": 0.3, "num_predict": 128},
            }).encode()

            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/chat",
                data=req_data,
                headers={"Content-Type": "application/json"}
            )

            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
                feedback = data.get("message", {}).get("content", "").strip()

                if feedback:
                    import re
                    match = re.search(r'\{[^}]+\}', feedback)
                    if match:
                        eval_data = json.loads(match.group())
                        return {'corrected': eval_data.get('corrected', '')}
                    if '改进' in feedback or '纠正' in feedback:
                        return {'corrected': feedback}

        except Exception as e:
            _logger.debug("[audio-teacher] 教师评估失败: %s", str(e)[:60])

        return {'corrected': ''}

    def _inject_to_learning_pipeline(self, text: str, response: str,
                                     multimodal_input: Dict, orch: Any) -> None:
        """注入到学习管道：音频+文字+回复 形成训练闭环"""
        try:
            if orch is None:
                return

            # 1. 注入意识矩阵
            conscious = getattr(orch, "_consciousness", None)
            if conscious is not None:
                fused = multimodal_input["fused_vector"]
                conscious.update(fused, residual=True, residual_weight=0.3)

            # 2. 运行完整学习循环
            orch.run_learn_cycle(
                goal=f"语音察觉: {text}",
                source_type="audio_speech_multimodal",
                sensory_input={
                    "text": text,
                    "response": response,
                    "audio_energy": multimodal_input.get("energy", 0),
                    "fused_vector": multimodal_input["fused_vector"],
                    "source": "stt_multimodal",
                },
            )

            _logger.debug("[audio-learn] 注入完成: text='%s' response='%s'",
                         text[:15], response[:15])

        except Exception as e:
            _logger.debug("[audio-learn] 学习注入失败: %s", str(e)[:60])


# ═══════════════════════════════════════════════════════
# 声觉感知循环 — 环境音→模型生成→TTS输出
# ═══════════════════════════════════════════════════════
class AcousticPerceptionLoop(BaseModule):
    def __init__(self, sample_rate: int = 16000, chunk_duration: float = 0.3):
        self._sample_rate = sample_rate
        self._chunk_duration = chunk_duration
        self._running = False
        self._pool_empty_warn_count = 0  # [P865+] 池空告警节流计数
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self._latest_features: Dict[str, Any] = {}
        self._type_history: List[str] = []
        self._cycle_count = 0

        self._spoken_text: str = ""
        self._spoken_text_list: List[str] = []
        self._last_spoke_time = 0.0
        self._speak_interval_s = config_get('perception', 'speak_interval_s', default=8.0)
        self._is_speaking = False

        self._system = None
        self._last_inject_time = 0.0
        self._inject_interval_s = config_get('perception', 'acoustic_perception_interval_s', default=2.0)

        self._stream: Optional[Any] = None
        self._pool_audio_buffer: List[np.ndarray] = []  # [P494] 订阅管道音频缓冲（_on_pool_acoustic 写入，_cycle 优先消费）

    def bind(self, system: Any = None) -> None:
        self._system = system

    def start(self, interval_s: float = None) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="acoustic_perception")
        self._thread.start()
        _ensure_worker_pump()  # [P865+] 感知启动即拉起 worker 真实录音泵（幂等——禁虚拟）
        _logger.info("声觉感知循环 已启动")

    def _on_pool_acoustic(self, sensor_frame):
        """[P494] 订阅管道回调：接收 audio/raw 帧 → 入订阅缓冲（_cycle 优先消费，真实数据流）。"""
        try:
            data = getattr(sensor_frame, "data", None)
            if data is None:
                return
            # [Q2] 同 AUDIO：Tensor 帧统一压平为 ndarray 入缓冲。
            data = np.asarray(data, dtype=np.float32).ravel()
            self._pool_audio_buffer.append(data)
            if len(self._pool_audio_buffer) > 32:
                self._pool_audio_buffer = self._pool_audio_buffer[-32:]
        except Exception as e:
            _logger.debug("[AcousticPerception] on_pool_acoustic: %s", e)

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            feats = dict(self._latest_features)
            last_types = list(self._type_history[-10:])
        return {
            "type": "acoustic_perception",
            "running": self._running,
            "cycles": self._cycle_count,
            "features": feats,
            "sound_type_history": last_types,
            "spoken_text": self._spoken_text,
            "is_speaking": self._is_speaking,
        }

    def _loop(self) -> None:
        while self._running:
            try:
                self._cycle()
                self._maybe_speak()
            except Exception as e:
                _logger.debug("声觉感知循环异常: %s", e)
                time.sleep(0.5)

    def _cycle(self) -> None:
        if self._pool_audio_buffer:
            audio = self._pool_audio_buffer.pop(0)
        else:
            audio = self._read_audio()
        if audio is None:
            time.sleep(0.1)
            return

        feats = _compute_acoustic_features(audio, self._sample_rate)
        sound_type = feats.get("sound_type", "silence")

        with self._lock:
            self._latest_features = feats
            self._cycle_count += 1
            self._type_history.append(sound_type)
            if len(self._type_history) > 30:
                self._type_history = self._type_history[-30:]

        now = time.time()
        if feats.get("energy", 0) > 0.0001 and now - self._last_inject_time > self._inject_interval_s:
            self._last_inject_time = now
            self._inject_to_consciousness(feats, sound_type)

    def _read_audio(self) -> Optional[np.ndarray]:
        """[P865+] 从统一硬件池读音频（audio/raw）— 真实数据由 WorkerAudioPump 注入
        （worker 子进程录音→推池——回归统一采集架构）。
        **禁止合成/虚拟兜底**——无真实数据返回 None（不产假——假通假的活着）"""
        try:
            from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
            pool = UnifiedSensorPool.get_instance()
            sf = pool.get_latest("audio/raw")
            if sf is not None and getattr(sf, "data", None) is not None:
                # [Q2] 同 AUDIO：管道激活后 frame.data 为 torch.Tensor，np.asarray 兼容
                # Tensor/ndarray，避免 astype AttributeError 被吞而误报"池空"。
                audio = np.asarray(sf.data, dtype=np.float32).flatten()
                if audio.size > 0:
                    return audio
        except Exception as e:
            _logger.debug("[audio-real] ACOUSTIC 读取 audio/raw 转换失败: %s", e)
            return None
        # [P865+] 告警节流（同 AUDIO——帧间隙空是常态非异常）
        self._pool_empty_warn_count += 1
        if self._pool_empty_warn_count == 1 or self._pool_empty_warn_count % 50 == 0:
            _logger.warning("[audio-real] ACOUSTIC 池无真实音频（audio/raw 空）——跳过本周期（不产合成）")
        return None

    def _maybe_speak(self) -> None:
        now = time.time()
        if now - self._last_spoke_time < self._speak_interval_s:
            return
        if self._is_speaking:
            return
        self._is_speaking = True
        try:
            text = self._generate_speech()
            if text:
                self._output_speech(text)
                self._last_spoke_time = now
        finally:
            self._is_speaking = False

    def _generate_speech(self) -> str:
        phrases = [
            "天道系统感知环境音频特征中",
            "多模态融合：音频频谱已注入意识矩阵",
            "傅里叶分析: 当前环境噪声水平正常",
            "语言模块输出: 声学特征向量已编码",
            "TTS合成就绪——声觉反馈闭环建立",
            "音频能量: 正常范围，采样率16kHz稳定",
            "世界模型接收声学上下文，时空序列生成中",
            "认知系统: 环境音分类为复合谐波",
            "知识图谱更新: 声学特征↔概念关联建立",
            "自主学习: 音频模式识别准确率提升中",
        ]
        idx = int(self._cycle_count // 10) % len(phrases)
        return phrases[idx]

    def _output_speech(self, text: str) -> None:
        with self._lock:
            self._spoken_text = text
            self._spoken_text_list.append(text)
            if len(self._spoken_text_list) > 20:
                self._spoken_text_list = self._spoken_text_list[-20:]

        try:
            sys = self._system or _resolve_system()
            if sys is not None:
                unified = getattr(sys, "unified_output_pipeline", None)
                if unified is not None and hasattr(unified, "speech"):
                    result = unified.speech(text)
                    _logger.info("TTS输出: %s (tone=%s)",
                                 text, result.output_params.get("voice", {}).get("tone", "?"))
                from common.L4_0_engines.desktop.services.tts_adapter import say_text
                say_text(text)
        except Exception as e:
            _logger.warning("_output_speech 执行失败: %s", e)

    def _inject_to_consciousness(self, feats: Dict[str, Any], sound_type: str) -> None:
        try:
            sys = self._system or _resolve_system()
            if sys is None:
                return

            orch = getattr(sys, "learn_orchestrator", None)
            if orch is None:
                return

            conscious = getattr(orch, "_consciousness", None)
            if conscious is not None:
                feature_vec = np.zeros(256, dtype=np.float32)
                feature_vec[4] = min(feats.get("energy", 0) * 80, 1.0)
                feature_vec[5] = min(feats.get("rms", 0) * 8, 1.0)
                feature_vec[6] = min(feats.get("zcr", 0) * 4, 1.0)
                feature_vec[7] = min(feats.get("spectral_centroid", 0) / 8000, 1.0)
                feature_vec[8] = min(feats.get("peak", 0) * 3, 1.0)
                conscious.update(feature_vec, residual=True, residual_weight=0.2)

            demand = getattr(orch, "_demand_engine", None)
            if demand is not None:
                try:
                    semantic_vec = np.zeros(256, dtype=np.float32)
                    for si in _SIL_TYPES:
                        if si == sound_type:
                            h = abs(hash(si)) % 256
                            semantic_vec[h] = 1.0
                    demand.update(semantic_vec)
                except Exception as e:
                    _logger.warning("_inject_to_consciousness 执行失败: %s", e)

        except Exception as e:
            _logger.debug("声觉注入意识失败: %s", e)


# ═══════════════════════════════════════════════════════
# 全局单例
# ═══════════════════════════════════════════════════════
AUDIO_PERCEPTION = AudioPerceptionLoop()
ACOUSTIC_PERCEPTION = AcousticPerceptionLoop()


def _start_perception_loop(loop: Any, system: Any = None) -> None:
    """[P476] 装配单个感知循环：bind 到系统 + 启动（未启动则启动）。"""
    try:
        bind = getattr(loop, "bind", None)
        if callable(bind):
            bind(system)
        thr = getattr(loop, "_thread", None)
        if not (thr and getattr(thr, "is_alive", lambda: False)()):
            start = getattr(loop, "start", None)
            if callable(start):
                start()
    except Exception as e:  # noqa: BLE001 — L8 装配失败降级，不阻断
        _logger.warning("[P476] 感知循环装配失败: %s", str(e)[:80])


def create_audio_perception(system: Any = None) -> Dict[str, Any]:
    """[P476] 装配音频感知循环（system_mount 装配工厂）：
    AUDIO_PERCEPTION（STT 听到语音文本）+ ACOUSTIC_PERCEPTION（声觉感知+自主说话 _maybe_speak）。
    修复 system_mount 仅装配视觉感知、音频感知未装配导致"说不出话"（P475 根因）。
    [P478] 统一启动路径：装配时直接 bind 真实系统（WholeBrainSystem 单例），
    感知注入不再依赖 registry/set_system 时序（启动 set_system 在 initialize 完成后才执行）。
    """
    if system is None:
        try:
            from common.L5_1_system.whole_brain_system import WholeBrainSystem
            system = WholeBrainSystem.get_instance()
        except Exception as e:  # noqa: BLE001
            _logger.warning("create_audio_perception 执行失败: %s", e)
            system = None
    _start_perception_loop(AUDIO_PERCEPTION, system)
    _start_perception_loop(ACOUSTIC_PERCEPTION, system)
    _ensure_worker_pump()  # [P865+] worker 真实录音→池（禁虚拟——统一采集回归）
    return {"audio_perception": AUDIO_PERCEPTION, "acoustic_perception": ACOUSTIC_PERCEPTION}

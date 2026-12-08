# -*- coding: utf-8 -*-
"""
声学回路 — 模型发声自听闭环（Phase 8-耦合-感知 补丁扩展）

用户思想（2026-08-02）：
  模型 TTS 发声后，声音通过回路回去被"听到"，
  同时传递脉冲（通路A 音频脉冲编码）和文字解析（通路B 文字），
  形成发声-听觉自我监控闭环（类比人类说话时能听到自己的声音、自我修正）。

实现（零 pip 依赖，本地离线）：
  - TTS 合成：Windows System.Speech（SAPI5，含 Huihui/Kangkang/Yaoyao zh-CN）
    → 合成 WAV → 读回波形（python wave 模块）
  - 软件回环：合成波形直接注入 perception["audio"]（不依赖物理声波/立体声混音设备）
  - 文字解析：自声文本 = TTS 输入文本（已知），直接配对进 perception["self_voice_text"]；
    物理回环可用时可选 STT 校验（speech_recognition 待装）
  - 可选物理播放：sounddevice 播放合成波形（用户能听到模型说话）

定位：E2ELanguageBridge.generate_with_intent 输出文本后调用 speak() 发声，
下一轮感知融合时自声波形自动参与（_perception_to_semantic 音频脉冲通路），
形成"说 → 听 → 解析 → 再感知"闭环。
"""

from __future__ import annotations

import logging
import os
import tempfile
import wave
from typing import Any, Dict, Optional

import numpy as np

from common.L1_0_definitions.brand import get_logger

logger = get_logger("acoustic_loopback")

TTS_SAMPLE_RATE = 16000      # System.Speech 默认 16kHz 16bit mono（与感知编码对齐）
TTS_VOICE_ZH = "Microsoft Huihui Desktop"  # 优先中文桌面语音
TTS_SYNTH_TIMEOUT = 20       # 合成超时（秒）


def _powershell_synth_wav(text: str, out_wav: str,
                          voice: Optional[str] = None,
                          rate: int = 0, volume: int = 100) -> bool:
    """TTS 合成文本 → WAV（[P398] 委托 OSAL.text_to_speech，跨平台）

    Windows 用 System.Speech（SAPI5），Linux/macOS 走 espeak/say。
    [P80-R2] rate（-10~10 语速）/volume（0~100 音量）为 SAPI5 原生参数；
    voice 为音色（SelectVoice，失败回退默认语音）。
    """
    try:
        from common.L3_0_base.os_abstraction import get_os_adapter
        return get_os_adapter().text_to_speech(
            text, out_wav, voice=voice, rate=rate, volume=volume)
    except Exception as e:  # noqa: BLE001 — L8 降级
        logger.debug("TTS 合成异常: %s", e)
        return False


def _read_wav(path: str) -> Optional[np.ndarray]:
    """读 WAV → float32 波形（16kHz 16bit mono）"""
    try:
        with wave.open(path, "rb") as wf:
            n = wf.getnframes()
            raw = wf.readframes(n)
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0
    except Exception as e:  # noqa: BLE001
        logger.warning("_read_wav 执行失败: %s", e)
        return None


def _load_emotion_warmth_config() -> Dict[str, Any]:
    """读取音色暖声/情感包络配置（L8：缺配置返回 {}，调用方走零回归）

    configs/model/cognitive/voice_self_modulation.yaml 顶层新增 emotion_warmth 块，
    由代码侧 cfg.get("enabled", False) 决定是否生效（缺配置默认关=零回归），
    yaml 里显式 enabled: true 才开启。与 VoiceSelfModulation 共用配置文件。
    """
    try:
        path = ""
        try:
            from common.L3_0_base.config.config_router import (
                get_config_path as _get_cfg)
            path = _get_cfg("voice_self_modulation", required=False) or ""
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时回退直取
            logger.debug("_load_emotion_warmth_config 执行失败: %s", e)
            path = ""
        if not path:
            root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))
            path = os.path.join(root, "configs", "voice_self_modulation.yaml")
        if os.path.exists(path):
            import yaml  # 懒加载
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("emotion_warmth") or {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_load_emotion_warmth_config 执行失败: %s", e)
    return {}


def _derive_emotion() -> Any:
    """从认知态矢推导情感类别（L8：任何失败→None，调用方走默认情感）"""
    try:
        from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
        from common.L4_1_models.tts.emotion_modulator import EmotionModulator
        gs = ConsciousnessRegistry.get_instance().global_space
        if gs is None:
            return None
        sv = getattr(gs, "_state_vec_param", None)
        if sv is None or sv.numel() == 0:
            return None
        vec = sv.data.detach().flatten().abs().float().cpu().numpy()
        energy = float(np.clip(np.linalg.norm(vec) / 2.0, 0.0, 1.0))
        p = np.abs(vec) + 1e-12
        p = p / p.sum()
        entropy = -float((p * np.log(p)).sum()) / max(1e-9, np.log(len(p)))
        entropy = float(np.clip(entropy, 0.0, 1.0))
        coherence = float(np.clip(1.0 - entropy, 0.0, 1.0))
        emod = EmotionModulator()
        return emod._map_to_emotion(energy, coherence, entropy)
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_derive_emotion 执行失败: %s", e)
        return None


class AcousticLoopback:
    """声学回路 — TTS 发声 + 软件回环 + 双通路（脉冲/文字）传回感知"""

    _instance: Optional["AcousticLoopback"] = None

    def __init__(self) -> None:
        self._self_voice: Optional[Dict[str, Any]] = None   # 最近一次自声 {text, audio, sr}
        self._synth_cache: Dict[str, np.ndarray] = {}       # 文本 → 波形缓存（不重复合成）
        self._calls = 0
        self._activation: Dict[str, Any] = {"ok": False, "error": "未初始化"}
        self._init()

    @classmethod
    def get_instance(cls) -> "AcousticLoopback":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _init(self) -> None:
        """动态激活（L8）：验证 System.Speech 可合成"""
        try:
            test_wav = os.path.join(tempfile.gettempdir(), "acoustic_probe.wav")
            ok = _powershell_synth_wav("测", test_wav)
            if ok:
                audio = _read_wav(test_wav)
                self._activation = {
                    "ok": True, "error": None,
                    "backend": "System.Speech(SAPI5 离线)",
                    "sample_rate": TTS_SAMPLE_RATE,
                    "voice_probe": (len(audio) if audio is not None else 0),
                }
            else:
                self._activation = {"ok": False, "error": "System.Speech 不可用"}
        except Exception as e:  # noqa: BLE001
            self._activation = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        logger.info("声学回路激活: %s", self._activation)

    # ── TTS 发声 ──

    @staticmethod
    def _normalize_ctl(voice_ctl: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """规范化音色参数（L8：非法/非 dict → None 走默认音色）"""
        if not isinstance(voice_ctl, dict):
            return None
        try:
            rate = max(-10, min(10, int(voice_ctl.get("rate", 0) or 0)))
            volume = max(0, min(100, int(voice_ctl.get("volume", 100) or 100)))
            voice = str(voice_ctl.get("voice") or TTS_VOICE_ZH)
            pitch = max(-0.5, min(0.5, float(voice_ctl.get("pitch", 0.0) or 0.0)))
            return {"rate": rate, "volume": volume, "voice": voice, "pitch": pitch}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_normalize_ctl 执行失败: %s", e)
            return None

    @staticmethod
    def _pitch_shift(audio: np.ndarray, pitch: float) -> np.ndarray:
        """线性重采样音调偏移（正=升高 负=降低）。

        [P80-R2] SAPI5 无原生音调参数 → 合成后 DSP 重采样实现音调调节。
        时间轴压缩（pitch>0）→ 波形变短 = 频率升高；不 pad 补零
        （补零会稀释下游 RMS/ZCR 包络；长度变化由下游自适应）。
        """
        if abs(pitch) < 0.005 or audio is None or len(audio) < 2:
            return audio
        scale = 1.0 / (1.0 + pitch)
        new_len = max(2, int(len(audio) * scale))
        idx = np.linspace(0, len(audio) - 1, new_len)
        return np.interp(idx, np.arange(len(audio)), audio)

    # ── 音色暖声 DSP（去「干」：低音增强 / 高频柔化 / 谐波丰度 / 颤音）──

    @staticmethod
    def _lowpass(audio: np.ndarray, window: int) -> np.ndarray:
        """简易滑动平均低通（box filter），去高频刺耳、提低频厚度"""
        window = max(1, int(window))
        if audio is None or len(audio) < 2 or window <= 1:
            return audio
        kernel = np.ones(window, dtype=np.float32) / window
        return np.convolve(audio.astype(np.float32), kernel,
                           mode="same").astype(audio.dtype)

    @staticmethod
    def _apply_vibrato(audio: np.ndarray, sample_rate: int,
                       depth: float, rate: float) -> np.ndarray:
        """时间可变延迟实现颤音（pitch wobble），让声音不呆板。

        depth=采样点位移幅度，rate=颤音频率（Hz）。
        """
        if depth <= 0.1 or rate <= 0 or audio is None or len(audio) < 2:
            return audio
        n = len(audio)
        t = np.arange(n, dtype=np.float64) / float(sample_rate)
        mod = depth * np.sin(2.0 * np.pi * rate * t)
        idx = np.clip(np.arange(n, dtype=np.float64) + mod, 0.0, n - 1)
        return np.interp(idx, np.arange(n, dtype=np.float64),
                         audio.astype(np.float32)).astype(audio.dtype)

    @classmethod
    def _apply_vocal_warmth(cls, audio: np.ndarray, sample_rate: int,
                            cfg: Dict[str, Any]) -> np.ndarray:
        """暖声包络：低音增强 + 高频柔化 + 谐波丰度 + 颤音 → 破除「干」感"""
        if audio is None or len(audio) < 2:
            return audio
        out = audio.astype(np.float32).copy()
        treble = max(0.0, float(cfg.get("treble_soften", 0.25)))
        bass = max(0.0, float(cfg.get("bass_gain", 0.35)))
        body = max(0.0, float(cfg.get("body_add", 0.12)))
        vibrato = max(0.0, float(cfg.get("vibrato_depth", 3.0)))
        vrate = max(0.0, float(cfg.get("vibrato_rate", 5.5)))

        win_treble = max(3, int(sample_rate * 0.003))   # ~3ms 柔化高频
        win_bass = max(3, int(sample_rate * 0.015))      # ~15ms 提低频
        if treble > 0 and win_treble > 1:
            low = cls._lowpass(out, win_treble)
            out = out * (1.0 - treble) + low * treble
        if bass > 0 and win_bass > 1:
            bass_sig = cls._lowpass(out, win_bass)
            out = out + bass * bass_sig
        if body > 0:
            out = out + body * np.tanh(out * 2.0)         # 软饱和添泛音
        if vibrato > 0.1 and vrate > 0:
            out = cls._apply_vibrato(out, sample_rate, vibrato, vrate)
        out = np.clip(out, -1.0, 1.0)
        return out.astype(audio.dtype)

    def _emotion_warmth(self, audio: np.ndarray) -> np.ndarray:
        """对合成波形统一做情感调制 + 暖声后处理（L8：配置驱动，缺省零回归）

        顺序：情感包络（音高/语速/音量，复用 EmotionModulator）→ 暖声（去干）。
        pipeline: Piper/SAPI5 基础音频 → 此处 → 缓存 → 回环/播放。
        """
        if audio is None or len(audio) < 2:
            return audio
        cfg = _load_emotion_warmth_config()
        if not cfg.get("enabled", False):
            return audio
        sr = TTS_SAMPLE_RATE
        # 情感调制（复用现成 EmotionModulator 谱参数）
        if cfg.get("emotional_modulation", True):
            try:
                from common.L4_1_models.tts.emotion_modulator import (
                    Emotion, EmotionProfile, EmotionModulator,
                    _SPECTRAL_EMOTIONS)
                emo = _derive_emotion()
                emo_name = emo.value if emo is not None else \
                    cfg.get("default_emotion", "neutral")
                em = emo_name if isinstance(emo_name, Emotion) \
                    else Emotion(emo_name)
                params = (_SPECTRAL_EMOTIONS.get(em)
                          or _SPECTRAL_EMOTIONS[Emotion.NEUTRAL]).copy()
                profile = EmotionProfile(emotion=em, **params)
                audio = EmotionModulator().apply_to_audio(audio, sr, profile)
            except Exception as e:  # noqa: BLE001 — L8 跳过情感仅保留暖声
                logger.warning("_emotion_warmth 执行失败: %s", e)
        # 暖声去「干」
        if cfg.get("vocal_warmth", True):
            audio = self._apply_vocal_warmth(audio, sr, cfg)
        return audio

    def _self_voice_tint(self, audio: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """模型自成音色基色层（在情感暖声之前叠加）

        [用户思想] 模型"成形成自己的音色"——不是人给的模拟音色，
        也不是复制人声，而是从自身身份确定性生成、可演化的基色。
        L8：配置关闭/异常 → 返回原音频，零回归。
        """
        if audio is None or len(audio) < 2:
            return audio
        try:
            from common.L4_0_engines.cognitive.self_voice_identity import (
                SelfVoiceIdentity)
            return SelfVoiceIdentity.get_instance().apply_timbre(
                audio, TTS_SAMPLE_RATE)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_self_voice_tint 执行失败: %s", e)
            return audio

    def synthesize(self, text: str,
                   voice_ctl: Optional[Dict[str, Any]] = None) -> Optional[np.ndarray]:
        """TTS 合成文本 → 波形（缓存命中直接返回）

        [P80-R2] voice_ctl={rate, volume, voice, pitch}：SAPI5 原生 rate/volume/
        voice 合成 + pitch 波形后处理（音调）。None → 默认音色（兼容旧调用）。
        [P97] 默认调用（无 voice_ctl）优先走第三方 TTS（Piper，16k 波形），
        不可用/失败回退 SAPI5（L8 零回归）；带 voice_ctl 保持 SAPI5（Piper 无
        原生 rate/volume/voice 调制，避免降质）。缓存键含参数（不同音色不同缓存）。
        """
        if not self._activation.get("ok") or not text:
            return None
        ctl = self._normalize_ctl(voice_ctl)
        if ctl is None:
            key = text
            if key in self._synth_cache:
                return self._synth_cache[key]
            # [P97] 第三方 TTS 优先：真实第三方权重（Piper 16k），失败回退 SAPI5
            try:
                from common.L4_0_engines.cognitive.third_party_tts import (
                    piper_synthesize)
                audio = piper_synthesize(text)
                if audio is not None and audio.size > 0:
                    audio = self._self_voice_tint(audio)
                    audio = self._emotion_warmth(audio)
                    self._synth_cache[key] = audio
                    return audio
            except Exception as e:  # noqa: BLE001 — L8 回退 SAPI5
                logger.debug("synthesize 执行失败: %s", e)
            wav_path = os.path.join(
                tempfile.gettempdir(), f"acoustic_{abs(hash(text)) % 10**8}.wav")
            if _powershell_synth_wav(text, wav_path, voice=TTS_VOICE_ZH):
                audio = _read_wav(wav_path)
                if audio is not None and audio.size > 0:
                    audio = self._self_voice_tint(audio)
                    audio = self._emotion_warmth(audio)
                    self._synth_cache[key] = audio
                    return audio
            return None
        key = (text, ctl["rate"], ctl["volume"], ctl["voice"],
               round(ctl["pitch"], 4))
        if key in self._synth_cache:
            return self._synth_cache[key]
        wav_path = os.path.join(
            tempfile.gettempdir(),
            f"acoustic_{abs(hash((text, key))) % 10**8}.wav")
        if _powershell_synth_wav(text, wav_path, voice=ctl["voice"],
                                 rate=ctl["rate"], volume=ctl["volume"]):
            audio = _read_wav(wav_path)
            if audio is not None and audio.size > 0:
                if ctl["pitch"]:
                    audio = self._pitch_shift(audio, ctl["pitch"])
                audio = self._self_voice_tint(audio)
                audio = self._emotion_warmth(audio)
                self._synth_cache[key] = audio
                return audio
        return None

    def speak(self, text: str, play: bool = False,
              voice_ctl: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """发声：合成 + 记录自声（可选物理播放）

        [P80-R2] voice_ctl 透传（模型自调音色）；自声记录含音色参数。

        Returns:
            {"ok", "text", "audio", "sample_rate"} 或 {"ok": False, "error"}
        """
        self._calls += 1
        audio = self.synthesize(text, voice_ctl=voice_ctl)
        if audio is None:
            return {"ok": False, "text": text, "error": "TTS 不可用/合成失败"}
        self._self_voice = {"text": text, "audio": audio,
                            "sr": TTS_SAMPLE_RATE,
                            "voice_ctl": self._normalize_ctl(voice_ctl)}
        if play:
            try:
                import sounddevice as sd
                sd.play(audio.astype(np.float32), TTS_SAMPLE_RATE)
            except Exception as e:  # noqa: BLE001 — 播放失败不影响回环
                logger.warning("speak 执行失败: %s", e)
        return {"ok": True, "text": text, "audio": audio,
                "sample_rate": TTS_SAMPLE_RATE}

    # ── 软件回环：自声注入感知 ──

    def loopback(self, perception: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """把最近自声注入 perception：audio 帧（通路A 脉冲）+ 文字（通路B 解析）

        - 外部已有 audio 帧时优先保留外部声（自声不覆盖环境声）
        - 自声文本直接作为文字解析配对（合成自已知文本，无需 STT）
        """
        if not isinstance(perception, dict) or self._self_voice is None:
            return {}
        if perception.get("audio") is not None:
            return {"injected": False, "reason": "已有外部音频帧"}
        perception["audio"] = self._self_voice["audio"]
        perception["self_voice_text"] = self._self_voice["text"]
        perception["_self_voice"] = True
        return {"injected": True, "text": self._self_voice["text"]}

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        report = {
            "module": "AcousticLoopback (Phase 8-耦合-感知-声学回路)",
            "activation": self._activation,
            "speak_calls": self._calls,
            "self_voice": bool(self._self_voice),
            "synth_cache_size": len(self._synth_cache),
            "last_self_voice_text": (self._self_voice or {}).get("text", ""),
        }
        # [P97] 第三方 TTS 状态并入报告（L8：探测失败不影响主报告）
        try:
            from common.L4_0_engines.cognitive.third_party_tts import (
                get_activation_report as tts_report)
            report["third_party_tts"] = tts_report()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("get_activation_report 执行失败: %s", e)
        return report


__all__ = ["AcousticLoopback", "TTS_SAMPLE_RATE"]

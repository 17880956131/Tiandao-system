#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TTSVoiceAdapter — 波值驱动的参数化语音合成

三层方案:
  1. 信号合成 — 从 freq/amp/energy/phase 生成 PCM 波形 (NumPy)
  2. pyttsx3 本地 TTS — 如果可用, 降级为波值参数控制
  3. 规则模式 — 返回参数字典供下游消费

数据流:
  cognitive_wave {freq, amp, energy, phase}  →  waveform →  PCM samples
                                             →  voice_params → TTS engine
"""

from common.L3_0_base import BaseModule
import logging
import threading
import numpy as np
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

_DEFAULT_SAMPLE_RATE = 22050


class TTSVoiceAdapter(BaseModule):
    """波值→语音参数→PCM波形的适配器"""

    FREQ_TO_TIMBRE = {
        (0, 40):   {'tone': 'deep',    'speed': 0.85, 'pitch': -3, 'vol_scale': 0.7},
        (40, 55):  {'tone': 'neutral', 'speed': 1.0,  'pitch': 0,  'vol_scale': 1.0},
        (55, 70):  {'tone': 'bright',  'speed': 1.15, 'pitch': 2,  'vol_scale': 1.2},
        (70, 85):  {'tone': 'high',    'speed': 1.3,  'pitch': 5,  'vol_scale': 1.4},
        (85, 100): {'tone': 'sparkle', 'speed': 1.5,  'pitch': 8,  'vol_scale': 1.6},
    }

    def __init__(self, backend: str = 'rule'):
        self.backend = backend
        self._sample_rate = _DEFAULT_SAMPLE_RATE
        self._pyttsx3_engine = None
        if backend != 'rule':
            self._try_pyttsx3()

    def _try_pyttsx3(self):
        try:
            import pyttsx3
            self._pyttsx3_engine = pyttsx3.init()
            logger.info("TTS: pyttsx3 后端已就绪")
        except Exception as e:
            logger.warning("_try_pyttsx3 执行失败: %s", e)
            self._pyttsx3_engine = None

    def wave_to_voice(self, wave) -> dict:
        if isinstance(wave, dict):
            freq = wave.get('frequency', 50)
            amp = wave.get('amplitude', 0.5)
            energy = wave.get('energy', 0.5)
            phase = wave.get('phase', 0.0)
        else:
            if hasattr(wave, 'detach'):
                wave = wave.detach().cpu().numpy()
            if hasattr(wave, 'flatten'):
                wave = wave.flatten()
            wlen = len(wave) if hasattr(wave, '__len__') else 0
            if wlen >= 4:
                freq = float(np.clip(wave[0] * 50 + 50, 20, 80))
                amp = float(np.clip(abs(wave[1]), 0.0, 1.0))
                energy = float(np.clip(abs(wave[2]), 0.0, 1.0))
                phase = float(np.clip(wave[3] * 3.14, -3.14, 3.14))
            else:
                freq, amp, energy, phase = 50, 0.5, 0.5, 0.0
        t = self._get_timbre(freq)
        return {
            'tone': t['tone'], 'speed': t['speed'],
            'pitch': t['pitch'] + int(energy * 4 - 2),
            'volume': min(1.0, amp * t['vol_scale']),
            'vibrato': phase / 6.28, 'backend': self.backend,
        }

    def _get_timbre(self, freq):
        for (lo, hi), p in self.FREQ_TO_TIMBRE.items():
            if lo <= freq < hi:
                return p
        return self.FREQ_TO_TIMBRE[(70, 85)]

    def synthesize(self, text, wave=None):
        v = self.wave_to_voice(wave or {})

        if self.backend == 'pcm' or self.backend == 'waveform':
            pcm = self._wave_to_pcm(wave, duration_s=len(text) * 0.15 + 0.5)
            return {'engine': 'pcm_synth', 'text': text, 'voice': v,
                    'pcm_samples': pcm.shape[0], 'sample_rate': self._sample_rate,
                    'waveform': pcm.tolist()[:100]}

        if self._pyttsx3_engine is not None:
            try:
                self._pyttsx3_engine.setProperty('rate', int(180 * v['speed']))
                self._pyttsx3_engine.setProperty('volume', v['volume'])
            except Exception as e:
                logger.warning("synthesize 执行失败: %s", e)
            return {'engine': 'pyttsx3', 'text': text, 'voice': v}

        pcm = self._wave_to_pcm(wave, duration_s=len(text) * 0.15 + 0.5)
        return {'engine': 'rule_waveform', 'text': text, 'voice': v,
                'sample_rate': self._sample_rate,
                'pcm_samples': pcm.shape[0]}

    def _wave_to_pcm(self, wave, duration_s: float = 1.5) -> np.ndarray:
        freq = wave.get('frequency', 50)
        amp = min(wave.get('amplitude', 0.5), 1.0)
        energy = min(wave.get('energy', 0.5), 1.0)
        phase = wave.get('phase', 0.0)

        base_freq = 80.0 + freq * 3.0
        t = np.linspace(0, duration_s, int(self._sample_rate * duration_s), dtype=np.float32)

        signal = np.sin(2 * np.pi * base_freq * t + phase)

        harmonic1 = 0.5 * amp * np.sin(2 * np.pi * base_freq * 2 * t + phase * 1.3)
        harmonic2 = 0.25 * amp * np.sin(2 * np.pi * base_freq * 3 * t + phase * 1.7)
        harmonic3 = 0.12 * amp * np.sin(2 * np.pi * base_freq * 0.5 * t + phase * 0.5)
        signal = signal + harmonic1 + harmonic2 + harmonic3

        vibrato = 0.008 * (phase if phase > 0 else 1.0) * np.sin(2 * np.pi * 5.5 * t)
        env = np.exp(-t * 2.0 / duration_s)
        signal = (signal * (1.0 + vibrato)) * env * energy * 0.7

        tremolo = 1.0 + 0.15 * energy * np.sin(2 * np.pi * 4.0 * t)
        signal = signal * tremolo

        signal = np.tanh(signal * 2.5) * 0.8
        signal = np.clip(signal, -1.0, 1.0)

        return (signal * 32767).astype(np.int16)

    def generate_waveform(self, text: str, wave: Optional[Dict] = None) -> np.ndarray:
        return self._wave_to_pcm(wave or {}, duration_s=len(text) * 0.12 + 0.8)

    def get_status(self) -> Dict[str, Any]:
        return {
            'backend': self.backend,
            'pyttsx3_available': self._pyttsx3_engine is not None,
            'sample_rate': self._sample_rate,
            'timbre_zones': len(self.FREQ_TO_TIMBRE),
        }

    def _speak_async(self, text: str) -> None:
        def _run():
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except Exception as e:
                logger.warning("_run 执行失败: %s", e)
            try:
                self._pyttsx3_engine.say(text)
                self._pyttsx3_engine.runAndWait()
            except Exception as e:
                logger.debug("TTS播放异常: %s", e)
            finally:
                try:
                    import pythoncom
                    pythoncom.CoUninitialize()
                except Exception as e:
                    logger.warning("_run 执行失败: %s", e)
        t = threading.Thread(target=_run, daemon=True)
        t.start()
        self._speech_thread = t

    def speak(self, text: str) -> None:
        if self._pyttsx3_engine is not None:
            self._speak_async(text)
        else:
            logger.info("TTS(无pyttsx3): %s", text)


_adapter: Optional[TTSVoiceAdapter] = None


def get_tts_adapter(backend='rule'):
    global _adapter
    if _adapter is None:
        _adapter = TTSVoiceAdapter(backend)
    return _adapter


def say_text(text: str) -> bool:
    try:
        a = get_tts_adapter('pyttsx3')
        a.speak(text)
        return True
    except Exception as e:
        logger.warning("say_text 执行失败: %s", e)
        return False

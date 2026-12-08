"""
音频感知循环常量与工具（从 audio_perception_loop_types 重建）

原文件 common.L5_0_core.audio_perception_loop_types 已删除，
常量与工具下沉到本目录内聚管理。
"""
from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
from typing import Any, Dict

import numpy as np

_logger = get_logger("acoustic_perception")

try:
    import sounddevice as _sd_avail
    _HAS_SD = True
except ImportError:
    _HAS_SD = False

_SIL_TYPES = [
    "silence",
    "speech",
    "music",
    "noise",
    "nature",
    "urban",
    "mechanical",
    "alert",
]


def _compute_acoustic_features(audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
    """计算基础声学特征（能量、RMS、过零率、频谱质心、峰值）."""
    if audio is None or len(audio) == 0:
        return {"sound_type": "silence", "energy": 0.0, "rms": 0.0,
                "zcr": 0.0, "spectral_centroid": 0.0, "peak": 0.0}

    audio = np.asarray(audio, dtype=np.float32).flatten()
    n = len(audio)

    energy = float(np.mean(audio ** 2))
    rms = float(np.sqrt(np.mean(audio ** 2)))
    peak = float(np.max(np.abs(audio)))

    zero_crossings = np.sum(np.diff(np.signbit(audio)))
    zcr = float(zero_crossings / n)

    try:
        spectrum = np.abs(np.fft.rfft(audio))
        freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
        if np.sum(spectrum) > 0:
            spectral_centroid = float(np.sum(freqs * spectrum) / np.sum(spectrum))
        else:
            spectral_centroid = 0.0
    except Exception:
        spectral_centroid = 0.0

    if energy < 1e-6:
        sound_type = "silence"
    elif zcr > 0.3:
        sound_type = "noise"
    elif 0.05 < zcr < 0.2 and 100 < spectral_centroid < 4000:
        sound_type = "speech"
    elif spectral_centroid > 500 and energy > 1e-4:
        sound_type = "music"
    else:
        sound_type = "urban"

    return {
        "sound_type": sound_type,
        "energy": energy,
        "rms": rms,
        "zcr": zcr,
        "spectral_centroid": spectral_centroid,
        "peak": peak,
    }


def _generate_synthetic_audio(chunk_duration: float, sample_rate: int) -> np.ndarray:
    """生成合成环境音（无麦克风时的降级方案）."""
    n_samples = int(sample_rate * chunk_duration)
    t = np.linspace(0, chunk_duration, n_samples, endpoint=False, dtype=np.float32)

    ambient = 0.005 * np.random.randn(n_samples).astype(np.float32)
    hum = 0.002 * np.sin(2 * np.pi * 50 * t).astype(np.float32)
    modulation = 0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * t)
    audio = ambient + hum * modulation

    return audio.astype(np.float32)


def _resolve_system():
    """解析系统单例（降级链）."""
    try:
        from common.L5_1_system.whole_brain_system import WholeBrainSystem
        return WholeBrainSystem.get_instance()
    except Exception as e:
        _logger.debug("_resolve_system 操作失败: %s", e)
    try:
        from common.L5_2_services.orchestrators.system_orchestrator import SystemOrchestrator
        return getattr(SystemOrchestrator, "_instance", None)
    except Exception as e:
        _logger.debug("_resolve_system 操作失败: %s", e)
    return None


__all__ = [
    "_HAS_SD",
    "_SIL_TYPES",
    "_compute_acoustic_features",
    "_generate_synthetic_audio",
    "_resolve_system",
]

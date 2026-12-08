# -*- coding: utf-8 -*-
"""
第三方 TTS 桥（ThirdPartyTTS）— P97 系统侧真实第三方语音合成

背景（用户 2026-08-12）：系统侧发声此前只有 Windows SAPI5（零第三方权重、音色单一机械，
P80 起训练配对音频也全用 SAPI5，P96 自研 STT 在合成音上 hit 仅 0.333）；用户要求"下载
第三方 TTS 权重文件，系统侧增加使用方式，先下载过来，用它做机制验证，增量训练也可用"。

选型（约束驱动）：
  - Piper TTS（MIT 许可证，zh_CN-huayan-medium onnx 60.3MB，本地离线推理，零网络 L12，
    完全符合硬约束"权重文件 ≤500MB"；piper-tts 1.6.0 + onnxruntime 1.23.2 已装，
    安装不降级项目 venv_lock 高版本依赖——numpy/transformers/networkx 保持锁定版）
  - 否决 MeloTTS：中文需 chinese-roberta-wwm-ext-large（~1.2GB）> 500MB 硬约束

定位：
  - piper_synthesize(text) → 16k float32 波形（与 acoustic_loopback TTS_SAMPLE_RATE 对齐）
  - piper_available() → 探测权重文件 + piper 可导入（结果缓存，L8 异常 False）
  - 限流：合成计算量中等，独立限流（默认 2/min，L12）
  - 激活报告：backend/model/sample_rate/rate/sediment/路径/调用统计

接线：acoustic_loopback.synthesize 内部优先走本模块（权重可用时），否则回退 SAPI5（L8 零回归）；
modality_align_trainer._sample_audio_pair 通过 acoustic.synthesize 自动受益（增量训练语料真实化）。
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Optional

import numpy as np

from common.L1_0_definitions.brand import get_logger
from common.L2_0_tools.ratelimit import RateLimit as _RateLimit  # 规则 J 提炼（2026-08-14）

logger = get_logger("third_party_tts")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "third_party_tts.yaml")
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _CONFIG_PATH = _get_cfg("third_party_tts", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("third_party_tts 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    try:
        import yaml
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("third_party_tts", {}) or {})
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("third_party_tts 配置加载失败(用缺省): %s", str(e)[:80])
    return {}


# 限流：配置驱动（configs/model/cognitive/third_party_tts.yaml rate_per_min，默认 2/min），
# 环境变量 TIANDAO_TTS_RATE_PER_MIN 可覆盖（桌宠自动表演 12s 一次需 ≥6/min，防 503）。
_rate = _RateLimit(per_min=float(os.environ.get(
    "TIANDAO_TTS_RATE_PER_MIN",
    str(_load_config().get("rate_per_min", 2) or 2))))
_call_stats = {"calls": 0, "ok": 0, "fail": 0, "last_ms": 0.0}
_available_cache: Optional[bool] = None
_piper_voice: Any = None      # 懒加载的 PiperVoice 实例
_piper_sr: int = 22050


def _resolve_path(p: str) -> str:
    """数据路径解析：先 path_canon.canonicalize 规范化（P382），再锚定项目根得绝对路径。

    - 配置仍走 config_router（_CONFIG_PATH），本函数只解析 model_path/config_path 等数据路径；
    - 保留对绝对路径的兼容（绝对路径原样返回，不做规范化/重锚定）；
    - canonicalize 不可用时退化为直接锚定项目根（L8 零阻断）。
    """
    if not p:
        return ""
    if os.path.isabs(p):
        return p
    try:
        # 函数级懒导入：避免模块导入期跨层(L5_0_core)依赖与潜在循环
        from common.L5_0_core.path_canon import path_canon as _pc
        rel = _pc.canonicalize(p.replace("\\", "/"))
        return os.path.join(_PROJECT_ROOT, rel.replace("/", os.sep))
    except Exception as e:  # noqa: BLE001 — L8：规范化不可用则退化为直接锚定
        logger.warning("_resolve_path 执行失败: %s", e)
        return os.path.join(_PROJECT_ROOT, p)


def piper_available() -> bool:
    """探测 Piper 可用性：权重文件存在 + 模块可导入（结果缓存，L8 异常 False）"""
    global _available_cache
    if _available_cache is not None:
        return _available_cache
    try:
        cfg = _load_config()
        if not bool(cfg.get("enabled", True)):
            _available_cache = False
            return False
        model_path = _resolve_path(str(cfg.get("model_path", "") or ""))
        config_path = _resolve_path(str(cfg.get("config_path", "") or ""))
        if not (os.path.exists(model_path) and os.path.exists(config_path)):
            _available_cache = False
            return False
        import piper  # noqa: F401 — L8：不可导入 → False
        _available_cache = True
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("piper_available 执行失败: %s", e)
        _available_cache = False
    return _available_cache


def _get_voice() -> Any:
    """懒加载 PiperVoice（失败 → None，L8）"""
    global _piper_voice, _piper_sr
    if _piper_voice is not None:
        return _piper_voice
    try:
        from piper import PiperVoice
        cfg = _load_config()
        model_path = _resolve_path(str(cfg.get("model_path", "") or ""))
        config_path = _resolve_path(str(cfg.get("config_path", "") or ""))
        voice = PiperVoice.load(
            model_path,
            config_path=config_path if os.path.exists(config_path) else None,
        )
        _piper_voice = voice
        _piper_sr = int(getattr(voice.config, "sample_rate", 22050) or 22050)
        return voice
    except Exception as e:  # noqa: BLE001 — L8
        _piper_voice = None
        logger.warning("Piper 语音加载失败(降级): %s", str(e)[:120])
        return None


def _resample(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """线性重采样（与 acoustic_loopback._pitch_shift 同风格；16k 目标）"""
    if src_sr == dst_sr or audio is None or len(audio) < 2:
        return audio
    new_len = max(2, int(len(audio) * dst_sr / src_sr))
    idx = np.linspace(0, len(audio) - 1, new_len)
    return np.interp(idx, np.arange(len(audio)), audio)


def piper_synthesize(text: str) -> Optional[np.ndarray]:
    """第三方 TTS 合成文本 → 16k float32 波形（L8：不可用/限流/失败/空 → None）

    Args:
        text: 待合成文本（中文）

    Returns:
        float32 波形（16k 采样率）；不可用/限流/失败 → None（调用方回退 SAPI5）
    """
    if not text or not piper_available():
        _call_stats["fail"] += 1
        return None
    if not _rate.allow():
        _call_stats["fail"] += 1
        return None
    voice = _get_voice()
    if voice is None:
        _call_stats["fail"] += 1
        return None
    t0 = time.time()
    _call_stats["calls"] += 1
    try:
        from piper.config import SynthesisConfig
        chunks = list(voice.synthesize(str(text), syn_config=SynthesisConfig()))
        audio = np.concatenate([
            np.asarray(c.audio_float_array, dtype=np.float32) for c in chunks
        ]) if chunks else np.array([], dtype=np.float32)
        if audio.size == 0:
            _call_stats["fail"] += 1
            return None
        audio = _resample(audio, _piper_sr, 16000).astype(np.float32)
        _call_stats["last_ms"] = round((time.time() - t0) * 1000, 1)
        _call_stats["ok"] += 1
        return audio
    except Exception as e:  # noqa: BLE001 — L8
        _call_stats["fail"] += 1
        logger.warning("Piper 合成失败(降级 SAPI5): %s", str(e)[:120])
        return None


# ═══ [P1 音素级口型] 音素→viseme 时间轴（with include_alignments=True）═══════════
# piper 1.6 提供 PiperVoice.load(include_alignments=True)（需 onnx 包）+ synthesize(..., include_alignments=True)
# → 每条音素的 num_samples（相对 voice sr），据此算每个 viseme 的起始秒。L8 失败→(None,None)。
_align_voice: Any = None
# espeak-ng 音素 → 口型 {sy: 开合度(嘴高), sx: 宽度}。未知/辅音走缺省半开，元音张开，双唇接近闭合。
_PHONEME_VISEME = {
    # 开元音（大张嘴）
    "a": (0.95, 0.9), "ɑ": (0.95, 0.85), "ɒ": (0.95, 0.85), "ɔ": (0.9, 0.8),
    "ʌ": (0.9, 0.8), "ɜ": (0.9, 0.8), "ɐ": (0.9, 0.85), "æ": (0.9, 0.9),
    "e": (0.85, 0.8), "ə": (0.8, 0.85), "ɛ": (0.85, 0.85), "ɚ": (0.8, 0.8),
    # 前/闭元音（略收窄）i 类
    "i": (0.6, 0.5), "ɪ": (0.6, 0.55), "ɨ": (0.6, 0.5), "y": (0.55, 0.5),
    # 圆唇元音（窄而圆）o u
    "o": (0.7, 0.7), "u": (0.65, 0.65), "ʊ": (0.7, 0.7), "ø": (0.6, 0.6), "œ": (0.7, 0.7),
    # 双唇（闭合宽）p b m
    "p": (0.22, 1.3), "b": (0.22, 1.3), "m": (0.25, 1.3),
    # 齿唇 f v
    "f": (0.3, 1.2), "v": (0.3, 1.2),
    # 舌齿/齿龈（半开）s z t d n l
    "s": (0.35, 0.9), "z": (0.35, 0.9), "t": (0.35, 0.85), "d": (0.35, 0.85),
    "n": (0.35, 1.0), "l": (0.4, 0.75),
    # 腭/卷舌（窄）ɕ ʂ tc dz
    "ɕ": (0.4, 0.8), "ʑ": (0.4, 0.8), "ʂ": (0.4, 0.7), "ʐ": (0.4, 0.7),
    "tɕ": (0.38, 0.8), "dʑ": (0.38, 0.8), "tʂ": (0.38, 0.7), "dʐ": (0.38, 0.7),
    "tʃ": (0.38, 0.8), "dʒ": (0.38, 0.8), "ʃ": (0.4, 0.75), "ʒ": (0.4, 0.75),
    # 软腭/喉 k g ŋ χ
    "k": (0.35, 0.85), "g": (0.35, 0.85), "ŋ": (0.35, 1.0), "χ": (0.4, 0.8),
    "h": (0.6, 0.7),
    # 滑音
    "w": (0.7, 0.6), "j": (0.55, 0.5),
    # 静音/标记（闭合）
    " ": (0.22, 1.0), "^": (0.22, 1.0), "$": (0.22, 1.0),
    # 声调数字/重音（中性）
    "1": (0.5, 0.7), "2": (0.5, 0.7), "3": (0.5, 0.7), "4": (0.5, 0.7), "5": (0.5, 0.7),
    "ˈ": (0.5, 0.7), "ˌ": (0.5, 0.7),
}


def _get_align_voice() -> Any:
    global _align_voice
    if _align_voice is not None:
        return _align_voice
    try:
        from piper import PiperVoice
        cfg = _load_config()
        model_path = _resolve_path(str(cfg.get("model_path", "") or ""))
        config_path = _resolve_path(str(cfg.get("config_path", "") or ""))
        if not os.path.exists(model_path):
            return None
        _align_voice = PiperVoice.load(
            model_path, config_path=config_path if os.path.exists(config_path) else None,
            include_alignments=True,  # 需要 onnx 包；失败 L8
        )
        return _align_voice
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("Piper 对齐语音加载失败(音素级口型降级): %s", str(e)[:120])
        _align_voice = None
        return None


def _phoneme_viseme(ph: str) -> tuple:
    sy, sx = _PHONEME_VISEME.get(ph, (0.5, 0.7))
    return sy, sx


def piper_synthesize_visemes(text: str) -> tuple:
    """合成文本 → (16k float32 波形, viseme 时间轴 list[{'t','sy','sx'}]).

    viseme 时间轴与返回波形同源（同一 synthesize 调用），t 单位为秒（对齐 voice sr，
    后续音频重采样到 16k 时长不变，故 t 有效）。L8：可用性/失败 → (None, None)。
    """
    if not text or not piper_available():
        _call_stats["fail"] += 1
        return None, None
    if not _rate.allow():
        _call_stats["fail"] += 1
        return None, None
    voice = _get_align_voice()
    if voice is None:
        return None, None
    try:
        from piper.config import SynthesisConfig
        import numpy as _np
        chunks = list(voice.synthesize(str(text), syn_config=SynthesisConfig(), include_alignments=True))
        if not chunks:
            _call_stats["fail"] += 1
            return None, None
        audio = _np.concatenate([
            _np.asarray(c.audio_float_array, dtype=_np.float32) for c in chunks
        ])
        # viseme 时间轴：每块对齐累积
        vis = []
        t = 0.0
        for c in chunks:
            if c.phoneme_alignments:
                for a in c.phoneme_alignments:
                    sy, sx = _phoneme_viseme(a.phoneme)
                    dur = a.num_samples / float(c.sample_rate or _piper_sr)
                    vis.append({"t": round(t, 4), "sy": sy, "sx": sx})
                    t += dur
            else:
                # 无对齐：整块按均摊（L8 兜底，仍产出序列）
                n = len(c.phoneme_ids) or 1
                dur = len(c.audio_float_array) / float(c.sample_rate or _piper_sr) / n
                for ph in c.phonemes:
                    sy, sx = _phoneme_viseme(ph)
                    vis.append({"t": round(t, 4), "sy": sy, "sx": sx})
                    t += dur
        if audio.size == 0:
            _call_stats["fail"] += 1
            return None, None
        audio = _resample(audio, _piper_sr, 16000).astype(_np.float32)
        _call_stats["ok"] += 1
        return audio, vis
    except Exception as e:  # noqa: BLE001 — L8
        _call_stats["fail"] += 1
        logger.warning("Piper 音素级合成失败: %s", str(e)[:120])
        return None, None

def get_activation_report() -> Dict[str, Any]:
    cfg = _load_config()
    model_path = _resolve_path(str(cfg.get("model_path", "") or ""))
    config_path = _resolve_path(str(cfg.get("config_path", "") or ""))
    return {
        "module": "ThirdPartyTTS (P97 Piper 本地离线)",
        "backend": cfg.get("backend", "piper"),
        "enabled": bool(cfg.get("enabled", True)),
        "available": piper_available(),
        "model_path": model_path,
        "config_path": config_path,
        "model_exists": os.path.exists(model_path),
        "config_exists": os.path.exists(config_path),
        "model_size_mb": round(os.path.getsize(model_path) / 1048576, 1)
        if os.path.exists(model_path) else 0.0,
        "sample_rate": _piper_sr,
        "output_sample_rate": int(cfg.get("output_sample_rate", 16000) or 16000),
        "rate_per_min": _rate.per_min,
        "sediment": bool(cfg.get("sediment", True)),
        "call_stats": dict(_call_stats),
    }


def get_call_stats() -> Dict[str, Any]:
    return dict(_call_stats)


__all__ = ["piper_synthesize", "piper_synthesize_visemes", "piper_available", "get_activation_report",
           "get_call_stats"]

# -*- coding: utf-8 -*-
"""PiperTTSBridge — 第三方 Piper TTS 权重桥接（薄适配层 / bridge 模式）

[P415] 第三方模型统一接入：tts 区域 bridge 模式
[P422] 外部权重=老师，参数扩散进全脑（用完即散，最终全脑自建 TTS）

收敛说明（2026-11-17）：
    本类不再持有 PiperVoice、不再 import torch 做急切投影、不再重复实现引擎。
    唯一真实离线引擎收敛到 common.L4_0_engines.cognitive.third_party_tts：
      - PiperVoice.load 仅存在于 third_party_tts（单一加载点）；
      - synthesize 委托 third_party_tts.piper_synthesize（返回 16k float32）；
      - 本类仅做：状态映射、pyttsx3 懒兜底、audio_to_brain 的 torch 投影（首次调用懒建）。

作用：
    1. synthesize(text) → (audio_wav, sample_rate)（语音合成接口，委托统一引擎）
    2. audio_to_brain(wav) → 合成语音特征 → 全脑听觉/发声认知矩阵（参数扩散入口）

注册：
    configs/model/language_model_tree.yaml  models.piper-tts-zh（bridge_class 指向本类）

日期: 2026-09-29（2026-11-17 收敛为薄适配层）
"""
from __future__ import annotations

import logging
import os
import tempfile
from typing import Any, Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger("PiperTTSBridge")

# 全脑听觉认知矩阵维度（auditory_cortex）
BRAIN_AUDIO_DIM = 128
# Piper 原生采样率（配置 sample_rate=22050；引擎输出统一重采样到 16k）
PIPER_SAMPLE_RATE = 22050
# 统一引擎输出采样率
OUTPUT_SAMPLE_RATE = 16000


def _engine():
    """函数级懒导入统一 Piper 引擎（避免模块导入期 L4_1→L4_0 跨层依赖/循环）。"""
    from common.L4_0_engines.cognitive import third_party_tts as _ttp
    return _ttp


class PiperTTSBridge:
    """bridge 模式：piper-tts 外部权重 → 全脑发声/听觉认知矩阵（薄适配层）"""

    def __init__(
        self,
        encoder_path: str = "data/models/piper/zh_CN-huayan-medium.onnx",
        hidden_dim: int = BRAIN_AUDIO_DIM,
        speaker_id: int = 0,
    ):
        # 仅保存配置，不加载权重、不建投影、不 import torch
        self.encoder_path = encoder_path
        self.target_dim = hidden_dim
        self.speaker_id = speaker_id
        self.projection = None          # torch 投影：首次 audio_to_brain 时懒建
        self._fallback_engine = None    # pyttsx3 引擎：首次兜底时懒 init

        try:
            self.available = bool(_engine().piper_available())
        except Exception as e:  # noqa: BLE001 — L8：引擎探测失败 → 不可用
            logger.warning("third_party_tts 探测失败: %s", e)
            self.available = False
        # fallback 仅表示"Piper 不可用、将走 pyttsx3 兜底"，不预先 init
        self._fallback = not self.available

    # ── 语音合成接口 ────────────────────────────────────────
    def synthesize(self, text: str, wav_path: Optional[str] = None) -> Tuple[np.ndarray, int]:
        """文本 → (16k float32 波形, 16000)；可保存 16k 单声道 wav。

        委托统一引擎 third_party_tts.piper_synthesize；仅当 Piper 返回 None 时
        才懒初始化 pyttsx3 走兜底（保留旧契约）；都失败返回 (空数组, 16000)。
        """
        audio: Optional[np.ndarray] = None
        try:
            audio = _engine().piper_synthesize(text)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("委托 third_party_tts.piper_synthesize 失败: %s", e)
            audio = None

        if audio is not None and len(audio) > 0:
            if wav_path:
                self._write_wav(wav_path, audio, OUTPUT_SAMPLE_RATE)
            return audio, OUTPUT_SAMPLE_RATE

        # Piper 返回 None → 懒初始化 pyttsx3 兜底
        try:
            return self._pyttsx3_fallback(text, wav_path)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("pyttsx3 兜底失败: %s", e)
            return np.zeros(0, dtype=np.float32), OUTPUT_SAMPLE_RATE

    def _pyttsx3_fallback(self, text: str, wav_path: Optional[str]) -> Tuple[np.ndarray, int]:
        """懒初始化 pyttsx3（SAPI5）兜底：写 wav 后读回，保留旧契约 (audio, 实际sr)。"""
        import wave
        import pyttsx3

        if self._fallback_engine is None:
            self._fallback_engine = pyttsx3.init()
        out = wav_path or os.path.join(tempfile.gettempdir(), "_piper_bridge_tts.wav")
        self._fallback_engine.save_to_file(text, out)
        self._fallback_engine.runAndWait()
        with wave.open(out, "rb") as w:
            sr = w.getframerate()
            frames = w.readframes(w.getnframes())
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if not wav_path and os.path.exists(out):
            try:
                os.remove(out)
            except OSError as e:
                logger.debug("_pyttsx3_fallback 执行失败: %s", e)
        return audio, sr

    @staticmethod
    def _write_wav(path: str, audio: np.ndarray, sr: int) -> None:
        """写 16k 单声道 16bit PCM wav。"""
        import wave
        pcm = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
        pcm = (pcm * 32767.0).astype(np.int16)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(pcm.tobytes())

    def to_wav(self, text: str, wav_path: str) -> bool:
        """合成并保存 wav 文件（VoiceConversationLoop 兼容接口）"""
        audio, _sr = self.synthesize(text, wav_path=wav_path)
        return len(audio) > 0

    # ── 特征桥接（参数扩散入口）────────────────────────────
    def audio_to_brain(self, audio: np.ndarray, sample_rate: int = PIPER_SAMPLE_RATE) -> np.ndarray:
        """合成语音 → 分段特征 → 投影 → 全脑听觉维 [T, 128]。

        torch 投影在首次调用时懒创建（禁止 __init__ 期创建）；其余逻辑同原实现。
        """
        if audio is None or len(audio) == 0:
            return np.zeros((1, self.target_dim), dtype=np.float32)
        import torch
        if self.projection is None:
            self.projection = torch.nn.Linear(PIPER_SAMPLE_RATE // 100, self.target_dim)
            self.projection.eval()
        with torch.no_grad():
            # 10ms 分帧 → [T, 220] 帧向量（与投影层 Linear(220, dim) 匹配）
            frame = PIPER_SAMPLE_RATE // 100  # 220 样本 ≈ 10ms
            n = max(1, len(audio) // frame)
            feats = audio[: n * frame].reshape(n, frame).astype(np.float32)  # [T, 220]
            x = torch.from_numpy(feats)
            if x.dim() == 1:
                x = x.unsqueeze(0)
            proj = self.projection(x)  # [T, 128]
        return proj.squeeze(0).numpy().astype(np.float32)

    # ── 状态 ────────────────────────────────────────────────
    def get_status(self) -> Dict[str, Any]:
        """从统一引擎真实状态映射，禁止编造。"""
        report: Dict[str, Any] = {}
        try:
            report = _engine().get_activation_report()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("get_status 执行失败: %s", e)
            report = {}
        return {
            "available": self.available,
            "encoder_path": self.encoder_path,
            "brain_dim": self.target_dim,
            "sample_rate": int(report.get("sample_rate", PIPER_SAMPLE_RATE)) if report else PIPER_SAMPLE_RATE,
            "speaker_id": self.speaker_id,
            "fallback_pyttsx3": self._fallback,
        }


__all__ = ["PiperTTSBridge", "BRAIN_AUDIO_DIM", "PIPER_SAMPLE_RATE"]

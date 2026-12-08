# -*- coding: utf-8 -*-
"""WhisperASRBridge — ASR 薄适配层（bridge 模式，委托共享 RealASR 引擎）

[P415] 第三方模型统一接入：audio 区域 bridge 模式落地
[P419] 语音交互：真实 ASR 桥接
[P1038-七] 收敛：本桥接类不再自行 faster-whisper 加载独立模型、不持有重复权重，
           转写能力委托项目内唯一在生产消费的 RealASR（`real_asr_tts_loop.RealASR`，
           内部走 `local_stt_bridge` 单例 + faster_whisper 兜底）。类名与公开方法
           签名保留（向后兼容、可回退）；权重加载点收敛到 RealASR 一处。

与 PiperTTSBridge 同一范式（薄适配层，引擎懒加载，桥接类不持有重复权重）。

保留的公开面（向后兼容）：
    1. transcribe(audio_path) → 文本          （对话闭环 ASR 接口，与 VoiceConversationLoop 兼容）
    2. encode(audio)          → [T,768] 特征  （兼容占位，见下“覆盖缺口”）
    3. to_brain(features)     → [T,128]       （兼容占位，见下“覆盖缺口”）
    4. audio_to_brain(audio)  → [T,128]       （端到端兼容占位）

覆盖缺口（规则 Q 诚实标注，未伪造特征）：
    共享 RealASR / local_stt_bridge 只暴露“文本转写”，未暴露 whisper encoder 768 维
    特征提取，也不持有 768→128 投影层。因此 encode/to_brain/audio_to_brain 三个
    特征扩散接口在适配层内为兼容占位：返回与原不可用路径同形的零数组，不构造
    torch 投影、不提取伪特征。这三个方法当前**零外部调用方**（P1038 已核实）；
    若未来需要 768 维听觉特征扩散，应先在共享引擎侧补 encoder 特征 API，再接回。

注册（历史登记，L1 元数据，非运行时装配）：
    configs/common/weights/model_registry.yaml  models.whisper-small
    configs/common/weights/multimodal_weights.yaml  audio: enabled: true, load_mode: bridge

日期: 2026-09-29（初版）；2026-11-18（P1038-七 收敛为薄适配层）
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

logger = logging.getLogger("WhisperASRBridge")

# whisper-small encoder 输出维度（ctranslate2 faster-whisper-small）
WHISPER_ENCODER_DIM = 768
# 全脑听觉区认知矩阵维度（auditory_cortex）
BRAIN_AUDIO_DIM = 128

# model_dir 末段 → RealASR model_size 映射（未命中回退 tiny，与生产 RealASR 默认一致）
_SIZE_ALIASES = {"tiny": "tiny", "base": "base", "small": "small",
                 "medium": "medium", "large": "large",
                 "large-v2": "large-v2", "large-v3": "large-v3"}


def _derive_model_size(model_dir: Optional[str]) -> str:
    if not model_dir:
        return "tiny"
    leaf = str(model_dir).replace("\\", "/").rstrip("/").split("/")[-1].lower()
    return _SIZE_ALIASES.get(leaf, "tiny")


class WhisperASRBridge:
    """bridge 模式：ASR 薄适配层，委托共享 RealASR 引擎（不再独立加载 whisper 权重）"""

    def __init__(
        self,
        model_dir: str = "data/models/whisper/small",
        target_dim: int = BRAIN_AUDIO_DIM,
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "zh",
    ):
        # P382：历史权重路径规范化；适配层内仅作配置描述，不再据此加载模型
        self.model_dir = path_canon.canonicalize(model_dir) if model_dir else model_dir
        self.target_dim = target_dim
        self.device = device
        self.compute_type = compute_type
        self.language = language
        # 兼容保留：原实现持有投影层；适配层不构造 torch 投影（见模块 docstring 覆盖缺口）
        self.projection = None
        self._asr = None  # RealASR 懒加载实例（唯一权重持有方）

    # ── 共享引擎（懒加载，避免构造桥接类即触发模型加载）──────────────
    def _get_asr(self):
        if self._asr is None:
            try:
                from common.L4_1_models.integrations.real_asr_tts_loop import RealASR
                self._asr = RealASR(
                    model_size=_derive_model_size(self.model_dir),
                    device=self.device,
                    compute_type=self.compute_type,
                )
            except Exception as e:  # noqa: BLE001 — L8 自护：引擎不可用不崩
                logger.warning("RealASR 委托引擎初始化失败: %s", e)
                self._asr = None
        return self._asr

    @property
    def available(self) -> bool:
        """引擎是否可用（懒探测，不强制加载）。"""
        asr = self._get_asr()
        return bool(asr is not None and asr.available)

    # ── ASR 接口（VoiceConversationLoop 兼容，委托 RealASR）─────
    def transcribe(self, audio_path: str, language: Optional[str] = None) -> Dict[str, Any]:
        """音频文件 → 文本（委托共享 RealASR 转写）。

        返回契约对齐原桥接类：{"text", "language", "duration"}；
        失败：{"text": "", "error": ...}。RealASR 的额外字段（segments/source）保留透传。
        """
        asr = self._get_asr()
        if asr is None:
            return {"text": "", "error": "ASR 引擎不可用"}
        try:
            result = asr.transcribe(audio_path, language=language or self.language)
        except Exception as e:  # noqa: BLE001
            logger.warning("转写失败: %s", e)
            return {"text": "", "error": str(e)}

        if "error" in result and not result.get("text"):
            return {"text": "", "error": result.get("error", "ASR 不可用")}
        return {
            "text": result.get("text", ""),
            "language": result.get("language", language or self.language),
            "duration": result.get("duration", 0.0),
            "segments": result.get("segments", []),
            "source": result.get("source", "RealASR"),
        }

    # ── 特征桥接（兼容占位；共享引擎未覆盖 encoder 特征 API）────
    def encode(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """whisper encoder 特征 [T, 768] 兼容占位。

        共享 RealASR 不暴露 encoder 特征提取；按原不可用路径返回同形零数组，
        不加载模型、不伪造特征（见模块 docstring 覆盖缺口）。
        """
        return np.zeros((1, WHISPER_ENCODER_DIM), dtype=np.float32)

    def to_brain(self, encoder_output: np.ndarray) -> np.ndarray:
        """768 → 128 投影兼容占位：适配层不持有投影层，返回同形零数组。"""
        if encoder_output is None or len(encoder_output) == 0:
            return np.zeros((1, self.target_dim), dtype=np.float32)
        return np.zeros((1, self.target_dim), dtype=np.float32)

    def audio_to_brain(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """端到端兼容占位：音频 → 全脑 128 维特征（当前为零数组，见覆盖缺口）。"""
        return self.to_brain(np.zeros((1, WHISPER_ENCODER_DIM), dtype=np.float32))

    # ── 状态 ────────────────────────────────────────────────
    def get_status(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "model_dir": self.model_dir,
            "encoder_dim": WHISPER_ENCODER_DIM,
            "brain_dim": self.target_dim,
            "device": self.device,
            "compute_type": self.compute_type,
            "language": self.language,
            "engine": "RealASR(local_stt_bridge 单例 + faster_whisper 兜底)",
            "feature_diffusion": "unavailable_delegate_gap",  # 768 特征扩散未覆盖，见 docstring
        }


__all__ = ["WhisperASRBridge", "WHISPER_ENCODER_DIM", "BRAIN_AUDIO_DIM"]

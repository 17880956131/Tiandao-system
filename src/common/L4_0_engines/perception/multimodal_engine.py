# -*- coding: utf-8 -*-
"""
多模态感知引擎 — 全脑模型感知入口

整合听觉、视觉、传感器数据，实现TrainableComponent接口，
由WholeBrainTrainingEngine统一调度。

架构：
  传感器（摄像头/麦克风）→ UnifiedMultimodalEncoder（已有，非重复实现）→ 多模态特征 → 全脑模型
  ASR/TTS闭环 → 语言区域 → 认知意识矩阵

遵循P145规则：通过核心扩展点接入，不创建独立训练器。
遵循P146规则：不重复实现，复用项目已有的UnifiedMultimodalEncoder。
"""
from __future__ import annotations

import logging
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # [P726] loss 改造用 F.mse_loss——原文件漏导入（NameError 实证）

from common.L3_0_base.base.trainer.trainable_component import (
    TrainableComponent,
    TrainStepResult,
    ComponentTrainConfig,
)

_logger = logging.getLogger("MultimodalPerceptionEngine")


class MultimodalFusionLayer(nn.Module):
    """多模态融合层 — 可训练的特征融合（复用UnifiedMultimodalEncoder的输出）

    注意：视觉/音频编码复用项目已有的UnifiedMultimodalEncoder，
    本层只负责多模态特征的可训练融合，不重复实现编码器。
    """

    def __init__(self, feature_dim: int = 256):
        super().__init__()
        self.feature_dim = feature_dim
        # 可训练融合：视觉+音频+文本 → 统一特征
        self.fusion = nn.Sequential(
            nn.Linear(feature_dim * 3, feature_dim * 2),
            nn.GELU(),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim),
        )

    def forward(self, vision_feat: Optional[torch.Tensor] = None,
                audio_feat: Optional[torch.Tensor] = None,
                text_feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        """多模态特征融合

        [禁假] None 模态 = 该模态无真实数据（调用方已标记），用零占位保持结构、
        但真实模态由调用方 modality_mask 显式标记——零占位不参与训练目标（_encs 过滤）。
        """
        ref = next((t for t in (vision_feat, audio_feat, text_feat) if t is not None), None)
        if ref is None:
            raise RuntimeError("[禁假] 融合层收到全 None 模态——无任何真实数据，拒绝零融合冒充")
        if vision_feat is None:
            vision_feat = torch.zeros(1, self.feature_dim, device=ref.device, dtype=ref.dtype)
        if audio_feat is None:
            audio_feat = torch.zeros(1, self.feature_dim, device=ref.device, dtype=ref.dtype)
        if text_feat is None:
            text_feat = torch.zeros_like(vision_feat)
        combined = torch.cat([vision_feat, audio_feat, text_feat], dim=-1)
        return self.fusion(combined)


class MultimodalPerceptionEngine(nn.Module):
    """多模态感知引擎 — 全脑模型感知入口

    整合：
    - 传感器桥接（摄像头/麦克风）
    - ASR语音识别（faster_whisper）
    - TTS语音合成（pyttsx3）
    - 听觉认知管道
    - UnifiedMultimodalEncoder（项目已有，复用非重复）
    - 可训练多模态融合层

    实现TrainableComponent接口，由WholeBrainTrainingEngine统一调度。
    """

    def __init__(self, feature_dim: int = 256):
        super().__init__()
        self.feature_dim = feature_dim

        # 可训练融合层（唯一新增的可训练组件）
        self.fusion_layer = MultimodalFusionLayer(feature_dim=feature_dim)
        # [P726] 重建型自监督头：fused → 投影回输入编码维（数据依赖损失，
        # 替代原 fused.pow(2).mean() 常量目标——见 train_step）
        self._recon_head = nn.Linear(feature_dim, feature_dim)

        # 训练配置
        self._train_config = ComponentTrainConfig(
            name="multimodal_perception",
            enabled=True,
            learning_rate=1e-4,
            weight_decay=1e-5,
            freeze=False,
            grad_clip=1.0,
            loss_weight=0.5,
        )

        # 懒加载外部组件
        self._unified_encoder = None  # 项目已有的UnifiedMultimodalEncoder
        self._asr = None
        self._tts = None
        self._audio_pipeline = None
        self._components_initialized = False

    def _init_components(self):
        """懒加载外部组件（ASR/TTS/听觉管道/统一编码器）"""
        if self._components_initialized:
            return
        try:
            # 复用项目已有的UnifiedMultimodalEncoder（P146：不重复实现）
            from common.L4_1_models.integrations.unified_multimodal_encoder import get_unified_encoder
            self._unified_encoder = get_unified_encoder(latent_dim=self.feature_dim)
            _logger.info("UnifiedMultimodalEncoder加载成功（复用已有实现）")
        except Exception as e:
            _logger.debug("UnifiedMultimodalEncoder加载失败: %s", e)

        try:
            from common.L4_1_models.integrations.real_asr_tts_loop import RealASR, RealTTS
            self._asr = RealASR()
            self._tts = RealTTS()
        except Exception as e:
            _logger.debug("ASR/TTS初始化失败: %s", e)

        try:
            from common.L4_0_engines.audio.acoustic.pipeline import AudioCognitivePipeline
            self._audio_pipeline = AudioCognitivePipeline()
        except Exception as e:
            _logger.debug("听觉认知管道初始化失败: %s", e)

        self._components_initialized = True

    def _encode_vision(self, image: np.ndarray) -> Optional[torch.Tensor]:
        """使用UnifiedMultimodalEncoder编码视觉（复用已有实现）

        [禁假] 无输入/编码失败 → 返回 None（不产 zeros 冒充特征），调用方跳过该模态。
        """
        if image is None or self._unified_encoder is None:
            return None
        try:
            feat_np = self._unified_encoder.encode_vision(image)
            return torch.from_numpy(feat_np).float().unsqueeze(0)
        except Exception as e:
            _logger.debug("[禁假] 视觉编码失败（跳过不产假）: %s", e)
            return None

    def _encode_audio(self, audio: np.ndarray) -> Optional[torch.Tensor]:
        """使用UnifiedMultimodalEncoder编码音频（复用已有实现）

        [禁假] 无输入/编码失败 → 返回 None（不产 zeros 冒充特征），调用方跳过该模态。
        """
        if audio is None or len(audio) == 0 or self._unified_encoder is None:
            return None
        try:
            feat_np = self._unified_encoder.encode_audio(audio)
            return torch.from_numpy(feat_np).float().unsqueeze(0)
        except Exception as e:
            _logger.debug("[禁假] 音频编码失败（跳过不产假）: %s", e)
            return None

    def perceive(self, include_vision: bool = True, include_audio: bool = True,
                 text: Optional[str] = None) -> Dict[str, Any]:
        """执行多模态感知

        Args:
            include_vision: 是否采集摄像头
            include_audio: 是否采集麦克风
            text: 可选文本输入（来自语言区域）

        Returns:
            感知结果字典，包含各模态特征和原始数据
        """
        self._init_components()
        result = {
            "vision_frame": None,
            "audio_data": None,
            "vision_feature": None,
            "audio_feature": None,
            "audio_cognitive_state": None,
            "asr_text": None,
            "fused_feature": None,
            "timestamp": None,
            "encoder_used": "UnifiedMultimodalEncoder" if self._unified_encoder else "fallback",
        }

        # 采集传感器数据
        try:
            from whole_brain.sensory_bridge import get_real_sensory
            if include_vision:
                frame = get_real_sensory("vision", camera_id=0)
                result["vision_frame"] = frame
            if include_audio:
                audio = get_real_sensory("audio")
                result["audio_data"] = audio
        except Exception as e:
            _logger.debug("传感器采集失败: %s", e)

        # 视觉编码（复用UnifiedMultimodalEncoder）
        if result["vision_frame"] is not None:
            result["vision_feature"] = self._encode_vision(result["vision_frame"])

        # 听觉编码（复用UnifiedMultimodalEncoder）+ 认知管道
        if result["audio_data"] is not None:
            result["audio_feature"] = self._encode_audio(result["audio_data"])
            if self._audio_pipeline is not None:
                try:
                    audio_feat = result["audio_feature"].numpy().flatten()
                    result["audio_cognitive_state"] = self._audio_pipeline.process(
                        audio_feat, energy=float(np.sqrt(np.mean(result["audio_data"]**2)))
                    )
                except Exception as e:
                    _logger.debug("听觉认知处理失败: %s", e)

        # ASR语音识别
        if result["audio_data"] is not None and self._asr is not None and self._asr._available:
            try:
                import soundfile as sf
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
                    sf.write(f.name, result["audio_data"], 16000)
                    temp_path = f.name
                result["asr_text"] = self._asr.transcribe(temp_path)
                os.unlink(temp_path)
            except Exception as e:
                _logger.debug("ASR识别失败: %s", e)

        # 文本特征（简单编码）
        text_feat = None
        if text and self._unified_encoder is not None:
            try:
                text_feat = self._unified_encoder.encode_semantic_trainable(text).unsqueeze(0)
            except Exception as e:
                _logger.warning("perceive 执行失败: %s", e)
                # [禁假] 文本编码失败 → None（拒绝 randn 噪声冒充文本特征）
                text_feat = None

        # 多模态融合（可训练融合层）——[禁假] 无真实数据模态保持 None，融合层 None-safe
        vision_feat = result.get("vision_feature")
        audio_feat = result.get("audio_feature")
        result["modality_mask"] = {
            "vision": vision_feat is not None,
            "audio": audio_feat is not None,
            "text": text_feat is not None,
        }
        if vision_feat is None and audio_feat is None and text_feat is None:
            # 全模态无真实数据 → 不产融合假特征
            _logger.error("[禁假] 感知调用无任何真实模态输入——fused_feature 置 None（拒绝零融合冒充）")
            result["fused_feature"] = None
        else:
            result["fused_feature"] = self.fusion_layer(vision_feat, audio_feat, text_feat)

        import time
        result["timestamp"] = time.time()
        return result

    def speak(self, text: str) -> Optional[str]:
        """TTS语音合成

        Args:
            text: 要合成的文本

        Returns:
            合成的音频文件路径，失败返回None
        """
        self._init_components()
        if self._tts is None or not self._tts._available:
            return None
        try:
            output_path = self._tts.synthesize(text)
            # 播放音频
            try:
                from whole_brain.sensory_bridge import play_audio
                import soundfile as sf
                audio, sr = sf.read(output_path)
                play_audio(audio, sample_rate=sr, blocking=False)
            except Exception as e:
                _logger.debug("音频播放失败: %s", e)
            return output_path
        except Exception as e:
            _logger.debug("TTS合成失败: %s", e)
            return None

    # ========================================================================
    # TrainableComponent接口实现
    # ========================================================================

    def get_trainable_params(self) -> List[nn.Parameter]:
        """获取可训练参数（只有融合层，编码器复用已有实现）"""
        return [p for p in self.fusion_layer.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        """获取组件名称"""
        return "multimodal_perception"

    def get_default_train_config(self) -> ComponentTrainConfig:
        """获取默认训练配置"""
        return ComponentTrainConfig(
            name="multimodal_perception",
            enabled=True,
            learning_rate=1e-4,
            weight_decay=1e-5,
            freeze=False,
            grad_clip=1.0,
            loss_weight=0.5,
        )

    def get_train_config(self) -> ComponentTrainConfig:
        """获取训练配置"""
        return self._train_config

    def is_trainable(self) -> bool:
        """检查是否可训练"""
        config = self.get_train_config()
        return config.enabled and not config.freeze and len(self.get_trainable_params()) > 0

    def set_train_config(self, config: ComponentTrainConfig):
        """设置训练配置"""
        self._train_config = config

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """执行单步训练

        注意：视觉/音频编码复用UnifiedMultimodalEncoder（推理模式，不训练），
        只有融合层是可训练的。训练目标是学习最优的多模态融合策略。

        Args:
            batch: 包含 images/audio/text 的多模态批次
            global_step: 全局步数

        Returns:
            TrainStepResult
        """
        # [P726 收口] vision 键已定契约为视觉编码特征（P715）；原始图像走 images 键
        # （P726 屏幕 PIL 接入写 images (B,3,H,W) float32，P646 图像契约）。
        # 本组件消费原始图像 → 读 images 并转 encode_vision 所需 (H,W,3)。
        _img = batch.get("images")
        vision = None
        if _img is not None:
            if isinstance(_img, np.ndarray):
                if _img.ndim == 4:
                    vision = _img[0].transpose(1, 2, 0)  # (B,3,H,W)->(H,W,3)
                else:
                    vision = _img
            elif isinstance(_img, torch.Tensor):
                try:
                    vision = _img[0].permute(1, 2, 0).detach().cpu().numpy()
                except Exception as e:
                    _logger.error("train_step 执行失败: %s", e)
                    vision = None
        audio = batch.get("audio")
        text = batch.get("text")

        # [P726] train_step 必须先初始化懒加载编码器——原缺陷：train_step 从不调用
        # _init_components()，_unified_encoder 恒为 None → 编码恒 zeros → 输入编码过滤后
        # encs 空 → loss 恒走降级分支（常量）——P726 探针实证帧A=帧B=0.984758 精确吻合。
        self._init_components()

        # 编码（复用UnifiedMultimodalEncoder，推理模式）——[禁假] 无输入/失败 → None
        vision_feat = self._encode_vision(vision) if vision is not None else None
        audio_feat = self._encode_audio(audio) if audio is not None else None
        text_feat = None
        if text is not None and self._unified_encoder is not None:
            # [P726] text 键类型防御：str 直接语义编码；LongTensor（token id）
            # 无法语义编码 → 跳过（旧代码 `if text` 对多元素 Tensor 有 bool() 歧义）
            try:
                if isinstance(text, torch.Tensor):
                    _logger.debug("[P726] text 键为张量（token id），跳过语义编码")
                elif isinstance(text, (list, tuple)) and text and isinstance(text[0], str):
                    text_feat = self._unified_encoder.encode_semantic_trainable(text[0]).unsqueeze(0)
                elif isinstance(text, str):
                    text_feat = self._unified_encoder.encode_semantic_trainable(text).unsqueeze(0)
            except Exception as e:
                _logger.error("train_step 执行失败: %s", e)

        # 可训练融合
        fused = self.fusion_layer(vision_feat, audio_feat, text_feat)

        # [P726] 重建型自监督（数据依赖）：fused → 重建头 → 对比输入各模态编码
        # 输入编码随真实数据（屏幕帧/音频/文本）变化 → loss 数据依赖 →
        # 真实源接入产生有效梯度（替代原 fused.pow(2).mean() 常量目标）
        _encs = []
        for _e in (vision_feat, audio_feat, text_feat):
            if _e is not None and bool((_e != 0).any().item()):
                _encs.append(_e)
        if _encs:
            _target = torch.stack([e.detach() for e in _encs]).mean(0)
            loss = F.mse_loss(self._recon_head(fused), _target)
        else:
            # [禁假] 无任何有效模态输入 → 本步无真实训练信号。
            # 保留占位 loss（训练循环结构需要），但显式 ERROR 标记——不假装训练有效。
            _logger.error(
                "[禁假] 多模态训练步无有效模态输入（vision=%s audio=%s text=%s）"
                "——loss 为占位非真实训练信号",
                vision is not None, audio is not None, text is not None,
            )
            loss = fused.pow(2).mean()

        metrics = {
            "perception_loss": loss.item(),
            "vision_active": vision is not None,
            "audio_active": audio is not None,
            "encoder_used": "UnifiedMultimodalEncoder" if self._unified_encoder else "fallback",
            "trainable_params": sum(p.numel() for p in self.get_trainable_params()),
        }

        return TrainStepResult(
            loss=loss,
            metrics=metrics,
            auxiliary_losses={},
            hidden_states=fused.detach(),
        )

    def count_parameters(self) -> Dict[str, int]:
        """统计参数量"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "fusion_layer": sum(p.numel() for p in self.fusion_layer.parameters()),
            "note": "编码器复用UnifiedMultimodalEncoder，不重复计算",
        }


# ============================================================================
# 模块级自动注册函数
# ============================================================================

def register_perception_component() -> Optional[MultimodalPerceptionEngine]:
    """自动注册多模态感知组件到全局ComponentRegistry"""
    try:
        from common.L3_0_base.base.trainer.trainable_component import ComponentRegistry

        registry = ComponentRegistry.get_instance()
        existing = registry.get("multimodal_perception")
        if existing is not None:
            _logger.info("多模态感知组件已注册，跳过")
            return existing

        engine = MultimodalPerceptionEngine(feature_dim=256)
        registry.register(engine)
        _logger.info(
            "多模态感知组件已注册: 可训练参数=%s (编码器复用UnifiedMultimodalEncoder)",
            engine.count_parameters()["trainable"],
        )
        return engine

    except Exception as e:
        _logger.error("多模态感知组件注册失败: %s", e)
        return None


# 模块导入时自动注册
import os as _os
if _os.environ.get("TIANDAO_AUTO_REGISTER_PERCEPTION", "1") == "1":
    try:
        register_perception_component()
    except Exception as e:
        _logger.warning("multimodal_engine 执行失败: %s", e)

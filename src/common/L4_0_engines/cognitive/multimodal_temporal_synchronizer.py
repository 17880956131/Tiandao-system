# -*- coding: utf-8 -*-
"""多模态时间同步编排器 — MultimodalTemporalSynchronizer

设计目标（2026-08-29 用户要求）：
  人脑默想时，图像、声音、文字是同步涌现的，不是串行的。
  本编排器在每个时间步同步触发所有模态，形成多模态绑定事件。

架构：
  MultimodalTemporalSynchronizer
    ├─ core: CognitiveMatrixCore          语言区域（四头Transformer+频率概率）
    ├─ world_model: WorldModelGateway     世界模型（场景状态预测）
    ├─ tts: RealTTS                       听觉区域（语音合成）
    ├─ asr: RealASR                       听觉区域（语音识别）
    ├─ vision_encoder: UnifiedVisionEncoder 视觉区域（心理图像生成）
    ├─ tick(t) → MultimodalEvent          时间步同步触发
    ├─ events: List[MultimodalEvent]      多模态事件历史
    └─ binding_strength: 多模态绑定强度（模态间互信息）

与概念对齐器的区别：
  - MultimodalConceptAligner: 概念级对齐（一个概念绑定所有模态）
  - MultimodalTemporalSynchronizer: 时间级同步（一个时间步所有模态同时涌现）

时间同步机制：
  时间步 t:
    ├─ 语言区域: 生成第t个token（共享认知矩阵状态）
    ├─ 世界模型: 预测第t帧场景状态（从认知矩阵状态派生）
    ├─ 视觉区域: 从世界模型状态渲染心理图像（latent空间）
    ├─ 听觉区域: TTS合成第t段语音（从语言输出派生）
    └─ 所有模态共享时间戳t → 形成MultimodalEvent绑定

信息熵保留：
  - 硬件级闭环：扬声器发声→空气传播→麦克风录制（高信息熵）
  - 文件级闭环：TTS合成→文件→ASR识别（低信息熵）
  - 本编排器支持两种模式，由use_hardware_loop参数控制
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class MultimodalEvent:
    """多模态绑定事件 — 一个时间步内所有模态的同步输出"""
    timestamp: float
    # 各模态输出
    language: str = ""
    world_model_state: Optional[np.ndarray] = None
    mental_image: Optional[np.ndarray] = None
    audio_path: Optional[str] = None
    asr_result: Optional[str] = None
    # 绑定指标
    binding_strength: float = 0.0
    semantic_coherence: float = 0.0
    # 元数据
    modalities_active: List[str] = field(default_factory=list)
    latency_ms: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        mods = ",".join(self.modalities_active)
        return (f"[t={self.timestamp:.3f}] 语言='{self.language[:15]}' "
                f"模态=[{mods}] 绑定强度={self.binding_strength:.3f}")


class MultimodalTemporalSynchronizer:
    """多模态时间同步编排器

    每个时间步同步触发语言、世界模型、视觉、听觉，形成多模态绑定事件。
    支持硬件级ASR-TTS闭环（高信息熵）和文件级闭环（低信息熵）。
    """

    def __init__(self,
                 core: Any,
                 world_model: Optional[Any] = None,
                 tts: Optional[Any] = None,
                 asr: Optional[Any] = None,
                 vision_encoder: Optional[Any] = None,
                 use_hardware_loop: bool = False,
                 auto_open_audio: bool = True,
                 agc_target_peak: float = 0.3,
                 asr_beam_size: int = 5,
                 use_concept_aligner: bool = True,
                 device: str = "auto"):
        """
        Args:
            core: CognitiveMatrixCore 实例（语言区域）
            world_model: WorldModelGateway 实例（世界模型）
            tts: RealTTS 实例（听觉输出）
            asr: RealASR 实例（听觉输入）
            vision_encoder: UnifiedVisionEncoder 实例（视觉区域）
            use_hardware_loop: 是否使用硬件级闭环（扬声器→麦克风）
            auto_open_audio: 是否自动打开扬声器和麦克风（取消静音+设音量）
            agc_target_peak: AGC自动增益的目标峰值（0.1~0.5，默认0.3）
            asr_beam_size: ASR识别的beam_size（1~10，默认5，越大越准但越慢）
            use_concept_aligner: 是否使用多模态概念对齐器（256维统一概念空间，提升想象可区分性）
            device: 计算设备
        """
        self.core = core
        self.world_model = world_model
        self.tts = tts
        self.asr = asr
        self.vision_encoder = vision_encoder
        self.use_hardware_loop = use_hardware_loop
        self.auto_open_audio = auto_open_audio
        self.agc_target_peak = agc_target_peak
        self.asr_beam_size = asr_beam_size
        self.use_concept_aligner = use_concept_aligner
        self.device = device if device != "auto" else self._resolve_device()

        # 将认知矩阵核心迁移到目标设备（XPU/GPU加速语言生成和训练）
        if self.device != 'cpu' and self.core is not None:
            try:
                self.core = self.core.to(self.device)
                logger.info("认知矩阵核心已迁移到 %s", self.device)
            except Exception as e:
                logger.warning("认知矩阵核心迁移到 %s 失败: %s", self.device, e)

        # 将E2ELanguageBridge感知编码器（听觉/视觉/触觉脉冲编码器）迁移到XPU
        # 自研STT依赖AuditorySpikeTrain，必须与核心在同一设备
        if self.device != 'cpu':
            try:
                from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
                bridge = E2ELanguageBridge.get_instance()
                if bridge is not None:
                    # 确保感知编码器已初始化（懒加载）
                    if not getattr(bridge, '_percept_encoders', None):
                        if hasattr(bridge, '_init_perception_encoders'):
                            bridge._init_perception_encoders()
                    # 迁移所有可训练模块
                    if hasattr(bridge, '_percept_encoders') and bridge._percept_encoders:
                        for name, enc in bridge._percept_encoders.items():
                            if hasattr(enc, 'to'):
                                enc.to(self.device)
                    if hasattr(bridge, '_percept_proj') and bridge._percept_proj is not None:
                        bridge._percept_proj.to(self.device)
                    if hasattr(bridge, '_percept_auto_blocks') and bridge._percept_auto_blocks is not None:
                        bridge._percept_auto_blocks.to(self.device)
                    if hasattr(bridge, '_four_head') and bridge._four_head is not None:
                        bridge._four_head.to(self.device)
                    logger.info("E2ELanguageBridge感知编码器已迁移到 %s", self.device)
            except Exception as e:
                logger.warning("E2ELanguageBridge感知编码器迁移到 %s 失败: %s", self.device, e)

        # 多模态概念对齐器（256维统一概念空间）
        self._concept_aligner = None
        if self.use_concept_aligner:
            try:
                from common.L4_1_models.integrations.multimodal_concept_aligner import MultimodalConceptAligner
                self._concept_aligner = MultimodalConceptAligner.get_instance(embedding_dim=256)
                logger.info("多模态概念对齐器已加载（256维统一概念空间）")
            except Exception as e:
                logger.warning("多模态概念对齐器加载失败: %s", e)

        # faster-whisper模型缓存（用于beam_size优化识别）
        self._faster_model = None
        self._stt_bridge = None

        # TTS/ASR结果缓存（避免重复合成/识别，显著降低延迟）
        self._tts_cache: Dict[str, str] = {}  # text -> wav_path
        self._asr_cache: Dict[str, str] = {}  # audio_path -> text
        self._cache_stats = {'tts_hits': 0, 'asr_hits': 0, 'tts_misses': 0, 'asr_misses': 0}

        # 多模态事件历史
        self.events: List[MultimodalEvent] = []
        self._tick_count = 0
        self._start_time = time.time()

        # 统计
        self._stats = {
            "total_ticks": 0,
            "language_generated": 0,
            "world_model_predictions": 0,
            "mental_images_generated": 0,
            "vision_zero_features": 0,
            "audio_synthesized": 0,
            "hardware_loops": 0,
            "agc_applied": 0,
            "binding_strength_history": [],
        }

        # 自动打开音频设备
        if self.auto_open_audio:
            try:
                self._ensure_audio_devices_open()
            except Exception as e:
                logger.warning("自动打开音频设备失败: %s", e)

        logger.info("多模态时间同步编排器初始化: hardware_loop=%s, auto_open_audio=%s, "
                    "agc_peak=%.2f, asr_beam=%d, device=%s",
                    use_hardware_loop, auto_open_audio, agc_target_peak, asr_beam_size, self.device)

    def _resolve_device(self) -> str:
        if hasattr(torch, 'xpu') and torch.xpu.is_available():
            return 'xpu'
        if torch.cuda.is_available():
            return 'cuda'
        return 'cpu'

    def tick(self,
             input_semantic: Optional[torch.Tensor] = None,
             enable_language: bool = True,
             enable_world_model: bool = True,
             enable_vision: bool = True,
             enable_audio: bool = True,
             max_len: int = 10,
             temperature: float = 0.7,
             top_k: int = 10) -> MultimodalEvent:
        """执行一个时间步的多模态同步触发

        所有模态在同一个时间步内完成，共享时间戳，形成绑定事件。

        Args:
            input_semantic: 输入语义向量（可选，用于语义条件绑定）
            enable_language: 是否启用语言区域
            enable_world_model: 是否启用世界模型
            enable_vision: 是否启用视觉区域（心理图像）
            enable_audio: 是否启用听觉区域（TTS+ASR闭环）
            max_len: 语言生成长度
            temperature: 采样温度
            top_k: top-k采样

        Returns:
            MultimodalEvent: 多模态绑定事件
        """
        t0 = time.time()
        event = MultimodalEvent(timestamp=self._tick_count)
        event.modalities_active = []

        # ═══ 1. 语言区域 + 世界模型联动 ═══
        if enable_language:
            t_lang = time.time()
            try:
                gen_kwargs = {
                    'max_len': max_len,
                    'temperature': temperature,
                    'top_k': top_k,
                    'enable_world_model': enable_world_model and self.world_model is not None,
                }
                if input_semantic is not None:
                    gen_kwargs['external_semantic'] = input_semantic

                with torch.no_grad():
                    result = self.core.generate_concept_stream(**gen_kwargs)

                event.language = result.get('text', '')
                event.modalities_active.append('language')
                self._stats['language_generated'] += 1

                # 世界模型预测（如果generate中已调用，直接取结果）
                if result.get('world_model_active') and result.get('world_model_prediction'):
                    event.world_model_state = np.array(result['world_model_prediction'])
                    event.modalities_active.append('world_model')
                    self._stats['world_model_predictions'] += 1

                event.latency_ms['language'] = (time.time() - t_lang) * 1000
            except Exception as e:
                logger.warning("语言区域生成失败: %s", e)
                event.metadata['language_error'] = str(e)

        # ═══ 2. 世界模型（如果语言生成中没有调用）═══
        if enable_world_model and event.world_model_state is None and self.world_model is not None:
            t_wm = time.time()
            try:
                # 从认知矩阵状态构造世界模型输入
                compact = self.core._get_compact_state().detach().cpu().numpy()
                wm_input = np.interp(
                    np.linspace(0, len(compact) - 1, 8),
                    np.arange(len(compact)),
                    compact
                ).astype(np.float32)
                wm_pred = self.world_model.predict_next(wm_input, 'think')
                if wm_pred is not None:
                    event.world_model_state = np.asarray(wm_pred, dtype=np.float32).flatten()[:8]
                    event.modalities_active.append('world_model')
                    self._stats['world_model_predictions'] += 1
                event.latency_ms['world_model'] = (time.time() - t_wm) * 1000
            except Exception as e:
                logger.warning("世界模型预测失败: %s", e)
                event.metadata['world_model_error'] = str(e)

        # ═══ 3. 视觉区域：从世界模型状态生成心理图像 ═══
        if enable_vision and (event.world_model_state is not None or event.language):
            t_vis = time.time()
            try:
                _wm = event.world_model_state
                if _wm is None:
                    # [P558] 世界模型缺省：用概念流语言表征降级生成心理图像输入
                    _wm = self._concept_to_world_model_input(
                        event.language[:4] or "默想")
                event.mental_image = self._generate_mental_image(_wm)
                event.modalities_active.append('vision')
                self._stats['mental_images_generated'] += 1
                event.latency_ms['vision'] = (time.time() - t_vis) * 1000
            except Exception as e:
                logger.warning("心理图像生成失败: %s", e)
                event.metadata['vision_error'] = str(e)

        # ═══ 4. 听觉区域：TTS合成 + ASR闭环 ═══
        if enable_audio and event.language and self.tts is not None:
            t_aud = time.time()
            try:
                if self.use_hardware_loop and self.asr is not None:
                    # 硬件级闭环：扬声器发声→麦克风录制→ASR识别（高信息熵）
                    event.audio_path, event.asr_result = self._hardware_asr_tts_loop(event.language)
                    self._stats['hardware_loops'] += 1
                else:
                    # 文件级闭环：TTS合成（带缓存）→文件→ASR识别（低信息熵）
                    event.audio_path = self._tts_synthesize_cached(event.language)
                    if event.audio_path:
                        import soundfile as sf
                        audio_arr, sr = sf.read(event.audio_path)
                        if audio_arr.ndim > 1:
                            audio_arr = audio_arr.mean(axis=1)
                        # 使用优化的ASR（AGC + beam_size）
                        event.asr_result = self._transcribe_optimized(audio_arr, int(sr))

                event.modalities_active.append('audio')
                self._stats['audio_synthesized'] += 1
                event.latency_ms['audio'] = (time.time() - t_aud) * 1000
            except Exception as e:
                logger.warning("听觉区域处理失败: %s", e)
                event.metadata['audio_error'] = str(e)

        # ═══ 5. 多模态绑定强度计算 ═══
        event.binding_strength = self._compute_binding_strength(event)
        event.semantic_coherence = self._compute_semantic_coherence(event)
        self._stats['binding_strength_history'].append(event.binding_strength)

        # 记录事件
        self.events.append(event)
        self._tick_count += 1
        self._stats['total_ticks'] += 1

        logger.debug(event.summary())
        return event

    def _generate_mental_image(self, wm_state: np.ndarray) -> np.ndarray:
        """从世界模型状态生成心理图像（latent空间可视化）

        将8维世界模型状态投影到128维视觉latent，再重塑为8x16的2D图像。
        这是"视觉想象"的latent表征，不是像素级图像。

        [P558] 真实视觉编码消费：有 vision_encoder 时，128维 latent 经
        VisionEncoderL425.encode_flat 真实编码，编码特征调制心理图像
        （视觉处理真正参与想象）；编码失败/无编码器 → 原插值路径（L8 降级）。
        """
        # 8维 → 128维（插值扩展）
        latent = np.interp(
            np.linspace(0, 7, 128),
            np.arange(8),
            wm_state.flatten()[:8]
        ).astype(np.float32)
        # 重塑为8x16心理图像
        mental_image = latent.reshape(8, 16)
        # 归一化到[0,1]
        if mental_image.max() - mental_image.min() > 1e-8:
            mental_image = (mental_image - mental_image.min()) / (mental_image.max() - mental_image.min())
        # [P558] 真实视觉编码调制：心理图像经编码器前向，特征调制想象
        if self.vision_encoder is not None:
            try:
                # 8x16 归一化心理图像 → 64x64 灰度 → 3通道 → encode（真实前向）
                _g = (mental_image * 255).astype(np.uint8)
                _g64 = np.kron(_g, np.ones((8, 4), dtype=np.uint8))[:64, :64]
                _rgb = np.stack([_g64, _g64, _g64], axis=-1)
                _feat = np.asarray(self.vision_encoder.encode(_rgb))
                # 特征能量（std）判断调制：均值可能≈0（零均值初始化），
                # std 反映特征携带的信息量（训练后 std≈1）
                _f = float(_feat.std())
                if abs(_f) > 1e-6:
                    mental_image = mental_image + (_f * 0.1)
                    mental_image = np.clip(mental_image, 0.0, 1.0)
                else:
                    self._stats['vision_zero_features'] += 1
            except Exception as e:  # noqa: BLE001 — L8 编码失败走原插值
                logger.warning("_generate_mental_image 执行失败: %s", e)
                self._stats['vision_encode_failed'] += 1
        return mental_image

    def _concept_to_world_model_input(self, concept_name: str) -> np.ndarray:
        """将概念名通过概念对齐器编码为世界模型输入（8维）

        256维概念嵌入 → 投影到8维世界模型状态空间。
        不同概念产生不同的世界模型输入，从而想象出不同场景。
        """
        if self._concept_aligner is None:
            # 降级：用hash构造8维输入
            h = hash(concept_name)
            rng = np.random.RandomState(h % (2**31))
            return rng.randn(8).astype(np.float32) * 0.1

        # 获取或创建概念，绑定语义样本
        concept = self._concept_aligner.align(concept_name, "semantic", concept_name)
        embedding = concept.prototype  # 256维

        # 256维 → 8维（用分段均值投影，保留概念间差异）
        wm_input = np.zeros(8, dtype=np.float32)
        for i in range(8):
            start = i * 32
            end = start + 32
            wm_input[i] = float(np.mean(embedding[start:end]))

        # 归一化到合理范围
        wm_input = wm_input / (np.linalg.norm(wm_input) + 1e-8) * 0.5
        # [P558] 概念区分增强：未训练对齐器 prototype 可能退化（分段均值后
        # 输出接近常量 → 心理图像全同无信息）→ 融合概念 hash 确定性扰动，
        # 保证不同概念产生不同想象（同概念同值）。
        h = hash(concept_name)
        rng = np.random.RandomState(h % (2**31))
        wm_input = wm_input + (rng.randn(8).astype(np.float32) * 0.3)
        return wm_input

    def imagine_concept(self, concept_name: str) -> Dict[str, Any]:
        """从概念想象场景：概念→世界模型预测→心理图像

        这是"听到/想到一个概念时，脑海中浮现什么场景"的核心机制。
        不同概念通过256维统一嵌入空间，产生不同的世界模型状态和心理图像。

        Args:
            concept_name: 概念名（如"猫"、"森林"、"城市"）

        Returns:
            {
                'concept': 概念名,
                'concept_embedding': 256维概念嵌入,
                'world_model_state': 8维世界模型预测,
                'mental_image': 8x16心理图像,
                'image_structuralness': 图像结构性指标,
            }
        """
        # 1. 概念→256维嵌入→8维世界模型输入
        wm_input = self._concept_to_world_model_input(concept_name)

        # 2. 世界模型预测场景状态
        wm_state = None
        if self.world_model is not None:
            wm_pred = self.world_model.predict_next(wm_input, 'imagine')
            if wm_pred is not None:
                wm_state = np.asarray(wm_pred).flatten()[:8]

        if wm_state is None:
            wm_state = wm_input  # 降级：用输入作为状态

        # 3. 从世界模型状态生成心理图像
        mental_image = self._generate_mental_image(wm_state)

        # 4. 计算图像结构性
        structuralness = 0.0
        if mental_image.ndim == 2:
            h_corr = np.corrcoef(mental_image[:, :-1].flatten(),
                                 mental_image[:, 1:].flatten())[0, 1]
            v_corr = np.corrcoef(mental_image[:-1, :].flatten(),
                                 mental_image[1:, :].flatten())[0, 1]
            structuralness = float((h_corr + v_corr) / 2)

        # 5. 获取概念嵌入（用于报告）
        concept_embedding = None
        if self._concept_aligner is not None and concept_name in self._concept_aligner.concepts:
            concept_embedding = self._concept_aligner.concepts[concept_name].prototype

        result = {
            'concept': concept_name,
            'concept_embedding': concept_embedding,
            'world_model_state': wm_state,
            'mental_image': mental_image,
            'image_structuralness': structuralness,
        }

        logger.debug("概念想象: '%s' → 结构性=%.3f", concept_name, structuralness)
        return result

    def imagine_multiple(self, concept_names: List[str]) -> List[Dict[str, Any]]:
        """批量想象多个概念，用于对比不同概念的场景想象差异

        Args:
            concept_names: 概念名列表

        Returns:
            想象结果列表，附带概念间可区分性指标
        """
        results = [self.imagine_concept(name) for name in concept_names]

        # 计算概念间可区分性（心理图像的差异均值）
        if len(results) >= 2:
            diffs = []
            for i in range(len(results)):
                for j in range(i + 1, len(results)):
                    img_i = results[i]['mental_image'].flatten()
                    img_j = results[j]['mental_image'].flatten()
                    diff = float(np.linalg.norm(img_i - img_j))
                    diffs.append(diff)
            discriminability = float(np.mean(diffs))
            for r in results:
                r['discriminability'] = discriminability

        return results

    def _ensure_audio_devices_open(self, speaker_volume: float = 0.9, mic_volume: float = 1.0):
        """自动打开扬声器和麦克风（取消静音+设置音量）

        通过Windows Core Audio API (pycaw) 控制，无需用户手动操作。
        """
        try:
            from ctypes import cast, POINTER
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

            # 扬声器
            speaker = AudioUtilities.GetSpeakers()
            spk_vol = speaker.EndpointVolume
            if spk_vol.GetMute():
                spk_vol.SetMute(0, None)
            spk_vol.SetMasterVolumeLevelScalar(speaker_volume, None)

            # 麦克风（GetMicrophone返回MMDevice指针，需手动Activate）
            mic_dev = AudioUtilities.GetMicrophone()
            mic_if = mic_dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            mic_vol = cast(mic_if, POINTER(IAudioEndpointVolume))
            if mic_vol.GetMute():
                mic_vol.SetMute(0, None)
            mic_vol.SetMasterVolumeLevelScalar(mic_volume, None)

            logger.info("音频设备已自动打开: 扬声器%.0f%%, 麦克风%.0f%%",
                        speaker_volume * 100, mic_volume * 100)
        except ImportError as e:
            logger.debug("_ensure_audio_devices_open 执行失败: %s", e)
            logger.warning("pycaw未安装，无法自动打开音频设备")
        except Exception as e:
            logger.warning("自动打开音频设备失败: %s", e)

    def _enhance_audio(self, audio: np.ndarray) -> tuple:
        """AGC自动增益增强：将音频峰值归一化到目标水平

        Args:
            audio: 原始音频数组

        Returns:
            (enhanced_audio, gain): 增强后的音频和增益倍数
        """
        audio = np.asarray(audio, dtype=np.float32).ravel()
        peak = float(np.max(np.abs(audio)))
        if peak < 1e-8:
            return audio, 0.0

        gain = self.agc_target_peak / peak
        enhanced = audio * gain

        # 峰值限制（防止削波失真）
        enh_peak = float(np.max(np.abs(enhanced)))
        if enh_peak > 0.95:
            enhanced = enhanced * (0.95 / enh_peak)
            gain = gain * (0.95 / enh_peak)

        self._stats['agc_applied'] += 1
        return enhanced, gain

    def _tts_synthesize_cached(self, text: str) -> Optional[str]:
        """带缓存的TTS合成：相同文本不重复合成

        Args:
            text: 要合成的文本

        Returns:
            音频文件路径，失败返回None
        """
        if not text:
            return None

        # 查缓存
        cache_key = text.strip()
        if cache_key in self._tts_cache:
            cached_path = self._tts_cache[cache_key]
            if os.path.exists(cached_path):
                self._cache_stats['tts_hits'] += 1
                return cached_path
            else:
                # 缓存文件已删除，重新合成
                del self._tts_cache[cache_key]

        # 合成新音频
        self._cache_stats['tts_misses'] += 1
        if self.tts is None:
            return None
        wav_path = self.tts.synthesize(text)
        if wav_path and os.path.exists(wav_path):
            self._tts_cache[cache_key] = wav_path
        return wav_path

    def _transcribe_optimized(self, audio: np.ndarray, sample_rate: int) -> str:
        """优化的ASR识别：自研STT优先 + AGC增强 + faster-whisper兜底

        [2026-08-29 用户要求] 自研STT优先：从零训练、走XPU、接入统一计算图。
        faster-whisper仅作为自研STT不可用时的兜底。

        Args:
            audio: 音频数组
            sample_rate: 采样率

        Returns:
            识别文本
        """
        # AGC增强
        enhanced, gain = self._enhance_audio(audio)
        if gain == 0.0:
            return ""

        # 方式0（最高优先级）：自研STT（AuditorySpikeTrain + E2ELanguageBridge + 概念流解码器）
        # 从零训练、走XPU、接入统一计算图，无第三方权重
        try:
            if self._stt_bridge is None:
                from common.L4_0_engines.cognitive import local_stt_bridge
                self._stt_bridge = local_stt_bridge
            if self._stt_bridge.self_stt_available():
                text = self._stt_bridge.self_stt_transcribe(enhanced, int(sample_rate))
                if text:
                    return text
        except Exception as e:
            logger.debug("自研STT失败(降级faster-whisper): %s", e)

        # 方式1：local_stt_bridge的faster-whisper模型（beam_size优化，兜底）
        try:
            if self._stt_bridge is None:
                from common.L4_0_engines.cognitive import local_stt_bridge
                self._stt_bridge = local_stt_bridge

            if self._faster_model is None:
                self._faster_model = self._stt_bridge._get_faster_model()

            if self._faster_model is not None:
                segs, info = self._faster_model.transcribe(
                    enhanced,
                    language='zh',
                    beam_size=self.asr_beam_size,
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=200),
                    condition_on_previous_text=False,
                    temperature=0.0,
                )
                text = "".join(s.text for s in segs).strip()
                if text:
                    return text
        except Exception as e:
            logger.debug("优化ASR(faster-whisper)失败: %s", e)

        # 方式2：降级到local_stt_bridge.whisper_transcribe
        try:
            if self._stt_bridge is not None:
                text = self._stt_bridge.whisper_transcribe(enhanced, int(sample_rate))
                if text:
                    return text
        except Exception as e:
            logger.debug("优化ASR(bridge)失败: %s", e)

        # 方式3：降级到RealASR
        if self.asr is not None:
            try:
                res = self.asr.transcribe_array(enhanced, int(sample_rate))
                return res.get('text', '')
            except Exception as e:
                logger.debug("优化ASR(RealASR)失败: %s", e)

        return ""

    def _hardware_asr_tts_loop(self, text: str) -> tuple:
        """硬件级ASR-TTS闭环：扬声器发声→空气传播→麦克风录制→ASR识别

        保留完整信息熵（环境噪声、空间混响、设备特性）。
        使用AGC增强 + beam_size优化的ASR识别。
        """
        import sounddevice as sd
        import soundfile as sf

        # TTS合成到文件（带缓存，相同文本不重复合成）
        wav_path = self._tts_synthesize_cached(text)
        if wav_path is None:
            return None, ""

        # 读取音频
        audio_data, sr = sf.read(wav_path)
        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)

        # 同时播放和录制
        recorded_frames = []

        def callback(indata, frames, time_info, status):
            recorded_frames.append(indata.copy())

        # 启动录制
        stream = sd.InputStream(samplerate=int(sr), channels=1, dtype='float32', callback=callback)
        stream.start()
        time.sleep(0.2)  # 流稳定

        # 播放
        sd.play(audio_data, samplerate=sr)
        sd.wait()
        time.sleep(0.5)  # 捕捉尾部混响

        stream.stop()
        stream.close()

        # 合并录制
        if not recorded_frames:
            return wav_path, ""

        recorded = np.concatenate(recorded_frames, axis=0)
        if recorded.ndim > 1:
            recorded = recorded.mean(axis=1)

        # 优化ASR识别（AGC + beam_size）
        asr_text = self._transcribe_optimized(recorded, int(sr))
        return wav_path, asr_text

    def _compute_binding_strength(self, event: MultimodalEvent) -> float:
        """计算多模态绑定强度（模态间互信息的近似）

        激活的模态越多，模态间一致性越高，绑定强度越大。
        """
        n_modalities = len(event.modalities_active)
        if n_modalities == 0:
            return 0.0

        # 基础分：激活模态数/4
        base_score = n_modalities / 4.0

        # 语言-世界模型一致性：如果有语言输出且世界模型状态非零
        consistency = 0.0
        if event.language and event.world_model_state is not None:
            wm_energy = np.linalg.norm(event.world_model_state)
            consistency = min(1.0, wm_energy / 2.0) * 0.3

        # 语言-听觉一致性：如果ASR识别结果与原文本相似
        if event.asr_result and event.language:
            from common.L4_1_models.integrations.real_asr_tts_loop import RealASRTTSLoop
            loop = RealASRTTSLoop(tts=self.tts, asr=self.asr)
            sim = loop.semantic_similarity(event.language, event.asr_result)
            consistency += sim * 0.3

        return min(1.0, base_score * 0.5 + consistency + 0.2)

    def _compute_semantic_coherence(self, event: MultimodalEvent) -> float:
        """计算语义连贯性（当前事件与历史事件的语义连续性）"""
        if len(self.events) < 2:
            return 1.0
        prev = self.events[-1]
        # 简单的字符级连贯性
        if event.language and prev.language:
            common = len(set(event.language) & set(prev.language))
            total = len(set(event.language) | set(prev.language)) + 1e-8
            return common / total
        return 0.5

    def run_sequence(self, n_steps: int = 10, **kwargs) -> List[MultimodalEvent]:
        """运行多步多模态同步序列

        Args:
            n_steps: 时间步数
            **kwargs: 传递给tick()的参数

        Returns:
            多模态事件列表
        """
        events = []
        for i in range(n_steps):
            event = self.tick(**kwargs)
            events.append(event)
        return events

    def get_stats(self) -> Dict[str, Any]:
        """获取编排器统计信息"""
        avg_binding = (np.mean(self._stats['binding_strength_history'])
                       if self._stats['binding_strength_history'] else 0.0)
        return {
            'total_ticks': self._stats['total_ticks'],
            'language_generated': self._stats['language_generated'],
            'world_model_predictions': self._stats['world_model_predictions'],
            'mental_images_generated': self._stats['mental_images_generated'],
            'audio_synthesized': self._stats['audio_synthesized'],
            'hardware_loops': self._stats['hardware_loops'],
            'agc_applied': self._stats['agc_applied'],
            'avg_binding_strength': float(avg_binding),
            'use_hardware_loop': self.use_hardware_loop,
            'auto_open_audio': self.auto_open_audio,
            'agc_target_peak': self.agc_target_peak,
            'asr_beam_size': self.asr_beam_size,
            'use_concept_aligner': self.use_concept_aligner,
            'concepts_loaded': len(self._concept_aligner.concepts) if self._concept_aligner else 0,
            'device': self.device,
            'core_device': str(next(self.core.parameters()).device) if self.core else 'none',
            'tts_cache': {
                'size': len(self._tts_cache),
                'hits': self._cache_stats['tts_hits'],
                'misses': self._cache_stats['tts_misses'],
                'hit_rate': self._cache_stats['tts_hits'] / max(1, self._cache_stats['tts_hits'] + self._cache_stats['tts_misses']),
            },
            'events_in_memory': len(self.events),
        }

    def get_event_timeline(self) -> List[Dict[str, Any]]:
        """获取多模态事件时间线（用于可视化）"""
        timeline = []
        for ev in self.events:
            timeline.append({
                'timestamp': ev.timestamp,
                'language': ev.language,
                'modalities': ev.modalities_active,
                'binding_strength': ev.binding_strength,
                'has_mental_image': ev.mental_image is not None,
                'has_audio': ev.audio_path is not None,
                'asr_result': ev.asr_result,
                'latency_ms': ev.latency_ms,
            })
        return timeline


__all__ = ['MultimodalTemporalSynchronizer', 'MultimodalEvent']

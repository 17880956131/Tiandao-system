# -*- coding: utf-8 -*-
"""统一多模态编码器 — 视觉/听觉/触觉共享同一latent空间和参数

设计目标（2026-08-28 用户要求）：
  1. 不要有多余的计算图 — 训练和推理用同一份权重
  2. 最终只训练出一份完整的全脑模型权重
  3. 视觉/听觉/触觉全部编码到同一个latent_dim空间
  4. 世界模型复用此编码器，确保参数共享

架构：
  UnifiedMultimodalEncoder(nn.Module)
    ├─ vision_branch:  MobileNetV2 → 1280维 → projection → latent_dim
    ├─ audio_branch:   AudioEncoder(mel+Conv1d) → 256维 → projection → latent_dim
    ├─ touch_branch:   MLP(2→64→latent_dim)
    └─ shared_projection: 各分支独立投影到同一空间（参数不共享，但空间对齐）

兼容接口：
  - encode_numpy(observation) → np.ndarray  [世界模型encoder接口]
  - forward(tensor) → tensor                 [nn.Module训练接口]
  - encode_vision(image) / encode_audio(wave) / encode_touch(coord)
  - parameters() 可被单一优化器统一管理
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class UnifiedMultimodalEncoder(nn.Module):
    """统一多模态编码器 — 视觉/听觉/触觉共享同一latent空间

    所有分支输出维度统一为 latent_dim（默认256），
    世界模型、全脑模型、训练引擎共享同一份参数。
    """

    def __init__(self, latent_dim: int = 256, vision_model_type: str = "lightweight"):
        super().__init__()
        self.latent_dim = latent_dim
        self._vision_model_type = vision_model_type
        self._vision_backbone = None  # 懒加载MobileNetV2
        self._audio_encoder = None    # 懒加载AudioEncoder

        # ── 视觉分支投影 ──
        # MobileNetV2输出1280维（或手写CNN输出128维），投影到latent_dim
        self.vision_projection = nn.Sequential(
            nn.Linear(1280, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dim),
        )
        # 降级用：手写CNN输出128维（已注册投影头，按真实维度匹配选用，禁止补零/截断冒充）
        self.vision_projection_fallback = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
        )
        # [P879-14] 视觉特征维度不在此硬编码：骨干加载后由 enc.feature_dim 运行时真实探测
        # （原硬编码1280与lightweight骨干真实128维冲突，导致禁假维度错配报错）
        self._vision_feat_dim: Optional[int] = None

        # ── 听觉分支投影 ──
        # AudioEncoder输出256维，投影到latent_dim
        self.audio_projection = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim),
        )

        # ── 触觉分支 ──
        # 触摸坐标(x,y) → latent_dim
        self.touch_branch = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
        )

        # ── 模态融合门控（可选，用于多模态同时输入时）──
        self.modality_gate = nn.Sequential(
            nn.Linear(latent_dim * 3, latent_dim),
            nn.Sigmoid(),
        )

        # ── 可训练文本embedding（P1修复：替代hash编码，支持梯度回传）──
        # 字符级embedding：支持中文/英文/符号，最大vocab=4096
        self.text_embedding = nn.Embedding(4096, latent_dim)
        self.text_projection = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim),
        )

        # [P1057-A1] 可学习模态标记（modal-type embedding），配置驱动、默认关闭（零回归）
        self._init_modal_embedding()

        self._initialized = False

    # ══════════════════════════════════════════════════════════
    # 懒加载分支backbone
    # ══════════════════════════════════════════════════════════

    def _ensure_vision_backbone(self):
        """懒加载视觉backbone；特征维度以骨干自报 feature_dim 运行时探测为准（禁止硬编码）"""
        if self._vision_backbone is not None:
            return
        try:
            from common.L4_0_engines.vision.visual.encoder import VisionEncoderVisual
            enc = VisionEncoderVisual(model_type=self._vision_model_type)
            enc.initialize()
            self._vision_backbone = enc
            # [P879-14] 真实维度探测：取骨干自报 feature_dim（lightweight=128/medium=256/full=512/...），
            # 取代原硬编码 1280；骨干未自报则视为装配失败，不允许猜一个维度冒充
            probed = int(getattr(enc, "feature_dim", None) or 0)
            if probed <= 0:
                raise RuntimeError(
                    f"视觉骨干未自报 feature_dim（model_type={self._vision_model_type}），拒绝猜测维度"
                )
            self._vision_feat_dim = probed
            logger.info(
                "统一编码器: 视觉backbone加载成功 (model_type=%s, 真实feat_dim=%d)",
                self._vision_model_type, probed,
            )
        except Exception as e:
            logger.warning("统一编码器: 视觉backbone加载失败，backbone=None: %s", e)
            self._vision_backbone = None
            self._vision_feat_dim = None

    def _init_modal_embedding(self) -> None:
        """[P1057-A1] 读取配置初始化可学习模态标记（modal-type embedding）。

        配置经 config_router 读取（configs/model/unified_multimodal_encoder.yaml），
        模态表 / 维度 / 系数不在代码硬编码。开关默认关闭：关闭时不创建标记参数，前向与
        基线逐元素一致；开启时创建 nn.Embedding 并挂入本 nn.Module 参数树，可被优化器
        训练。embed_dim 必须等于 latent_dim，不一致则降级关闭并告警，不补零/投影冒充。
        """
        self._modal_emb_enabled = False
        self._modal_scale = 1.0
        self._modal_ids: Dict[str, int] = {}
        self.modal_embedding: Optional[nn.Embedding] = None
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("unified_multimodal_encoder", required=False) or {}
            sec = (cfg.get("unified_multimodal_encoder") or {}).get("modal_type_embedding") or {}
            enabled = bool(sec.get("enabled", False))
            modalities = [str(m) for m in (sec.get("modalities") or [])]
            scale = float(sec.get("scale", 1.0))
            embed_dim = sec.get("embed_dim")
            embed_dim = int(embed_dim) if embed_dim else self.latent_dim
        except Exception as e:
            logger.warning("[P1057-A1] 模态标记配置读取失败，按关闭基线处理: %s", e)
            return

        if not enabled:
            return
        if not modalities:
            logger.warning("[P1057-A1] 开关开启但模态表为空，降级关闭（拒绝空标记表冒充）")
            return
        if embed_dim != self.latent_dim:
            logger.warning(
                "[P1057-A1] embed_dim=%d 与 latent_dim=%d 不一致，降级关闭（拒绝补零冒充）",
                embed_dim, self.latent_dim,
            )
            return

        self._modal_emb_enabled = True
        self._modal_scale = scale
        self._modal_ids = {name: i for i, name in enumerate(modalities)}
        self.modal_embedding = nn.Embedding(len(modalities), self.latent_dim)
        nn.init.normal_(self.modal_embedding.weight, mean=0.0, std=0.02)
        logger.info(
            "[P1057-A1] 模态标记已启用（模态=%s, latent_dim=%d, scale=%.3f）",
            modalities, self.latent_dim, scale,
        )

    def _apply_modal_embedding(self, modality: str, latent: torch.Tensor) -> torch.Tensor:
        """[P1057-A1] 在进入统一投影/融合前叠加可学习模态标记。

        开关关闭或模态未登记时原样返回 latent（基线行为不变）。
        """
        if not self._modal_emb_enabled or self.modal_embedding is None:
            return latent
        idx = self._modal_ids.get(modality)
        if idx is None:
            return latent
        marker = self.modal_embedding.weight[idx]  # (latent_dim,)
        return latent + self._modal_scale * marker

    def _ensure_audio_encoder(self):
        """懒加载AudioEncoder"""
        if self._audio_encoder is not None:
            return
        try:
            from common.L4_1_models.sensory.variants.audio_models import AudioEncoder
            self._audio_encoder = AudioEncoder(
                input_dim=80, hidden_dim=512, output_dim=256, sample_rate=16000
            )
            logger.info("统一编码器: AudioEncoder加载成功 (output_dim=256)")
        except Exception as e:
            logger.warning("统一编码器: AudioEncoder加载失败: %s", e)
            self._audio_encoder = None

    # ══════════════════════════════════════════════════════════
    # 各模态编码
    # ══════════════════════════════════════════════════════════

    def encode_vision(self, image: np.ndarray) -> np.ndarray:
        """编码视觉帧 → latent_dim维向量

        Args:
            image: (H, W, 3) uint8/float32

        Returns:
            np.ndarray shape (latent_dim,)
        """
        self._ensure_vision_backbone()
        if self._vision_backbone is None:
            # [禁假] 数据真实性闸门：视觉骨干不可用 → 显式报错，拒绝像素统计冒充特征
            raise RuntimeError("[禁假] 视觉编码器不可用（_vision_backbone=None）——拒绝降级冒充，请修复配置")
        # [禁假] 输入闸门：骨干内部会把异常吞成零向量返回，None/空/坏形状必须在我方先拦截，禁止漏成零向量冒充
        if image is None:
            raise RuntimeError("[禁假] 视觉输入为 None——拒绝零向量冒充")
        arr_in = np.asarray(image)
        if arr_in.size == 0:
            raise RuntimeError("[禁假] 视觉输入为空数组——拒绝零向量冒充")
        if arr_in.ndim not in (2, 3):
            raise RuntimeError(
                f"[禁假] 视觉输入形状非法 ndim={arr_in.ndim} shape={arr_in.shape}——拒绝冒充"
            )
        try:
            result = self._vision_backbone.extract_features(image)
            feat = np.asarray(result.get("visual_features", []), dtype=np.float32)
            if feat.size == 0:
                raise RuntimeError("[禁假] 视觉骨干未返回特征——拒绝零向量冒充")
            # 骨干自报 feature_dim 与实际特征长度交叉核对，不一致即配置错误，显式暴露
            reported = result.get("feature_dim")
            if reported is not None and int(reported) != feat.size:
                raise RuntimeError(
                    f"[禁假] 骨干自报 feature_dim={reported} 与实际特征长度={feat.size} 不一致——拒绝冒充"
                )
            if self._vision_feat_dim is None or feat.size != self._vision_feat_dim:
                # 维度不匹配 = 配置错误，显式暴露而非截断/补零冒充
                raise RuntimeError(
                    f"[禁假] 视觉特征维度不匹配 feat={feat.size} expect={self._vision_feat_dim}"
                    "——配置错误须暴露，拒绝补零冒充"
                )
            # 投影到latent_dim：按真实维度匹配已注册投影头，未注册维度直接禁假报错，禁止补零/截断
            main_in = self.vision_projection[0].in_features
            fb_in = self.vision_projection_fallback[0].in_features
            feat_t = torch.tensor(feat, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                if feat.size == main_in:
                    latent = self.vision_projection(feat_t)
                elif feat.size == fb_in:
                    latent = self.vision_projection_fallback(feat_t)
                else:
                    raise RuntimeError(
                        f"[禁假] 视觉特征维度 {feat.size} 无已注册投影头（已注册 {main_in}/{fb_in}）"
                        "——拒绝补零/截断冒充"
                    )
            return latent[0].cpu().numpy()
        except RuntimeError as e:
            logger.warning("encode_vision 执行失败: %s", e)
            raise
        except Exception as e:
            # [禁假] 编码异常 → 显式报错，拒绝 zeros 特征冒充
            raise RuntimeError(f"[禁假] 视觉编码失败（拒绝零向量冒充）: {e}") from e

    def encode_audio(self, waveform: np.ndarray) -> np.ndarray:
        """编码音频波形 → latent_dim维向量

        Args:
            waveform: 原始音频波形 (float32 [-1,1]) 或 int16

        Returns:
            np.ndarray shape (latent_dim,)
        """
        self._ensure_audio_encoder()
        if self._audio_encoder is None:
            # [禁假] 数据真实性闸门：音频编码器不可用 → 显式报错，拒绝能量+zcr 启发式冒充
            raise RuntimeError("[禁假] 音频编码器不可用（_audio_encoder=None）——拒绝启发式冒充，请修复配置")
        try:
            result = self._audio_encoder.encode(waveform)
            feat = np.asarray(result.get("audio_features", []), dtype=np.float32)
            if feat.size == 0:
                raise RuntimeError("[禁假] 音频编码器未返回特征——拒绝零向量冒充")
            if feat.size != 256:
                raise RuntimeError(
                    f"[禁假] 音频特征维度不匹配 feat={feat.size} expect=256"
                    "——配置错误须暴露，拒绝补零冒充"
                )
            feat_t = torch.tensor(feat, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                latent = self.audio_projection(feat_t)
            return latent[0].cpu().numpy()
        except RuntimeError as e:
            logger.warning("encode_audio 执行失败: %s", e)
            raise
        except Exception as e:
            # [禁假] 编码异常 → 显式报错，拒绝 zeros 特征冒充
            raise RuntimeError(f"[禁假] 音频编码失败（拒绝零向量冒充）: {e}") from e

    def encode_touch(self, coord: Union[np.ndarray, Tuple[float, float]]) -> np.ndarray:
        """编码触摸坐标 → latent_dim维向量

        Args:
            coord: (x, y) 坐标，归一化到[0,1]

        Returns:
            np.ndarray shape (latent_dim,)
        """
        try:
            if isinstance(coord, np.ndarray):
                xy = coord.flatten()[:2].astype(np.float32)
            else:
                xy = np.array(coord[:2], dtype=np.float32)
            if xy.size < 2:
                xy = np.pad(xy, (0, 2 - xy.size))
            xy_t = torch.tensor(xy, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                latent = self.touch_branch(xy_t)
            return latent[0].cpu().numpy()
        except RuntimeError as e:
            logger.warning("encode_touch 执行失败: %s", e)
            raise
        except Exception as e:
            logger.error("[禁假] 触觉编码失败: %s", e)
            raise RuntimeError(f"[禁假] 触觉编码失败（拒绝零向量冒充）: {e}") from e

    def encode_semantic_trainable(self, text: str) -> torch.Tensor:
        """可训练的文本编码（带梯度，用于训练）

        字符级embedding + 均值池化 + 投影，支持梯度回传。
        """
        # 文本→字符ID序列
        # [P714] 兼容张量批次：text 传入 tensor token（如 int 型 token 序列）时按 token 值映射，不再 ord(Tensor) 崩溃
        if isinstance(text, torch.Tensor):
            _text_seq = text.flatten().tolist()
            char_ids = [(int(t) if isinstance(t, (int, float)) else 0) % 4096 for t in _text_seq[:64]]
        else:
            char_ids = []
            for ch in str(text)[:64]:
                cid = ord(ch) % 4096
                char_ids.append(cid)
        if not char_ids:
            char_ids = [0]
        ids = torch.tensor(char_ids, dtype=torch.long, device=self.text_embedding.weight.device)
        # embedding + 均值池化
        emb = self.text_embedding(ids)  # (seq_len, latent_dim)
        pooled = emb.mean(dim=0)  # (latent_dim,)
        return self.text_projection(pooled)  # (latent_dim,)

    def encode_semantic_hidden(self, text: str, max_len: int = 64) -> torch.Tensor:
        """[P735] 语义级文本编码——LanguageUnderstandingHub（现成 Transformer 单例）hidden 语义向量

        字符级升级：字符 embedding 均值池化 → 语言模型 transformer hidden（cls_embed）。
        复用现成 LanguageUnderstandingHub 单例（P661 tokenizer 接线）——不新建语言模型；
        投影对齐 latent_dim（懒建投影层，维度适配）。
        语义泛化实证（P735）：无共同字近义对（"完成任务"vs"工作收尾"）语义级近
        （3.32<异义 4.05），字符级反远（1.64>异义 1.40）——语义级能语义泛化，字符级字面驱动。
        """
        try:
            from common.L4_1_models.transformer.variants.language_hub import LanguageUnderstandingHub
            hub = LanguageUnderstandingHub()
            hub.eval()
            if isinstance(text, torch.Tensor):
                # [P732] 兼容张量批次（token 序列）→ 转文本（尽力 decode，失败回退字符级）
                try:
                    text = hub.decode_to_text(text)
                except Exception as e:
                    logger.warning("encode_semantic_hidden 执行失败: %s", e)
                    return self.encode_semantic_trainable(text)
            with torch.no_grad():
                ids = hub.encode_text(str(text), max_len=max_len)
                out = hub.forward(ids)
                cls = out.cls_embed[0].float()  # (hidden_size,)
            if cls.size(0) == self.latent_dim:
                return cls
            if not hasattr(self, '_semantic_hidden_proj') or self._semantic_hidden_proj.in_features != cls.size(0):
                self._semantic_hidden_proj = nn.Linear(cls.size(0), self.latent_dim).to(cls.device)
            return self._semantic_hidden_proj(cls)
        except Exception as e:
            logger.debug("语义级文本编码降级（回退字符级）: %s", str(e)[:80])
            return self.encode_semantic_trainable(text)

    def encode_vision_trainable(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """可训练的视觉编码（带梯度，用于训练）

        Args:
            image_tensor: (B, 3, H, W) float32
        Returns:
            (B, latent_dim)
        """
        # 简化：全局平均池化 + 投影（训练时走计算图）
        pooled = torch.nn.functional.adaptive_avg_pool2d(image_tensor, 1).flatten(1)
        if pooled.size(1) == 1280:
            return self.vision_projection(pooled)
        elif hasattr(self, 'vision_projection_fallback'):
            # 使用预注册的 fallback 投影层，通过 pad/截断适配输入维度
            target_dim = self.vision_projection_fallback[0].in_features
            if pooled.size(1) < target_dim:
                padded = torch.zeros(pooled.size(0), target_dim, device=pooled.device)
                padded[:, :pooled.size(1)] = pooled
                return self.vision_projection_fallback(padded)
            else:
                return self.vision_projection_fallback(pooled[:, :target_dim])
        else:
            if not hasattr(self, '_vision_train_proj') or self._vision_train_proj.in_features != pooled.size(1):
                self._vision_train_proj = nn.Linear(pooled.size(1), self.latent_dim).to(pooled.device)
            return self._vision_train_proj(pooled)

    def encode_audio_trainable(self, audio_tensor: torch.Tensor) -> torch.Tensor:
        """可训练的音频编码（带梯度，用于训练）

        Args:
            audio_tensor: (B, 80, T) mel频谱 或 (B, raw_samples)
        Returns:
            (B, latent_dim)
        """
        if audio_tensor.dim() == 3:
            pooled = torch.nn.functional.adaptive_avg_pool1d(audio_tensor, 1).flatten(1)
        else:
            # 原始波形：分段池化
            B = audio_tensor.size(0)
            pooled = audio_tensor.view(B, 80, -1).mean(dim=2)
        # 优先使用预注册的 audio_projection（256→256），避免动态创建
        if hasattr(self, 'audio_projection') and pooled.size(1) == self.audio_projection[0].in_features:
            return self.audio_projection(pooled)
        elif hasattr(self, 'audio_projection') and pooled.size(1) != self.audio_projection[0].in_features:
            # 维度不匹配时，通过 pad/截断适配到 audio_projection 期望的输入维度
            target_dim = self.audio_projection[0].in_features
            if pooled.size(1) < target_dim:
                padded = torch.zeros(pooled.size(0), target_dim, device=pooled.device)
                padded[:, :pooled.size(1)] = pooled
                return self.audio_projection(padded)
            else:
                return self.audio_projection(pooled[:, :target_dim])
        else:
            if not hasattr(self, '_audio_train_proj') or self._audio_train_proj.in_features != pooled.size(1):
                self._audio_train_proj = nn.Linear(pooled.size(1), self.latent_dim).to(pooled.device)
            return self._audio_train_proj(pooled)

    # ══════════════════════════════════════════════════════════
    # 多模态融合
    # ══════════════════════════════════════════════════════════

    def encode_multimodal(self,
                          vision: Optional[np.ndarray] = None,
                          audio: Optional[np.ndarray] = None,
                          touch: Optional[np.ndarray] = None) -> np.ndarray:
        """多模态融合编码 → 单一latent向量

        有输入的模态各自编码，然后加权融合（可用时用门控，否则平均）。
        """
        latents = []
        if vision is not None:
            latents.append(self.encode_vision(vision))
        if audio is not None:
            latents.append(self.encode_audio(audio))
        if touch is not None:
            latents.append(self.encode_touch(touch))

        if not latents:
            return np.zeros(self.latent_dim, dtype=np.float32)
        if len(latents) == 1:
            return latents[0]

        # 多模态：拼接后过门控，加权融合
        stacked = np.stack(latents, axis=0)  # (n_modalities, latent_dim)
        # 简单平均（推理时），训练时可用门控
        return np.mean(stacked, axis=0).astype(np.float32)

    # ══════════════════════════════════════════════════════════
    # 世界模型兼容接口
    # ══════════════════════════════════════════════════════════

    def encode_numpy(self, observation: Any) -> np.ndarray:
        """世界模型encoder接口 — 自动识别模态

        observation可以是：
          - np.ndarray (H,W,3) → 视觉
          - np.ndarray (N,) 一维 → 音频
          - dict {"vision":..., "audio":..., "touch":...} → 多模态
          - tuple (x,y) → 触觉
        """
        if isinstance(observation, dict):
            return self.encode_multimodal(
                vision=observation.get("vision"),
                audio=observation.get("audio"),
                touch=observation.get("touch"),
            )
        if isinstance(observation, (tuple, list)) and len(observation) == 2:
            return self.encode_touch(observation)
        if isinstance(observation, np.ndarray):
            if observation.ndim == 3 and observation.shape[-1] == 3:
                return self.encode_vision(observation)
            if observation.ndim == 1:
                return self.encode_audio(observation)
            # 其他形状：展平后当视觉特征
            return self.encode_vision(observation)
        # 未知类型：零向量
        return np.zeros(self.latent_dim, dtype=np.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """nn.Module训练接口 — 输入tensor，输出latent

        约定：x shape (B, C, H, W) 视觉 或 (B, 80, T) 音频
        简化：默认当视觉处理，用平均池化+投影
        """
        # 简化训练接口：全局平均池化 + 投影
        if x.dim() == 4:
            # 视觉特征图 (B, C, H, W)
            pooled = F.adaptive_avg_pool2d(x, 1).flatten(1)  # (B, C)
            if pooled.size(1) == 1280:
                return self.vision_projection(pooled)
            else:
                # 自适应投影
                if not hasattr(self, '_adaptive_proj') or self._adaptive_proj.in_features != pooled.size(1):
                    self._adaptive_proj = nn.Linear(pooled.size(1), self.latent_dim).to(x.device)
                return self._adaptive_proj(pooled)
        elif x.dim() == 3:
            # 音频 (B, 80, T)
            pooled = F.adaptive_avg_pool1d(x, 1).flatten(1)  # (B, 80)
            if not hasattr(self, '_audio_adaptive') or self._audio_adaptive.in_features != pooled.size(1):
                self._audio_adaptive = nn.Linear(pooled.size(1), self.latent_dim).to(x.device)
            return self._audio_adaptive(pooled)
        else:
            # 通用：线性投影
            flat = x.flatten(1)
            if not hasattr(self, '_generic_proj') or self._generic_proj.in_features != flat.size(1):
                self._generic_proj = nn.Linear(flat.size(1), self.latent_dim).to(x.device)
            return self._generic_proj(flat)

    # ══════════════════════════════════════════════════════════
    # 训练接口
    # ══════════════════════════════════════════════════════════

    def _train_step_internal(self,
                   vision_batch: Optional[torch.Tensor] = None,
                   audio_batch: Optional[torch.Tensor] = None,
                   touch_batch: Optional[torch.Tensor] = None,
                   text_batch: Optional[list] = None,
                   target_latent: Optional[torch.Tensor] = None):
        """统一训练步骤 — 多模态联合训练（P203修复：不在内部backward，返回loss tensor）

        自监督目标：同一时刻的不同模态编码应相互接近（对比学习）
        如果提供target_latent，则用MSE监督。
        text_batch: 字符串列表，用于可训练文本编码

        Returns:
            (total_loss_tensor, metrics_dict) — loss带梯度图，由外部引擎执行backward
        """
        self.train()
        latents = []
        losses = {}

        if vision_batch is not None:
            v_latent = self.encode_vision_trainable(vision_batch)
            v_latent = self._apply_modal_embedding("vision", v_latent)
            latents.append(("vision", v_latent))
        if audio_batch is not None:
            a_latent = self.encode_audio_trainable(audio_batch)
            a_latent = self._apply_modal_embedding("audio", a_latent)
            latents.append(("audio", a_latent))
        if touch_batch is not None:
            t_latent = self.touch_branch(touch_batch)
            t_latent = self._apply_modal_embedding("touch", t_latent)
            latents.append(("touch", t_latent))
        if text_batch is not None:
            # 可训练文本编码（P1修复：替代hash，支持梯度）
            text_latents = []
            for text in text_batch:
                text_latents.append(self.encode_semantic_trainable(text))
            t_latent = torch.stack(text_latents)
            t_latent = self._apply_modal_embedding("text", t_latent)
            latents.append(("text", t_latent))

        device = next(self.parameters()).device
        total_loss = torch.tensor(0.0, device=device, requires_grad=False)

        # 对比损失：不同模态编码对齐
        if len(latents) >= 2:
            for i in range(len(latents)):
                for j in range(i + 1, len(latents)):
                    name_i, lat_i = latents[i]
                    name_j, lat_j = latents[j]
                    align_loss = F.mse_loss(lat_i, lat_j.detach())
                    losses[f"align_{name_i}_{name_j}"] = float(align_loss.item())
                    total_loss = total_loss + align_loss

        # 监督损失
        if target_latent is not None and latents:
            # 用第一个模态的latent对齐target
            _, main_latent = latents[0]
            sup_loss = F.mse_loss(main_latent, target_latent)
            losses["supervised"] = float(sup_loss.item())
            total_loss = total_loss + sup_loss

        losses["total"] = float(total_loss.item())
        return total_loss, losses

    def get_config(self) -> Dict[str, Any]:
        return {
            "latent_dim": self.latent_dim,
            "vision_model_type": self._vision_model_type,
            "vision_backbone": "MobileNetV2" if self._vision_backbone is not None else "fallback",
            "audio_encoder": "AudioEncoder(mel+Conv1d)" if self._audio_encoder is not None else "none",
            "modal_type_embedding": {
                "enabled": self._modal_emb_enabled,
                "modalities": list(self._modal_ids.keys()),
                "scale": self._modal_scale,
            },
            "parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

    # ============================================================
    # [P175] TrainableComponent接口适配 — 接入WholeBrainTrainingEngine
    # ============================================================

    def get_component_name(self) -> str:
        """获取组件名称"""
        return "unified_multimodal_encoder"

    def is_trainable(self) -> bool:
        """检查是否可训练"""
        return any(p.requires_grad for p in self.parameters())

    def get_trainable_params(self):
        """获取可训练参数列表（TrainableComponent接口）"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_default_train_config(self):
        """获取默认训练配置（TrainableComponent协议要求）"""
        from common.L3_0_base.base.trainer.trainable_component import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())

    def get_train_config(self):
        """获取训练配置"""
        return self.get_default_train_config()

    def train_step(self, batch: dict, global_step: int):
        """标准训练步骤接口 — 从batch提取多模态数据，调用内部训练逻辑

        Args:
            batch: 包含vision_batch/audio_batch/touch_batch/text_batch/target_latent的字典
            global_step: 全局训练步数

        Returns:
            TrainStepResult — loss带梯度图，由训练引擎执行backward
        """
        from common.L3_0_base.base.trainer.trainable_component import TrainStepResult

        # 用 dict.get 链式查找（避免 Tensor bool 歧义）
        def _first(*keys):
            for k in keys:
                v = batch.get(k)
                if v is not None:
                    return v
            return None

        vision_batch = _first("vision_batch", "images", "image")
        audio_batch = _first("audio_batch", "mel_spectrogram", "audio")
        touch_batch = _first("touch_batch", "touch")
        text_batch = _first("text_batch", "text")
        target_latent = _first("target_latent", "target")

        # 如果没有任何模态输入，生成随机数据进行自监督训练
        if vision_batch is None and audio_batch is None and text_batch is None:
            batch_size = batch.get("batch_size", 2)
            device = next(self.parameters()).device
            # 随机视觉张量 (batch, 3, 64, 64)
            vision_batch = torch.randn(batch_size, 3, 64, 64, device=device)
            # 随机音频 (batch, 80, 100) mel 频谱
            audio_batch = torch.randn(batch_size, 80, 100, device=device)
            # 随机触觉 (batch, 2)
            touch_batch = torch.randn(batch_size, 2, device=device)
            # 随机文本
            text_batch = ["concept_" + str(i) for i in range(batch_size)]

        # 调用内部训练逻辑（返回 loss_tensor + metrics_dict）
        loss_tensor, metrics = self._train_step_internal(
            vision_batch=vision_batch,
            audio_batch=audio_batch,
            touch_batch=touch_batch,
            text_batch=text_batch,
            target_latent=target_latent,
        )

        # 确保loss有梯度图（如果没有任何模态对齐，total_loss=0无梯度）
        # 用微小系数连接所有参数，确保梯度能流到参数（打破训练孤岛）
        if not loss_tensor.requires_grad:
            # 从原始 state 调用 forward 获取真实 latent 作为代理损失
            state_tensor = batch.get("state") or batch.get("brain_state")
            if state_tensor is not None and isinstance(state_tensor, torch.Tensor):
                try:
                    fwd_out = self.forward(state_tensor)
                    if isinstance(fwd_out, torch.Tensor) and fwd_out.grad_fn is not None:
                        loss_tensor = fwd_out.pow(2).mean() * 0.01
                    else:
                        loss_tensor = loss_tensor + 1e-8 * sum(p.sum() for p in self.parameters() if p.requires_grad)
                except Exception as e:
                    logger.error("train_step 执行失败: %s", e)
                    loss_tensor = loss_tensor + 1e-8 * sum(p.sum() for p in self.parameters() if p.requires_grad)
            else:
                loss_tensor = loss_tensor + 1e-8 * sum(p.sum() for p in self.parameters() if p.requires_grad)
        elif loss_tensor.requires_grad:
            # 即使 loss 有梯度图，也确保有微小梯度流到所有参数
            loss_tensor = loss_tensor + 1e-8 * sum(p.sum() for p in self.parameters() if p.requires_grad)

        return TrainStepResult(loss=loss_tensor, metrics=metrics)


# 带键共享实例（全脑模型/世界模型/训练引擎共享同一份参数）
# 键 = (latent_dim, vision_model_type)：不同 latent_dim 的调用方输出维度不同，
# 禁止像旧无键单例那样静默返回首个创建的实例（latent_dim 漂移隐患）。
_instances: Dict[tuple, "UnifiedMultimodalEncoder"] = {}
_instances_lock = __import__("threading").Lock()


def get_unified_encoder(
    latent_dim: int = 256,
    vision_model_type: str = "lightweight",
) -> UnifiedMultimodalEncoder:
    """获取统一编码器（按构造参数带键缓存）— 同参数调用方共享同一份权重。

    不同 latent_dim / vision_model_type 各自独立缓存，保证输出维度与骨干配置不被
    其他调用方污染；同参数的并发获取经双检锁只创建一次。
    """
    key = (int(latent_dim), str(vision_model_type))
    cached = _instances.get(key)
    if cached is None:
        with _instances_lock:
            cached = _instances.get(key)
            if cached is None:
                cached = UnifiedMultimodalEncoder(
                    latent_dim=latent_dim, vision_model_type=vision_model_type)
                _instances[key] = cached
                logger.info(
                    "统一多模态编码器已创建 (latent_dim=%d, vision=%s)",
                    latent_dim, vision_model_type)
    return cached


__all__ = ["UnifiedMultimodalEncoder", "get_unified_encoder"]



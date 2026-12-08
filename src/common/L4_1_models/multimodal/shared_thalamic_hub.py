# -*- coding: utf-8 -*-
"""共享丘脑/联合皮层枢纽（Shared Thalamic Hub）。

定位：把"集中托管、路径不连通"改造成真实共享的最小两模态（音频/视觉）枢纽。
  - SharedThalamicHub 是被多模态路径以**同一实例**引用的 nn.Module（同一参数存储）；
    含模态专属中继投影（audio/visual_in_proj，对应丘脑特异性中继核）+ 真正跨模态
    共享核心（shared_core/shared_gate/shared_norm，对应联合皮层）。
  - ThalamicPathTrainable / Audio/Visual 两个子类是 BaseTrainableComponent，各自持有
    真实可微的初级编码器与对该枢纽的引用；枢纽引用由装配层 SharedBackboneLinkMixin
    ._apply_shared_links 经 setattr 注入（先建后连，不复制），本模块不自行硬编码共享。
  - 名义 vision_encoder 是不可微 randn 桩，禁止接入；视觉初级编码器用 SpikingCNN。

设计纪律：不新建独立训练框架，路径 train_step 仅做 forward→loss，统一 backward/step
由调用方（引擎/契约测试）执行。
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult


class SharedThalamicHub(nn.Module):
    """被多模态共享的枢纽实例。

    模态专属：audio_in_proj / visual_in_proj（仅对应模态前向使用）。
    跨模态共享：shared_core / shared_gate / shared_norm（任一接口反传都更新同一参数）。
    """

    def __init__(self, latent_dim: int = 32, audio_in: int = 256,
                 visual_in: int = 10, language_in: int = 16):
        super().__init__()
        self.latent_dim = int(latent_dim)
        # 模态特异性中继核（参数物理上在枢纽实例内，但功能上各模态私有）
        self.audio_in_proj = nn.Linear(audio_in, latent_dim)
        self.visual_in_proj = nn.Linear(visual_in, latent_dim)
        self.language_in_proj = nn.Linear(language_in, latent_dim)
        # 真正的跨模态共享核心（同一对象、同一参数存储）
        self.shared_core = nn.Linear(latent_dim, latent_dim)
        self.shared_gate = nn.Linear(latent_dim, latent_dim)
        self.shared_norm = nn.LayerNorm(latent_dim)

    def shared_param_numel(self) -> int:
        """跨模态共享核心的参数量（不含模态专属中继投影）。"""
        n = 0
        for name in ("shared_core", "shared_gate", "shared_norm"):
            n += sum(p.numel() for p in getattr(self, name).parameters())
        return n

    def forward(self, modality: str, x: torch.Tensor) -> torch.Tensor:
        if modality == "audio":
            z = self.audio_in_proj(x)
        elif modality == "visual":
            z = self.visual_in_proj(x)
        elif modality == "language":
            z = self.language_in_proj(x)
        else:
            raise ValueError(f"未知模态中继: {modality}（枢纽接 audio/visual/language）")
        h = self.shared_core(z)
        gate = torch.sigmoid(self.shared_gate(z))
        z = self.shared_norm(z + gate * torch.tanh(h))
        return z


class ThalamicPathTrainable(BaseTrainableComponent):
    """单模态经共享枢纽的可训练路径（基类）。

    子类设定 modality_key / 编码器 / 输出头。self.hub 在 __init__ 先建同维度占位
    实例，装配层 _apply_shared_links 用 setattr 把它替换为共享实例（I/O 维度一致）。
    """

    modality_key: str = "none"
    _component_name: str = "thalamic_path"

    def __init__(self, latent_dim: int = 32, out_dim: int = 8):
        super().__init__()
        self._latent_dim = int(latent_dim)
        # 占位枢纽：与共享实例同维度，随后被 setattr 替换（旧实例失引用 GC）
        self.hub = SharedThalamicHub(latent_dim=latent_dim)
        self.output_head = nn.Linear(latent_dim, int(out_dim))

    def get_component_name(self) -> str:
        return self._component_name

    def build_encoder(self) -> nn.Module:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder.forward(x)
        z = self.hub(self.modality_key, feat)
        return self.output_head(z)

    def train_step(self, batch: Dict[str, Any],
                   global_step: int) -> TrainStepResult:
        x = batch["x"]
        logits = self.forward(x)
        target = batch.get("target")
        if target is None:
            # 确定性回退（非随机）：调用方应显式提供真实目标
            target = torch.zeros_like(logits)
        loss = F.mse_loss(logits, target)
        return TrainStepResult(
            loss=loss,
            metrics={"loss": float(loss.detach()), "degraded": 0.0},
            logits=logits,
        )


class AudioThalamicPath(ThalamicPathTrainable):
    """音频路径：真实 AudioEncoder（可微）→ 共享枢纽。"""

    modality_key = "audio"
    _component_name = "audio_thalamic_path"

    def __init__(self, latent_dim: int = 32, out_dim: int = 8):
        super().__init__(latent_dim=latent_dim, out_dim=out_dim)
        self.encoder = self.build_encoder()

    def build_encoder(self) -> nn.Module:
        from common.L4_1_models.sensory.variants.audio_models import AudioEncoder
        return AudioEncoder()


class VisualThalamicPath(ThalamicPathTrainable):
    """视觉路径：真实 SpikingCNN（可微）→ 共享枢纽（不用不可微 vision_encoder 桩）。"""

    modality_key = "visual"
    _component_name = "visual_thalamic_path"

    def __init__(self, latent_dim: int = 32, out_dim: int = 6):
        super().__init__(latent_dim=latent_dim, out_dim=out_dim)
        self.encoder = self.build_encoder()

    def build_encoder(self) -> nn.Module:
        from common.L4_1_models.snn.architectures.spiking_cnn import SpikingCNN
        return SpikingCNN()


class FourHeadIntentAdapter(nn.Module):
    """真实意图 Transformer 的接口适配器（复用，不另建骨干）。

    持有真实可微的 FourHeadLanguageModel（小尺寸实例），把其前向 meta 中的
    I 头意图向量（dim=d_intent）作为固定维度语言特征返回，供枢纽语言中继消费。
    输入为真实文本经 WholeBrainTokenizer 得到的 token ids（非 randn 桩）。
    """

    def __init__(self, vocab_size: int = 1024, d_intent: int = 16):
        super().__init__()
        self.d_intent = int(d_intent)
        from common.L4_0_engines.language.four_head_model import FourHeadLanguageModel
        self.lm = FourHeadLanguageModel(
            vocab_size=int(vocab_size), d_model=32, n_layers=2, n_heads=4,
            num_kv_heads=2, d_ff=64, max_seq_len=64, cognitive_dim=16,
            d_intent=self.d_intent, workspace_dim=16, dropout=0.0,
            use_reading_encoder=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, _, meta = self.lm(input_ids)
        return meta["intent_vec"]


class LanguageThalamicPath(ThalamicPathTrainable):
    """语言路径：真实意图 Transformer（可微）→ 同一共享枢纽（language_in=16）。"""

    modality_key = "language"
    _component_name = "language_thalamic_path"

    def __init__(self, latent_dim: int = 32, out_dim: int = 4):
        super().__init__(latent_dim=latent_dim, out_dim=out_dim)
        self.encoder = self.build_encoder()

    def build_encoder(self) -> nn.Module:
        return FourHeadIntentAdapter(vocab_size=1024, d_intent=16)

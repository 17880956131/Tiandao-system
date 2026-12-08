# -*- coding: utf-8 -*-
"""[P1052-说话人收口批] 说话人识别标准 TrainableComponent — 监督 CE 生产路径。

方案 2（最小侵入，与前 9 个收口同范式）：
  - 不修改 AudioEncoder 与遗留 SpeakerEmbeddingExtractor，新增本专用组件；
  - 共享 AudioEncoder 由装配器创建一次并注入（类型不符/None 即 TypeError），本组件
    禁止内部 new、禁止重复实例化 backbone；backbone 参数对象与共享单例完全相同。
  - 说话人 CE 是遗留 #28 离线训练的主损失口径（对比损失仅为其辅助项，本组件不引入，
    保持"一个 loss"），未凭空添加新机制。

诚实的参数口径（规则 Q）：
  - AudioEncoder 无现成说话人头，24 类监督在结构上必须新增一个最小 Linear(256→24)
    说话人头（6,168 参数）；backbone 本身零重复、参数对象 id 相同，反孤岛不变量成立。
  - 只做一次前向 + 一个监督 CE，不创建优化器、不 backward、不实现训练循环；
  - 真实 log-mel + 真实演员标签由 speaker_identification_dataset 提供，无 randn/合成/回放；
  - 输入缺失时 L8 降级：返回与自身参数相连的零损失，metrics 标 degraded=True，不冒充学习。

标准 batch 键：
  - mels       : (B,80,T) 真实 log-mel
  - speaker_id : (B,) 24 类真实说话人标签（long）
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common.L1_0_definitions.trainer_types import TrainStepResult  # noqa: E402
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent  # noqa: E402
from common.L4_1_models.sensory.variants.audio_models import AudioEncoder  # noqa: E402

NUM_SPEAKERS = 24
BACKBONE_DIM = 256


class SpeakerIdentificationTrainable(BaseTrainableComponent):
    """监督说话人识别组件（包装注入的共享 AudioEncoder，零第三方权重）。"""

    def __init__(self, audio_encoder: AudioEncoder, num_speakers: int = NUM_SPEAKERS) -> None:
        super().__init__()
        if not isinstance(audio_encoder, AudioEncoder):
            raise TypeError(
                "SpeakerIdentificationTrainable 需要注入 AudioEncoder 实例，"
                "禁止内部自建或传 None"
            )
        self.audio_encoder = audio_encoder
        # 结构上必需的唯一新参数：最小说话人分类头
        self.speaker_head = torch.nn.Linear(BACKBONE_DIM, num_speakers)

    def get_component_name(self) -> str:
        return "speaker_identification"

    def _zero_loss(self, reason: str) -> TrainStepResult:
        # 与真实说话人头参数相连的零损失：backward 安全但不产生有效更新
        anchor = self.speaker_head.weight.sum() * 0.0
        return TrainStepResult(
            loss=anchor,
            metrics={"loss": 0.0, "acc": 0.0, "degraded": 1.0, "reason": reason},
        )

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        if not isinstance(batch, dict):
            return self._zero_loss("batch_not_dict")

        mels = batch.get("mels")
        labels = batch.get("speaker_id")
        if mels is None:
            return self._zero_loss("missing_mels")
        if labels is None:
            return self._zero_loss("missing_labels")

        mels = torch.as_tensor(mels, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.long)
        if mels.dim() != 3 or mels.size(0) != labels.size(0):
            return self._zero_loss("bad_shape")

        # 一次前向：真实 mel → 共享 AudioEncoder 256 维特征 → 说话人 logits
        features = self.audio_encoder(mels)
        logits = self.speaker_head(features)
        # 一个监督 CE 损失
        loss = F.cross_entropy(logits, labels)

        with torch.no_grad():
            acc = float((logits.argmax(dim=-1) == labels).float().mean())

        return TrainStepResult(
            loss=loss,
            metrics={"loss": float(loss.item()), "acc": acc, "degraded": 0.0},
            logits=logits,
        )

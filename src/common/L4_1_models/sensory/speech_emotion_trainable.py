# -*- coding: utf-8 -*-
"""[P1052-监督SER批] 语音情感识别（SER）标准 TrainableComponent — 监督 CE 生产路径。

方案选择（方案 2，最小侵入）：
  - 不修改 AudioEncoderTrainableMixin 的通用 train_step（它被多个 enable_ser=False 的
    实例共享、且其自监督重构路径有既有测试依赖），改为新增本专用组件，避免污染/破坏
    既有自监督装配；
  - 共享 AudioEncoder 由装配器创建一次并注入（类型不符/None 即 TypeError），本组件
    禁止内部 new、禁止重复实例化；emotion_head 是该共享 AudioEncoder 的既有子模块。

口径（规则 Q / P145）：
  - 只做一次前向 + 一个监督 CE loss，不创建优化器、不 backward、不实现训练循环；
  - 真实 log-mel + 真实标签由数据管线（speech_emotion_dataset）提供，无 randn/合成/回放；
  - 输入缺失时 L8 降级：返回与自身参数相连的零损失，metrics 标 degraded=True，不冒充学习。

标准 batch 键：
  - mels           : (B,80,T) 真实 log-mel
  - emotion_labels : (B,) 6 类真实标签（long）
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


class SpeechEmotionTrainable(BaseTrainableComponent):
    """监督 SER 可训练组件（包装注入的共享 AudioEncoder，零第三方权重）。"""

    def __init__(self, audio_encoder: AudioEncoder) -> None:
        super().__init__()
        if not isinstance(audio_encoder, AudioEncoder):
            raise TypeError(
                "SpeechEmotionTrainable 需要注入 AudioEncoder 实例，"
                "禁止内部自建或传 None"
            )
        if not getattr(audio_encoder, "enable_ser", False):
            raise ValueError(
                "注入的 AudioEncoder 必须 enable_ser=True，否则无 emotion_head 可训练"
            )
        self.audio_encoder = audio_encoder

    def get_component_name(self) -> str:
        return "speech_emotion_ser"

    def _zero_loss(self, reason: str) -> TrainStepResult:
        # 与真实 emotion_head 参数相连的零损失：backward 安全但不产生有效更新
        anchor = self.audio_encoder.emotion_head[-1].weight.sum() * 0.0
        return TrainStepResult(
            loss=anchor,
            metrics={"loss": 0.0, "acc": 0.0, "degraded": 1.0, "reason": reason},
        )

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        if not isinstance(batch, dict):
            return self._zero_loss("batch_not_dict")

        mels = batch.get("mels")
        labels = batch.get("emotion_labels")
        if mels is None:
            return self._zero_loss("missing_mels")
        if labels is None:
            return self._zero_loss("missing_labels")

        mels = torch.as_tensor(mels, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.long)
        if mels.dim() != 3 or mels.size(0) != labels.size(0):
            return self._zero_loss("bad_shape")

        # 一次前向：真实 mel → 共享 AudioEncoder 的 emotion logits
        ser = self.audio_encoder.forward_with_ser(mels)
        logits = ser["emotion_logits"]
        # 一个监督 CE 损失
        loss = F.cross_entropy(logits, labels)

        with torch.no_grad():
            acc = float((logits.argmax(dim=-1) == labels).float().mean())

        return TrainStepResult(
            loss=loss,
            metrics={"loss": float(loss.item()), "acc": acc, "degraded": 0.0},
            logits=logits,
        )

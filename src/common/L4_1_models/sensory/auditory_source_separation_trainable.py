# -*- coding: utf-8 -*-
"""[P1052-源分离收口批] 听觉源分离标准 TrainableComponent — 单 MSE 重建生产路径。

方案 2（最小侵入，与前 10 个收口同范式）：
  - 不改 AudioEncoder，复用既有的 AuditoryAttentionGate（仅把条件从合成 rate 标量改为
    真实演员 one-hot，cond_dim=24），不凭空加新机制、不新建第二个门控类；
  - 共享 AudioEncoder 由装配器创建一次并注入（类型不符/None 即 TypeError），禁止内部
    new、禁止重复实例化 backbone；backbone 参数对象与共享单例完全相同。
  - 门控含其既有结构参数（cond_projection + mask_predictor），如实计为新增，不谎称 0。

口径（规则 Q / P145）：
  - 一次可微前向（mix mel → encoder 时序特征 → gate → selected），目标特征 no_grad；
  - 一个 MSE 分离/重建损失，不建优化器、不 backward、不实现训练循环；
  - 真实混合 + 真实干净目标 + 真实 one-hot 由 auditory_source_separation_dataset 提供，
    无 randn/合成/回放；
  - 输入缺失时 L8 降级：返回与门控真实参数相连的零损失，metrics 标 degraded，不冒充学习。

标准 batch 键：
  - mix_mels  : (B,80,T) 真实混合 log-mel
  - tgt_mels  : (B,80,T) 真实干净目标 log-mel
  - condition : (B,24) 目标说话人 one-hot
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
from common.L4_1_models.sensory.auditory_attention_gate import AuditoryAttentionGate  # noqa: E402
from common.L4_1_models.sensory.variants.audio_models import AudioEncoder  # noqa: E402

NUM_SPEAKERS = 24


class AuditorySourceSeparationTrainable(BaseTrainableComponent):
    """真实源分离组件（共享 AudioEncoder + 复用 AuditoryAttentionGate，零第三方权重）。"""

    def __init__(self, audio_encoder: AudioEncoder, num_speakers: int = NUM_SPEAKERS) -> None:
        super().__init__()
        if not isinstance(audio_encoder, AudioEncoder):
            raise TypeError(
                "AuditorySourceSeparationTrainable 需要注入 AudioEncoder 实例，"
                "禁止内部自建或传 None"
            )
        self.audio_encoder = audio_encoder
        # 复用既有门控，仅条件维度改为真实 one-hot（24），结构不新增机制
        self.gate = AuditoryAttentionGate(
            feature_dim=256, cond_dim=num_speakers, hidden_dim=64
        )

    def get_component_name(self) -> str:
        return "auditory_source_separation"

    def _zero_loss(self, reason: str) -> TrainStepResult:
        anchor = self.gate.mask_predictor[-2].weight.sum() * 0.0
        return TrainStepResult(
            loss=anchor,
            metrics={"loss": 0.0, "degraded": 1.0, "reason": reason},
        )

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        if not isinstance(batch, dict):
            return self._zero_loss("batch_not_dict")
        mix = batch.get("mix_mels")
        tgt = batch.get("tgt_mels")
        cond = batch.get("condition")
        if mix is None or tgt is None or cond is None:
            return self._zero_loss("missing_inputs")

        mix = torch.as_tensor(mix, dtype=torch.float32)
        tgt = torch.as_tensor(tgt, dtype=torch.float32)
        cond = torch.as_tensor(cond, dtype=torch.float32)
        if mix.dim() != 3 or mix.shape != tgt.shape:
            return self._zero_loss("bad_shape")

        # 一次可微前向：混合时序特征 → 门控选择
        mix_feat = self.audio_encoder.forward_temporal(mix)
        result = self.gate(mix_feat, cond)
        selected = result["selected"]
        mask = result["mask"]

        # 目标特征不建图
        with torch.no_grad():
            tgt_feat = self.audio_encoder.forward_temporal(tgt)
        # 一个 MSE 分离损失
        loss = F.mse_loss(selected, tgt_feat)

        with torch.no_grad():
            mask_mean = float(mask.mean())
        return TrainStepResult(
            loss=loss,
            metrics={
                "loss": float(loss.item()),
                "mask_mean": mask_mean,
                "degraded": 0.0,
            },
        )

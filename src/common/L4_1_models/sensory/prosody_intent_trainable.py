# -*- coding: utf-8 -*-
"""[P145] 韵律意图头 — 标准 TrainableComponent 适配器

将既有 ``ProsodyIntentHead``（见同目录 ``prosody_intent.py``）接入
WholeBrainTrainingEngine 统一计算图，替代该文件中已废弃的独立训练循环
（独立 backward/optimizer.step，P360 训练孤岛）。

设计边界（规则 Q / 数据真实性闸门）：
  - 本组件只负责前向 + 损失，不创建优化器、不做 optimizer.step、不实现训练循环；
  - 韵律特征提取（ProsodyFeatureExtractor）是确定性机械层（规则 Y），可由数据
    管线预提取后经 batch 传入，也可在仅给 waveform 时现场提取；
  - 输入缺失/为 None 时 L8 降级：返回与自身参数相连的零损失，metrics 标记
    degraded=True，不冒充有效学习；
  - 本组件只证明"可被统一调度、可注册"，不证明"有效"——有效性须由真实数据上
    的意图指标前后对比验证（合成 TTS 语料不构成真实能力证据）。

标准 batch 键：
  - labels            : (B,) 意图标签（long）
  - prosody_features  : (B, 3, T) 预提取韵律序列（可选）
  - prosody_stats     : (B, 12) 预提取韵律统计（可选）
  - waveform          : list[np.ndarray] / np.ndarray，无预提取特征时现场提取
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common.L1_0_definitions.trainer_types import TrainStepResult
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L4_1_models.sensory.prosody_intent import (
    DEFAULT_INTENT_CATEGORIES,
    ProsodyFeatureExtractor,
    ProsodyIntentHead,
)


class ProsodyIntentTrainableComponent(BaseTrainableComponent):
    """韵律意图标准可训练组件（包装 ProsodyIntentHead，零第三方权重）。"""

    def __init__(
        self,
        num_intents: int = 20,
        n_frames: int = 100,
        hidden_dim: int = 64,
        class_weights: Optional[List[float]] = None,
    ) -> None:
        super().__init__()
        self.num_intents = num_intents
        self.n_frames = n_frames

        # 复用既有网络结构，不重写算法
        self.head = ProsodyIntentHead(
            num_intents=num_intents,
            n_frames=n_frames,
            hidden_dim=hidden_dim,
        )
        self._extractor = ProsodyFeatureExtractor(n_frames=n_frames)

        if class_weights is not None:
            self.register_buffer(
                "class_weights",
                torch.tensor(class_weights, dtype=torch.float32),
            )
        else:
            self.class_weights = None

        self.categories = DEFAULT_INTENT_CATEGORIES[:num_intents]

    def get_component_name(self) -> str:
        return "prosody_intent"

    # ── 输入整理 ──────────────────────────────────────────────
    def _build_features(
        self, batch: Dict[str, Any]
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        feats = batch.get("prosody_features")
        stats = batch.get("prosody_stats")

        if feats is None and batch.get("waveform") is not None:
            waveforms = batch["waveform"]
            if isinstance(waveforms, np.ndarray) and waveforms.ndim == 1:
                waveforms = [waveforms]
            feat_list, stat_list = [], []
            for w in waveforms:
                w = np.asarray(w, dtype=np.float32)
                feat_list.append(self._extractor.extract(w))
                stat_list.append(self._extractor.extract_stats(w))
            feats = np.stack(feat_list)
            stats = np.stack(stat_list)

        if feats is None:
            return None, None

        feats = torch.as_tensor(feats, dtype=torch.float32)
        stats = (
            torch.as_tensor(stats, dtype=torch.float32)
            if stats is not None
            else torch.zeros(feats.size(0), 12, dtype=torch.float32)
        )
        return feats, stats

    def _zero_loss(self, reason: str) -> TrainStepResult:
        # 与自身参数相连的零损失：backward 安全但不产生有效更新
        anchor = self.head.classifier[-1].weight.sum() * 0.0
        return TrainStepResult(
            loss=anchor,
            metrics={"loss": 0.0, "degraded": 1.0, "reason": reason},
        )

    # ── 统一训练单步 ──────────────────────────────────────────
    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        if not isinstance(batch, dict):
            return self._zero_loss("batch_not_dict")

        labels = batch.get("labels")
        if labels is None:
            return self._zero_loss("missing_labels")

        feats, stats = self._build_features(batch)
        if feats is None:
            return self._zero_loss("missing_features")

        labels = torch.as_tensor(labels, dtype=torch.long)
        if feats.size(0) != labels.size(0):
            return self._zero_loss("batch_size_mismatch")

        logits = self.head(feats, stats)
        loss = F.cross_entropy(logits, labels, weight=self.class_weights)

        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            acc = (preds == labels).float().mean().item()

        return TrainStepResult(
            loss=loss,
            metrics={"loss": float(loss.item()), "acc": float(acc), "degraded": 0.0},
            logits=logits,
        )

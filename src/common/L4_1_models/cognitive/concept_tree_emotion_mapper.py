# -*- coding: utf-8 -*-
"""情感映射层组件 — ConceptTreeEmotionMapper

定位（P442 §3.4 / 《信息分类树》要点）：概念树特征本身无情感语义。
本组件将概念树特征经分类器映射到情感维度，再查询情感概念库提取
情感表示，与概念特征拼接增强后输出，供下游情感相关决策消费。

设计：
  - 概念特征 → 情感激活向量（sigmoid 分类器，多情感维度）
  - 情感表示 → 概念空间投影（增强概念特征）
  - 复用现有情感类型（L1 定义层 EmotionConcept / emotion_types.py）
  - train_step 情感对齐损失：与目标情感向量对齐

约束：P373 五项接口；train_step 缺失输入零损失降级。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger("ConceptTreeEmotionMapper")


class ConceptTreeEmotionMapper(nn.Module):
    """情感映射层（概念树特征 → 情感维度）

    将概念树特征经分类器映射到正/负情感维度，查询情感概念库提取
    情感表示，与概念特征拼接后输出，增强情感语义。
    """

    def __init__(self, concept_dim: int = 64, emotion_dim: int = 8,
                 preset_emotions: Optional[List[str]] = None):
        super().__init__()
        self.concept_dim = int(concept_dim)
        self.emotion_dim = int(emotion_dim)
        # 概念特征 → 情感激活向量
        self._emotion_clf = nn.Linear(concept_dim, emotion_dim)
        # 情感表示 → 概念空间（增强投影）
        self._emotion_emb = nn.Linear(emotion_dim, concept_dim)
        # 情感库（与 EmotionConcept.name / preset_emotional_tone 语义对齐）
        self._presets: Dict[str, Dict[str, Any]] = {
            str(n): {"tone": str(n), "emb": None}
            for n in (preset_emotions or ["喜悦", "悲伤", "平静", "恐惧"])
        }
        self._stats = {"inferences": 0, "trained_steps": 0,
                       "preset_count": len(self._presets)}

    # ── P373 五接口 ──
    def get_component_name(self) -> str:
        return "concept_tree_emotion_mapper"

    def is_trainable(self) -> bool:
        return True

    def get_train_config(self):
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(), enabled=True,
            learning_rate=1e-4, weight_decay=1e-5, freeze=False,
            grad_clip=1.0, loss_weight=1.0,
        )

    def get_default_train_config(self):
        """[P441] 协议4方法契约：默认训练配置"""
        return self.get_train_config()

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        feats = batch.get("concept_features")
        targets = batch.get("emotion_targets")   # 目标情感向量
        if feats is None or targets is None or feats.numel() == 0:
            dev = self._first_dev()
            return TrainStepResult(
                loss=torch.zeros(1, device=dev, requires_grad=True) * 0.0,
                metrics={"loss": 0.0, "skipped": "missing_emotion_input"})
        act = torch.sigmoid(self._emotion_clf(feats))
        loss = F.mse_loss(act, targets.float().to(act.device))
        self._stats["trained_steps"] += 1
        return TrainStepResult(
            loss=loss,
            metrics={"loss": float(loss.detach())})

    def _first_dev(self):
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")

    # ── 情感映射 ──
    @torch.no_grad()
    def map_concept_emotion(self, concept_feature: torch.Tensor):
        """概念特征 → (情感强度 dict, 情感增强概念特征)

        - 情感强度：{情感名: 激活强度 0~1}
        - 增强特征：concept_feature + 0.5 * 情感表示投影
        """
        self.eval()
        act = torch.sigmoid(self._emotion_clf(concept_feature.float()))
        scores = {}
        for i, name in enumerate(self._presets):
            idx = min(i, act.shape[-1] - 1)
            scores[name] = float(act[..., idx].detach())
        emotion_rep = self._emotion_emb(act)
        enhanced = concept_feature + 0.5 * emotion_rep
        self._stats["inferences"] += 1
        return scores, enhanced

    def get_preset_names(self) -> List[str]:
        """情感库概念名列表（供消费方查询）"""
        return list(self._presets.keys())

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats)

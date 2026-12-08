# -*- coding: utf-8 -*-
"""视觉约束校验组件 — VisualConstraintChecker

定位（P441 补充）：视觉脑区只有生成（VAE+流匹配），无"生成后校验"。
YoloDetectionBridge 提供目标检测但未接入约束。本组件提供：
  - 视觉约束库（配置驱动）：如 human_hand: finger_count∈[4,6]、has_claw=False
  - check() 推理接口：检测特征 → 违规列表（供生成后校验/修正）
  - train_step 可微约束损失：对违反约束的预测特征施压（同图优化）

约束：P373 五项接口；train_step 缺失输入零损失降级；约束库只读。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger("VisualConstraintChecker")


class VisualConstraintChecker(nn.Module):
    """视觉约束校验（视觉脑区生成后校验补充）

    约束库格式（配置驱动）：
      constraints:
        human_hand:
          finger_count: [4, 6]
          has_claw: [0, 0]
        animal_paw:
          toe_count: [3, 5]
          has_claw: [1, 1]
    推理：check(detected_features) → (valid, violations)
    训练：越界特征投影到约束区间外时产生可微损失。
    """

    def __init__(self, input_dim: int = 64, constraints: Optional[Dict] = None,
                 violation_weight: float = 2.0):
        super().__init__()
        self.input_dim = int(input_dim)
        self.violation_weight = float(violation_weight)
        # 约束库：concept_id -> {feature: [min, max]}
        self.constraints: Dict[str, Dict[str, List[float]]] = {}
        if constraints:
            for cid, feats in constraints.items():
                self.constraints[str(cid)] = {
                    str(k): [float(v[0]), float(v[1])] for k, v in feats.items()
                }
        # 特征投影（检测特征 → 约束度量空间）
        self._feat_proj = nn.Linear(input_dim, 64)
        self._stats = {"checks": 0, "violations": 0, "trained_steps": 0}

    # ── P373 五接口 ──
    def get_component_name(self) -> str:
        return "visual_constraint_checker"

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
        feats = batch.get("detected_features")
        concept_ids = batch.get("concept_ids")
        if feats is None or concept_ids is None or feats.numel() == 0:
            dev = self._first_dev()
            return TrainStepResult(
                loss=torch.zeros(1, device=dev, requires_grad=True) * 0.0,
                metrics={"loss": 0.0, "skipped": "missing_constraint_input"})
        # 特征投影到约束度量空间
        proj = self._feat_proj(feats)
        # 越界软损失（按区间宽度归一化 + 样本平均，量纲与全脑其他组件一致）
        dev = proj.device
        loss = torch.zeros(1, device=dev, requires_grad=True) * 0.0
        n = proj.shape[0]
        for i in range(n):
            cid = str(concept_ids[i]) if isinstance(concept_ids[i], str) \
                else str(concept_ids[i].item())
            rules = self.constraints.get(cid)
            if not rules:
                continue
            for j, (_name, bounds) in enumerate(rules.items()):
                if j >= proj.shape[1]:
                    break
                low, high = float(bounds[0]), float(bounds[1])
                span = high - low
                if span < 1.0:
                    span = 1.0  # 固定值约束（如 has_claw: [0,0]）按值尺度归一
                val = proj[i, j]
                over = (F.relu(val - high) + F.relu(low - val)) / span
                loss = loss + self.violation_weight * over
        loss = loss / max(1, n)
        self._stats["trained_steps"] += 1
        return TrainStepResult(
            loss=loss,
            metrics={"loss": float(loss.detach()),
                     "violations": self._stats["violations"]})

    def _first_dev(self):
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")

    # ── 约束库管理 ──
    def add_constraint(self, concept_id: str, feature: str,
                       low: float, high: float) -> None:
        """添加/更新单条约束（运行时可扩展）"""
        cid = str(concept_id)
        if cid not in self.constraints:
            self.constraints[cid] = {}
        self.constraints[cid][str(feature)] = [float(low), float(high)]

    def get_constraint_count(self) -> int:
        return sum(len(v) for v in self.constraints.values())

    # ── 推理接口 ──
    def check(self, concept_id: str,
              detected_features: Dict[str, float]) -> Tuple[bool, Dict]:
        """约束校验：返回 (是否合规, 违规明细)"""
        rules = self.constraints.get(str(concept_id), {})
        violations: Dict[str, str] = {}
        self._stats["checks"] += 1
        for feat, bounds in rules.items():
            val = detected_features.get(feat)
            if val is None:
                continue
            low, high = float(bounds[0]), float(bounds[1])
            if not (low <= float(val) <= high):
                violations[feat] = f"预期[{low}-{high}], 实际{val}"
        if violations:
            self._stats["violations"] += 1
        return len(violations) == 0, violations

    def check_batch(self, concept_ids: List[str],
                    detected_features: List[Dict[str, float]]) -> List[Dict]:
        """批量校验：返回每条结果（含概念ID/合规/违规）"""
        results = []
        for cid, feats in zip(concept_ids, detected_features):
            valid, violations = self.check(cid, feats)
            results.append({"concept_id": cid, "valid": valid,
                            "violations": violations})
        return results

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats)

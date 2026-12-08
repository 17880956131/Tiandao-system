r"""
意识涌现 — 三元集成训练器

4. 三元集成训练器 (EmergenceTriadTrainer)
   统一训练三元核心算法:
     时间累积 → 意识流
     自指涉   → 闭环调制
     吸引子   → 混沌动力学

[P297] 合规化改造：
  - 继承 BaseTrainableComponent，由 WholeBrainTrainingEngine 统一优化器/backward
  - 移除内部 3 个独立 optimizer 与 train_step 内的 zero_grad/backward/step
  - train_step 签名对齐 (batch: dict, global_step: int) -> TrainStepResult
  - 组件只负责前向+组合 loss，不做优化器步进
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult

# 注：TemporalAccumulator / SelfReferentialLoop / AttractorDynamics 在 __init__ 延迟导入，
# 避免 trainer.py → temporal.py → variants/emergence.py → trainer.py 的循环导入。


class EmergenceTriadTrainer(BaseTrainableComponent):
    """
    统一训练三元核心算法:
      时间累积 → 意识流
      自指涉   → 闭环调制
      吸引子   → 混沌动力学

    [P297] 本组件不持有优化器、不执行 backward；
    可训练参数由 WholeBrainTrainingEngine 统一收集并构建优化器。
    """

    def __init__(self, sensory_dim: int = 128):
        super().__init__()
        # 延迟导入打破循环：variants/emergence.py 模块级会反向 import 本类
        from .temporal import TemporalAccumulator
        from .selfref import SelfReferentialLoop
        from .attractor import AttractorDynamics

        self.sensory_dim = sensory_dim
        self.temporal = TemporalAccumulator(sensory_dim=sensory_dim)
        self.self_ref = SelfReferentialLoop(sensory_dim=sensory_dim)
        self.attractor = AttractorDynamics(state_dim=128)

    def get_component_name(self) -> str:
        return "emergence_triad"

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """单步前向+损失，返回带 grad_fn 的组合 loss。

        batch 标准键名：sensory / brain_state 任一存在即取作输入。
        不执行 zero_grad/backward/step —— 由统一优化器处理。
        """
        sensory = batch.get("sensory")
        if sensory is None:
            sensory = batch.get("brain_state")

        # L8 降级：无可用输入时返回零 loss（仍来自参数，保留 grad_fn）
        if sensory is None:
            dummy = sum(p.sum() * 0.0 for p in self.parameters() if p.requires_grad)
            return TrainStepResult(loss=dummy, metrics={"empty_input": 1.0})

        losses: Dict[str, float] = {}

        # 1) 时间累积 → 新颖度损失
        temp_out = self.temporal.forward(sensory)
        temporal_loss = temp_out["novelty"].mean()
        losses["temporal_loss"] = float(temporal_loss.item())

        # 2) 自指涉 → 闭环调制损失
        ref_loss = self.self_ref.compute_self_reference_loss(sensory)
        losses["self_reference_loss"] = float(ref_loss.item())

        # 3) 吸引子 → 混沌动力学损失
        cons_for_attractor = self.self_ref.get_current_consciousness()
        if cons_for_attractor is None:
            cons_for_attractor = sensory[:, : self.sensory_dim]
        att_loss_dict = self.attractor.compute_attractor_loss(cons_for_attractor)
        attractor_loss = att_loss_dict["attractor_total"]
        for k, v in att_loss_dict.items():
            try:
                losses[k] = float(v.item())
            except Exception:
                losses[k] = 0.0

        # 组合 loss —— 统一优化器据此 backward
        combined_loss = temporal_loss + ref_loss + attractor_loss
        losses["total_loss"] = float(combined_loss.item())

        return TrainStepResult(loss=combined_loss, metrics=losses)

    def get_all_modules(self) -> List[nn.Module]:
        return [self.temporal, self.self_ref, self.attractor]

    def total_params(self) -> int:
        return sum(sum(p.numel() for p in m.parameters())
                   for m in self.get_all_modules())

    def save(self, base_dir: str):
        os.makedirs(base_dir, exist_ok=True)
        torch.save(self.temporal.state_dict(),
                   os.path.join(base_dir, "temporal.pt"))
        torch.save(self.self_ref.state_dict(),
                   os.path.join(base_dir, "self_ref.pt"))
        torch.save(self.attractor.state_dict(),
                   os.path.join(base_dir, "attractor.pt"))

    def load(self, base_dir: str) -> bool:
        try:
            self.temporal.load_state_dict(torch.load(
                os.path.join(base_dir, "temporal.pt"),
                map_location="cpu", weights_only=False))
            self.self_ref.load_state_dict(torch.load(
                os.path.join(base_dir, "self_ref.pt"),
                map_location="cpu", weights_only=False))
            self.attractor.load_state_dict(torch.load(
                os.path.join(base_dir, "attractor.pt"),
                map_location="cpu", weights_only=False))
            return True
        except Exception:
            return False

    def reset_all(self):
        self.temporal.reset()
        self.self_ref.reset()
        self.attractor.reset()

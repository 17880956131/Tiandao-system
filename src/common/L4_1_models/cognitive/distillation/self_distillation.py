# -*- coding: utf-8 -*-
# [P430 A12 受限自我蒸馏] 统一计算图自蒸馏组件（2026-09-30）
# 设计：教师 = 组件自身的 EMA 冻结副本（自身输出作软标签，结构化成长路径，非黑盒突变）；
#      蒸馏频率受 distill_interval 控制；执行受 A11 autonomous_action_gate.distill_from_self 闸门控制
#      （default_deny：闸门关闭时蒸馏步跳过并返回零损失，开启后才激活受限自蒸馏）。
#      温度 T / 强度 alpha 可经 CognitiveDistillationController.adapt_from_signal 自适应（能量/熵信号）。
# 约束：P373 TrainableComponent 五项接口；自监督；缺输入零损失降级；独立推理接口。
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any

from common.L3_0_base import BaseModule
from common.L1_0_definitions.trainer_types import TrainStepResult
import logging
_logger = logging.getLogger(__name__)


class SelfDistillationHead(nn.Module, BaseModule):
    """受限自我蒸馏头：教师（EMA 冻结）→ 学生（可训练），自身输出作蒸馏目标。

    - student: Linear(input_dim→64)→GELU→LayerNorm 表征
    - teacher: 与 student 同构的 EMA 权重副本（frozen，指数滑动平均）
    - 蒸馏 loss: KL(student_logits/T, teacher_logits/T) * T^2 * alpha（软标签蒸馏，温度缩放）
    - 闸门: distill_gate_allowed=False 时蒸馏步零损失跳过（A11 default_deny 语义）
    - 频率: 仅当 global_step % distill_interval == 0 才执行蒸馏（受控调度）
    """

    def __init__(self, input_dim: int = 128, distill_dim: int = 64,
                 temperature: float = 2.0, alpha: float = 0.5,
                 distill_interval: int = 3, distill_gate_allowed: bool = False,
                 ema_decay: float = 0.99):
        nn.Module.__init__(self)
        BaseModule.__init__(self)
        self.input_dim = input_dim
        self.distill_dim = distill_dim
        self.temperature = max(0.5, float(temperature))
        self.alpha = min(1.0, max(0.0, float(alpha)))
        self.distill_interval = max(1, int(distill_interval))
        self.distill_gate_allowed = bool(distill_gate_allowed)
        self.ema_decay = float(ema_decay)

        self.student = nn.Sequential(
            nn.Linear(input_dim, distill_dim), nn.GELU(),
            nn.LayerNorm(distill_dim),
            nn.Linear(distill_dim, input_dim),  # 回投影做软标签空间
        )
        self.teacher = nn.Sequential(
            nn.Linear(input_dim, distill_dim), nn.GELU(),
            nn.LayerNorm(distill_dim),
            nn.Linear(distill_dim, input_dim),
        )
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self._sync_teacher(init=True)

        self._stats = {"distill_steps": 0, "skipped_gate": 0, "skipped_interval": 0,
                       "mean_kl": 0.0, "temperature": self.temperature, "alpha": self.alpha}

    # ── P373 五项接口 ──
    def get_component_name(self) -> str:
        return "self_distillation_head"

    def is_trainable(self) -> bool:
        return True

    def get_train_config(self):
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(), enabled=True,
            learning_rate=1e-4, weight_decay=1e-5, freeze=False,
            grad_clip=1.0, loss_weight=1.0,
        )

    def get_trainable_params(self):
        return [p for p in self.student.parameters() if p.requires_grad]

    def _sync_teacher(self, init: bool = False) -> None:
        """EMA 教师同步：学生权重滑动平均进教师（教师永远滞后于学生 → 稳定的自目标）"""
        with torch.no_grad():
            for sp, tp in zip(self.student.parameters(), self.teacher.parameters()):
                if init:
                    tp.copy_(sp.detach())
                else:
                    tp.lerp_(sp.detach(), 1.0 - self.ema_decay)

    # ── 蒸馏核心 ──
    def distill(self, x: torch.Tensor) -> torch.Tensor:
        """学生/教师软标签蒸馏 loss（温度缩放 KL）。"""
        with torch.no_grad():
            teacher_logits = self.teacher(x)
        student_logits = self.student(x)
        t = self.temperature
        kl = F.kl_div(
            F.log_softmax(student_logits / t, dim=-1),
            F.log_softmax(teacher_logits / t, dim=-1),
            log_target=True, reduction="batchmean",
        )
        return kl * (t * t) * self.alpha

    def _zero_loss(self, x=None):
        """零损失降级：带 grad_fn（可安全 backward），不污染统一计算图。"""
        dev = x.device if (x is not None and torch.is_tensor(x)) else self._first_dev()
        return torch.zeros(1, device=dev, requires_grad=True) * 0.0

    # ── P373 train_step ──
    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        x = batch.get("brain_state")
        if x is None:
            x = batch.get("visual_features")
        if x is None or x.numel() == 0:
            return TrainStepResult(loss=self._zero_loss(None),
                                   metrics={"loss": 0.0, "skipped": "no_input"})
        # A11 闸门：受限蒸馏默认拒绝（default_deny），闸门开才执行
        if not self.distill_gate_allowed:
            self._stats["skipped_gate"] += 1
            return TrainStepResult(loss=self._zero_loss(x),
                                   metrics={"loss": 0.0, "skipped": "gate_deny"})
        # 频率受控：仅 interval 步执行
        if global_step % self.distill_interval != 0:
            self._stats["skipped_interval"] += 1
            return TrainStepResult(loss=self._zero_loss(x),
                                   metrics={"loss": 0.0, "skipped": "interval"})
        loss = self.distill(x)
        self._sync_teacher()
        self._stats["distill_steps"] += 1
        self._stats["mean_kl"] = 0.9 * self._stats["mean_kl"] + 0.1 * float(loss.detach())
        return TrainStepResult(loss=loss, metrics={"loss": float(loss.detach()),
                                                   "distill_kl": float(loss.detach())})

    def _first_dev(self):
        p = next(self.student.parameters(), None)
        return p.device if p is not None else torch.device("cpu")

    # ── 推理接口 ──
    def distill_probe(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """推理探针：返回学生/教师输出与软标签散度（学生=实时，教师=EMA 稳定目标）。"""
        with torch.no_grad():
            s = self.student(x)
            t = self.teacher(x)
            kl = self.distill(x)
        return {"student_out": s, "teacher_out": t, "divergence": kl}

    # ── 自适应（复用 CognitiveDistillationController 思想：能量/熵信号→温度/强度） ──
    def adapt_from_signal(self, energy: float = 0.0, entropy: float = 0.0) -> Dict[str, float]:
        """能量高（活跃）→ 温度升（软化目标）；熵高（混乱）→ 强度降（保守蒸馏）。"""
        try:
            from common.L4_0_engines.cognitive.distillation.cognitive_distillation import (
                CognitiveDistillationController)
            ctrl = CognitiveDistillationController(
                base_temperature=self.temperature, base_alpha=self.alpha)
            p = ctrl.adapt_from_signal(float(energy), float(entropy))
            self.temperature = float(p.get("temperature", self.temperature))
            self.alpha = float(p.get("alpha", self.alpha))
            self._stats["temperature"] = self.temperature
            self._stats["alpha"] = self.alpha
            return p
        except Exception as e:  # noqa: BLE001
            _logger.warning("adapt_from_signal 执行失败: %s", e)
            return {"temperature": self.temperature, "alpha": self.alpha}

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats)

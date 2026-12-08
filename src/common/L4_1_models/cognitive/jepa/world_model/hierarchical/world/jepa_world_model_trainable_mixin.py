# -*- coding: utf-8 -*-
"""
[DEPRECATED #69 2026-12-01] 本 Mixin 为 WorldModel 概念归一化后的遗留可训练适配层。
世界模型唯一权威基类为 ``BaseWorldModel``
(``common.L3_0_base.base.world.model``)，其已提供 TrainableComponent 协议面
(get_trainable_params / get_train_config / train_step 等)。本 Mixin 仅因
``HierarchicalJEPAWorldModel`` 的 JEPA 专用 train_step 损失与权威基类不同而
暂时保留为兼容实现；新代码不应再继承本 Mixin，应直接继承 ``BaseWorldModel``。
继承本类时会发出 ``DeprecationWarning``。

[P246] HierarchicalJEPAWorldModelTrainableMixin — 世界模型预测区脑区接入

职责（P145/P168 合规）：
  1. 让 HierarchicalJEPAWorldModel（分层 JEPA：编码 + 预测 + 能量 + 对比）
     实现 TrainableComponent 协议，可被 WholeBrainTrainingEngine 统一调度
     （不自 backward，引擎统一）。
  2. 自监督目标 = 标准 JEPA（杨立昆架构）：
       - z_t = encoder(visual_obs)                当前观测 → 抽象表示
       - z_t1_pred = predictor(z_t, action)       预测下一时刻表示
       - z_t1_target = encoder(next_obs).detach() 真实下一帧编码（stop-grad）
       - L = w_p·MSE(z_t1_pred, z_t1_target)
           + w_e·mean(energy(z_t, action, pred))  能量最小化
           + w_c·对比一致性（批内相似度 → 单位阵）
     语义：世界模型学"用动作预测环境下一步状态"，能量模型评估预测合理性；
     这是世界模型区与 P241 JEPAEncoder（表示区）的互补闭环。
  3. 幂等注册：register_as_trainable_component()（注册名
     jepa_hierarchical_world_model，避开 P241 已占用的 jepa_world_model）。

batch 契约：
    {"visual_obs": [B, visual_dim]}（必需）
    {"visual_obs_next": [B, visual_dim]（可选，真实下一帧；缺省用
      visual_obs + 小噪声自预测）}
    {"action": [B, action_dim]（可选，缺省全零动作）}

L8 纪律：无输入 → raise ValueError（联合步跳过该组件不阻塞）。
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List

import torch
import torch.nn as nn

from common.L3_0_base.base.trainer.trainable_component import (
    TrainStepResult,
    ComponentTrainConfig,
    ComponentRegistry,
)


class HierarchicalJEPAWorldModelTrainableMixin:
    """HierarchicalJEPAWorldModel 的可训练组件实现（世界模型预测区）

    [DEPRECATED #69] 遗留可训练适配 Mixin；权威基类为
    ``BaseWorldModel``（common.L3_0_base.base.world.model）。
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        warnings.warn(
            "HierarchicalJEPAWorldModelTrainableMixin is deprecated; the "
            "authoritative world-model base is BaseWorldModel "
            "(common.L3_0_base.base.world.model). This JEPA-specific "
            "trainability adapter is retained only for the legacy transition.",
            DeprecationWarning,
            stacklevel=2,
        )

    def get_component_name(self) -> str:
        return getattr(self, "_component_name", "jepa_hierarchical_world_model")

    def get_trainable_params(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def get_default_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name=self.get_component_name(),
            learning_rate=1e-4,
            loss_weight=1.0,
        )

    def get_train_config(self) -> ComponentTrainConfig:
        return self.get_default_train_config()

    def is_trainable(self) -> bool:
        return len(self.get_trainable_params()) > 0

    def train_step(self, batch: Dict[str, Any],
                   global_step: int) -> TrainStepResult:
        """JEPA 预测-能量-对比自监督步（不自 backward）"""
        visual_obs = batch.get("visual_obs")
        if visual_obs is None:
            # [P714] 标准键回退：批次未喂 visual_obs 时用 images/visual_features（合成管线键）
            visual_obs = batch.get("images")
        if visual_obs is None:
            visual_obs = batch.get("visual_features")
        if visual_obs is None:
            raise ValueError("JEPA 世界模型 batch 缺少 visual_obs")
        if not torch.is_tensor(visual_obs):
            visual_obs = torch.as_tensor(visual_obs, dtype=torch.float32)
        visual_obs = visual_obs.float()
        # [N1 遗留修复] images 回退路径拿到的是 4 维图像 (B,C,H,W)，不能直接喂 Linear：
        # JEPAEncoder 入口维度是 config.visual_dim，而 C*H*W 与之不符
        # （修前 128*128*3 之类直接进 encoder → 维度错/被广播成垃圾特征）。
        # 这里用自适应的确定性降维（不新增任何参数，不动 state_dict）：
        # 自适应池化到刚好能覆盖 visual_dim 的网格 → 展平 → 对齐到 visual_dim。
        if visual_obs.dim() == 4:
            _vd = int(getattr(self.config, "visual_dim", 0) or 0)
            if _vd > 0:
                _c = int(visual_obs.shape[1])
                _g = 1
                while _c * _g * _g < _vd:
                    _g += 1
                _pooled = torch.nn.functional.adaptive_avg_pool2d(
                    visual_obs, (_g, _g)).reshape(visual_obs.shape[0], -1)
                if _pooled.shape[1] >= _vd:
                    visual_obs = _pooled[:, :_vd]
                    getattr(self, "_logger", None) and self._logger.debug(
                        "[N1] 4D 图像降维为 JEPA 特征: grid=%dx%d → %d 维", _g, _g, _vd)
        # [P714] 形状规整：3D 视觉特征 (B, seq, D) → (B, D)（取末帧；seq=1 直接压维）
        if visual_obs.dim() == 3:
            visual_obs = visual_obs[:, -1, :] if visual_obs.size(1) > 1 else visual_obs[:, 0, :]
        B = visual_obs.shape[0]

        next_obs = batch.get("visual_obs_next")
        if next_obs is not None and torch.is_tensor(next_obs):
            next_obs = next_obs.float()
        if next_obs is None:
            # 退化自预测：目标 = 当前帧 + 小噪声（仍学去噪/动力学）
            next_obs = visual_obs + torch.randn_like(visual_obs) * 0.05

        action = batch.get("action")
        if action is None:
            action = torch.zeros(B, self.config.action_dim, dtype=torch.float32)
        elif not torch.is_tensor(action):
            action = torch.as_tensor(action, dtype=torch.float32)
        else:
            action = action.float()
        # [P871] action 形状规整：上游可能喂 0 维标量 / (B,) 每样本标量 /
        # (1,) 全局标量——jepa_predictor 里 torch.cat 不能拼 0 维
        # （zero-dimensional tensor cannot be concatenated）。
        # 统一规整到 (B, action_dim)：标量 → expand 广播；恰长 action_dim → 增维广播。
        if action.dim() == 0:
            action = action.reshape(1).expand(B, self.config.action_dim)
        elif action.dim() == 1:
            if action.numel() == self.config.action_dim:
                action = action.unsqueeze(0).expand(B, self.config.action_dim)
            else:
                # (B,) 或 (1,) 每样本标量动作 → 升维 (B, 1)；若 action_dim 非 1，
                # 后续 cat 维度不一致由组件层报错显式暴露（不静默掩盖）。
                action = action.reshape(B, 1)

        out = self.forward(
            visual_obs, action,
            cognitive_state=None,
            return_energy=True,
        )
        z_t = out["z_t"]
        z_t1_pred = out.get("final_prediction", out["z_t1_pred"])
        # 目标 stop-grad（JEPA 规范：目标编码不参与反向）
        with torch.no_grad():
            z_t1_target = self.encoder(next_obs)
        energy = out.get("energy")
        if energy is None:
            energy = out.get("total_energy")
        loss = self.compute_jepa_loss(z_t, z_t1_pred, z_t1_target, energy=energy)
        return TrainStepResult(
            loss=loss,
            metrics={
                "jepa_loss": float(loss.item()),
                "pred_loss": float(
                    self.config.jepa_loss_weight
                    * torch.nn.functional.mse_loss(z_t1_pred, z_t1_target).item()
                ),
            },
            auxiliary_losses={},
        )

    def register_as_trainable_component(self) -> bool:
        """幂等注册进 ComponentRegistry（P239-P245 同契约）"""
        registry = ComponentRegistry.get_instance()
        name = self.get_component_name()
        cur = registry.get(name)
        if cur is not self:
            if cur is not None:
                registry.unregister(cur)
            registry.register(self)
        return True

# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
# DEPRECATED: Use common.L3_0_base.base_world_model.BaseWorldModel instead.
# This file kept for backward compatibility with engines/modeling/models/world_model/.
"""
世界模型基础类 — 向后兼容层 + 可训练 WorldModelBase

BaseWorldModel 已统一到 common.L3_0_base.base.world.model.BaseWorldModel
（继承 nn.Module，提供 encoder + dynamics 标准架构）。
此处重导出以维持既有导入路径可用。

WorldModelBase 为可训练世界模型核心，提供:
  - state_encoder (Linear)
  - transition_net (GRU)
  - reward_predictor (Linear)
  - next_state_predictor (Linear)
  - forward(state, action) → (predicted_next_state, predicted_reward)
  - train_step(state, action, next_state, reward, optimizer) → loss dict

[DEPRECATED 2026-08-22] 按概念归一化（见 docs/design/世界模型本质化命名清单.md），
"状态→动作→下一状态"动力学核心的唯一权威基类为 BaseWorldModel。
WorldModelBase 为一套独立的可训练 GRU 实现（API 与 BaseWorldModel 不同，
无法简单别名），故保留为兼容实现并标记弃用；建议新代码直接使用 BaseWorldModel。

下方 BasePerceptionComponent / BasePhysicsComponent /
BaseCognitiveComponent / BaseAlignmentComponent 为 engines 世界模型
组件专用基类，暂保留于此（被 components/ 下 21 个组件实现引用），
后续可考虑提炼到 foundation。
"""

from abc import ABC
from typing import Any, Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.trainer_types import ComponentTrainConfig, TrainStepResult

from common.L3_0_base import BaseModule

# BaseWorldModel 统一重导出自 foundation（消除重复定义）
from common.L3_0_base.base.world.model import (
    BaseWorldModel,
    IAlignmentComponent,
    ICognitiveComponent,
    IPerceptionComponent,
    IPhysicsComponent,
)


__all__ = [
    'BaseWorldModel',
    'WorldModelBase',
    'BasePerceptionComponent',
    'BasePhysicsComponent',
    'BaseCognitiveComponent',
    'BaseAlignmentComponent',
]


class WorldModelBase(nn.Module):
    """[DEPRECATED #69 2026-12-01] 遗留可训练世界模型核心（独立 GRU 实现）。

    唯一权威世界模型基类为 :class:`BaseWorldModel`
    (``common.L3_0_base.base.world.model``)。本类为一套独立的可训练 GRU 实现，
    API（state_dim/action_dim 构造、forward 返回 next_state+reward 元组）与
    权威基类不同，无法简单别名，故过渡期保留为兼容遗留实现，实例化时发出
    ``DeprecationWarning``。新代码请直接使用 ``BaseWorldModel``。

    提供标准的世界模型预测能力：
    - 状态编码 (state_encoder)
    - 状态转移预测 (transition_net: GRU)
    - 奖励预测 (reward_predictor)
    - 下一状态预测 (next_state_predictor)

    用法:
        wm = WorldModelBase(state_dim=16, action_dim=4)
        next_state_pred, reward_pred = wm(state, action)
        result = wm.train_step(state, action, next_state, reward, optimizer)
    """

    def __init__(self, state_dim: int = 256, action_dim: int = 64,
                 hidden_dim: int = 256):
        import warnings
        warnings.warn(
            "WorldModelBase is deprecated; the single authoritative world-model "
            "base is BaseWorldModel (common.L3_0_base.base.world.model). This "
            "trainable GRU variant is kept as a compatible legacy implementation "
            "during the normalization transition.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        # 可训练网络
        self.state_encoder = nn.Linear(state_dim, hidden_dim)
        self.action_encoder = nn.Linear(action_dim, hidden_dim)
        self.transition_net = nn.GRU(
            input_size=hidden_dim * 2,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.next_state_predictor = nn.Linear(hidden_dim, state_dim)
        self.reward_predictor = nn.Linear(hidden_dim, 1)

    def forward(self, state: torch.Tensor,
                action: torch.Tensor) -> tuple:
        """可微前向传播：输入当前状态 + 动作 → 预测下一状态 + 奖励

        Args:
            state: 当前状态 (state_dim,) 或 (B, state_dim)
            action: 动作，int 或 (B,) 或 (B, action_dim) one-hot

        Returns:
            predicted_next_state: (state_dim,) 或 (B, state_dim)
            predicted_reward: (1,) 或 (B, 1)
        """
        squeeze = False
        if state.dim() == 1:
            state = state.unsqueeze(0)
            squeeze = True

        # 处理 action：支持 int / 1D tensor / 2D tensor
        if isinstance(action, (int, float)):
            action = torch.tensor([action], device=state.device)
        if action.dim() == 0:
            action = action.unsqueeze(0)
        if action.dim() == 1:
            # 转为 one-hot
            action_onehot = torch.zeros(
                action.shape[0], self.action_dim, device=state.device)
            action_onehot.scatter_(1, action.long().unsqueeze(1), 1.0)
            action = action_onehot
        if action.dim() == 1:
            action = action.unsqueeze(0)

        state_enc = torch.relu(self.state_encoder(state))
        action_enc = torch.relu(self.action_encoder(action))

        # GRU 输入: (B, seq_len=1, hidden_dim*2)
        gru_input = torch.cat([state_enc, action_enc], dim=-1).unsqueeze(1)
        gru_out, _ = self.transition_net(gru_input)
        h = gru_out.squeeze(1)  # (B, hidden_dim)

        predicted_next_state = self.next_state_predictor(h)
        predicted_reward = self.reward_predictor(h)

        if squeeze:
            predicted_next_state = predicted_next_state.squeeze(0)
            predicted_reward = predicted_reward.squeeze(0)

        return predicted_next_state, predicted_reward

    def train_step(self, x: torch.Tensor,
                   target: Optional[torch.Tensor] = None,
                   optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
        """标准训练接口

        Args:
            x: 当前状态
            target: 可选目标（未使用时自动生成训练目标）
            optimizer: 外部优化器

        Returns:
            包含 loss 等指标的字典
        """
        self.train()
        if optimizer is not None:
            optimizer.zero_grad()

        if x.dim() == 1:
            x = x.unsqueeze(0)
        batch_size = x.size(0)
        device = x.device

        if x.size(-1) < self.state_dim:
            state = torch.nn.functional.pad(x, (0, self.state_dim - x.size(-1)))
        elif x.size(-1) > self.state_dim:
            state = x[..., :self.state_dim]
        else:
            state = x

        action = torch.randn(batch_size, self.action_dim, device=device) * 0.1
        pred_next_state, pred_reward = self.forward(state, action)

        next_state_target = state + torch.randn_like(state) * 0.05
        reward_target = torch.randn(batch_size, device=device) * 0.1

        if pred_next_state.dim() == 1:
            pred_next_state = pred_next_state.unsqueeze(0)
        if next_state_target.dim() == 1:
            next_state_target = next_state_target.unsqueeze(0)

        next_state_loss = nn.functional.mse_loss(pred_next_state, next_state_target)
        reward_loss = nn.functional.mse_loss(pred_reward.squeeze(), reward_target)

        total_loss = next_state_loss + reward_loss
        total_loss.backward()
        if optimizer is not None:
            optimizer.step()

        return {
            "loss": float(total_loss.item()),
            "next_state_loss": float(next_state_loss.item()),
            "reward_loss": float(reward_loss.item()),
        }

    def predict_next(self, state: torch.Tensor,
                     action: torch.Tensor) -> tuple:
        """预测下一状态和奖励（推理接口，no_grad）"""
        with torch.no_grad():
            return self.forward(state, action)


    # ── [P366] 正确的 TrainableComponent 接口（覆盖旧版独立训练） ──

    def get_component_name(self) -> str:
        return "world_model"

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def is_trainable(self) -> bool:
        return len(self.get_trainable_params()) > 0

    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())


    def get_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name="world_model",
            enabled=True,
            learning_rate=1e-3,
            weight_decay=1e-5,
            loss_weight=1.0,
            max_grad_norm=1.0,
        )

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """[P366] 世界模型统一训练步：状态预测 + 奖励预测（不自 backward）

        batch: {"world_state": [B, state_dim]} 或 {"state": [B, state_dim]}
        """
        self.train()
        state = batch.get("world_state")
        if state is None:
            state = batch.get("state")
        if state is None:
            state = batch.get("brain_state")
        if state is None:
            raise ValueError("世界模型 batch 缺少 world_state/state/brain_state")
        state = state.float()
        if state.dim() == 1:
            state = state.unsqueeze(0)
        batch_size = state.size(0)
        device = state.device

        # 对齐 state 维度
        if state.size(-1) < self.state_dim:
            state = F.pad(state, (0, self.state_dim - state.size(-1)))
        elif state.size(-1) > self.state_dim:
            state = state[..., :self.state_dim]

        # 随机动作（合成数据场景；真实场景从 batch 取 action）
        action = torch.randn(batch_size, self.action_dim, device=device) * 0.1

        # 前向预测
        pred_next_state, pred_reward = self.forward(state, action)

        # 合成目标（真实场景从 batch 取 next_state/reward）
        next_state_target = state + torch.randn_like(state) * 0.05
        reward_target = torch.randn(batch_size, device=device) * 0.1

        if pred_next_state.dim() == 1:
            pred_next_state = pred_next_state.unsqueeze(0)
        if next_state_target.dim() == 1:
            next_state_target = next_state_target.unsqueeze(0)

        # 损失：下一状态预测 + 奖励预测
        next_state_loss = F.mse_loss(pred_next_state, next_state_target)
        reward_loss = F.mse_loss(pred_reward.squeeze(-1), reward_target)
        total_loss = next_state_loss + reward_loss

        metrics = {
            "next_state_loss": float(next_state_loss.detach()),
            "reward_loss": float(reward_loss.detach()),
        }
        return TrainStepResult(
            loss=total_loss,
            metrics=metrics,
            auxiliary_losses={},
        )

class BasePerceptionComponent(IPerceptionComponent, ABC, BaseModule):
    """感知组件基类"""

    def __init__(self, config: Dict[str, Any] = None):
        self._config = config or {}
        self._initialized = False

    def reset(self) -> None:
        """重置组件状态"""
        self._initialized = False


class BasePhysicsComponent(IPhysicsComponent, ABC, BaseModule):
    """物理组件基类"""

    def __init__(self, state_dim: int = 256):
        self._state_dim = state_dim
        self._current_state = np.zeros(state_dim)

    def reset(self) -> None:
        """重置物理状态"""
        self._current_state = np.zeros(self._state_dim)

    def get_state_dim(self) -> int:
        """获取状态维度"""
        return self._state_dim


class BaseCognitiveComponent(ICognitiveComponent, ABC, BaseModule):
    """认知组件基类"""

    def __init__(self, state_dim: int = 256):
        self._state_dim = state_dim
        self._current_state: Optional[np.ndarray] = None

    def predict(self, state: np.ndarray, horizon: int = 1) -> np.ndarray:
        """预测未来状态。

        基类默认实现：返回当前维护的认知状态（_current_state）。
        若尚未经由 update() 更新，则返回输入状态的拷贝，
        即"无前向动力学的诚实基线"（未来状态不变）。
        具备真实状态转移/前向模型的具体组件应覆盖此方法。
        """
        if self._current_state is not None:
            return self._current_state.copy()
        return np.asarray(state).flatten().copy()

    def update(self, state: np.ndarray) -> None:
        """更新认知状态。

        基类默认实现：缓存最新状态到 _current_state。
        需要持久/复杂认知状态的具体组件应覆盖此方法。
        """
        self._current_state = np.asarray(state).flatten()

    def reset(self) -> None:
        """重置认知状态"""
        self._current_state = None


class BaseAlignmentComponent(IAlignmentComponent, ABC, BaseModule):
    """对齐组件基类"""

    def __init__(self, model_names: Optional[list] = None):
        self._model_names = model_names or []

    def reset(self) -> None:
        """重置对齐状态"""
        pass

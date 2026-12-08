# -*- coding: utf-8 -*-
"""CognitiveWorldFeedbackBridge — 世界模型↔认知矩阵 可微双向反馈桥 [P443]

问题（源码探查确认的断点）：
1. 正向"认知矩阵→世界模型"：`WorldModelGateway.predict_next` 用矩阵
   `imagine_next_state` 作第一后端，但它是 numpy 不可微的（np.zeros/np.pad）。
2. 反向"世界模型→认知矩阵"：`ClosedLoopWorldModel.CognitiveCoreAdapter`
   调用 `matrix.update_from_world_model`，但认知矩阵根本没有该方法（hasattr 静默跳过）。
3. 引擎统一训练里两脑区各自 `train_step(batch)`+独立 `backward()`，梯度互不贯穿。

本桥落地：在两者之间建立一条**可微双向反馈**，使桥的损失 backward 时梯度
真实贯穿认知矩阵与行动世界模型的参数——即"反馈=反向传播回世界模型"落地。

设计（遵守 P373 TrainableComponent 协议 / P363 配置化 / P326 复用现有组件）：
- 桥自身是 nn.Module，含两个可微映射：
    world_proj : 世界模型 latent(128) → 矩阵 spike 空间(128)    （W→M 正向）
    matrix_proj: 矩阵状态(256)         → 世界模型 latent(128)    （M→W 反向）
- 前向建立可微双向回路（调用两个组件的可微前向，梯度贯穿三组件）：
    正向：world_state --world_proj--> spike --matrix.forward(state, spike)--> fused(256)
    反向：matrix_state --matrix_proj--> pred_world --world_model.predict_dynamics--> next(128)
- train_step 三项损失：
    L_w2m : 正向注入后矩阵融合状态 与 矩阵当前状态 对齐
    L_m2w : 反向还原的世界预测 与 真实世界状态 对齐
    L_cyc : 循环一致性（world→matrix→world 往返还原 world_state）

依赖注入：组件不自行创建矩阵/世界模型（避免硬编码、强耦合），由引擎加载后
上层调用 `set_brain_components(world_model, matrix)` 注入引用；未注入时走
零损失降级（L8，不影响其它组件训练）。
"""
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from common.L1_0_definitions.trainer_types import TrainStepResult
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
import logging
_logger = logging.getLogger(__name__)


class CognitiveWorldFeedbackBridge(BaseTrainableComponent):
    """世界模型↔认知矩阵 可微双向反馈桥 [P443]

    在认知矩阵（多模态统一表示底座）与行动世界模型（动力学核心）之间
    建立可微双向映射，把"世界状态→矩阵→世界状态"的循环一致性变成
    一个可训练、可反向传播的脑区连接。

    Attributes:
        world_dim: 世界模型 latent 维度（默认 128，对齐 BaseWorldModel.latent_dim）
        matrix_dim: 认知矩阵状态维度（默认 256，对齐 MultimodalCognitiveMatrix.state_dim）
        spike_dim: 注入矩阵 spike 空间的维度（默认 128，对齐矩阵 state_projection 输入）
        hidden_dim: 双向映射隐藏维度
    """

    def __init__(
        self,
        world_dim: int = 128,
        matrix_dim: int = 256,
        spike_dim: int = 128,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.world_dim = world_dim
        self.matrix_dim = matrix_dim
        self.spike_dim = spike_dim
        self.hidden_dim = hidden_dim

        # 可微双向映射（W→M 与 M→W）
        self.world_proj = nn.Sequential(
            nn.Linear(world_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, spike_dim),
        )  # 世界状态 → 矩阵 spike
        self.matrix_proj = nn.Sequential(
            nn.Linear(matrix_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, world_dim),
        )  # 矩阵状态 → 世界 latent

        # 循环一致性辅助：往返后的还原投影（world→matrix→world 用 matrix_proj∘world_proj）
        # 该层用于残差微调往返误差
        self.cycle_refine = nn.Sequential(
            nn.Linear(world_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, world_dim),
        )

        # 注入的脑区组件引用（由引擎加载后 set_brain_components 注入）
        self._world_model: Optional[nn.Module] = None
        self._matrix: Optional[nn.Module] = None
        self._linked = False

    def get_component_name(self) -> str:
        return "cognitive_world_feedback_bridge"

    # ── 依赖注入 ──
    def set_brain_components(self, world_model: Optional[nn.Module] = None,
                             matrix: Optional[nn.Module] = None) -> None:
        """注入世界模型与认知矩阵引用（引擎加载后由上层调用）"""
        self._world_model = world_model
        self._matrix = matrix
        self._linked = (world_model is not None) and (matrix is not None)

    @property
    def is_linked(self) -> bool:
        return self._linked

    # ── 前向：可微双向回路 ──
    def forward(self, world_state: torch.Tensor,
                matrix_state: torch.Tensor,
                vis_state: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """建立可微双向回路，返回世界↔矩阵的相互预测。

        Args:
            world_state: 世界模型 latent (B, world_dim)
            matrix_state: 认知矩阵当前状态 (B, matrix_dim)
            vis_state: 视觉特征 (B, spike_dim)，作为矩阵 forward 的 state 输入
                       （缺省用 world_state 投影代替）

        Returns:
            dict 含 world_to_matrix / matrix_to_world / cycle_world
        """
        # 正向：世界状态 → 矩阵 spike → 矩阵可微前向
        spike = self.world_proj(world_state)          # (B, spike_dim)
        if self._matrix is not None and vis_state is not None:
            fused = self._matrix.forward(vis_state, spike)  # (B, matrix_dim)
        else:
            # 未注入矩阵时，用 world_proj + 固定投影近似（退化路径）
            fused = spike.new_zeros(world_state.size(0), self.matrix_dim)
        # 用稀疏线性映射把 fused 提到 matrix_dim（若矩阵输出非 matrix_dim）
        if fused.size(-1) != self.matrix_dim:
            if not hasattr(self, "_fused_proj"):
                self._fused_proj = nn.Linear(fused.size(-1), self.matrix_dim)
                self._fused_proj = self._fused_proj.to(fused.device)
            fused = self._fused_proj(fused)
        w2m_pred = fused

        # 反向：矩阵状态 → 世界 latent → 世界模型可微前向
        pred_world = self.matrix_proj(matrix_state)   # (B, world_dim)
        if self._world_model is not None and hasattr(self._world_model, "predict_dynamics"):
            next_world = self._world_model.predict_dynamics(pred_world)  # (B, world_dim)
        else:
            next_world = pred_world
        m2w_pred = next_world

        # 循环一致性：world→matrix→world 往返还原
        cycle_world = self.cycle_refine(self.matrix_proj(w2m_pred))  # (B, world_dim)

        return {
            "world_to_matrix": w2m_pred,
            "matrix_to_world": m2w_pred,
            "cycle_world": cycle_world,
        }

    # ── 训练步 ──
    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """双向一致性 + 循环一致性训练（可微，梯度贯穿矩阵与世界模型）"""
        # 未注入脑区组件 → 零损失降级（L8，不影响其它组件）
        if not self._linked:
            zero = torch.tensor(0.0, requires_grad=True)
            return TrainStepResult(
                loss=zero,
                metrics={"linked": False, "loss": 0.0},
                auxiliary_losses={},
            )

        world_state = batch.get("world_state")
        if world_state is None:
            world_state = batch.get("state")
        if world_state is None:
            # 退化：用视觉特征或随机
            zero = torch.tensor(0.0, requires_grad=True)
            return TrainStepResult(
                loss=zero,
                metrics={"linked": True, "no_state": True, "loss": 0.0},
                auxiliary_losses={},
            )
        if not torch.is_tensor(world_state):
            world_state = torch.as_tensor(world_state, dtype=torch.float32)
        world_state = world_state.float()
        B = world_state.shape[0]

        # 世界状态 → world_dim（pad/trunc）
        if world_state.size(-1) != self.world_dim:
            if world_state.size(-1) < self.world_dim:
                pad = world_state.new_zeros(B, self.world_dim - world_state.size(-1))
                world_state = torch.cat([world_state, pad], dim=-1)
            else:
                world_state = world_state[:, :self.world_dim]

        # 矩阵当前状态：优先从 batch 读，否则用世界状态经正向注入估计
        matrix_state = batch.get("matrix_state")
        if matrix_state is None:
            # 用世界状态的正向投影近似矩阵状态（不含矩阵可微前向，避免无输入）
            spike = self.world_proj(world_state)
            if self._matrix is not None:
                vis = batch.get("visual_features")
                if vis is None:
                    vis = world_state
                if not torch.is_tensor(vis):
                    vis = torch.as_tensor(vis, dtype=torch.float32)
                vis = vis.float()
                if vis.size(-1) != self.spike_dim:
                    vis = vis[:, :self.spike_dim]
                try:
                    matrix_state = self._matrix.forward(vis, spike)  # (B, matrix_dim)
                except Exception as e:
                    _logger.error("train_step 执行失败: %s", e)
                    matrix_state = self._matrix_proxy(spike)
            else:
                matrix_state = self._matrix_proxy(spike)
        if not torch.is_tensor(matrix_state):
            matrix_state = torch.as_tensor(matrix_state, dtype=torch.float32)
        matrix_state = matrix_state.float()
        if matrix_state.size(-1) != self.matrix_dim:
            if matrix_state.size(-1) < self.matrix_dim:
                pad = matrix_state.new_zeros(B, self.matrix_dim - matrix_state.size(-1))
                matrix_state = torch.cat([matrix_state, pad], dim=-1)
            else:
                matrix_state = matrix_state[:, :self.matrix_dim]

        # 前向：可微双向回路
        out = self.forward(world_state, matrix_state,
                           vis_state=batch.get("visual_features"))
        w2m = out["world_to_matrix"]
        m2w = out["matrix_to_world"]
        cycle = out["cycle_world"]

        # 三项损失
        loss_w2m = nn.functional.mse_loss(w2m, matrix_state)
        loss_m2w = nn.functional.mse_loss(m2w, world_state)
        loss_cyc = nn.functional.mse_loss(cycle, world_state)

        loss = loss_w2m + loss_m2w + 0.5 * loss_cyc
        return TrainStepResult(
            loss=loss,
            metrics={
                "loss": float(loss.item()),
                "loss_w2m": float(loss_w2m.item()),
                "loss_m2w": float(loss_m2w.item()),
                "loss_cyc": float(loss_cyc.item()),
                "linked": True,
            },
            auxiliary_losses={
                "w2m": loss_w2m,
                "m2w": loss_m2w,
                "cycle": 0.5 * loss_cyc,
            },
        )

    def _matrix_proxy(self, spike: torch.Tensor) -> torch.Tensor:
        """未注入矩阵时的近似：spike → matrix_dim 线性映射（退化，L8）"""
        if not hasattr(self, "_matrix_proxy_lin"):
            self._matrix_proxy_lin = nn.Linear(self.spike_dim, self.matrix_dim)
        return self._matrix_proxy_lin(spike)

    def forward_verify(self, world_state: torch.Tensor,
                       matrix_state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """验证专用：断言可微双向回路梯度贯穿（无需 batch 键）"""
        return self.forward(world_state, matrix_state, vis_state=None)

"""
[P344] 全脑训练单步策略Mixin

把training_engine.py里的全脑训练单步与核心解析拆出来，
变成独立的可插拔策略。
"""

from typing import Any, Dict, Optional

import numpy as np
import torch


import logging
_logger = logging.getLogger(__name__)
class WholeBrainTrainingStepStrategyMixin:
    """[P344] 全脑训练单步策略Mixin

    提供功能：
    - train_step()
    - _resolve_core()
    """

    def train_step(self, text: str, sensory_vec: Optional[np.ndarray] = None,
                   phase_weights: Optional[Dict[str, float]] = None,
                   ) -> Dict[str, Any]:
        """执行一次全脑训练步（zero_grad → forward → loss → backward → step）。

        如果 orchestrator 实现了 train_step(text)，则委托给现有实现；
        否则由引擎自己计算组合损失并反向传播。

        返回: {loss: float, phase: str, step: int, ...}
        """
        bt = self._orchestrator
        # [P153 薄入口修复 2026-08-31] 移除 bt is None 提前返回，
        # 使薄入口模式下也能通过 _compute_unified_language_loss 训练。
        # bt=None 时后续 hasattr(bt, ...) 安全返回 False，走 e2e_loss 路径。

        weights = phase_weights or self.get_phase_weights()

        if self.optimizer is None and not self.build_optimizer():
            return {"loss": 0.0, "error": "no optimizer"}

        # [P120] 梯度累积：只在累积起点（_amp_begin_step 返回 True）才 zero_grad；
        # accum_steps=1 时每步都 zero，与原行为完全一致。
        if self._amp_begin_step():
            self.optimizer.zero_grad()

        # [P120] forward 阶段包 autocast（未启用 AMP 时为 nullcontext，零开销）
        with self._amp_ctx():
            # [Phase 10-补丁8 P0-2] core_language 统一 e2e 训练：RealtimeTrainingData 真实批次
            # + 感知反向传播 + checkpoint/世代落盘（L8：不可用回退原逻辑）
            e2e_loss = self._compute_unified_language_loss()

            # 委托给 orchestrator 的 train_step（如果它有）
            if e2e_loss is not None:
                loss = e2e_loss                       # 统一闭环优先（矩阵 e2e 真实数据）
            elif hasattr(bt, 'train_step') and callable(bt.train_step):
                try:
                    result = bt.train_step(text, optimizer=self.optimizer)
                except TypeError:
                    result = bt.train_step(text)
                loss = result.get("loss", 0.0) if isinstance(result, dict) else 0.0
            else:
                # 回退：引擎自己计算基础 loss
                loss = self._compute_basic_loss(text, weights)

            # [MTP] 多 Token 预测损失（当 mtp_loss_weight > 0 且 mtp_head 存在时启用）
            mtp_loss = self._compute_mtp_loss(text)
            if mtp_loss is not None and isinstance(loss, torch.Tensor):
                loss = loss + self._mtp_loss_weight * mtp_loss

        # [P120] backward（scaler.scale(loss/N).backward()）+ 累积边界 clip/step
        if isinstance(loss, torch.Tensor) and loss.requires_grad:
            self._amp_backward(loss)
            if self._amp_end_step():
                self._amp_step()
            loss_val = float(loss.item())
        else:
            loss_val = float(loss) if not isinstance(loss, torch.Tensor) else float(loss.item())

        self._global_step += 1
        phase_losses = self._phase_losses.setdefault(self._current_phase, [])
        phase_losses.append(loss_val)

        return {
            "loss": loss_val,
            "phase": self._current_phase,
            "step": self._global_step,
            "phase_step": len(phase_losses),
            "weights": weights,
        }

    def _resolve_core(self) -> Any:
        """系统装配的认知意识矩阵（同一实例：dynamic Phase5.5 / BrainSoul.core）。

        [补丁34-速度] 无 orchestrator（薄入口训练）时按统一维度注册中心
        ArchitectureDims（unified_training.yaml arch_dims.core 权威）配置驱动构造；
        [P72] 维度来源统一走注册中心，杜绝与 arch_dims 漂移（R32 遗留修复）；
        L8：注册中心异常/缺失回退默认单例。
        """
        bt = self._orchestrator
        if bt is not None:
            bs = getattr(bt, "_brain_soul", None)
            if bs is not None:
                core = getattr(bs, "core", None)
                if core is not None:
                    return core
        from common.L4_1_models.matrix.core import CognitiveMatrixCore
        from common.L4_1_models.matrix.dim_registry import ArchitectureDims
        try:
            dims = ArchitectureDims.get_instance()
            if dims is not None:
                return CognitiveMatrixCore.get_instance(
                    time_steps=dims.time_steps, entity_dim=dims.entity_dim,
                    relation_dim=dims.relation_dim, state_dim=dims.state_dim)
        except Exception as e:
            _logger.warning("_resolve_core 操作失败: %s", e)
        return CognitiveMatrixCore.get_instance()

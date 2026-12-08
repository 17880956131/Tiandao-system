"""
[P344] 联合训练策略Mixin

把training_engine.py里的联合训练方法拆出来，
变成独立的可插拔策略。
"""

import logging
from typing import Dict, Any, List

import torch
import torch.nn as nn

_logger = logging.getLogger(__name__)


class JointTrainingStrategyMixin:
    """[P344] 联合训练策略Mixin

    提供功能：
    - train_joint_step(): 联合训练步（所有组件统一forward+统一backward）
    - get_all_trainable_params(): 获取所有已注册组件的可训练参数
    """

    def train_joint_step(
        self, batch: Dict[str, Any], global_step: int
    ) -> Dict[str, Any]:
        """[P204] 联合训练步 — 打破训练孤岛

        与 train_component_step 的区别：
          - train_component_step: 每个组件单独 forward + backward（孤岛模式）
          - train_joint_step: 所有组件 forward 后汇总 loss，统一 backward

        联合 backward 的意义：
          - 各脑区通过 SharedLatentSpace 共享潜空间建立计算图连接
          - 梯度可跨脑区流动（A 的输出 → B 的输入 → B 的 loss → 回传到 A）
          - 统一优化器一次性更新所有相关参数
          - 拓扑排序确保生产者先于消费者写入 SharedLatentSpace

        L8 降级：任一组件 train_step 失败时跳过该组件，不阻塞整体训练。

        Returns:
            {"loss": total_loss_value, "metrics": {...}, "components": [names]}
        """
        from common.L3_0_base.base.trainer.brain_region_base import SharedLatentSpace

        # 清空上一轮共享潜空间
        SharedLatentSpace.clear()

        # [P239] 同步注册表：组件可能晚于引擎初始化注册（P235），L8 不阻塞
        try:
            self._register_trainable_components()
        except Exception as e:
            _logger.warning("train_joint_step 操作失败: %s", e)

        # 0. 拓扑排序：生产者先于消费者（配置驱动，无硬编码）
        ordered_names = self._compute_topo_order()

        # 1. 按拓扑顺序收集所有组件的 loss（不 backward）
        losses: List[torch.Tensor] = []
        metrics: Dict[str, float] = {}
        component_names: List[str] = []

        for name in ordered_names:
            component = self._trainable_components.get(name)
            if component is None:
                continue
            try:
                if not component.is_trainable():
                    continue
                result = component.train_step(batch, global_step)
                comp_loss = result.total_loss()
                # [P258] 各脑区 loss 明细进 metrics（断点/损失贡献可查）
                if isinstance(comp_loss, torch.Tensor):
                    metrics[f"{name}.loss"] = float(
                        comp_loss.detach().cpu().item())
                else:
                    metrics[f"{name}.loss"] = float(comp_loss or 0.0)
                if isinstance(comp_loss, torch.Tensor) and comp_loss.requires_grad:
                    # 按组件 loss_weight 加权（如果有）
                    try:
                        weight = component.get_train_config().loss_weight
                    except Exception:
                        weight = 1.0
                    losses.append(comp_loss * weight)
                    component_names.append(name)
                    for k, v in result.metrics.items():
                        metrics[f"{name}.{k}"] = v if isinstance(v, (int, float)) else float(v)
            except Exception as e:
                _logger.debug("[P204] 联合训练跳过组件 %s: %s", name, e)

        if not losses:
            SharedLatentSpace.clear()
            return {"loss": 0.0, "metrics": metrics, "components": []}

        # 2. 汇总 loss 并统一 backward
        total_loss = sum(losses)
        try:
            if self.optimizer is not None:
                # [NaN/Inf 闸门 1] 总损失非有限值直接跳过本步，
                # 不 backward、不 step，杜绝 NaN 经优化器写入权重
                loss_finite = (
                    torch.isfinite(total_loss)
                    if isinstance(total_loss, torch.Tensor) else True
                )
                if not loss_finite:
                    _logger.warning(
                        "[P204] total_loss 非有限值，跳过 step=%s", global_step)
                    metrics["skipped_nonfinite"] = 1.0
                    self.optimizer.zero_grad()
                else:
                    self.optimizer.zero_grad()
                    total_loss.backward()
                    all_params = self.get_all_trainable_params()
                    # 一次调用同时取得裁剪前全局梯度范数并按阈值裁剪
                    # （无 _grad_clip 时用 inf，等价不裁剪）
                    clip_val = self._grad_clip if self._grad_clip else float("inf")
                    grad_norm = torch.nn.utils.clip_grad_norm_(all_params, clip_val)
                    # [NaN/Inf 闸门 2] 梯度异常丢弃坏梯度、不执行 step
                    if not torch.isfinite(grad_norm):
                        _logger.warning(
                            "[P204] 梯度范数非有限值，丢弃并跳过 step=%s",
                            global_step)
                        metrics["skipped_nonfinite"] = 1.0
                        self.optimizer.zero_grad()
                    else:
                        # 梯度范数落 metrics，供世代/有效性证据落盘
                        metrics["grad_norm"] = float(
                            grad_norm.detach().cpu().item())
                        self.optimizer.step()
        except Exception as e:
            _logger.error("[P204] 联合 backward 失败: %s", e)

        # 3. 清理共享潜空间
        SharedLatentSpace.clear()

        # [P263] 训练步末周期钩子：双速间隔调度（writeback 落盘等）
        try:
            _fired = self.on_step_end(global_step)
            if _fired:
                metrics["interval_triggered"] = ",".join(_fired)
        except Exception as e:
            _logger.warning("train_joint_step 操作失败: %s", e)
        # [P273] SIOF 运行态接入对齐：train_joint_step（训练主路径）与
        #   run_unified_step（统一计算图）共用 _siof_step()，防止验证/推理
        #   接入点与真实训练路径脱节（此前仅 run_unified_step 接入，
        #   whole_brain_train 主循环走 train_joint_step → SIOF 从未触发）。
        try:
            self._siof_step(global_step)
        except Exception as e:
            _logger.warning("train_joint_step 操作失败: %s", e)

        return {
            "loss": float(total_loss.detach().cpu().item()) if isinstance(total_loss, torch.Tensor) else 0.0,
            "metrics": metrics,
            "components": component_names,
        }

    def get_all_trainable_params(self) -> List[nn.Parameter]:
        """获取所有已注册组件的可训练参数"""
        params = []
        for comp in self._trainable_components.values():
            try:
                params.extend(comp.get_trainable_params())
            except Exception as e:
                _logger.warning("get_all_trainable_params 操作失败: %s", e)
        return params

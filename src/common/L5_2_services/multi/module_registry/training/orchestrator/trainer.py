# -*- coding: utf-8 -*-
"""
[P526 归位合并 2026-10-09] 训练组件（TrainingOrchestratorTrainer）：
  - 归位说明：训练组件应位于 L4 引擎层（L4_0_engines/infra/training/multi_module/
    为权威实现）；本文件所在 L5_2_services/multi/... 为历史布局残留，
    因同包 core.py 依赖暂留原处，已登记架构审计（禁止新增该路径依赖）。
  - 归位修复：补 BaseTrainableComponent import（原缺 import → import 即 NameError）
"""

from __future__ import annotations

import logging
import time
import traceback
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    import torch.optim as optim
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    torch = None
    F = None
    optim = None

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent  # [P526] 归位修复：缺 import → NameError
from common.L5_2_services.multi.module_registry.training.orchestrator.core import TrainingOrchestratorCore
from common.L4_0_engines.infra.training.multi_module.orchestrator import TrainingResult
from common.L2_0_tools.loader.module import L2ModuleAwareWeightLoader

logger = logging.getLogger("MultiModuleTrainingOrchestrator.Trainer")


class TrainingOrchestratorTrainer(BaseTrainableComponent, TrainingOrchestratorCore):
    """(P37 审计：项目共61个Orchestrator类。TrainingOrchestratorTrainer是多模块训练器实现，继承TrainingOrchestratorCore，添加step/epoch/loss_history训练循环管理。)

    训练器相关（已改造为 TrainableComponent）

    [P346] 新增 train_step() 统一训练接口
    """

    def get_component_name(self) -> str:
        return "training_orchestrator"

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """统一训练接口：占位实现，实际训练逻辑在 step() 中（过渡期）"""
        return TrainStepResult(loss=torch.tensor(0.0, requires_grad=True), metrics={})

    def __init__(self, device: str = "cpu"):
        super().__init__(device)
        self._step = 0
        self._epoch = 0
        self._loss_history: List[Dict[str, float]] = []
        self._best_loss = float('inf')
        self.weight_loader = L2ModuleAwareWeightLoader.get_instance()

    def step(self, sensory_data: np.ndarray,
             targets: Optional[torch.Tensor] = None,
             compute_losses: bool = True) -> TrainingResult:
        """统一训练步骤"""
        start_time = time.time()
        self._step += 1

        if not _HAS_TORCH or self.optimizer is None:
            return TrainingResult(
                step=self._step,
                total_loss=0.0,
                warnings=["PyTorch或优化器不可用"]
            )

        try:
            if isinstance(sensory_data, np.ndarray):
                sensory_tensor = torch.tensor(sensory_data, dtype=torch.float32, device=self.device)
            else:
                sensory_tensor = sensory_data.to(self.device)

            if sensory_tensor.dim() == 2:
                sensory_tensor = sensory_tensor.unsqueeze(0)

            forward_results = self._forward(sensory_tensor, targets)

            if compute_losses:
                losses = self._compute_losses(forward_results, targets)
            else:
                losses = {"main": forward_results.get("main_loss", torch.tensor(0.0))}

            total_loss = torch.tensor(0.0, device=self.device)
            module_losses = {}

            for loss_name, loss_value in losses.items():
                if torch.is_tensor(loss_value):
                    loss_value = loss_value.mean()
                else:
                    loss_value = torch.tensor(loss_value, device=self.device)

                weight = 1.0
                if loss_name != "main":
                    tm = self.modules.get(loss_name)
                    if tm:
                        weight = tm.loss_weight

                total_loss = total_loss + loss_value * weight
                module_losses[loss_name] = loss_value.item()

            self.optimizer.zero_grad()
            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                [p for pg in self.optimizer.param_groups for p in pg["params"]],
                max_norm=1.0
            )

            self.optimizer.step()

            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.CosineAnnealingWarmRestarts):
                    self.scheduler.step()
                else:
                    self.scheduler.step(total_loss)

            module_gradients = {}
            for module_id, tm in self.modules.items():
                if tm.trainable and tm.enabled:
                    grad_norm = sum(
                        p.grad.norm().item()
                        for p in tm.module.parameters()
                        if p.grad is not None
                    )
                    module_gradients[module_id] = grad_norm

            self._loss_history.append({
                "step": self._step,
                "total_loss": total_loss.item(),
                **module_losses
            })

            if total_loss.item() < self._best_loss:
                self._best_loss = total_loss.item()

            return TrainingResult(
                step=self._step,
                total_loss=total_loss.item(),
                main_loss=module_losses.get("main", 0.0),
                module_losses=module_losses,
                module_gradients=module_gradients,
                duration_ms=(time.time() - start_time) * 1000
            )

        except Exception as e:
            logger.error("[训练] 步骤 %d 失败: %s", self._step, e)
            logger.debug(traceback.format_exc())
            return TrainingResult(
                step=self._step,
                total_loss=self._best_loss,
                warnings=[f"训练失败: {e}"]
            )

    def save_checkpoint(self, path: str,
                       metadata: Optional[Dict[str, Any]] = None,
                       version: str = "1.0.0") -> bool:
        """保存checkpoint"""
        if not _HAS_TORCH:
            return False

        try:
            modules_to_save = {
                module_id: tm.module
                for module_id, tm in self.modules.items()
                if tm.enabled
            }

            success = self.weight_loader.save_checkpoint(
                path=path,
                modules=modules_to_save,
                metadata={
                    "step": self._step,
                    "epoch": self._epoch,
                    "best_loss": self._best_loss,
                    "optimizer_state": self.optimizer.state_dict() if self.optimizer else None,
                    **(metadata or {})
                },
                version=version
            )

            if success:
                logger.info("[保存] 统一checkpoint已保存: %s", path)

            return success

        except Exception as e:
            logger.error("[保存] checkpoint保存失败: %s", e)
            return False

    def load_checkpoint(self, path: str,
                        strict: bool = False,
                        ignore_missing: bool = True) -> Dict[str, Any]:
        """加载checkpoint（兼容性处理）"""
        if not _HAS_TORCH:
            return {"success": False, "error": "PyTorch不可用"}

        reports = {}
        total_success = True
        all_matched = []
        all_missing = []

        for module_id, tm in self.modules.items():
            if not tm.enabled:
                continue

            try:
                report = self.weight_loader.load_module_weights(
                    checkpoint_path=path,
                    module=tm.module,
                    module_id=module_id,
                    ignore_missing=ignore_missing
                )
                reports[module_id] = report

                if report.success:
                    all_matched.extend(report.matched_keys)
                else:
                    all_missing.extend(report.missing_keys)
                    if strict:
                        total_success = False

            except Exception as e:
                logger.warning("[加载] 模块 %s 加载失败: %s", module_id, e)
                reports[module_id] = {"success": False, "error": str(e)}
                all_missing.append(module_id)
                if strict:
                    total_success = False

        optimizer_loaded = False
        if total_success or not strict:
            try:
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                if "optimizer_state" in checkpoint and self.optimizer:
                    self.optimizer.load_state_dict(checkpoint["optimizer_state"])
                    optimizer_loaded = True
            except Exception as e:
                logger.warning("[加载] 优化器状态加载失败: %s", e)

        result = {
            "success": total_success,
            "reports": reports,
            "optimizer_loaded": optimizer_loaded,
            "total_matched": len(all_matched),
            "total_missing": len(all_missing),
            "compatibility": self._get_overall_compatibility(reports)
        }

        logger.info("[加载] checkpoint加载完成: success=%s matched=%d missing=%d",
                    total_success, len(all_matched), len(all_missing))

        return result

    def get_training_state(self) -> Dict[str, Any]:
        """获取训练状态（含step/epoch/best_loss）"""
        return {
            "step": self._step,
            "epoch": self._epoch,
            "best_loss": self._best_loss,
            "history_length": len(self._loss_history)
        }

    def summary(self) -> str:
        """获取训练摘要"""
        lines = [
            "=" * 60,
            "MultiModuleTrainingOrchestrator 训练摘要",
            "=" * 60,
            f"步骤: {self._step}",
            f"最佳损失: {self._best_loss:.6f}",
            "",
            "已注册模块:",
        ]

        for module_id, tm in sorted(self.modules.items()):
            status = "✓" if tm.enabled else "✗"
            trainable = "T" if tm.trainable else "F"
            params = sum(p.numel() for p in tm.module.parameters())
            lines.append(
                f"  [{status}{trainable}] {module_id:30s} "
                f"role={tm.role.value:12s} v{tm.version} "
                f"lr_scale={tm.lr_scale:.2f} params={params:,}"
            )

        if self.optimizer:
            total_params = sum(
                sum(p.numel() for p in pg["params"])
                for pg in self.optimizer.param_groups
            )
            lines.append(f"\n优化器: {len(self.optimizer.param_groups)} 组, {total_params:,} 参数")

        lines.append("=" * 60)
        return "\n".join(lines)


__all__ = [
    "TrainingOrchestratorTrainer",
]

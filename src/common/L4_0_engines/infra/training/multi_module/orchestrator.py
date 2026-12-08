# -*- coding: utf-8 -*-
"""
MultiModuleTrainingOrchestrator — 多模块统一训练编排器 v1.0

核心问题：
  子模块会动态变化（替换/删除/升级），需要统一训练机制。

解决方案：
  1. 注册所有可训练的子模块
  2. 统一收集参数到一个优化器
  3. 统一反向传播，梯度分配给所有模块
  4. 统一的checkpoint保存和加载（带版本信息）
  5. 兼容性加载机制，处理模块变化

架构：
  ┌──────────────────────────────────────────────────────────────┐
  │  MultiModuleTrainingOrchestrator                            │
  │                                                              │
  │  ┌──────────────────────────────────────────────────────┐  │
  │  │  ModuleRegistry                                      │  │
  │  │  ├── 主模型 (始终参与训练)                           │  │
  │  │  ├── 感知编码器 (可选参与训练)                        │  │
  │  │  ├── 验证模块 (可选参与训练)                          │  │
  │  │  ├── 认知模块 (可选参与训练)                          │  │
  │  │  └── 辅助模块 (可选参与训练)                          │  │
  │  └──────────────────────────────────────────────────────┘  │
  │                                                              │
  │  ┌──────────────────────────────────────────────────────┐  │
  │  │  UnifiedOptimizer                                    │  │
  │  │  所有模块参数 → 单一AdamW优化器                      │  │
  │  └──────────────────────────────────────────────────────┘  │
  │                                                              │
  │  ┌──────────────────────────────────────────────────────┐  │
  │  │  UnifiedLoss                                        │  │
  │  │  loss = 主损失 + Σ(子模块损失 * 权重)                │  │
  │  │  主损失: MSE(pred, target)                          │  │
  │  │  子模块损失: 各模块的自定义损失                       │  │
  │  └──────────────────────────────────────────────────────┘  │
  │                                                              │
  │  ┌──────────────────────────────────────────────────────┐  │
  │  │  SmartCheckpoint (ModuleAwareWeightLoader)            │  │
  │  │  ├── 保存: 所有模块state_dict + 版本信息             │  │
  │  │  └── 加载: 兼容性加载，忽略不匹配的模块               │  │
  │  └──────────────────────────────────────────────────────┘  │
  └──────────────────────────────────────────────────────────────┘

使用：
  orchestrator = MultiModuleTrainingOrchestrator()
  
  # 注册模块
  orchestrator.register_module("tiandao_core_model", model, trainable=True)
  orchestrator.register_module("triple_verification", triple_verifier, trainable=False)
  orchestrator.register_module("cognitive_matrix", matrix, trainable=False)
  
  # 构建优化器
  orchestrator.build_optimizer(lr=1e-3)
  
  # 统一训练步骤
  result = orchestrator.step(sensory_data, targets)
  
  # 保存checkpoint
  orchestrator.save_checkpoint("data/checkpoints/unified.pt")
  
  # 加载checkpoint（处理模块变化）
  orchestrator.load_checkpoint("data/checkpoints/unified.pt")
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

# 提升归位记录（2026-07-07，P4-4f）：
#   原位置: common.L2_0_tools.training.multi.module_registry.training.orchestrator
#   新位置: common.L4_0_engines.infra.training.multi_module.orchestrator  (本文件)
#   原因:   BaseModule 子类是行为类（多模块训练编排器，有完整生命周期），应在 L4 引擎层
#   原 L2 路径已替换为薄壳重导出，向后兼容旧 import。

from common.L3_0_base import BaseModule

import logging
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
_logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError as e:
    _logger.debug("orchestrator 执行失败: %s", e)
    _HAS_TORCH = False
    torch = None
    nn = None
    optim = None
    F = None

try:
    from common.L2_0_tools.loader.module import ModuleAwareWeightLoader
except ImportError as e:
    _logger.debug("orchestrator 执行失败: %s", e)
    class L4MultiModuleWeightLoader:
        """Fallback: L4 ModuleAwareWeightLoader 不可用时的空实现"""
        _instance = None
        @classmethod
        def get_instance(cls):
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance
        def load_weights(self, *a, **kw): return None
        def check_compatibility(self, *a, **kw): return CompatibilityLevel.UNKNOWN

from ._types import CompatibilityLevel, ModuleRole, TrainableModule, TrainingResult

logger = logging.getLogger("MultiModuleTrainingOrchestrator")
_l = logging.getLogger(__name__)


class MultiModuleTrainingOrchestrator(BaseModule):
    """
    (P37 审计：项目共61个Orchestrator类。MultiModuleTrainingOrchestrator是多模块统一训练编排器，单一优化器+统一损失函数+智能checkpoint管理。)
    多模块统一训练编排器
    
    统一管理所有子模块的训练，确保：
    1. 单一优化器，所有参数统一更新
    2. 统一的损失函数，权重可配置
    3. 智能checkpoint保存和加载（带版本信息）
    4. 模块动态变化的兼容性处理
    """
    
    _instance: Optional["MultiModuleTrainingOrchestrator"] = None
    
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device) if _HAS_TORCH else None
        self.modules: Dict[str, TrainableModule] = {}
        self.optimizer: Optional[optim.Optimizer] = None
        self.scheduler = None
        self.weight_loader = ModuleAwareWeightLoader.get_instance()
        
        self._step = 0
        self._epoch = 0
        self._loss_history: List[Dict[str, float]] = []
        self._best_loss = float('inf')
        
        # 配置
        self._base_lr = 1e-3
        self._base_weight_decay = 1e-5
    
    @classmethod
    def get_instance(cls) -> "MultiModuleTrainingOrchestrator":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    @classmethod
    def reset_instance(cls):
        """重置单例（测试用）"""
        cls._instance = None
    
    # ── 模块注册 ──
    
    def register_module(self, module_id: str, module: Any,
                      role: ModuleRole = ModuleRole.AUXILIARY,
                      trainable: bool = True,
                      lr_scale: float = 1.0,
                      loss_weight: float = 1.0,
                      version: str = "1.0.0",
                      **kwargs) -> TrainableModule:
        """注册模块"""
        if module_id in self.modules:
            logger.warning("[注册] 模块 %s 已存在，将被覆盖", module_id)
        
        trainable_module = TrainableModule(
            module_id=module_id,
            module=module,
            role=role,
            trainable=trainable,
            lr_scale=lr_scale,
            loss_weight=loss_weight,
            version=version,
            **kwargs
        )
        
        self.modules[module_id] = trainable_module
        
        # 注册到权重加载器
        self.weight_loader.register_from_module(module, module_id, version)
        
        logger.info("[注册] 模块=%s 角色=%s 可训练=%s lr_scale=%.2f loss_weight=%.2f",
                   module_id, role.value, trainable, lr_scale, loss_weight)
        
        return trainable_module
    
    def unregister_module(self, module_id: str) -> bool:
        """注销模块"""
        if module_id in self.modules:
            del self.modules[module_id]
            logger.info("[注销] 模块=%s", module_id)
            return True
        return False
    
    def get_module(self, module_id: str) -> Optional[TrainableModule]:
        """获取模块"""
        return self.modules.get(module_id)
    
    def set_module_trainable(self, module_id: str, trainable: bool):
        """设置模块是否可训练"""
        if module_id in self.modules:
            self.modules[module_id].trainable = trainable
            for p in self.modules[module_id].module.parameters():
                p.requires_grad = trainable
            logger.info("[设置] 模块=%s 可训练=%s", module_id, trainable)
    
    def set_module_enabled(self, module_id: str, enabled: bool):
        """设置模块是否启用"""
        if module_id in self.modules:
            self.modules[module_id].enabled = enabled
            logger.info("[设置] 模块=%s 启用=%s", module_id, enabled)
    
    # ── 优化器构建 ──
    
    def build_optimizer(self, lr: float = 1e-3,
                       weight_decay: float = 1e-5,
                       betas: Tuple = (0.9, 0.999),
                       scheduler_kind: str = "cosine_warm_restarts",
                       scheduler_T_0: int = 400,
                       scheduler_eta_min_factor: float = 0.05) -> bool:
        """构建统一优化器"""
        if not _HAS_TORCH:
            logger.error("[优化器] PyTorch不可用")
            return False
        
        self._base_lr = lr
        self._base_weight_decay = weight_decay
        
        # 收集所有可训练参数
        param_groups = []
        total_params = 0
        
        for module_id, tm in self.modules.items():
            if not tm.trainable or not tm.enabled:
                continue
            
            module = tm.module
            if not isinstance(module, nn.Module):
                continue
            
            params = [p for p in module.parameters() if p.requires_grad]
            if not params:
                continue
            
            group_lr = lr * tm.lr_scale
            group_wd = weight_decay * tm.weight_decay_scale
            
            param_groups.append({
                "params": params,
                "lr": group_lr,
                "weight_decay": group_wd,
                "name": module_id,
                "role": tm.role.value
            })
            total_params += sum(p.numel() for p in params)
        
        if not param_groups:
            logger.warning("[优化器] 没有可训练参数")
            return False
        
        self.optimizer = optim.AdamW(param_groups, lr=lr, betas=betas)
        
        if scheduler_kind == "cosine_warm_restarts":
            self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer, T_0=scheduler_T_0, T_mult=1,
                eta_min=lr * scheduler_eta_min_factor)
        else:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', patience=5, factor=0.5)
        
        logger.info("[优化器] 已构建: %d 参数组, %d 参数, lr=%.6f",
                   len(param_groups), total_params, lr)
        
        return True
    
    # ── 统一训练步骤 ──
    
    def step(self, sensory_data: np.ndarray,
             targets: Optional[torch.Tensor] = None,
             compute_losses: bool = True) -> TrainingResult:
        """
        统一训练步骤
        
        Args:
            sensory_data: 感知数据 (N, D) 或 (B, N, D)
            targets: 目标张量（可选，用于计算损失）
            compute_losses: 是否计算各模块损失
        
        Returns:
            TrainingResult: 训练结果
        """
        start_time = time.time()
        self._step += 1
        
        if not _HAS_TORCH or self.optimizer is None:
            return TrainingResult(
                step=self._step,
                total_loss=0.0,
                warnings=["PyTorch或优化器不可用"]
            )
        
        try:
            # 准备输入
            if isinstance(sensory_data, np.ndarray):
                sensory_tensor = torch.tensor(sensory_data, dtype=torch.float32, device=self.device)
            else:
                sensory_tensor = sensory_data.to(self.device)
            
            if sensory_tensor.dim() == 2:
                sensory_tensor = sensory_tensor.unsqueeze(0)
            
            # 前向传播
            forward_results = self._forward(sensory_tensor, targets)
            
            # 计算损失
            if compute_losses:
                losses = self._compute_losses(forward_results, targets)
            else:
                losses = {"main": forward_results.get("main_loss", torch.tensor(0.0))}
            
            # 加权总损失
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
            
            # 反向传播
            self.optimizer.zero_grad()
            total_loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(
                [p for pg in self.optimizer.param_groups for p in pg["params"]],
                max_norm=1.0
            )
            
            # 参数更新
            self.optimizer.step()
            
            # 学习率调度
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.CosineAnnealingWarmRestarts):
                    self.scheduler.step()
                else:
                    self.scheduler.step(total_loss)
            
            # 计算梯度范数
            module_gradients = {}
            for module_id, tm in self.modules.items():
                if tm.trainable and tm.enabled:
                    grad_norm = sum(
                        p.grad.norm().item()
                        for p in tm.module.parameters()
                        if p.grad is not None
                    )
                    module_gradients[module_id] = grad_norm
            
            # 记录历史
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
            _l.debug(traceback.format_exc())
            return TrainingResult(
                step=self._step,
                total_loss=self._best_loss,
                warnings=[f"训练失败: {e}"]
            )
    
    def _forward(self, sensory: torch.Tensor,
                targets: Optional[torch.Tensor]) -> Dict[str, Any]:
        results = {}

        main_modules = [m for m in self.modules.values()
                        if m.role in (ModuleRole.MAIN, ModuleRole.ENCODER) and m.enabled]
        for tm in main_modules:
            try:
                # [P370] 优先标准 train_step，回退旧 train_sensory_step
                if hasattr(tm.module, "train_step") and callable(getattr(tm.module, "train_step")):
                    _r = tm.module.train_step({"sensory_features": sensory}, 0)
                    _l = _r.total_loss() if hasattr(_r, 'total_loss') else _r
                    results["main_loss"] = float(_l.item()) if hasattr(_l, 'item') else float(_l)
                elif hasattr(tm.module, "train_sensory_step"):
                    main_loss, outputs = tm.module.train_sensory_step(sensory)
                    results["main_loss"] = main_loss
                    results["main_outputs"] = outputs
                elif hasattr(tm.module, "forward"):
                    outputs = tm.module(sensory)
                    if tm.role == ModuleRole.MAIN:
                        results["main_outputs"] = outputs
                    else:
                        results[f"{tm.module_id}_output"] = outputs
            except Exception as e:
                _l.debug("_forward %s: %s", tm.module_id, e)

        for tm in self.modules.values():
            if tm.role not in (ModuleRole.ENCODER, ) or not tm.enabled:
                continue
            if tm.module_id in [m.module_id for m in main_modules]:
                continue
            try:
                encoded = tm.module(sensory)
                results[f"{tm.module_id}_output"] = encoded
            except Exception as e:
                logger.warning("_forward 执行失败: %s", e)

        for tm in self.modules.values():
            if tm.role != ModuleRole.VERIFIER or not tm.enabled:
                continue
            try:
                if hasattr(tm.module, "verify"):
                    verified = tm.module.verify(sensory)
                    results["verified_sensory"] = verified
            except Exception as e:
                logger.warning("_forward 执行失败: %s", e)

        for tm in self.modules.values():
            if tm.role != ModuleRole.COGNITIVE or not tm.enabled:
                continue
            try:
                if hasattr(tm.module, "update"):
                    tm.module.update(sensory)
                if hasattr(tm.module, "get_state"):
                    state = tm.module.get_state()
                    results["cognitive_state"] = state
            except Exception as e:
                logger.warning("_forward 执行失败: %s", e)

        return results

    def _compute_losses(self, forward_results: Dict[str, Any],
                       targets: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        losses = {}

        if "main_loss" in forward_results:
            losses["main"] = forward_results["main_loss"]
        elif "main_outputs" in forward_results:
            outputs = forward_results["main_outputs"]
            if torch.is_tensor(outputs) and targets is not None:
                losses["main"] = F.mse_loss(outputs, targets)

        for module_id, tm in self.modules.items():
            if tm.role != ModuleRole.ENCODER or not tm.enabled:
                continue
            enc_key = f"{module_id}_output"
            if enc_key in forward_results:
                encoded = forward_results[enc_key]
                if torch.is_tensor(encoded):
                    recon_loss = encoded.abs().mean() * 0.01
                    losses[module_id] = recon_loss

        return losses
    
    # ── Checkpoint 保存和加载 ──
    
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
        """
        加载checkpoint（兼容性处理）
        
        Args:
            path: checkpoint路径
            strict: 是否严格加载（默认False，允许部分加载）
            ignore_missing: 是否忽略缺失的模块
        
        Returns:
            Dict[str, Any]: 加载报告
        """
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
        
        # 加载优化器状态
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
    
    def _get_overall_compatibility(self, reports: Dict[str, Any]) -> CompatibilityLevel:
        """获取整体兼容性级别"""
        levels = []
        for module_id, report in reports.items():
            if hasattr(report, "compatibility"):
                levels.append(report.compatibility)
            elif isinstance(report, dict) and "compatibility" in report:
                levels.append(CompatibilityLevel(report["compatibility"]))
        
        if not levels:
            return CompatibilityLevel.UNKNOWN
        
        if all(l == CompatibilityLevel.PERFECT for l in levels):
            return CompatibilityLevel.PERFECT
        elif any(l == CompatibilityLevel.INCOMPATIBLE for l in levels):
            return CompatibilityLevel.INCOMPATIBLE
        else:
            return CompatibilityLevel.PARTIAL
    
    # ── 训练状态 ──
    
    def get_state(self) -> Dict[str, Any]:
        """获取训练状态"""
        return {
            "step": self._step,
            "epoch": self._epoch,
            "best_loss": self._best_loss,
            "modules": {
                module_id: {
                    "role": tm.role.value,
                    "trainable": tm.trainable,
                    "enabled": tm.enabled,
                    "version": tm.version,
                    "lr_scale": tm.lr_scale,
                    "loss_weight": tm.loss_weight,
                    "params": sum(p.numel() for p in tm.module.parameters())
                }
                for module_id, tm in self.modules.items()
            },
            "optimizer": {
                "lr": self.optimizer.param_groups[0]["lr"] if self.optimizer else 0,
                "groups": len(self.optimizer.param_groups) if self.optimizer else 0
            },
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


def get_training_orchestrator() -> MultiModuleTrainingOrchestrator:
    """获取训练编排器单例"""
    return MultiModuleTrainingOrchestrator.get_instance()


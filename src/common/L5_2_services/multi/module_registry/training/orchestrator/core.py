"""
MultiModuleTrainingOrchestrator 核心基类（从 multi_module_training_orchestrator_core 重建）

原文件 common.L5_0_core.multi_module_training_orchestrator_core 已删除，
基类下沉到本目录内聚管理。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    torch = None

logger = logging.getLogger("MultiModuleTrainingOrchestrator.Core")


class TrainingOrchestratorCore:
    """(P37 审计：项目共61个Orchestrator类。TrainingOrchestratorCore是多模块训练编排器核心基类(L5)，提供device/optimizer/modules基础训练编排框架。)

    多模块训练编排器核心基类"""

    def __init__(self, device: str = "cpu"):
        self.device = device if _HAS_TORCH else "cpu"
        self.optimizer = None
        self.modules: Dict[str, Any] = {}
        self._module_order: List[str] = []

    def register_module(self, module_id: str, module: Any) -> None:
        """注册训练模块"""
        self.modules[module_id] = module
        if module_id not in self._module_order:
            self._module_order.append(module_id)

    def build_optimizer(self, lr: float = 1e-3, optimizer_type: str = "adam") -> None:
        """构建优化器"""
        if not _HAS_TORCH:
            return
        all_params = []
        for mid in self._module_order:
            mod = self.modules.get(mid)
            if mod is None:
                continue
            params = getattr(mod, "parameters", None)
            if callable(params):
                all_params.extend(list(params()))
        if not all_params:
            return
        if optimizer_type == "adam":
            self.optimizer = torch.optim.Adam(all_params, lr=lr)
        elif optimizer_type == "adamw":
            self.optimizer = torch.optim.AdamW(all_params, lr=lr)
        else:
            self.optimizer = torch.optim.SGD(all_params, lr=lr)

    def _forward(self, x: Any, targets: Any = None) -> Dict[str, Any]:
        """前向传播（子类重写）"""
        return {"output": x, "main_loss": torch.tensor(0.0, device=self.device) if _HAS_TORCH else 0.0}

    def _compute_losses(self, forward_results: Dict[str, Any], targets: Any = None) -> Dict[str, Any]:
        """计算损失（子类重写）"""
        return {"main": forward_results.get("main_loss", 0.0)}

    def get_trainable_params(self) -> int:
        """获取可训练参数总数"""
        total = 0
        if self.optimizer is None:
            return 0
        for pg in self.optimizer.param_groups:
            for p in pg["params"]:
                total += p.numel()
        return total


__all__ = ["TrainingOrchestratorCore"]

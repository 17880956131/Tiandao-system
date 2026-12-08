# -*- coding: utf-8 -*-
"""
优化器管理器 — 从 UnifiedSingularTrainer 中提取的优化器管理职责

负责: AdamW 优化器设置、余弦退火调度器、梯度裁剪、学习率管理
"""
from __future__ import annotations

# 提升归位记录（2026-07-07，P3-2）：
#   原位置: common.L4_0_engines.infra.training.optimizer_manager
#   新位置: common.L4_0_engines.infra.training.optimizer_manager  (本文件)
#   原因:   BaseModule 子类是行为类，应在 L4 引擎层而非 L2 工具层
#   原 L2 路径已替换为薄壳重导出，向后兼容旧 import。

from common.L3_0_base import BaseModule

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.optim as optim

from common.L2_0_tools.exception_handler import ExceptionHandler

_logger = logging.getLogger("OptimizerManager")


class OptimizerManager(BaseModule):
    """优化器管理器 — 管理优化器和学习率调度"""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 0.001,
        weight_decay: float = 1e-5,
        warmup_steps: int = 100,
        device: str = "cpu",
    ):
        self.model = model
        self.device = device
        self._initial_lr = lr
        self._warmup_steps = warmup_steps
        self._current_step = 0
        self._eh = ExceptionHandler.skip_on_error(_logger, "OptimizerManager")

        self._setup_optimizer(weight_decay)
        self._setup_scheduler()

    def _setup_optimizer(self, weight_decay: float) -> None:
        """设置 AdamW 优化器，区分 decay/no-decay 参数组"""
        no_decay = ["bias", "norm", "LayerNorm"]
        optimizer_params = [
            {
                "params": [
                    p for n, p in self.model.named_parameters()
                    if not any(nd in n for nd in no_decay)
                ],
                "weight_decay": weight_decay,
            },
            {
                "params": [
                    p for n, p in self.model.named_parameters()
                    if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]
        self.optimizer = optim.AdamW(optimizer_params, lr=self._initial_lr)

    def _setup_scheduler(self) -> None:
        """设置余弦退火预热重启调度器"""
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=400,
            T_mult=1,
            eta_min=self._initial_lr * 0.05,
        )

    # ── 优化步骤 ──

    def zero_grad(self) -> None:
        """清零梯度"""
        self.optimizer.zero_grad()

    def step(self, loss: torch.Tensor, extra_params: Optional[List[nn.Module]] = None) -> None:
        """执行完整的优化步骤：反向传播 + 梯度裁剪 + 优化器 + 调度器"""
        loss.backward()

        params_to_clip = list(self.model.parameters())
        if extra_params:
            for mod in extra_params:
                params_to_clip += list(mod.parameters())

        torch.nn.utils.clip_grad_norm_(params_to_clip, 1.0)
        self.optimizer.step()
        self.scheduler.step()
        self._current_step += 1

    def conditional_step(
        self,
        loss: torch.Tensor,
        condition: bool = True,
        extra_params: Optional[List[nn.Module]] = None,
    ) -> None:
        """条件性优化步骤：满足条件时执行 step，否则清零梯度"""
        loss.backward()
        params_to_clip = list(self.model.parameters())
        if extra_params:
            for mod in extra_params:
                params_to_clip += list(mod.parameters())

        if condition:
            torch.nn.utils.clip_grad_norm_(params_to_clip, 1.0)
            self.optimizer.step()
        else:
            self.optimizer.zero_grad()

        self.scheduler.step()
        self._current_step += 1

    # ── 学习率管理 ──

    @property
    def current_lr(self) -> float:
        """当前学习率"""
        return self.optimizer.param_groups[0]["lr"]

    def set_lr(self, lr: float) -> None:
        """设置所有参数组的学习率"""
        for g in self.optimizer.param_groups:
            g['lr'] = lr

    def adjust_lr(self, factor: float) -> float:
        """按因子调整学习率，返回新 LR"""
        new_lr = self.current_lr * factor
        self.set_lr(new_lr)
        return new_lr

    # ── 状态属性 ──

    @property
    def current_step(self) -> int:
        return self._current_step

    @current_step.setter
    def current_step(self, value: int) -> None:
        self._current_step = value

    # ── 保存/恢复 ──

    def state_dict(self) -> Dict[str, Any]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "current_step": self._current_step,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> bool:
        """加载优化器状态，形状不匹配时优雅降级"""
        try:
            self.optimizer.load_state_dict(state["optimizer"])
        except Exception as e:
            _logger.error("load_state_dict 执行失败: %s", e)
            _logger.info("[OptimizerManager] 优化器状态加载失败，使用全新初始化")

        try:
            self.scheduler.load_state_dict(state["scheduler"])
        except Exception as e:
            _logger.error("load_state_dict 执行失败: %s", e)
            _logger.info("[OptimizerManager] 调度器状态加载失败，使用全新初始化")

        self._current_step = state.get("current_step", 0)
        return True

    def is_compatible(self, ckpt_opt_sd: Dict) -> bool:
        """检查检查点中的优化器状态是否与当前模型兼容"""
        if not ckpt_opt_sd:
            return True
        try:
            current_opt_sd = self.optimizer.state_dict()
            ckpt_param_groups = ckpt_opt_sd.get("param_groups", [])
            cur_param_groups = current_opt_sd.get("param_groups", [])
            if len(ckpt_param_groups) != len(cur_param_groups):
                return False
            ckpt_state = ckpt_opt_sd.get("state", {})
            cur_state = current_opt_sd.get("state", {})
            if len(ckpt_state) != len(cur_state):
                return False
            for ck_key, cu_key in zip(sorted(ckpt_state.keys()), sorted(cur_state.keys())):
                ck_entry = ckpt_state[ck_key]
                cu_entry = cur_state[cu_key]
                for buff_name in ("exp_avg", "exp_avg_sq"):
                    ck_shape = getattr(ck_entry.get(buff_name), "shape", None)
                    cu_shape = getattr(cu_entry.get(buff_name), "shape", None)
                    if ck_shape != cu_shape:
                        return False
        except Exception as e:
            # P543-包4b: 原裸 return False —— 兼容性检查本身抛异常时被当成"不兼容"，
            # 调用方会跳过优化器状态恢复（AdamW 动量清零，LR 重新预热）。记录原因。
            _logger.warning(
                "[P543] 优化器状态兼容性检查异常，按不兼容处理（恢复将跳过动量）: err=%s",
                str(e)[:200],
            )
            return False
        return True

    def rebuild_scheduler(self, loaded_steps: int = 0) -> None:
        """重建调度器并预热到指定步数"""
        lr = self.current_lr
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=400, T_mult=1, eta_min=lr * 0.05,
        )
        for _ in range(loaded_steps):
            self.scheduler.step()

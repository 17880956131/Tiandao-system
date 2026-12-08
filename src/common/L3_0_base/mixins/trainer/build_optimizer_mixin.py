# -*- coding: utf-8 -*-
"""BuildOptimizerMixin — 优化器构建主入口 + 课程学习管理

从 WholeBrainTrainingEngine 拆分（2026-09-18），负责：
- build_optimizer：构建单一优化器 + 调度器（覆盖全脑所有 nn.Module）
- 课程学习管理：phases / switch_phase / advance_phase / get_phase_weights / get_phase_steps

依赖主类持有：_load_yaml_config() / _osal_config / _freeze_components() /
_collect_all_param_groups() / optimizer / scheduler / _phase_cfg /
_current_phase / _current_phase_idx / _phase_losses / align_intervals_to_epoch() /
_init_amp()
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
from torch import optim

logger = logging.getLogger(__name__)


class BuildOptimizerMixin:
    """优化器构建主入口 + 课程学习管理 Mixin

    用法：主类继承本 Mixin，即可获得优化器构建与课程学习调度能力。
    依赖主类持有 optimizer / scheduler / _phase_cfg 等实例属性。
    """

    def build_optimizer(self, config: Optional[Dict[str, Any]] = None) -> bool:
        """构建单一优化器 + 调度器 — 覆盖全脑所有 nn.Module 的可训练参数。

        从 config 读取 optimizer/scheduler/components 段，
        自动发现 orchestrator 上所有 nn.Module（model/bridge/extension_modules/H 等），
        为每个组件创建独立的参数组（带 lr_scale），统一交由单一 AdamW 管理。
        """
        cfg = config or self._load_yaml_config()
        if cfg is None:
            return False

        opt_cfg = cfg.get("optimizer", {})
        base_lr = opt_cfg.get("base_lr", 0.001)
        base_wd = opt_cfg.get("base_weight_decay", 1e-5)

        # [P144] OSAL学习率适配 — 根据运行模式调整学习率
        if getattr(self, '_osal_config', None):
            mode = self._osal_config.get("run_mode", "standard")
            lr_map = {
                "full": 1e-4,
                "standard": 5e-4,
                "light": 1e-3,
                "minimal": 2e-3,
                "mobile": 5e-4,
            }
            osal_lr = lr_map.get(mode)
            if osal_lr and not opt_cfg.get("base_lr"):
                base_lr = osal_lr
                logger.info("[P144] OSAL学习率适配: mode=%s, lr=%s", mode, base_lr)
        betas = tuple(opt_cfg.get("betas", [0.9, 0.999]))
        opt_kind = opt_cfg.get("kind", "AdamW")

        # 兼容 performance.optimizer_type 配置
        perf_cfg = cfg.get("performance", {})
        if "optimizer_type" in perf_cfg:
            opt_kind = perf_cfg["optimizer_type"]

        components_cfg = {c["name"]: c for c in cfg.get("components", [])}

        # 参数冻结：在收集参数组前冻结指定组件
        freeze_list = perf_cfg.get("freeze_components", [])
        if freeze_list:
            self._freeze_components(freeze_list)

        param_groups = self._collect_all_param_groups(base_lr, base_wd, components_cfg)
        if not param_groups:
            logger.warning("无可训练参数")
            return False

        if opt_kind == "SGD":
            momentum = opt_cfg.get("momentum", 0.9)
            self.optimizer = optim.SGD(param_groups, lr=base_lr,
                                        momentum=momentum, weight_decay=base_wd)
        elif opt_kind == "Adam":
            self.optimizer = optim.Adam(param_groups, lr=base_lr,
                                         betas=betas, weight_decay=base_wd)
        else:
            self.optimizer = optim.AdamW(param_groups, lr=base_lr,
                                          betas=betas, weight_decay=base_wd)

        sched_cfg = cfg.get("scheduler", {})
        sched_kind = sched_cfg.get("kind", "cosine_warm_restarts")
        warmup_steps = int(sched_cfg.get("warmup_steps", 0))
        if warmup_steps > 0:
            # [P356] warmup + cosine（复用 auto_trainable._WarmupCosineScheduler）
            from common.L3_0_base.base.mixin.auto_trainable import _WarmupCosineScheduler
            total_steps = int(sched_cfg.get("T_0", 400))
            eta_min = base_lr * sched_cfg.get("eta_min_factor", 0.05)
            self.scheduler = _WarmupCosineScheduler(
                self.optimizer, warmup_steps=warmup_steps,
                total_steps=total_steps, eta_min=eta_min, base_lr=base_lr)
            logger.info("LR调度器: warmup=%d + cosine(T_0=%d)", warmup_steps, total_steps)
        elif sched_kind == "cosine_warm_restarts":
            self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=sched_cfg.get("T_0", 400),
                T_mult=sched_cfg.get("T_mult", 1),
                eta_min=base_lr * sched_cfg.get("eta_min_factor", 0.05),
            )

        total_params = sum(sum(p.numel() for p in pg["params"]) for pg in param_groups)
        logger.info("优化器构建完成: %d 参数组, %d 参数, lr=%.5f",
                      len(param_groups), total_params, base_lr)
        # [P120] 优化器就绪后初始化 AMP GradScaler + 梯度累积计数（幂等，L8 自动降级 FP32）
        self._init_amp()
        # [P356] 权重安全：初始化自动快照+退化回滚
        self._init_weight_safety()
        return True

    # ── 课程学习 ──

    @property
    def phases(self) -> List[Dict[str, Any]]:
        return list(self._phase_cfg)

    @property
    def current_phase(self) -> str:
        return self._current_phase

    def switch_phase(self, phase_name: str) -> bool:
        """切换到指定训练阶段（课程学习调度）。"""
        for idx, pc in enumerate(self._phase_cfg):
            if pc.get("name") == phase_name:
                self._current_phase = phase_name
                self._current_phase_idx = idx
                if phase_name not in self._phase_losses:
                    self._phase_losses[phase_name] = []
                # [P272] 世代重对齐：相位切换 → steps_per_epoch 可能变化
                #   → 自动重跑 align_intervals_to_epoch（epoch_alignment.enabled）。
                _ea = getattr(self, "_epoch_alignment_cfg", {}) or {}
                if bool(_ea.get("enabled", True)):
                    try:
                        self.align_intervals_to_epoch()
                    except Exception as e:
                        logger.warning("switch_phase 操作失败: %s", e)
                logger.info("切换训练阶段: %s (idx=%d)", phase_name, idx)
                return True
        logger.warning("未知训练阶段: %s", phase_name)
        return False

    def advance_phase(self) -> Optional[str]:
        """推进到下一个课程阶段。返回新阶段名，无更多阶段时返回 None。"""
        next_idx = self._current_phase_idx + 1
        if next_idx >= len(self._phase_cfg):
            return None
        next_name = self._phase_cfg[next_idx].get("name", "")
        self.switch_phase(next_name)
        return next_name

    def get_phase_weights(self) -> Dict[str, float]:
        """获取当前阶段的损失权重。"""
        for pc in self._phase_cfg:
            if pc.get("name") == self._current_phase:
                return dict(pc.get("loss_weights", {}))
        return {}

    def get_phase_steps(self) -> int:
        """获取当前阶段每 epoch 的步数。"""
        for pc in self._phase_cfg:
            if pc.get("name") == self._current_phase:
                return pc.get("steps_per_epoch", 100)
        return 100

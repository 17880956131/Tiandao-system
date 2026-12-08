# -*- coding: utf-8 -*-
"""
统一训练循环基类 — 塔珀式参数化训练 + 编译器加速

核心思想（源于塔珀自指公式 + Wan-Streamer端到端架构）：
  一个训练循环 + 不同的配置参数 = 覆盖所有模态和目标的训练

设计目标：
  1. 67个分散训练模块 → 1个统一循环 + 配置驱动差异
  2. 所有模态（音频/视觉/文本/多模态）共享同一训练骨架
  3. 配置参数化（就像塔珀公式的 k 值定位不同内容）

性能优化（参考 microGPT + HRM-Text）：
  - torch.compile 编译加速训练 step（1.5-2x 加速）
  - fused AdamW 自动检测（CUDA 环境自动启用）
  - weight_decay 分离优化器组（参考 HRM-Text）

用法:
  from common.L3_0_base import UnifiedTrainingLoop, ModalityConfig

  # 纯文本训练
  loop = UnifiedTrainingLoop(ModalityConfig(text=True))
  loop.wire_model(model)
  loop.wire_optimizer(loop.create_fused_optimizer(model))

  # 训练一步
  metrics = loop.step(batch)
"""

from __future__ import annotations

import inspect
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from common.L3_0_base import BaseModule
# TrainingMetrics 已下沉到 L1 定义层（2026-08-01 治理）
# 此处 re-export 保持向后兼容：外部 `from common.L3_0_base.unified.training.loop import TrainingMetrics` 仍可用
from common.L1_0_definitions.types.training.core_types import TrainingMetrics  # noqa: F401

logger = logging.getLogger("UnifiedTrainingLoop")


@dataclass
class ModalityConfig:
    """模态配置 — 训练循环的 k 值参数

    不同模态组合 = 同一个循环 + 不同的配置标志
    """

    text: bool = True
    audio: bool = False
    vision: bool = False
    video: bool = False

    joint_training: bool = False
    contrastive: bool = False

    curriculum: bool = False
    mixed_precision: bool = False
    gradient_accumulation_steps: int = 1
    torch_compile: bool = False

    max_steps: int = 100000
    eval_every: int = 1000
    save_every: int = 5000
    log_every: int = 100

    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_grad_norm: float = 1.0

    @property
    def active_modalities(self) -> List[str]:
        mods = []
        if self.text:
            mods.append("text")
        if self.audio:
            mods.append("audio")
        if self.vision:
            mods.append("vision")
        if self.video:
            mods.append("video")
        return mods

    @property
    def is_multimodal(self) -> bool:
        return len(self.active_modalities) > 1


@dataclass
class Checkpoint:
    """统一 Checkpoint 格式"""

    step: int
    model_state: Dict[str, Any]
    optimizer_state: Dict[str, Any]
    scheduler_state: Optional[Dict[str, Any]] = None
    metrics: Optional[Dict[str, Any]] = None
    modality_config: Optional[Dict[str, Any]] = None
    timestamp: float = 0.0


class UnifiedTrainingLoop(BaseModule):
    """统一训练循环

    塔珀公式灵感：一个公式 + 不同 k 值 → 生成万物。
    UnifiedTrainingLoop + 不同 ModalityConfig → 训练所有模态。

    子类只需实现三个钩子：
      compute_loss()     — 前向+损失计算（每个模态可以不同）
      prepare_batch()    — 批次预处理（每个模态可以不同）
      evaluate()          — 评估逻辑（每个模态可以不同）

    其他逻辑（优化器步进、checkpoint、日志、调度）由基类统一处理。

    性能优化（参考 microGPT + HRM-Text）：
      - torch.compile(torch_compile=True) 编译加速 step → 1.5-2x
      - create_fused_optimizer() 自动检测 fused AdamW
      - _compile_step() 将 step 方法编译为 TorchScript
    """

    def __init__(self, config: Optional[ModalityConfig] = None):
        super().__init__()
        self.config = config or ModalityConfig()
        self._step = 0
        self._model = None
        self._optimizer = None
        self._scheduler = None
        self._scaler = None
        self._history: List[TrainingMetrics] = []
        self._compiled_step = None
        self._use_fused_optim = False
        self._device_type = "cpu"
        # P591 HRM BPTT warmup 接线点：wire_model 时一次性收集模型树中实现
        # set_global_step(step:int) 的子模块（如 RecurrentTransformerWrapper）。
        # 普通模型无此接口 → 空列表，每步零开销、零行为变化。
        self._global_step_setters: List[Callable[[int], None]] = []

    def wire_model(self, model: Any) -> None:
        self._model = model
        # P591: 扫描一次模型树，缓存 global_step 注入点（避免每步遍历整棵树）。
        self._global_step_setters = self._discover_global_step_setters(model)
        if self.config.torch_compile:
            self._compile_model()

    @staticmethod
    def _discover_global_step_setters(model: Any) -> List[Callable[[int], None]]:
        """收集模型树中所有实现 ``set_global_step(step: int)`` 的子模块。

        P591 HRM BPTT warmup 引擎接线：训练循环每步 forward 前把当前
        ``global_step`` 注入到这类子模块。``RecurrentTransformerWrapper`` 据此
        计算 BPTT warmup 保留反传深度（组件 API 见 P589）。

        设计为鸭子类型发现：普通模型没有该方法 → 返回空列表，对既有训练路径
        零侵入、零回归。仅当模型（或其子模块）实现了 ``set_global_step`` 时才
        会被注入。
        """
        setters: List[Callable[[int], None]] = []
        if model is None:
            return setters
        modules_fn = getattr(model, "modules", None)
        if not callable(modules_fn):
            return setters
        for module in model.modules():
            setter = getattr(module, "set_global_step", None)
            if callable(setter):
                setters.append(setter)
        return setters

    def _compile_model(self):
        try:
            import torch
            self._model = torch.compile(
                self._model, dynamic=False, mode="reduce-overhead")
            logger.info("Model compiled with torch.compile(mode=reduce-overhead)")
        except Exception as e:
            logger.warning("torch.compile failed, using eager mode: %s", e)

    def wire_optimizer(self, optimizer: Any) -> None:
        self._optimizer = optimizer

    def create_fused_optimizer(self, model: Any) -> Any:
        """创建优化器，自动选择 fused AdamW（参考 microGPT）

        在 CUDA 环境下自动启用 fused AdamW（减少显存 + 加速）。
        同时实现 weight_decay 分离优化器组（参考 HRM-Text）。

        Args:
            model: PyTorch 模型

        Returns:
            torch.optim.AdamW（自动选择 fused）
        """
        import torch

        try:
            if torch.cuda.is_available():
                self._device_type = "cuda"
        except Exception as e:
            logger.warning("create_fused_optimizer 操作失败: %s", e)

        param_dict = {pn: p for pn, p in model.named_parameters()
                      if p.requires_grad}
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': self.config.weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0},
        ]

        fused_available = False
        try:
            fused_available = ('fused' in inspect.signature(
                torch.optim.AdamW).parameters)
        except Exception as e:
            logger.warning("create_fused_optimizer 操作失败: %s", e)

        self._use_fused_optim = fused_available and self._device_type == 'cuda'
        extra_args = {'fused': True} if self._use_fused_optim else {}

        n_decay = sum(p.numel() for p in decay_params)
        n_nodecay = sum(p.numel() for p in nodecay_params)
        logger.info(
            "Optimizer: decay_params=%d (%.1fM) nodecay=%d (%.1fK) fused=%s",
            len(decay_params), n_decay / 1e6,
            len(nodecay_params), n_nodecay / 1e3,
            self._use_fused_optim,
        )

        return torch.optim.AdamW(
            optim_groups,
            lr=self.config.learning_rate,
            betas=(0.9, 0.95),
            **extra_args,
        )

    def wire_scheduler(self, scheduler: Any) -> None:
        self._scheduler = scheduler

    def step(self, batch: Any) -> TrainingMetrics:
        t0 = time.time()

        self._model.train()
        # P591: forward 前把当前 global_step 注入实现了 set_global_step 的子模块
        # （RecurrentTransformerWrapper 据此决定本步 BPTT warmup 保留反传深度）。
        # 无此接口的模型 → 空列表，空操作。
        for _set_global_step in self._global_step_setters:
            _set_global_step(self._step)
        batch = self.prepare_batch(batch)

        if self.config.mixed_precision:
            metrics = self._step_amp(batch)
        else:
            metrics = self._step_fp32(batch)

        self._step += 1
        metrics.step = self._step
        metrics.elapsed = time.time() - t0

        if self._scheduler is not None:
            self._scheduler.step()
        metrics.learning_rate = self._optimizer.param_groups[0]["lr"]

        if self._step % self.config.log_every == 0:
            self._log_metrics(metrics)

        if self._step % self.config.eval_every == 0:
            eval_metrics = self.evaluate()
            metrics.eval_loss = eval_metrics.loss

        if self._step % self.config.save_every == 0:
            self.save_checkpoint()

        self._history.append(metrics)
        # [P484-3] 内存治理：_history 无界增长（每 tick 1 条）——长度截断保持 List
        # 类型（调用方兼容切片），仅保留最近 5000 条（~70 分钟 tick，展示够用）。
        if len(self._history) > 5000:
            del self._history[: len(self._history) - 5000]
        return metrics

    def prepare_batch(self, batch: Any) -> Any:
        return batch

    def compute_loss(self, batch: Any) -> Tuple[Any, Dict[str, float]]:
        raise NotImplementedError("Subclass must implement compute_loss()")

    def evaluate(self) -> TrainingMetrics:
        return TrainingMetrics()

    def _step_fp32(self, batch: Any) -> TrainingMetrics:
        loss, extra_losses = self.compute_loss(batch)

        self._optimizer.zero_grad()
        loss.backward()

        grad_norm = 0.0
        if self.config.max_grad_norm > 0:
            grad_norm = self._clip_grad_norm()

        self._optimizer.step()

        metrics = TrainingMetrics(
            loss=float(loss.detach()),
            grad_norm=grad_norm,
            modality_losses=extra_losses,
        )
        return metrics

    def _step_amp(self, batch: Any) -> TrainingMetrics:
        import torch
        if self._scaler is None:
            self._scaler = torch.amp.GradScaler()

        loss, extra_losses = self.compute_loss(batch)

        self._optimizer.zero_grad()
        self._scaler.scale(loss).backward()

        if self.config.max_grad_norm > 0:
            self._scaler.unscale_(self._optimizer)

        grad_norm = self._clip_grad_norm()

        self._scaler.step(self._optimizer)
        self._scaler.update()

        metrics = TrainingMetrics(
            loss=float(loss.detach()),
            grad_norm=grad_norm,
            modality_losses=extra_losses,
        )
        return metrics

    def _clip_grad_norm(self) -> float:
        import torch
        params = [p for p in self._model.parameters() if p.grad is not None]
        if not params:
            return 0.0
        return float(
            torch.nn.utils.clip_grad_norm_(params, self.config.max_grad_norm)
        )

    def save_checkpoint(self, path: Optional[str] = None) -> str:
        import torch

        if path is None:
            path = f"checkpoint_step_{self._step}.pt"

        ckpt = Checkpoint(
            step=self._step,
            model_state=self._model.state_dict(),
            optimizer_state=self._optimizer.state_dict(),
            scheduler_state=self._scheduler.state_dict() if self._scheduler else None,
            metrics=self._history[-1].to_dict() if self._history else None,
            modality_config={
                "modalities": self.config.active_modalities,
                "lr": self.config.learning_rate,
            },
            timestamp=time.time(),
        )

        torch.save(ckpt, path)
        logger.info("Checkpoint saved: step=%d path=%s", self._step, path)
        return path

    def load_checkpoint(self, path: str) -> int:
        import torch

        ckpt: Checkpoint = torch.load(path, map_location="cpu")
        self._model.load_state_dict(ckpt.model_state)
        self._optimizer.load_state_dict(ckpt.optimizer_state)
        if ckpt.scheduler_state and self._scheduler:
            self._scheduler.load_state_dict(ckpt.scheduler_state)
        self._step = ckpt.step
        logger.info("Checkpoint loaded: step=%d path=%s", ckpt.step, path)
        return ckpt.step

    def _log_metrics(self, metrics: TrainingMetrics) -> None:
        parts = [f"step={metrics.step}", f"loss={metrics.loss:.4f}"]
        if metrics.modality_losses:
            for k, v in metrics.modality_losses.items():
                parts.append(f"{k}_loss={v:.4f}")
        parts.append(f"lr={metrics.learning_rate:.2e}")
        parts.append(f"elapsed={metrics.elapsed:.2f}s")
        logger.info(" | ".join(parts))

    @property
    def history(self) -> List[TrainingMetrics]:
        return self._history

    @property
    def current_step(self) -> int:
        return self._step

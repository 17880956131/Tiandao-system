# -*- coding: utf-8 -*-
"""
TrainingInfrastructure — 统一训练基础设施 v1.0

集成:
  1. SchedulerBuilder: LR scheduler 一行创建 (Cosine/Plateau/Linear)
  2. CheckpointManager: 统一 save/resume/best 管理
  3. EarlyStopping: 独立可复用早停控制器
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

# 提升归位记录（2026-07-07，P3-3）：
#   原位置: common.L2_0_tools.training.infrastructure
#   新位置: common.L4_0_engines.infra.training.infrastructure  (本文件)
#   原因:   BaseModule 子类是行为类，应在 L4 引擎层而非 L2 工具层
#   原 L2 路径已替换为薄壳重导出，向后兼容旧 import。

from common.L3_0_base import BaseModule

import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ._types import SchedulerConfig, CheckpointConfig

logger = get_logger("train_infra")

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    _HAS_TORCH = True
except ImportError as e:
    logger.debug("infrastructure 执行失败: %s", e)
    _HAS_TORCH = False


# ── LR Scheduler Builder ──

class SchedulerBuilder(BaseModule):
    @staticmethod
    def create(optimizer: torch.optim.Optimizer,
               config: SchedulerConfig,
               warmup_lr: float = 1e-5) -> torch.optim.lr_scheduler.LRScheduler:
        cfg = config
        if cfg.kind == "cosine":
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=cfg.T_0, T_mult=cfg.T_mult,
                eta_min=cfg.min_lr)
        elif cfg.kind == "plateau":
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', patience=cfg.plateau_patience,
                factor=cfg.plateau_factor, min_lr=cfg.min_lr)
        elif cfg.kind == "step":
            scheduler = optim.lr_scheduler.StepLR(
                optimizer, step_size=cfg.step_size, gamma=cfg.step_gamma)
        else:
            scheduler = optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda=lambda _: 1.0)

        if cfg.warmup_steps > 0:
            scheduler = _WarmupScheduler(
                optimizer, cfg.warmup_steps, cfg.lr, warmup_lr, scheduler)
        return scheduler


class _WarmupScheduler:
    def __init__(self, optimizer, warmup_steps, target_lr, start_lr, after_scheduler):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.start_lr = start_lr
        self.target_lr = target_lr
        self.after = after_scheduler
        self._step = 0
        self._last_lr = [start_lr]

    def step(self, metrics=None):
        self._step += 1
        if self._step <= self.warmup_steps:
            ratio = self._step / self.warmup_steps
            lr = self.start_lr + (self.target_lr - self.start_lr) * ratio
            for pg in self.optimizer.param_groups:
                pg['lr'] = lr
            self._last_lr = [lr]
        else:
            if hasattr(self.after, 'step'):
                self.after.step(metrics)
            self._last_lr = [pg['lr'] for pg in self.optimizer.param_groups]

    def state_dict(self):
        return {"step": self._step, "after": self.after.state_dict() if hasattr(self.after, 'state_dict') else {}}

    def load_state_dict(self, d):
        self._step = d.get("step", 0)
        if hasattr(self.after, 'load_state_dict') and "after" in d:
            self.after.load_state_dict(d["after"])

    def get_last_lr(self):
        return self._last_lr


# ── Checkpoint Manager ──

class TrainingCheckpointMgr(BaseModule):
    def __init__(self, config: CheckpointConfig):
        self.cfg = config
        os.makedirs(self.cfg.dir, exist_ok=True)
        self._best_metric = float("inf") if self.cfg.metric_mode == "min" else float("-inf")
        self._saved_files: list = []

    def is_better(self, metric: float) -> bool:
        if self.cfg.metric_mode == "min":
            return metric < self._best_metric
        return metric > self._best_metric

    def _save_wnpz(self, checkpoint: Dict, path: str) -> str:
        """[P498 A3] wnpz 压缩/量化存储：模型权重量化 int8(+per-tensor scale)，
        optimizer/meta 原样 pickle 保 float32 精度（不量化训练动量，保训练连续性）。
        用 pickle+zlib（非 npz，避免 numpy zip 条目标名校验问题）。"""
        import pickle
        import zlib
        import numpy as np
        msd = checkpoint.get("model_state_dict", {})
        quant = {}
        for k, v in msd.items():
            if isinstance(v, torch.Tensor):
                arr = v.detach().cpu().numpy()
                if v.dtype in (torch.float32, torch.float16) and v.numel() > 0:
                    amax = float(np.abs(arr).max()) or 1.0
                    q = np.clip(np.round(arr / amax * 127), -127, 127).astype(np.int8)
                    quant[k] = (q, np.array([amax], dtype=np.float32))
                else:
                    quant[k] = (arr, None)
        data = {
            "quant": quant,
            "optimizer": checkpoint.get("optimizer_state_dict", {}),
            "meta": {k: v for k, v in checkpoint.items()
                     if k not in ("model_state_dict", "optimizer_state_dict")},
        }
        blob = zlib.compress(pickle.dumps(data))
        if not path.endswith(".wnpz"):
            path = path[:-3] + ".wnpz"
        with open(path, "wb") as f:
            f.write(blob)
        return path

    def _load_wnpz(self, path: str) -> Tuple[Dict, Dict, Dict]:
        """[P498 A3] wnpz 读取：反量化模型权重回 float32 + 恢复 optimizer/meta"""
        import pickle
        import zlib
        with open(path, "rb") as f:
            data = pickle.loads(zlib.decompress(f.read()))
        msd = {}
        for k, (arr, scale) in data["quant"].items():
            if scale is not None:
                s = float(scale[0])
                msd[k] = torch.tensor(arr.astype(np.float32) * (s / 127.0))
            else:
                msd[k] = torch.tensor(arr)
        return msd, data["optimizer"], data["meta"]

    def save(self, epoch: int, model: nn.Module,
             optimizer: torch.optim.Optimizer,
             scheduler=None, metric: float = 0.0,
             extra_state: Optional[Dict] = None) -> str:
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict() if _HAS_TORCH else {},
            "optimizer_state_dict": optimizer.state_dict() if _HAS_TORCH else {},
            "metric": metric,
        }
        if scheduler is not None and hasattr(scheduler, 'state_dict'):
            checkpoint["scheduler_state_dict"] = scheduler.state_dict()
        if extra_state:
            checkpoint["extra"] = extra_state

        compress = getattr(self.cfg, "compression", True)
        suffix = ".wnpz" if compress else ".pt"
        path = os.path.join(self.cfg.dir, f"checkpoint_e{epoch:04d}{suffix}")
        if compress:
            path = self._save_wnpz(checkpoint, path)
        else:
            torch.save(checkpoint, path)
        self._saved_files.append(path)

        if self.cfg.save_best and self.is_better(metric):
            self._best_metric = metric
            best_path = os.path.join(self.cfg.dir, f"best_model{suffix}")
            if compress:
                best_path = self._save_wnpz(checkpoint, best_path)
            else:
                torch.save(checkpoint, best_path)
            self._saved_files.append(best_path)

        if self.cfg.save_latest:
            latest_path = os.path.join(self.cfg.dir, f"latest{suffix}")
            if compress:
                self._save_wnpz(checkpoint, latest_path)
            else:
                torch.save(checkpoint, latest_path)

        self._cleanup()
        return path

    def resume(self, model: nn.Module, optimizer: torch.optim.Optimizer,
               scheduler=None) -> Tuple[int, float]:
        compress = getattr(self.cfg, "compression", True)
        resume_path = os.path.join(self.cfg.dir, "latest.wnpz" if compress else "latest.pt")
        if not os.path.exists(resume_path):
            best_path = os.path.join(self.cfg.dir, "best_model.wnpz" if compress else "best_model.pt")
            if os.path.exists(best_path):
                resume_path = best_path
            else:
                files = sorted([f for f in os.listdir(self.cfg.dir)
                                if f.startswith("checkpoint_e")], reverse=True)
                if files:
                    resume_path = os.path.join(self.cfg.dir, files[0])
                else:
                    return 0, float("inf") if self.cfg.metric_mode == "min" else float("-inf")

        try:
            if resume_path.endswith(".wnpz"):
                msd, opt, meta = self._load_wnpz(resume_path)
                model.load_state_dict(msd)
                optimizer.load_state_dict(opt)
                if scheduler and "scheduler_state_dict" in meta:
                    scheduler.load_state_dict(meta["scheduler_state_dict"])
                epoch = meta.get("epoch", 0)
                metric = meta.get("metric", self._best_metric)
            else:
                checkpoint = torch.load(resume_path, map_location='cpu',
                                        weights_only=False)
                model.load_state_dict(checkpoint["model_state_dict"])
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                if scheduler and "scheduler_state_dict" in checkpoint:
                    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                epoch = checkpoint.get("epoch", 0)
                metric = checkpoint.get("metric", self._best_metric)
            self._best_metric = metric
            logger.info("Resumed from %s (epoch=%d metric=%.4f)",
                        resume_path, epoch, metric)
            return epoch, metric
        except Exception as e:
            logger.warning("Failed to resume: %s", e)
            return 0, float("inf") if self.cfg.metric_mode == "min" else float("-inf")

    def _cleanup(self):
        ckpts = sorted(set(p for p in self._saved_files
                           if "best_model" not in p and "latest" not in p),
                       reverse=True)
        while len(ckpts) > self.cfg.keep_last_n:
            old = ckpts.pop()
            try:
                os.remove(old)
            except OSError as e:
                logger.debug("_cleanup 执行失败: %s", e)

    def get_best_metric(self) -> float:
        return self._best_metric


# ── Early Stopping ──

class EarlyStopping(BaseModule):
    def __init__(self, patience: int = 10, min_delta: float = 1e-4,
                 mode: str = "min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_metric = float("inf") if mode == "min" else float("-inf")
        self.stopped = False

    def step(self, metric: float) -> bool:
        if self.mode == "min":
            improved = metric < self.best_metric - self.min_delta
        else:
            improved = metric > self.best_metric + self.min_delta

        if improved:
            self.best_metric = metric
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.stopped = True
            logger.info("Early stopping triggered at patience=%d metric=%.4f",
                        self.patience, metric)
        return self.stopped

    def state_dict(self) -> Dict:
        return {"counter": self.counter, "best_metric": self.best_metric,
                "stopped": self.stopped}

    def load_state_dict(self, d: Dict):
        self.counter = d.get("counter", 0)
        self.best_metric = d.get("best_metric", self.best_metric)
        self.stopped = d.get("stopped", False)


class CheckpointManager(BaseModule):
    """统一 checkpoint 管理器 — save/resume/best 管理

    补齐记录（2026-08-01）：
      原本 __init__.py 和 create_training_infrastructure 都引用了 CheckpointManager，
      但该类从未在 infrastructure.py 中定义，导致 `from common.L4_0_engines.infra.training
      import CheckpointManager` 触发 ImportError。
      本实现为最小可用版本，满足 save/resume/save_best 核心契约。
    """

    def __init__(self, config: "CheckpointConfig" = None):
        super().__init__()
        self.config = config or CheckpointConfig()
        self._best_metric = float("inf") if self.config.metric_mode == "min" else float("-inf")
        self._saved_paths: list = []

    def save(self, model, optimizer=None, epoch: int = 0,
             metric: Optional[float] = None, tag: str = "latest") -> Optional[str]:
        if not _HAS_TORCH:
            logger.warning("torch unavailable, skip checkpoint save")
            return None
        import os
        os.makedirs(self.config.dir, exist_ok=True)
        path = os.path.join(self.config.dir, f"ckpt_{tag}_epoch{epoch}.pt")
        state = {"epoch": epoch, "model_state": model.state_dict(),
                 "metric": metric}
        if optimizer is not None:
            state["optimizer_state"] = optimizer.state_dict()
        torch.save(state, path)
        self._saved_paths.append(path)
        # keep_last_n 清理
        if self.config.keep_last_n > 0 and len(self._saved_paths) > self.config.keep_last_n:
            old = self._saved_paths.pop(0)
            try:
                os.remove(old)
            except OSError as e:
                logger.error("save 执行失败: %s", e)
        logger.info("checkpoint saved: %s (metric=%s)", path, metric)
        return path

    def save_best(self, model, optimizer=None, epoch: int = 0,
                  metric: Optional[float] = None) -> Optional[str]:
        if metric is None:
            return self.save(model, optimizer, epoch, metric, tag="latest")
        improved = (metric < self._best_metric) if self.config.metric_mode == "min" \
                   else (metric > self._best_metric)
        if not improved:
            return None
        self._best_metric = metric
        return self.save(model, optimizer, epoch, metric, tag="best")

    def resume(self, model, optimizer=None) -> Tuple[int, Optional[float]]:
        if not _HAS_TORCH:
            logger.warning("torch unavailable, skip checkpoint resume")
            return 0, None
        import os
        if not self.config.resume_if_exists:
            return 0, None
        # 优先恢复 latest
        latest = os.path.join(self.config.dir, "ckpt_latest_epoch0.pt")
        if not os.path.exists(latest):
            # 退化：扫描目录
            try:
                cands = sorted(
                    [f for f in os.listdir(self.config.dir) if f.endswith(".pt")],
                    reverse=True)
                if cands:
                    latest = os.path.join(self.config.dir, cands[0])
                else:
                    return 0, None
            except OSError as e:
                logger.warning("resume 执行失败: %s", e)
                return 0, None
        state = torch.load(latest, map_location="cpu")
        model.load_state_dict(state["model_state"])
        if optimizer is not None and "optimizer_state" in state:
            optimizer.load_state_dict(state["optimizer_state"])
        logger.info("checkpoint resumed: %s (epoch=%s)", latest, state.get("epoch", 0))
        return state.get("epoch", 0), state.get("metric")


def create_training_infrastructure(
        model: nn.Module, lr: float = 1e-3,
        checkpoint_dir: str = path_canon.canonicalize("data/checkpoints"),
        early_stop_patience: int = 10,
        scheduler_kind: str = "cosine",
) -> Tuple[Any, Any, CheckpointManager, EarlyStopping]:
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch required")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched_cfg = SchedulerConfig(kind=scheduler_kind, lr=lr)
    scheduler = SchedulerBuilder.create(optimizer, sched_cfg)

    ckpt_cfg = CheckpointConfig(dir=checkpoint_dir, save_best=True, resume_if_exists=True)
    ckpt_mgr = CheckpointManager(ckpt_cfg)

    early_stop = EarlyStopping(patience=early_stop_patience)
    return optimizer, scheduler, ckpt_mgr, early_stop


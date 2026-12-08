from typing import Any  # p1-cleanup auto
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
# -*- coding: utf-8 -*-
from dataclasses import dataclass


@dataclass
class SchedulerConfig:
    kind: str = "cosine"
    lr: float = 1e-3
    min_lr: float = 1e-5
    warmup_steps: int = 200
    total_steps: int = 5000
    plateau_patience: int = 5
    plateau_factor: float = 0.5
    step_size: int = 1000
    step_gamma: float = 0.5
    T_0: int = 400
    T_mult: int = 1
    eta_min_factor: 'Any' = None


@dataclass
class CheckpointConfig:
    dir: str = path_canon.canonicalize("data/checkpoints")
    keep_last_n: int = 3
    save_best: bool = True
    save_latest: bool = True
    resume_if_exists: bool = True
    metric_mode: str = "min"


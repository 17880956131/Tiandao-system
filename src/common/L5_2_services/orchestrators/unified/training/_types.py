# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch.nn as nn


@dataclass
class ComponentEntry:
    name: str
    _class: str = ""
    enabled: bool = True
    priority: int = 50
    lr_scale: float = 1.0
    weight_decay: float = 1e-5
    init_kwargs: Any = field(default_factory=dict)
    cls: 'Any' = None
    error: 'Any' = None
    instance: 'Any' = None
    layer: 'Any' = None
    module_path: 'Any' = None
    provides: 'Any' = None
    registered_at: 'Any' = None
    registration_error: 'Any' = None
    requires: 'Any' = None
    status: 'Any' = None
    suggestions: 'Any' = None
    wired_deps: 'Any' = None

    @staticmethod
    def from_dict(d: dict) -> "ComponentEntry":
        return ComponentEntry(
            name=d["name"],
            _class=d.get("_class", d.get("class", "")),
            enabled=d.get("enabled", True),
            priority=d.get("priority", 50),
            lr_scale=d.get("lr_scale", 1.0),
            weight_decay=d.get("weight_decay", 1e-5),
            init_kwargs=d.get("init_kwargs", {}),
        )


@dataclass
class OrchestratorConfig:
    """(P37 审计：项目共61个Orchestrator类。OrchestratorConfig(L5)是编排器训练配置数据类，定义device/grad_clip/base_lr/scheduler_kind等参数。已合并L2的save_every_steps/max_checkpoints/enable_amp字段，L2现从此导入。)"""
    device: str = "cpu"
    grad_clip: float = 1.0
    checkpoint_dir: str = path_canon.canonicalize("data/checkpoints")
    save_every_steps: int = 100
    max_checkpoints: int = 5
    enable_amp: bool = False
    base_lr: float = 0.001
    base_weight_decay: float = 1e-5
    betas: tuple = (0.9, 0.999)
    scheduler_kind: str = "cosine_warm_restarts"
    scheduler_T_0: int = 400
    scheduler_eta_min_factor: float = 0.05
    components: List[ComponentEntry] = field(default_factory=list)

    @staticmethod
    def from_file(path: str) -> "OrchestratorConfig":
        with open(path, 'r', encoding='utf-8') as f:
            d = json.load(f)
        return OrchestratorConfig.from_dict(d)

    @staticmethod
    def from_dict(d: dict) -> "OrchestratorConfig":
        orch = d.get("orchestrator", {})
        opt = d.get("optimizer", {})
        sched = d.get("scheduler", {})
        comps = d.get("components", [])

        return OrchestratorConfig(
            device=orch.get("device", "cpu"),
            grad_clip=orch.get("grad_clip", 1.0),
            checkpoint_dir=orch.get("checkpoint_dir", "data/checkpoints"),
            base_lr=opt.get("base_lr", 0.001),
            base_weight_decay=opt.get("base_weight_decay", 1e-5),
            betas=tuple(opt.get("betas", [0.9, 0.999])),
            scheduler_kind=sched.get("kind", "cosine_warm_restarts"),
            scheduler_T_0=sched.get("T_0", 400),
            scheduler_eta_min_factor=sched.get("eta_min_factor", 0.05),
            components=[ComponentEntry.from_dict(c) for c in comps],
        )


@dataclass
class RegisteredComponent:
    name: str
    module: Any
    param_group_config: dict = field(default_factory=dict)
    train_forward: Optional[Callable] = None
    enabled: bool = True
    priority: int = 50

    def parameters(self):
        if isinstance(self.module, nn.Module):
            return self.module.named_parameters()
        if hasattr(self.module, 'parameters'):
            return [(f"{self.name}_{i}", p) for i, p in enumerate(self.module.parameters())]
        return []


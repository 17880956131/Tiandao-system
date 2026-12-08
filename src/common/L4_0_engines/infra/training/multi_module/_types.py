# -*- coding: utf-8 -*-
"""多模块训练编排器的类型定义"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List
import logging
_logger = logging.getLogger(__name__)

try:
    from common.L2_0_tools.loader.module import CompatibilityLevel
except ImportError as e:
    _logger.debug("_types 执行失败: %s", e)
    from common.L2_0_tools.loader._types import CompatibilityLevel


class ModuleRole(Enum):
    """模块角色"""
    MAIN = "main"
    ENCODER = "encoder"
    VERIFIER = "verifier"
    COGNITIVE = "cognitive"
    AUXILIARY = "auxiliary"


@dataclass
class TrainableModule:
    """可训练模块"""
    module_id: str
    module: Any
    role: ModuleRole = ModuleRole.AUXILIARY
    trainable: bool = True
    lr_scale: float = 1.0
    weight_decay_scale: float = 1.0
    loss_weight: float = 1.0
    version: str = "1.0.0"
    enabled: bool = True
    requires_grad: bool = True

    def __post_init__(self):
        if isinstance(self.role, str):
            self.role = ModuleRole(self.role)


@dataclass
class TrainingResult:
    """训练结果"""
    step: int
    total_loss: float
    main_loss: float = 0.0
    module_losses: Dict[str, float] = field(default_factory=dict)
    module_gradients: Dict[str, float] = field(default_factory=dict)
    compatibility: CompatibilityLevel = CompatibilityLevel.UNKNOWN
    duration_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)
    best_model_path: 'Any' = None
    final_model_path: 'Any' = None
    message: 'Any' = None
    metrics: 'Any' = None
    status: 'Any' = None
    total_time: 'Any' = None

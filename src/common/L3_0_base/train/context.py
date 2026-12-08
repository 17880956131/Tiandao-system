# -*- coding: utf-8 -*-
"""
天道系统 — 训练上下文
================================================
TrainingContext: 在训练步骤之间传递所有共享状态

P348 配置化训练流程引擎专项
创建时间：2026-09-20
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch


@dataclass
class TrainingContext:
    """训练上下文 - 在步骤之间传递所有共享状态

    所有训练步骤共享同一个上下文，步骤之间通过上下文传递数据。
    """

    # === 输入 ===
    text: str = ""
    step_num: int = 0
    phase_name: str = ""
    phase_weights: Dict[str, float] = field(default_factory=dict)

    # === 模型输入/输出 ===
    x: Optional[torch.Tensor] = None
    target: Optional[torch.Tensor] = None
    hidden: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None
    loss_total: Optional[torch.Tensor] = None
    sub_losses: Dict[str, float] = field(default_factory=dict)

    # === 多模态 ===
    sensory_context: Optional[torch.Tensor] = None
    audio_context: Optional[torch.Tensor] = None
    touch_context: Optional[torch.Tensor] = None

    # === 概念/状态 ===
    combined_concepts: Dict[str, float] = field(default_factory=dict)
    extracted_concepts: Dict[str, float] = field(default_factory=dict)

    # === 引擎调用 ===
    call_state: Dict[str, Any] = field(default_factory=dict)

    # === 标志位 ===
    should_compute_aux: bool = True
    wb_state: Optional[Dict[str, Any]] = None

    # === 其他 ===
    metadata: Dict[str, Any] = field(default_factory=dict)

    # === Orchestrator 引用（步骤组件访问 orchestrator 状态） ===
    orchestrator: Any = None

    def get(self, key: str, default: Any = None) -> Any:
        """获取上下文中的值"""
        return getattr(self, key, default)

    def set(self, key: str, value: Any) -> None:
        """设置上下文中的值"""
        setattr(self, key, value)

    def merge_sub_losses(self, losses: Dict[str, float]) -> None:
        """合并子损失"""
        self.sub_losses.update(losses)

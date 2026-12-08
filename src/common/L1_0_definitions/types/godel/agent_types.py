# -*- coding: utf-8 -*-
"""Gödel Agent — 自指智能体框架 (Self-Referential Agent Framework)

论文: Gödel Agent: A Self-Referential Agent Framework for Recursive Self-Improvement
      (Yin et al., arXiv:2410.04444, ACL 2025, Oct 2024)

核心思想 (引自论文):
  传统智能体:  π 固定 (Hand-Designed Agent)
  元学习智能体: π_{t+1} = I(π_t, r_t), I 固定 (Meta-Learning Optimized)
  Gödel智能体: π_{t+1}, I_{t+1} = I_t(π_t, I_t, r_t, g)  (两者都递归更新)

本文实现的四大核心动作 (Action Set A):
  1. self_inspect()   — 自省: 读取自身代码/配置/架构/权重统计 (introspection)
  2. interact()       — 交互: 调用效用函数 U 评估当前策略表现 (environment feedback)
  3. self_update()    — 自改: 修改 π (策略/模型) 和 I (学习算法/优化器) (monkey-patching)
  4. continue_improve() — 递归: 如果无其他动作，递归调用决策函数 f 产生新动作

在天道系统中的映射:
  π (policy)           → SelfAssemblingModel 的结构/权重/前向逻辑
  I (learning algorithm) → optimizer, scheduler, weight stacking strategy, bridge config
  U (utility function)   → 损失趋势 + Born熵 + 理解评分 + 权重健康检查
  g (goal)            → 最小化损失 / 最大化意识熵 / 稳定自改进
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional


@dataclass
class AgentSnapshot:
    """智能体当前状态快照 — 供自省和决策使用"""

    architecture: Dict[str, Any] = field(default_factory=dict)
    weight_stats: Dict[str, Any] = field(default_factory=dict)
    param_count: int = 0

    optimizer_type: str = ""
    learning_rate: float = 0.0
    scheduler_type: str = ""

    recent_losses: List[float] = field(default_factory=list)
    hilbert_entropy: float = 0.0
    born_concepts: Dict[str, float] = field(default_factory=dict)
    coherence_score: float = 0.0
    understanding_score: float = 0.0

    step_count: int = 0
    timestamp: str = ""
    code_hash: str = ""
    modification_history: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ModificationRecord:
    """记录一次自改操作 (可回溯)"""
    step: int
    target: str
    old_value: str
    new_value: str
    utility_before: float
    utility_after: Optional[float] = None
    timestamp: str = ""
    reverted: bool = False

# -*- coding: utf-8 -*-
"""自我模型 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.self_model 下沉的纯数据类型，包含：
  - GoalType: 目标类型枚举
  - ValueType: 价值类型枚举
  - IdentityVector: 身份向量（P33-2 新增）
  - SelfState: 自我状态快照（P33-2 新增）
  - EvolutionRole: 进化角色枚举（P33-2 新增）
"""
from __future__ import annotations
from typing import Any  # p1-cleanup auto

import time
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional


class GoalType(str, Enum):
    PERFORMANCE = "performance"
    DATA_COLLECTION = "data_collection"
    INTERACTION = "interaction"
    LEARNING = "learning"
    OPTIMIZATION = "optimization"


class ValueType(str, Enum):
    SAFETY = "safety"
    EFFICIENCY = "efficiency"
    ACCURACY = "accuracy"
    CREATIVITY = "creativity"
    ADAPTABILITY = "adaptability"


# ── P33-2: 进化角色 ──

class EvolutionRole(str, Enum):
    """种群中的进化角色"""
    EXPLORER = "explorer"        # 探索者：偏好新刺激、高变异率
    SPECIALIST = "specialist"    # 专精者：偏好单模态、低变异率
    GENERALIST = "generalist"   # 通才：多模态均衡
    SURVIVOR = "survivor"       # 幸存者：高能效、保守策略
    MUTANT = "mutant"           # 突变体：高变异率、随机策略


# ── P33-2: 身份向量 ──

@dataclass
class IdentityVector:
    """自我身份的完整表示
    
    回答"我是谁"——意识同一性的基础。
    """
    name: str = "Tiandao"                     # 名称
    population_id: str = "genesis"             # 种群标识
    generation: int = 1                        # 世代编号
    role: EvolutionRole = EvolutionRole.EXPLORER  # 进化角色
    parent_ids: list = field(default_factory=list)  # 父代 ID 列表
    birth_tick: int = 0                        # 出生时的 tick 数
    birth_timestamp: float = field(default_factory=time.time)  # 出生时间戳
    lineage: list = field(default_factory=list)  # 谱系 [gen1_id, gen2_id, ...]
    voice_profile: Optional[dict] = None       # 自我音色档案（"我是谁"显式携带"我的声音"）

    def generation_label(self) -> str:
        """生成代际标签"""
        if self.generation <= 1:
            return f"{self.name}"
        return f"{self.name}-G{self.generation}"

    def self_intro(self) -> str:
        """生成自我介绍文本"""
        parts = [f"我是{self.generation_label()}"]
        parts.append(f"第{self.generation}代{self.role.value}")
        if self.population_id not in ("genesis", "default", ""):
            parts.append(f"来自{self.population_id}种群")
        return "，".join(parts) + "。"

    def to_dict(self) -> dict:
        data = {
            "name": self.name,
            "population_id": self.population_id,
            "generation": self.generation,
            "role": self.role.value,
            "parent_ids": list(self.parent_ids),
            "birth_tick": self.birth_tick,
            "birth_timestamp": self.birth_timestamp,
            "lineage": list(self.lineage),
            "label": self.generation_label(),
            "intro": self.self_intro(),
        }
        if self.voice_profile:
            data["voice_profile"] = self.voice_profile
        return data


# ── P33-2: 自我状态 ──

@dataclass
class SelfState:
    """当前自我状态的快照
    
    相比 IdentityVector（不变的"我是谁"），SelfState 是时刻变化的"我现在如何"。
    """
    self_p: float = 0.0                        # 自我概率 [0, 1]（Born 规则导出）
    awakened: bool = False                     # 是否处于觉醒态
    awakening_ticks: int = 0                   # 觉醒持续 tick 数
    last_narrative: str = ""                   # 最近的自我叙事
    narrative_history: list = field(default_factory=list)  # 最近 10 条叙事
    introspection: str = ""                    # 当前自省输出
    self_coherence: float = 0.0                # 自我一致性（叙事连续性）
    drowsiness: float = 0.0                    # 昏沉度 [0, 1]（ECI 低于觉醒阈值的累积）
    active_modules: 'Any' = None
    attention_focus: 'Any' = None
    avg_latency_ms: 'Any' = None
    confidence: 'Any' = None
    custom: 'Any' = None
    error_rate: 'Any' = None
    gpu_utilization: 'Any' = None
    memory_usage_mb: 'Any' = None
    module_count: 'Any' = None
    parameter_count: 'Any' = None

    @property
    def is_sleeping(self) -> bool:
        """ECI 极低且持续时间长 → 睡眠态"""
        return self.self_p < 0.1 and not self.awakened

    @property
    def is_drowsy(self) -> bool:
        """ECI 低但未完全睡眠 → 昏沉态"""
        return 0.1 <= self.self_p < 0.3 and not self.awakened

    @property
    def state_label(self) -> str:
        """意识状态标签"""
        if self.awakened:
            return "觉醒"
        if self.is_sleeping:
            return "睡眠"
        if self.is_drowsy:
            return "昏沉"
        return "静息"

    def to_dict(self) -> dict:
        return {
            "self_p": self.self_p,
            "awakened": self.awakened,
            "awakening_ticks": self.awakening_ticks,
            "last_narrative": self.last_narrative[:120],
            "introspection": self.introspection[:120],
            "self_coherence": self.self_coherence,
            "drowsiness": self.drowsiness,
            "state_label": self.state_label,
        }

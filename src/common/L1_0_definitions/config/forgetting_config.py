# -*- coding: utf-8 -*-
"""统一遗忘策略配置入口 — 聚合所有模块的遗忘/衰减参数

22处分散的衰减参数 → 单一权威配置源
提供查询、更新、导出、持久化接口
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional
import json
import os


@dataclass
class TieredMemoryParams:
    working_threshold: float = 0.05
    task_threshold: float = 0.02
    longterm_threshold: float = 0.005
    hardened_threshold: float = 0.0
    decay_formula: str = "importance * exp(-threshold * age_hours)"


@dataclass
class ConceptDecayParams:
    decay_after_active_sec: float = 86400.0
    decay_after_hardened_sec: float = 604800.0
    decay_rate_per_day: float = 0.95
    critical_remove_threshold: float = 0.10
    min_interval_sec: float = 300.0
    hardened_downgrade_threshold: float = 0.80
    non_hardened_downgrade_threshold: float = 0.70
    decaying_floor: float = 0.01


@dataclass
class NoveltyDecayParams:
    half_life_exposures: float = 20.0
    ema_alpha: float = 0.05
    habituation_threshold: float = 0.1
    batch_weight: float = 0.3
    realtime_weight: float = 1.0


@dataclass
class SpatiotemporalDecayParams:
    time_axis_decay: float = 0.95
    spatial_grid_decay: float = 0.99
    spatial_decay_rate_fraction: float = 0.1
    window_size: int = 10


@dataclass
class SNNDecayParams:
    membrane_decay: float = 0.9
    stdp_tau_pre: float = 20.0
    stdp_tau_post: float = 20.0
    stdp_a_plus: float = 0.01
    stdp_a_minus: float = 0.012
    lif_tau_m: float = 10.0
    lif_tau_ref: float = 2.0


@dataclass
class AttentionDecayParams:
    attention_map_decay: float = 0.95
    cognitive_attention_decay: float = 0.9
    social_half_life_sec: float = 300.0
    reflection_bias_decay: float = 0.9
    era_attention_decay: float = 0.9


@dataclass
class KnowledgeDecayParams:
    fusion_decay_rate: float = 0.001
    fusion_floor: float = 0.05
    kg_self_builder_decay_rate: float = 0.001
    kg_self_builder_floor: float = 0.10
    kg_decay_schedule_enabled: bool = False
    kg_decay_interval_sec: float = 3600.0
    kg_decay_rate: float = 0.001
    kg_cleanup_threshold: float = 0.01
    kg_max_cleanup_per_cycle: int = 100


@dataclass
class TrainingDecayParams:
    weight_decay: float = 1e-5
    gradient_clip: float = 1.0


@dataclass
class CodeCapabilityDecayParams:
    modify_own_weights: float = 0.15
    modify_own_code: float = 0.20
    modify_own_architecture: float = 0.25
    modify_safety_constraint: float = 0.30
    modify_value_imprint: float = 0.35
    modify_kernel_logic: float = 0.40
    recovery_rate_per_sec: float = 0.0001
    critical_threshold: float = 0.20


@dataclass
class DreamDecayParams:
    energy_decay_rate: float = 0.002
    temperature_default: float = 0.5
    energy_floor: float = 0.1


@dataclass
class ForgettingPolicy:
    module_name: str
    param_group: str
    params: Dict[str, Any]
    description: str
    editable: bool = True
    note: str = ""


@dataclass
class ForgettingConfig:
    tiered_memory: TieredMemoryParams = field(default_factory=TieredMemoryParams)
    concept_decay: ConceptDecayParams = field(default_factory=ConceptDecayParams)
    novelty_decay: NoveltyDecayParams = field(default_factory=NoveltyDecayParams)
    spatiotemporal_decay: SpatiotemporalDecayParams = field(
        default_factory=SpatiotemporalDecayParams)
    snn_decay: SNNDecayParams = field(default_factory=SNNDecayParams)
    attention_decay: AttentionDecayParams = field(default_factory=AttentionDecayParams)
    knowledge_decay: KnowledgeDecayParams = field(default_factory=KnowledgeDecayParams)
    training_decay: TrainingDecayParams = field(default_factory=TrainingDecayParams)
    code_capability_decay: CodeCapabilityDecayParams = field(
        default_factory=CodeCapabilityDecayParams)
    dream_decay: DreamDecayParams = field(default_factory=DreamDecayParams)

    version: str = "1.0.0"
    description: str = "天道系统统一遗忘策略配置 - 22处衰减参数聚合"

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {"version": self.version, "description": self.description}
        for key in ["tiered_memory", "concept_decay", "novelty_decay",
                     "spatiotemporal_decay", "snn_decay", "attention_decay",
                     "knowledge_decay", "training_decay", "code_capability_decay",
                     "dream_decay"]:
            obj = getattr(self, key, None)
            if obj is not None:
                result[key] = asdict(obj)
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ForgettingConfig:
        mapping = {
            "tiered_memory": TieredMemoryParams,
            "concept_decay": ConceptDecayParams,
            "novelty_decay": NoveltyDecayParams,
            "spatiotemporal_decay": SpatiotemporalDecayParams,
            "snn_decay": SNNDecayParams,
            "attention_decay": AttentionDecayParams,
            "knowledge_decay": KnowledgeDecayParams,
            "training_decay": TrainingDecayParams,
            "code_capability_decay": CodeCapabilityDecayParams,
            "dream_decay": DreamDecayParams,
        }
        kwargs: Dict[str, Any] = {}
        for key, cls_type in mapping.items():
            if key in data:
                kwargs[key] = cls_type(**data[key])
        config = cls(**kwargs)
        config.version = data.get("version", config.version)
        config.description = data.get("description", config.description)
        return config

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> ForgettingConfig:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return cls.from_dict(json.load(f))
        return cls()

    def query(self, module_name: str) -> List[ForgettingPolicy]:
        """按模块名查询所有相关遗忘参数"""
        results: List[ForgettingPolicy] = []
        module_lower = module_name.lower().strip()
        for name, desc, params in [
            ("tiered_memory", "分层记忆遗忘参数", self.tiered_memory),
            ("concept_decay", "概念固化衰减参数", self.concept_decay),
            ("novelty_decay", "新鲜感衰减参数", self.novelty_decay),
            ("spatiotemporal_decay", "时空网格衰减参数", self.spatiotemporal_decay),
            ("snn_decay", "SNN膜电位/STDP衰减参数", self.snn_decay),
            ("attention_decay", "注意力衰减参数", self.attention_decay),
            ("knowledge_decay", "知识图谱衰减参数", self.knowledge_decay),
            ("training_decay", "训练权重衰减参数", self.training_decay),
            ("code_capability_decay", "代码能力衰减参数", self.code_capability_decay),
            ("dream_decay", "梦境能量衰减参数", self.dream_decay),
        ]:
            if module_lower in name.lower() or module_lower in desc:
                results.append(ForgettingPolicy(
                    module_name=name, param_group=name,
                    params=asdict(params), description=desc))
        if not results:
            keywords_map = {
                "hermes": "tiered_memory", "agent": "tiered_memory",
                "记忆": "tiered_memory", "memory": "tiered_memory",
                "概念": "concept_decay", "concept": "concept_decay",
                "固化": "concept_decay", "harden": "concept_decay",
                "新鲜感": "novelty_decay", "习惯化": "novelty_decay",
                "novelty": "novelty_decay", "habituation": "novelty_decay",
                "时空": "spatiotemporal_decay", "spatiotemporal": "spatiotemporal_decay",
                "snn": "snn_decay", "脉冲": "snn_decay",
                "stdp": "snn_decay", "lif": "snn_decay",
                "注意力": "attention_decay", "attention": "attention_decay",
                "知识图谱": "knowledge_decay", "天书": "knowledge_decay",
                "tianshu": "knowledge_decay", "kg": "knowledge_decay",
                "训练": "training_decay", "training": "training_decay",
                "weight_decay": "training_decay", "jepa": "training_decay",
                "沙箱": "code_capability_decay", "sandbox": "code_capability_decay",
                "能力衰减": "code_capability_decay",
                "梦境": "dream_decay", "dream": "dream_decay",
            }
            for kw, grp in keywords_map.items():
                if kw in module_lower:
                    for name, desc, params in [
                        ("tiered_memory", "分层记忆遗忘参数", self.tiered_memory),
                        ("concept_decay", "概念固化衰减参数", self.concept_decay),
                        ("novelty_decay", "新鲜感衰减参数", self.novelty_decay),
                        ("spatiotemporal_decay", "时空网格衰减参数",
                         self.spatiotemporal_decay),
                        ("snn_decay", "SNN膜电位/STDP衰减参数", self.snn_decay),
                        ("attention_decay", "注意力衰减参数", self.attention_decay),
                        ("knowledge_decay", "知识图谱衰减参数", self.knowledge_decay),
                        ("training_decay", "训练权重衰减参数", self.training_decay),
                        ("code_capability_decay", "代码能力衰减参数",
                         self.code_capability_decay),
                        ("dream_decay", "梦境能量衰减参数", self.dream_decay),
                    ]:
                        if name == grp:
                            results.append(ForgettingPolicy(
                                module_name=name, param_group=name,
                                params=asdict(params), description=desc))
                    break
        return results

    def query_all(self) -> List[ForgettingPolicy]:
        results: List[ForgettingPolicy] = []
        for name, desc, params in [
            ("tiered_memory", "分层记忆遗忘参数", self.tiered_memory),
            ("concept_decay", "概念固化衰减参数", self.concept_decay),
            ("novelty_decay", "新鲜感衰减参数", self.novelty_decay),
            ("spatiotemporal_decay", "时空网格衰减参数", self.spatiotemporal_decay),
            ("snn_decay", "SNN膜电位/STDP衰减参数", self.snn_decay),
            ("attention_decay", "注意力衰减参数", self.attention_decay),
            ("knowledge_decay", "知识图谱衰减参数", self.knowledge_decay),
            ("training_decay", "训练权重衰减参数", self.training_decay),
            ("code_capability_decay", "代码能力衰减参数", self.code_capability_decay),
            ("dream_decay", "梦境能量衰减参数", self.dream_decay),
        ]:
            results.append(ForgettingPolicy(
                module_name=name, param_group=name,
                params=asdict(params), description=desc))
        return results

    def update(self, param_group: str, updates: Dict[str, Any]) -> bool:
        """更新指定参数组的参数值"""
        mapping = {
            "tiered_memory": self.tiered_memory,
            "concept_decay": self.concept_decay,
            "novelty_decay": self.novelty_decay,
            "spatiotemporal_decay": self.spatiotemporal_decay,
            "snn_decay": self.snn_decay,
            "attention_decay": self.attention_decay,
            "knowledge_decay": self.knowledge_decay,
            "training_decay": self.training_decay,
            "code_capability_decay": self.code_capability_decay,
            "dream_decay": self.dream_decay,
        }
        target = mapping.get(param_group)
        if target is None:
            return False
        for key, value in updates.items():
            if hasattr(target, key):
                setattr(target, key, value)
        return True

    def summary(self) -> Dict[str, Any]:
        return {
            "total_param_groups": 10,
            "total_params": sum(
                len(asdict(getattr(self, g))) for g in [
                    "tiered_memory", "concept_decay", "novelty_decay",
                    "spatiotemporal_decay", "snn_decay", "attention_decay",
                    "knowledge_decay", "training_decay", "code_capability_decay",
                    "dream_decay"
                ]
            ),
            "version": self.version,
            "groups": list(self.to_dict().keys()),
        }


def get_forgetting_config() -> ForgettingConfig:
    """获取全局遗忘配置实例"""
    global _global_forgetting_config
    if _global_forgetting_config is None:
        _global_forgetting_config = ForgettingConfig()
    return _global_forgetting_config


def set_forgetting_config(config: ForgettingConfig) -> None:
    global _global_forgetting_config
    _global_forgetting_config = config


_global_forgetting_config: Optional[ForgettingConfig] = None

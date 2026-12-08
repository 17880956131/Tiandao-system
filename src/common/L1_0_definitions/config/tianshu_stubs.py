# -*- coding: utf-8 -*-
"""天书系统配置相关 stub 类型 — 下沉到 L1 定义层

正本从 systems/tianshu/config.py 迁移，消除 L1→systems 反向依赖。
"""
from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class KnowledgeConfig:
    data_dir: str = "data/tianshu"
    graph_db_path: str = ""
    embeddings_path: str = ""
    vocab_path: str = ""
    backup_dir: str = ""
    auto_snapshot_interval: int = 100
    fusion_default_alpha: float = 0.7
    source_weights: Dict[str, float] = field(default_factory=lambda: {
        "user_correction": 1.0, "user_instruction": 0.95,
        "pattern_zh": 0.75, "pattern_en": 0.65,
        "data_fetcher": 0.60, "tianwang": 0.70,
        "sensor": 0.50, "system": 0.50,
    })
    embed_dim: int = 64
    max_entity_cache: int = 2000
    max_relation_cache: int = 5000
    reasoning_depth_limit: int = 5
    sync_interval_ticks: int = 10


from common.L1_0_definitions.config.manager import ConfigManager


from common.L1_0_definitions.config.forgetting_config import ForgettingConfig


from common.L1_0_definitions.config.gpt_config import GPTConfig


def get_forgetting_config() -> ForgettingConfig:
    return ForgettingConfig()


__all__ = [
    "KnowledgeConfig", "ConfigManager", "ForgettingConfig",
    "GPTConfig", "get_forgetting_config",
]

TianshuConfig = KnowledgeConfig  # [品牌兼容] 旧名别名指向同一类（新代码请用 KnowledgeConfig）

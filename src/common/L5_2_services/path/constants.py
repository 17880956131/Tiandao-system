# -*- coding: utf-8 -*-
"""
tiandao.L5_0_core.path.constants — 路径常量重导出模块

此模块用于兼容旧版导入路径 `from common.L5_2_services.path.constants import ...`。
真实实现已迁移到 `foundation.L1_0_definitions.constants.path_constants`。

用法（已废弃，请使用新路径）:
    from common.L5_2_services.path.constants import WEIGHTS_DIR  # 旧
    from common.L1_0_definitions.constants.path_constants import WEIGHTS_DIR  # 新
"""
from common.L1_0_definitions.constants.path_constants import (
    PROJECT_ROOT,
    CONFIG_DIR,
    DATA_DIR,
    LOGS_DIR,
    BACKUPS_DIR,
    SCRIPTS_DIR,
    SRC_DIR,
    TESTS_DIR,
    DOCS_DIR,
    PATH_REGISTRY_FILE,
    MODULE_CONFIG_FILE,
    SYSTEM_CONFIG_FILE,
    MODEL_REGISTRY_FILE,
    INTEGRATION_FLOW_FILE,
    PATH_MAPPINGS_FILE,
    OUTPUT_DIR,
    REFLECTIONS_DIR,
    ERRORS_DIR,
    MODELS_DIR,
    WEIGHTS_DIR,
    KNOWLEDGE_DIR,
    CHECKPOINTS_DIR,
    DATA_BACKUPS_DIR,
    SNAPSHOTS_DIR,
    MEMORIES_DB,
    KG_FILE,
    KG_WEIGHT_MAPPINGS,
    MODEL_REGISTRY,
    INTEGRITY_MANIFEST,
    API_REGISTRY,
    KG_EXPORT,
    DIAGNOSTIC_DIR,
    reload,
    get_path,
    resolve,
    config_get,
    get_system_config,
)

# 以下是旧版 path_constants 特有的别名
# 兼容旧代码中使用的名字
DATA_ROOT = DATA_DIR
LOGS_ROOT = LOGS_DIR
CONFIG_ROOT = CONFIG_DIR
WEIGHTS_ROOT = WEIGHTS_DIR
KNOWLEDGE_ROOT = KNOWLEDGE_DIR
MEMORIES_ROOT = DATA_DIR  # memories 没有独立 root，使用 data_root
MODELS_ROOT = MODELS_DIR
EXPORTS_ROOT = OUTPUT_DIR  # exports 没有独立 root，使用 output

TIANDAO_STATE = PROJECT_ROOT / "data" / "states" / "tiandao_system.pid"
TIANDAO_LOCK = PROJECT_ROOT / "data" / "states" / ".tiandao.lock"
KNOWLEDGE_DB = KNOWLEDGE_DIR / "knowledge_graph.json"
WEIGHTS_INDEX = WEIGHTS_DIR / "weights_index.json"
CONFIG_INDEX = CONFIG_DIR / "config_index.json"
LOGS_OUTPUT_DIR = OUTPUT_DIR

__all__ = [
    # 原始导出
    "PROJECT_ROOT",
    "CONFIG_DIR",
    "DATA_DIR",
    "LOGS_DIR",
    "BACKUPS_DIR",
    "SCRIPTS_DIR",
    "SRC_DIR",
    "TESTS_DIR",
    "DOCS_DIR",
    "PATH_REGISTRY_FILE",
    "MODULE_CONFIG_FILE",
    "SYSTEM_CONFIG_FILE",
    "MODEL_REGISTRY_FILE",
    "INTEGRATION_FLOW_FILE",
    "PATH_MAPPINGS_FILE",
    "OUTPUT_DIR",
    "REFLECTIONS_DIR",
    "ERRORS_DIR",
    "MODELS_DIR",
    "WEIGHTS_DIR",
    "KNOWLEDGE_DIR",
    "CHECKPOINTS_DIR",
    "DATA_BACKUPS_DIR",
    "SNAPSHOTS_DIR",
    "MEMORIES_DB",
    "KG_FILE",
    "KG_WEIGHT_MAPPINGS",
    "MODEL_REGISTRY",
    "INTEGRITY_MANIFEST",
    "API_REGISTRY",
    "KG_EXPORT",
    "DIAGNOSTIC_DIR",
    "reload",
    "get_path",
    "resolve",
    "config_get",
    "get_system_config",
    # 别名
    "DATA_ROOT",
    "LOGS_ROOT",
    "CONFIG_ROOT",
    "WEIGHTS_ROOT",
    "KNOWLEDGE_ROOT",
    "MEMORIES_ROOT",
    "MODELS_ROOT",
    "EXPORTS_ROOT",
    "TIANDAO_STATE",
    "TIANDAO_LOCK",
    "KNOWLEDGE_DB",
    "WEIGHTS_INDEX",
    "CONFIG_INDEX",
    "LOGS_OUTPUT_DIR",
]

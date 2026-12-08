# -*- coding: utf-8 -*-
"""L1 定义层 — 常量定义

所有常量集中管理。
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
    MODELS_DIR,
    WEIGHTS_DIR,
    KNOWLEDGE_DIR,
    reload,
    get_path,
    resolve,
    config_get,
    get_system_config,
)

# ── UI 展示常量 ──
DEFAULT_SEP_WIDTH = 72
SEP = "═" * DEFAULT_SEP_WIDTH

__all__ = [
    "PROJECT_ROOT",
    "CONFIG_DIR",
    "DATA_DIR",
    "LOGS_DIR",
    "BACKUPS_DIR",
    "SCRIPTS_DIR",
    "SRC_DIR",
    "TESTS_DIR",
    "DOCS_DIR",
    "MODELS_DIR",
    "WEIGHTS_DIR",
    "KNOWLEDGE_DIR",
    "reload",
    "get_path",
    "resolve",
    "config_get",
    "get_system_config",
    "SEP",
    "DEFAULT_SEP_WIDTH",
]
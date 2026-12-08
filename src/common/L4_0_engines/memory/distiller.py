# -*- coding: utf-8 -*-
"""记忆蒸馏引擎 — 从 memory_distiller.yaml 配置驱动"""
from __future__ import annotations
import logging
from pathlib import Path
import yaml

_logger = logging.getLogger("MemoryDistiller")


def load_memory_distiller_config(config_path: str = None) -> dict:
    if config_path is None:
        _default = str(Path(__file__).resolve().parents[4]
                       / "configs" / "memory" / "memory_distiller.yaml")
        # [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
        # 路由不可用时降级为默认路径（L8 自护，不崩）。
        try:
            from common.L3_0_base.config.config_router import (
                get_config_path as _get_cfg)
            config_path = _get_cfg("memory_distiller", required=False) or _default
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
            _logger.debug("load_memory_distiller_config 执行失败: %s", e)
            config_path = _default
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_distiller_config() -> dict:
    cfg = load_memory_distiller_config()
    return cfg.get("memory_distiller", {})

__all__ = ["load_memory_distiller_config", "get_distiller_config"]

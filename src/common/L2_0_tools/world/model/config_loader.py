# -*- coding: utf-8 -*-
"""配置加载器 - Config Loader

加载和解析世界模型配置文件
"""

import yaml
import os
from typing import Dict, Any


import logging
_logger = logging.getLogger(__name__)
def _resolve_default_config_path() -> str:
    # [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
    # 路由不可用时降级为默认路径（L8 自护，不崩）。
    try:
        from common.L3_0_base.config.config_router import get_config_path as _get_cfg
        _routed = _get_cfg("world_models", required=False)
        if _routed:
            return _routed
    except Exception as e:
        _logger.warning("_resolve_default_config_path 操作失败: %s", e)
    try:
        from common.L1_0_definitions.constants import PROJECT_ROOT
        return os.path.join(str(PROJECT_ROOT), "configs", "world_model", "world_models.yaml")
    except Exception:  # noqa: BLE001
        return os.path.join("configs", "world_model", "world_models.yaml")


def load_world_model_config(config_path: str = None) -> Dict[str, Any]:
    """加载世界模型配置

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典
    """
    if config_path is None:
        # 默认配置路径（P327 路由优先）
        config_path = _resolve_default_config_path()

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    return config


def get_optical_flow_config(mode: str = "fast_monitoring") -> Dict[str, Any]:
    """获取光流配置

    Args:
        mode: 模式名称

    Returns:
        光流配置
    """
    config = load_world_model_config()
    optical_flow_config = config.get(
        'world_models', {}).get('optical_flow', {})
    modes = optical_flow_config.get('modes', {})

    if mode not in modes:
        raise ValueError(f"Mode '{mode}' not found in optical flow config")

    return modes[mode]

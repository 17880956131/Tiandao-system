# -*- coding: utf-8 -*-
"""
模型配置加载模块
负责加载模型注册配置、路由配置等
"""

import logging
from typing import Dict, Any, Optional
from pathlib import Path

from common.L1_0_definitions.constants.path_constants import MODEL_REGISTRY_FILE

logger = logging.getLogger(__name__)

# 配置文件路径
MODEL_REGISTRY_CONFIG_PATH = MODEL_REGISTRY_FILE


def load_model_config(config_path: str = MODEL_REGISTRY_CONFIG_PATH) -> Dict[str, Any]:
    """
    加载模型注册配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        配置字典
    """
    import yaml
    
    config_path = Path(config_path)
    if not config_path.exists():
        logger.warning(f"模型注册配置文件不存在: {config_path}")
        return {}
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        logger.info(f"模型注册配置加载成功: {config_path}")
        return config
    except Exception as e:
        logger.error(f"加载模型注册配置失败: {e}")
        return {}


def get_model_config(model_id: str) -> Optional[Dict[str, Any]]:
    """
    获取模型的配置信息
    
    Args:
        model_id: 模型ID
        
    Returns:
        模型配置字典
    """
    config = load_model_config()
    model_configs = config.get('models', {})
    return model_configs.get(model_id)


def get_routing_config() -> Dict[str, Any]:
    """获取模型分工路由配置"""
    config = load_model_config()
    return config.get('分工策略', {})


def get_integration_config() -> Dict[str, Any]:
    """获取模型集成策略配置"""
    config = load_model_config()
    return config.get('集成策略', {})


def get_models_by_type(model_type: str) -> list:
    """
    根据类型获取模型列表
    
    Args:
        model_type: 模型类型
        
    Returns:
        模型ID列表
    """
    config = load_model_config()
    model_configs = config.get('models', {})
    return [
        mid for mid, mconfig in model_configs.items()
        if mconfig.get('type') == model_type and mconfig.get('enabled', True)
    ]


__all__ = [
    'load_model_config',
    'get_model_config',
    'get_routing_config',
    'get_integration_config',
    'get_models_by_type'
]

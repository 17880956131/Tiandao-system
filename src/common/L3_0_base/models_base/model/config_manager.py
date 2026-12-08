# -*- coding: utf-8 -*-
"""
模型配置管理器 - 统一管理模型架构、参数和权重
"""

import json
import os
import logging
from typing import Dict, Any, Optional

from common.L3_0_base.base.module.module import BaseModule
from common.L1_0_definitions.constants import PROJECT_ROOT

from ._types import ModelConfig

logger = logging.getLogger(__name__)


class ModelConfigManager(BaseModule):
    """模型配置管理器"""
    
    _configs: Dict[str, ModelConfig] = {}
    _architecture_file: str = ''
    _weights_dir: str = ''
    
    def __init__(self):
        super().__init__(name="model_config_manager", config=None)
    
    @classmethod
    def initialize(cls, architecture_file: str = '', weights_dir: str = '') -> None:
        """初始化配置管理器"""
        manager = cls()
        
        if architecture_file:
            manager._architecture_file = architecture_file
        else:
            # 尝试默认路径（优先 PathManager 统一解析）
            default_paths = []
            # [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
            # 路由不可用时降级为默认路径（L8 自护，不崩）。
            try:
                from common.L3_0_base.config.config_router import get_config_path as _get_cfg
                _routed = _get_cfg("model_architecture", required=False)
                if _routed:
                    default_paths.append(_routed)
            except Exception as e:
                logger.debug("initialize 操作失败: %s", e)
            try:
                from common.L2_0_tools.path.manager import PathManager
                pm = PathManager()
                default_paths.append(str(pm.get_configs_dir() / "model" / "model_architecture.json"))
            except Exception as e:
                logger.debug("initialize 操作失败: %s", e)
            default_paths.extend([
                'configs/model/model_architecture.json',
                '../configs/model/model_architecture.json',
                '../../configs/model/model_architecture.json'
            ])
            for path in default_paths:
                if os.path.exists(path):
                    manager._architecture_file = path
                    logger.info(f"使用默认架构文件: {path}")
                    break
        
        if weights_dir:
            manager._weights_dir = weights_dir
        else:
            manager._weights_dir = str(PROJECT_ROOT / 'data/cache/weights')
        if not os.path.isabs(manager._weights_dir):
            manager._weights_dir = str(PROJECT_ROOT / manager._weights_dir)
        
        # 确保权重目录存在
        os.makedirs(manager._weights_dir, exist_ok=True)
        
        # 加载架构配置
        if manager._architecture_file and os.path.exists(manager._architecture_file):
            manager._load_architecture_config()
        else:
            logger.warning("未找到架构配置文件，使用空配置")
    
    @classmethod
    def _load_architecture_config(cls) -> None:
        """加载架构配置文件"""
        manager = cls()
        try:
            with open(manager._architecture_file, 'r', encoding='utf-8') as f:
                config_data = json.load(f)
            
            models_data = config_data.get('models', {})
            
            for model_id, model_info in models_data.items():
                config = ModelConfig(
                    model_id=model_id,
                    module_path=model_info.get('module_path', ''),
                    class_name=model_info.get('class_name', ''),
                    version=model_info.get('version', '1.0.0'),
                    description=model_info.get('description', ''),
                    architecture=model_info.get('architecture', {}),
                    parameters=model_info.get('parameters', {}),
                    weights=model_info.get('weights', {}),
                    dependencies=model_info.get('dependencies', []),
                    metadata={
                        'global_config': config_data.get('global_config', {})
                    }
                )
                manager._configs[model_id] = config
            
            logger.info(f"成功加载 {len(manager._configs)} 个模型配置")
            
        except Exception as e:
            logger.error(f"加载架构配置失败: {e}")
    
    @classmethod
    def get_model_config(cls, model_id: str) -> Optional[ModelConfig]:
        """获取模型配置"""
        manager = cls()
        return manager._configs.get(model_id)
    
    @classmethod
    def get_all_configs(cls) -> Dict[str, ModelConfig]:
        """获取所有配置"""
        manager = cls()
        return manager._configs.copy()
    
    @classmethod
    def get_default_parameters(cls, model_id: str) -> Dict[str, Any]:
        """获取模型的默认参数"""
        config = cls.get_model_config(model_id)
        if config:
            return config.parameters.get('default_config', {}).copy()
        return {}
    
    @classmethod
    def get_architecture(cls, model_id: str) -> Dict[str, Any]:
        """获取模型架构"""
        config = cls.get_model_config(model_id)
        if config:
            return config.architecture.copy()
        return {}
    
    @classmethod
    def get_weight_spec(cls, model_id: str) -> Dict[str, Any]:
        """获取权重规格"""
        config = cls.get_model_config(model_id)
        if config:
            return config.weights.copy()
        return {}
    
    @classmethod
    def register_custom_config(cls, config: ModelConfig) -> bool:
        """注册自定义模型配置"""
        manager = cls()
        try:
            manager._configs[config.model_id] = config
            logger.info(f"成功注册模型配置: {config.model_id}")
            return True
        except Exception as e:
            logger.error(f"注册模型配置失败: {e}")
            return False
    
    @classmethod
    def update_config(cls, model_id: str, updates: Dict[str, Any]) -> bool:
        """更新模型配置"""
        manager = cls()
        config = manager._configs.get(model_id)
        if not config:
            logger.warning(f"未找到模型配置: {model_id}")
            return False
        
        try:
            if 'architecture' in updates:
                config.architecture.update(updates['architecture'])
            if 'parameters' in updates:
                config.parameters.update(updates['parameters'])
            if 'weights' in updates:
                config.weights.update(updates['weights'])
            if 'description' in updates:
                config.description = updates['description']
            
            logger.info(f"成功更新模型配置: {model_id}")
            return True
        except Exception as e:
            logger.error(f"更新模型配置失败: {e}")
            return False
    
    @classmethod
    def save_architecture_config(cls, filepath: str = '') -> bool:
        """保存架构配置到文件"""
        manager = cls()
        save_path = filepath or manager._architecture_file
        if not save_path:
            logger.error("没有指定保存路径")
            return False
        
        try:
            # 构建完整配置结构
            config_data = {
                'version': '1.0.0',
                'description': '天道系统模型架构配置',
                'models': {},
                'global_config': {}
            }
            
            for model_id, config in manager._configs.items():
                config_data['models'][model_id] = {
                    'module_path': config.module_path,
                    'class_name': config.class_name,
                    'version': config.version,
                    'description': config.description,
                    'architecture': config.architecture,
                    'parameters': config.parameters,
                    'weights': config.weights,
                    'dependencies': config.dependencies
                }
            
            # 添加全局配置
            if config.metadata.get('global_config'):
                config_data['global_config'] = config.metadata['global_config']
            
            # 保存文件
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(config_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"成功保存架构配置到: {save_path}")
            return True
            
        except Exception as e:
            logger.error(f"保存架构配置失败: {e}")
            return False
    
    @classmethod
    def create_model_config(
        cls,
        model_id: str,
        module_path: str,
        class_name: str,
        description: str = '',
        architecture: Dict[str, Any] = None,
        parameters: Dict[str, Any] = None,
        weights: Dict[str, Any] = None,
        dependencies: list = None
    ) -> ModelConfig:
        """创建新的模型配置"""
        config = ModelConfig(
            model_id=model_id,
            module_path=module_path,
            class_name=class_name,
            version='1.0.0',
            description=description,
            architecture=architecture or {},
            parameters=parameters or {},
            weights=weights or {},
            dependencies=dependencies or []
        )
        return config


# 模块级单例
_config_instance = None


def get_config_manager() -> ModelConfigManager:
    """获取配置管理器实例"""
    global _config_instance
    if _config_instance is None:
        _config_instance = ModelConfigManager()
        _config_instance.initialize()
    return _config_instance


# 便捷函数
def get_model_default_config(model_id: str) -> Dict[str, Any]:
    """获取模型默认配置的便捷函数"""
    return ModelConfigManager.get_default_parameters(model_id)


def get_model_architecture(model_id: str) -> Dict[str, Any]:
    """获取模型架构的便捷函数"""
    return ModelConfigManager.get_architecture(model_id)

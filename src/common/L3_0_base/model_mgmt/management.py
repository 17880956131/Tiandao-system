from typing import Any  # p1-cleanup auto
# -*- coding: utf-8 -*-
"""
模型管理模块 - tiandao.L5_0_core.model.management

提供模型的注册、加载、卸载和生命周期管理功能。
"""

import logging
import importlib
from typing import Dict, Any, Optional, Type, List
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class ModelInfo:
    """模型信息"""
    model_id: str
    model_class: Type
    instance: Optional[Any] = None
    config: Dict[str, Any] = field(default_factory=dict)
    status: str = "registered"  # registered, initialized, active, disabled
    dependencies: List[str] = field(default_factory=list)
    feature_dim: 'Any' = None
    is_active: 'Any' = None
    model_name: 'Any' = None
    model_type: 'Any' = None
    weight: 'Any' = None


class ModelManagementSystem:
    """模型管理系统"""
    
    def __init__(self):
        self.models: Dict[str, ModelInfo] = {}
        self.logger = logger
    
    def register_model(self, model_id: str, model_class: Type, 
                      config: Optional[Dict[str, Any]] = None,
                      dependencies: Optional[List[str]] = None):
        """
        注册模型
        
        Args:
            model_id: 模型唯一标识符
            model_class: 模型类
            config: 模型配置
            dependencies: 依赖的其他模型ID列表
        """
        if model_id in self.models:
            self.logger.warning(f"模型已存在: {model_id}")
            return False
        
        self.models[model_id] = ModelInfo(
            model_id=model_id,
            model_class=model_class,
            config=config or {},
            dependencies=dependencies or []
        )
        self.logger.info(f"模型注册成功: {model_id}")
        return True
    
    def unregister_model(self, model_id: str) -> bool:
        """
        注销模型
        
        Args:
            model_id: 模型唯一标识符
        
        Returns:
            是否成功注销
        """
        if model_id not in self.models:
            self.logger.warning(f"模型不存在: {model_id}")
            return False
        
        # 检查是否有其他模型依赖此模型
        for info in self.models.values():
            if model_id in info.dependencies:
                self.logger.error(f"无法注销模型 {model_id}，存在依赖")
                return False
        
        del self.models[model_id]
        self.logger.info(f"模型注销成功: {model_id}")
        return True
    
    def initialize_model(self, model_id: str, **kwargs) -> Optional[Any]:
        """
        初始化模型
        
        Args:
            model_id: 模型唯一标识符
            **kwargs: 初始化参数
        
        Returns:
            模型实例
        """
        if model_id not in self.models:
            self.logger.error(f"模型不存在: {model_id}")
            return None
        
        info = self.models[model_id]
        
        # 检查依赖
        for dep_id in info.dependencies:
            if dep_id not in self.models:
                self.logger.error(f"依赖模型不存在: {dep_id}")
                return None
            if self.models[dep_id].status != "initialized":
                if not self.initialize_model(dep_id):
                    self.logger.error(f"依赖模型初始化失败: {dep_id}")
                    return None
        
        try:
            # 合并配置
            config = {**info.config, **kwargs}
            
            # 创建实例
            instance = info.model_class(**config)
            
            # 如果有initialize方法，调用它
            if hasattr(instance, 'initialize'):
                instance.initialize(config)
            
            info.instance = instance
            info.status = "initialized"
            self.logger.info(f"模型初始化成功: {model_id}")
            return instance
        except Exception as e:
            self.logger.error(f"模型初始化失败 {model_id}: {e}")
            return None
    
    def get_model(self, model_id: str) -> Optional[Any]:
        """
        获取模型实例
        
        Args:
            model_id: 模型唯一标识符
        
        Returns:
            模型实例
        """
        if model_id not in self.models:
            self.logger.warning(f"模型不存在: {model_id}")
            return None
        
        info = self.models[model_id]
        if info.instance is None:
            return self.initialize_model(model_id)
        
        return info.instance
    
    def list_models(self, status: Optional[str] = None) -> List[str]:
        """
        列出模型
        
        Args:
            status: 筛选状态（可选）
        
        Returns:
            模型ID列表
        """
        if status is None:
            return list(self.models.keys())
        
        return [mid for mid, info in self.models.items() if info.status == status]
    
    def get_model_info(self, model_id: str) -> Optional[ModelInfo]:
        """
        获取模型信息
        
        Args:
            model_id: 模型唯一标识符
        
        Returns:
            模型信息
        """
        return self.models.get(model_id)
    
    def load_model_from_config(self, config: Dict[str, Any]) -> bool:
        """
        从配置加载模型
        
        Args:
            config: 模型配置
        
        Returns:
            是否加载成功
        """
        try:
            model_id = config.get('id')
            module_path = config.get('module_path')
            class_name = config.get('class_name')
            
            if not model_id or not module_path or not class_name:
                self.logger.error("配置缺少必填字段")
                return False
            
            # 动态导入类
            module = importlib.import_module(module_path)
            model_class = getattr(module, class_name)
            
            # 注册模型
            return self.register_model(
                model_id=model_id,
                model_class=model_class,
                config=config.get('config', {}),
                dependencies=config.get('dependencies', [])
            )
        except Exception as e:
            self.logger.error(f"从配置加载模型失败: {e}")
            return False


__all__ = [
    "ModelInfo",
    "ModelManagementSystem"
]

# -*- coding: utf-8 -*-
"""
模型工厂和注册机制(优化版)
"""

import logging
from typing import Dict, Any, Type, Optional, List

from common.L3_0_base import BaseModule
from .model_interface import (
    IModel, IWorldModel, ICognitiveModel, INeuralModel,
    ISpikingNeuralNetwork, ITransformerModel, IVisionModel,
    IAudioModel, IMemoryModel, IKnowledgeGraph
)

from common.L3_0_base.base.registry.central_registry import central_registry


class L3BaseModelRegistry:
    """模型注册表(优化版 - L3基础模型库)"""

    _models = {}
    _model_metadata = {}

    @classmethod
    def register_model(cls, model_class: Type[IModel], model_type: str,
                       metadata: Dict[str, Any] = None):
        """注册模型类"""
        cls._models[model_type] = model_class

        # 存储模型元数据
        cls._model_metadata[model_type] = {
            'class_name': model_class.__name__,
            'module': model_class.__module__,
            'interfaces': cls._get_model_interfaces(model_class),
            'metadata': metadata or {}
        }

        logging.info(
            f"Model registered: {model_type} -> {model_class.__name__}")

        central_registry.register_model(model_class, model_type, metadata)

    @classmethod
    def get_model_class(cls, model_type: str) -> Optional[Type[IModel]]:
        """获取模型类"""
        return cls._models.get(model_type)

    @classmethod
    def get_registered_models(cls) -> Dict[str, Type[IModel]]:
        """获取所有注册的模型"""
        return cls._models.copy()

    @classmethod
    def has_model(cls, model_type: str) -> bool:
        """检查模型是否已注册"""
        return model_type in cls._models

    @classmethod
    def get_model_metadata(cls, model_type: str) -> Optional[Dict[str, Any]]:
        """获取模型元数据"""
        return cls._model_metadata.get(model_type)

    @classmethod
    def get_all_metadata(cls) -> Dict[str, Dict[str, Any]]:
        """获取所有模型元数据"""
        return cls._model_metadata.copy()

    @classmethod
    def unregister_model(cls, model_type: str) -> bool:
        """注销模型"""
        if model_type in cls._models:
            del cls._models[model_type]
            del cls._model_metadata[model_type]
            logging.info(f"Model unregistered: {model_type}")
            return True
        return False

    @classmethod
    def get_models_by_interface(cls, interface_type: Type) -> List[str]:
        """根据接口类型获取模型类型列表"""
        model_types = []
        for model_type, metadata in cls._model_metadata.items():
            if interface_type.__name__ in metadata['interfaces']:
                model_types.append(model_type)
        return model_types

    @classmethod
    def _get_model_interfaces(cls, model_class: Type) -> List[str]:
        """获取模型实现的接口"""
        interfaces = []
        for interface in [IModel, IWorldModel, ICognitiveModel, INeuralModel,
                          ISpikingNeuralNetwork, ITransformerModel, IVisionModel,
                          IAudioModel, IMemoryModel, IKnowledgeGraph]:
            if issubclass(model_class, interface):
                interfaces.append(interface.__name__)
        return interfaces


class ModelFactoryL3100:
    """模型工厂(优化版)"""

    @staticmethod
    def create_model(model_type: str, config: Dict[str, Any] = None) -> Optional[IModel]:
        """创建模型实例"""
        model_class = ModelRegistry.get_model_class(model_type)
        if not model_class:
            logging.error(f"Model type not registered: {model_type}")
            return None

        try:
            model = model_class()

            # 检查模型是否有set_config方法
            if hasattr(model, 'set_config') and config:
                model.set_config(config)

            # 初始化模型
            initialize_success = model.initialize(config)

            if initialize_success:
                logging.info(f"Model created: {model_type}")
                return model
            else:
                logging.error(f"Failed to initialize model {model_type}")
                return None

        except Exception as e:
            logging.error(f"Failed to create model {model_type}: {e}")
            return None

    @staticmethod
    def create_model_with_validation(model_type: str, config: Dict[str, Any] = None) -> Dict[str, Any]:
        """创建模型并进行验证"""
        result = {
            'success': False,
            'model': None,
            'error': None,
            'metadata': None
        }

        try:
            # 获取模型元数据
            metadata = ModelRegistry.get_model_metadata(model_type)
            if metadata:
                result['metadata'] = metadata

            # 创建模型
            model = ModelFactoryL3100.create_model(model_type, config)
            if model:
                result['success'] = True
                result['model'] = model
            else:
                result['error'] = f"Failed to create model: {model_type}"

        except Exception as e:
            result['error'] = str(e)

        return result

    @staticmethod
    def create_world_model(model_type: str, config: Dict[str, Any] = None) -> Optional[IWorldModel]:
        """创建世界模型实例"""
        model = ModelFactoryL3100.create_model(model_type, config)
        if isinstance(model, IWorldModel):
            return model
        logging.error(f"Model {model_type} is not a world model")
        return None

    @staticmethod
    def create_cognitive_model(model_type: str, config: Dict[str, Any] = None) -> Optional[ICognitiveModel]:
        """创建认知模型实例"""
        model = ModelFactoryL3100.create_model(model_type, config)
        if isinstance(model, ICognitiveModel):
            return model
        logging.error(f"Model {model_type} is not a cognitive model")
        return None

    @staticmethod
    def create_neural_model(model_type: str, config: Dict[str, Any] = None) -> Optional[INeuralModel]:
        """创建神经网络模型实例"""
        model = ModelFactoryL3100.create_model(model_type, config)
        if isinstance(model, INeuralModel):
            return model
        logging.error(f"Model {model_type} is not a neural model")
        return None

    @staticmethod
    def create_spiking_nn(model_type: str, config: Dict[str, Any] = None) -> Optional[ISpikingNeuralNetwork]:
        """创建脉冲神经网络实例"""
        model = ModelFactoryL3100.create_model(model_type, config)
        if isinstance(model, ISpikingNeuralNetwork):
            return model
        logging.error(f"Model {model_type} is not a spiking neural network")
        return None

    @staticmethod
    def create_transformer(model_type: str, config: Dict[str, Any] = None) -> Optional[ITransformerModel]:
        """创建Transformer模型实例"""
        model = ModelFactoryL3100.create_model(model_type, config)
        if isinstance(model, ITransformerModel):
            return model
        logging.error(f"Model {model_type} is not a transformer model")
        return None

    @staticmethod
    def create_vision_model(model_type: str, config: Dict[str, Any] = None) -> Optional[IVisionModel]:
        """创建视觉模型实例"""
        model = ModelFactoryL3100.create_model(model_type, config)
        if isinstance(model, IVisionModel):
            return model
        logging.error(f"Model {model_type} is not a vision model")
        return None

    @staticmethod
    def create_audio_model(model_type: str, config: Dict[str, Any] = None) -> Optional[IAudioModel]:
        """创建音频模型实例"""
        model = ModelFactoryL3100.create_model(model_type, config)
        if isinstance(model, IAudioModel):
            return model
        logging.error(f"Model {model_type} is not an audio model")
        return None

    @staticmethod
    def create_memory_model(model_type: str, config: Dict[str, Any] = None) -> Optional[IMemoryModel]:
        """创建记忆模型实例"""
        model = ModelFactoryL3100.create_model(model_type, config)
        if isinstance(model, IMemoryModel):
            return model
        logging.error(f"Model {model_type} is not a memory model")
        return None

    @staticmethod
    def create_knowledge_graph(model_type: str, config: Dict[str, Any] = None) -> Optional[IKnowledgeGraph]:
        """创建知识图谱实例"""
        model = ModelFactoryL3100.create_model(model_type, config)
        if isinstance(model, IKnowledgeGraph):
            return model
        logging.error(f"Model {model_type} is not a knowledge graph")
        return None


class ModelManager(BaseModule):
    """模型管理器(优化版)"""

    def __init__(self):
        super().__init__(name='ModelManager')
        self._models = {}
        self._model_configs = {}

    def create_model(self, model_type: str, config: Dict[str, Any] = None) -> Optional[IModel]:
        """创建并管理模型"""
        # 如果模型已存在,先关闭旧模型
        if model_type in self._models:
            self.remove_model(model_type)

        # 创建新模型
        model = ModelFactoryL3100.create_model(model_type, config)
        if model:
            self._models[model_type] = model
            self._model_configs[model_type] = config or {}
            self.log.info("Model managed: %s", model_type)
        return model

    def create_model_with_validation(self, model_type: str, config: Dict[str, Any] = None) -> Dict[str, Any]:
        """创建模型并进行验证"""
        result = ModelFactoryL3100.create_model_with_validation(model_type, config)

        if result['success'] and result['model']:
            # 管理创建的模型
            self._models[model_type] = result['model']
            self._model_configs[model_type] = config or {}
            self.log.info("Model managed with validation: %s", model_type)

        return result

    def get_model(self, model_type: str) -> Optional[IModel]:
        """获取模型实例"""
        return self._models.get(model_type)

    def get_model_config(self, model_type: str) -> Optional[Dict[str, Any]]:
        """获取模型配置"""
        return self._model_configs.get(model_type)

    def remove_model(self, model_type: str) -> bool:
        """移除模型"""
        if model_type in self._models:
            model = self._models.pop(model_type)
            if model_type in self._model_configs:
                del self._model_configs[model_type]

            try:
                model.shutdown()
                self.logger.info("Model removed: %s", model_type)
                return True
            except Exception as e:
                self.logger.error("Failed to shutdown model %s: %s", model_type, e)
                return False
        return False

    def update_model_config(self, model_type: str, config: Dict[str, Any]) -> bool:
        """更新模型配置"""
        model = self.get_model(model_type)
        if model and hasattr(model, 'set_config'):
            model.set_config(config)
            self._model_configs[model_type] = config
            self.log.info("Model config updated: %s", model_type)
            return True
        return False

    def restart_model(self, model_type: str) -> bool:
        """重启模型"""
        config = self.get_model_config(model_type)
        if config is not None:
            self.remove_model(model_type)
            new_model = self.create_model(model_type, config)
            return new_model is not None
        return False

    def get_all_models(self) -> Dict[str, IModel]:
        """获取所有管理的模型"""
        return self._models.copy()

    def get_models_by_interface(self, interface_type: Type) -> Dict[str, IModel]:
        """根据接口类型获取模型"""
        filtered_models = {}
        model_types = ModelRegistry.get_models_by_interface(interface_type)

        for model_type in model_types:
            if model_type in self._models:
                filtered_models[model_type] = self._models[model_type]

        return filtered_models

    def shutdown_all(self) -> bool:
        """关闭所有模型"""
        success = True
        model_types = list(self._models.keys())

        for model_type in model_types:
            if not self.remove_model(model_type):
                success = False

        return success

    def get_model_status(self, model_type: str) -> Dict[str, Any]:
        """获取模型状态"""
        model = self.get_model(model_type)
        if model:
            status = model.get_status()
            status['config'] = self.get_model_config(model_type)
            return status
        return {"status": "not_found"}

    def get_all_model_statuses(self) -> Dict[str, Dict[str, Any]]:
        """获取所有模型状态"""
        statuses = {}
        for model_type, model in self._models.items():
            statuses[model_type] = self.get_model_status(model_type)
        return statuses

    def get_model_statistics(self) -> Dict[str, Any]:
        """获取模型统计信息"""
        stats = {
            'total_models': len(self._models),
            'model_types': list(self._models.keys()),
            'models_by_interface': {}
        }

        # 按接口统计模型
        interfaces = [IModel, IWorldModel, ICognitiveModel, INeuralModel,
                      ISpikingNeuralNetwork, ITransformerModel, IVisionModel,
                      IAudioModel, IMemoryModel, IKnowledgeGraph]

        for interface in interfaces:
            interface_models = self.get_models_by_interface(interface)
            if interface_models:
                stats['models_by_interface'][interface.__name__] = list(
                    interface_models.keys())

        return stats


# 全局模型管理器实例
model_manager = ModelManager()

# [2026-07-31 P0-fix] ModelRegistry 别名
# 历史代码中存在 from ..models_base.model_factory import ModelRegistry 的引用,
# 但本文件实际类名是 L3BaseModelRegistry, 添加别名保持向后兼容
ModelRegistry = L3BaseModelRegistry


def get_model_manager() -> ModelManager:
    """获取全局模型管理器"""
    return model_manager


def register_model(model_class: Type[IModel], model_type: str,
                   metadata: Dict[str, Any] = None):
    """注册模型类（ModelRegistry.register_model 的别名）"""
    return ModelRegistry.register_model(model_class, model_type, metadata)


def create_model(model_type: str, config: Dict[str, Any] = None) -> Optional[IModel]:
    """创建模型的便捷函数"""
    return model_manager.create_model(model_type, config)


def get_model(model_type: str) -> Optional[IModel]:
    """获取模型的便捷函数"""
    return model_manager.get_model(model_type)

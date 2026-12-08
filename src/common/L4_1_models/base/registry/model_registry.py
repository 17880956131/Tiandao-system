# -*- coding: utf-8 -*-
"""
模型注册文件 - 基于配置文件的动态模型注册系统

实现模型动态分工架构，从配置文件读取模型定义并自动注册。
"""

import logging
import importlib
from typing import Dict, Any, List, Optional, Type
from common.L1_0_definitions.strict_init import handle_init_error

from ..model_factory import ModelRegistry
from ..config.model_config import (
    MODEL_REGISTRY_CONFIG_PATH,
    load_model_config
)

logger = logging.getLogger(__name__)


def import_class(module_path: str, class_name: str) -> Optional[Type]:
    """
    动态导入类
    
    Args:
        module_path: 模块路径
        class_name: 类名
        
    Returns:
        类对象，失败返回None
    """
    try:
        module = importlib.import_module(module_path)
        cls = getattr(module, class_name)
        logger.debug(f"成功导入类: {module_path}.{class_name}")
        return cls
    except ImportError as e:
        logger.error(f"导入模块失败: {module_path}, 错误: {e}")
        return None
    except AttributeError as e:
        logger.error(f"类不存在: {class_name} in {module_path}, 错误: {e}")
        return None


def register_model_from_config(model_config: Dict[str, Any]) -> bool:
    """
    根据配置注册单个模型
    
    Args:
        model_config: 模型配置字典
        
    Returns:
        注册是否成功
    """
    try:
        model_id = model_config.get('id')
        module_path = model_config.get('module_path')
        class_name = model_config.get('class_name')
        enabled = model_config.get('enabled', True)
        config = model_config.get('config', {})
        
        # 检查必填字段
        if not model_id or not module_path or not class_name:
            logger.error(f"模型配置缺少必填字段: {model_config}")
            return False
        
        # 如果未启用，跳过注册
        if not enabled:
            logger.info(f"模型未启用，跳过注册: {model_id}")
            return True
        
        # 动态导入类
        model_class = import_class(module_path, class_name)
        if model_class is None:
            return False
        
        # 准备注册元数据
        metadata = {
            'name': model_config.get('name', model_id),
            'description': model_config.get('description', ''),
            'version': model_config.get('version', '1.0.0'),
            'type': model_config.get('type', 'unknown'),
            'priority': model_config.get('priority', 0),
            'capabilities': model_config.get('capabilities', []),
            'dependencies': model_config.get('dependencies', []),
            'config': config
        }
        
        # 注册模型
        ModelRegistry.register_model(model_class, model_id, metadata)
        logger.info(f"模型注册成功: {model_id} ({class_name})")
        return True
        
    except Exception as e:  # noqa: BLE001
        handle_init_error("model_registry", e, logger=logger)
        model_id = model_config.get('id', 'unknown')
        logger.error(f"注册模型失败: {model_id}, 错误: {e}")
        return False


def get_dependency_order(model_configs: Dict[str, Dict[str, Any]]) -> List[str]:
    """
    根据依赖关系计算模型注册顺序
    
    Args:
        model_configs: 模型配置字典
        
    Returns:
        排序后的模型ID列表
    """
    # 使用拓扑排序
    in_degree = {model_id: 0 for model_id in model_configs}
    graph = {model_id: [] for model_id in model_configs}
    
    for model_id, config in model_configs.items():
        dependencies = config.get('dependencies', [])
        for dep_id in dependencies:
            if dep_id in model_configs:
                graph[dep_id].append(model_id)
                in_degree[model_id] += 1
    
    # BFS拓扑排序
    from collections import deque
    
    queue = deque([
        model_id for model_id, degree in in_degree.items()
        if degree == 0
    ])
    order = []
    
    while queue:
        model_id = queue.popleft()
        order.append(model_id)
        
        for neighbor in graph[model_id]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)
    
    # 检查是否有循环依赖
    if len(order) != len(model_configs):
        remaining = [mid for mid in model_configs if mid not in order]
        logger.warning(f"检测到循环依赖，剩余模型: {remaining}")
        # 添加剩余模型，可能会有问题
        order.extend(remaining)
    
    return order


def register_models_from_config(
    config_path: str = MODEL_REGISTRY_CONFIG_PATH
) -> bool:
    """
    从配置文件注册所有模型
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        是否成功注册至少一个模型
    """
    logger.info("开始从配置文件注册模型...")
    
    # 加载配置
    config = load_model_config(config_path)
    if not config:
        logger.error("无法加载模型注册配置")
        return False
    
    model_configs = config.get('models', {})
    if not model_configs:
        logger.warning("配置文件中没有定义任何模型")
        return False
    
    # 根据依赖关系排序
    model_order = get_dependency_order(model_configs)
    logger.info(f"模型注册顺序: {model_order}")
    
    # 按顺序注册模型
    success_count = 0
    for model_id in model_order:
        model_config = model_configs[model_id]
        if 'type' in model_config and 'path' in model_config and 'module_path' not in model_config:
            continue
        if register_model_from_config(model_config):
            success_count += 1
    
    # 打印注册结果
    enabled_models = [
        m for m in model_configs.values()
        if m.get('enabled', True)
    ]
    total_models = len(enabled_models)
    logger.info(f"模型注册完成: 成功 {success_count}/{total_models}")
    
    return success_count > 0


def register_models():
    """注册所有模型组件（兼容旧接口）"""
    # 尝试从配置文件注册
    if register_models_from_config():
        return True
    
    # 如果配置文件注册失败，使用硬编码作为降级方案
    logger.info("配置文件为权重注册表（无模型类条目），使用降级注册方案")
    return _register_models_fallback()


def _register_models_fallback():
    try:
        # [P494 修复] 原 ..cognitive/..neural/..snn 相对导入在 base.registry 下解析为
        # base.cognitive/base.neural/base.snn（base/ 下无这些子目录）→ ImportError
        # → 每次启动完整降级失败只走最小注册。改为各模型类真实绝对路径。
        from common.L3_0_base.models_cognitive.world_model.simplified import SimplifiedWorldModel
        from common.L4_1_models.world_model.models.unified import UnifiedWorldModel
        from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
        from common.L3_0_base.models_neural.mlp import MLP
        from common.L4_1_models.neural.architectures.cnn import CNN
        from common.L4_1_models.neural.architectures.rnn import RNN
        from common.L3_0_base.models_neural.universal.subspace.adapter import UniversalSubspaceAdapter
        from common.L4_1_models.snn.spiking.neural.network import SpikingNeuralNetwork

        logger.info("使用降级方案注册模型...")

        ModelRegistry.register_model(SimplifiedWorldModel, "world_model")
        ModelRegistry.register_model(UnifiedWorldModel, "unified_world_model")
        ModelRegistry.register_model(KnowledgeGraph, "knowledge_graph")
        ModelRegistry.register_model(MLP, "mlp")
        ModelRegistry.register_model(CNN, "cnn")
        ModelRegistry.register_model(RNN, "rnn")
        ModelRegistry.register_model(
            SpikingNeuralNetwork,
            "spiking_neural_network"
        )
        ModelRegistry.register_model(
            UniversalSubspaceAdapter,
            "universal_subspace",
            {
                'description': '通用子空间统一表征系统',
                'capabilities': [
                    '多模态融合', '跨模型知识迁移',
                    '特征对齐', '知识共享'
                ]
            }
        )
        try:
            from common.L4_1_models.transformer.four.head.localized.transformer import (
                FourHeadLocalizedTransformer
            )
            ModelRegistry.register_model(
                FourHeadLocalizedTransformer,
                "four_head_localized_transformer"
            )
        except ImportError as e:
            logger.debug("_register_models_fallback 执行失败: %s", e)
            logger.warning("四头本地化Transformer导入失败，跳过注册")

        registered_count = len(ModelRegistry.get_registered_models())
        logger.info(f"降级注册完成，共注册 {registered_count} 个模型")
        return registered_count > 0

    except ImportError as e:
        logger.warning("完整降级注册失败(%s)，使用最小注册", e)
    except Exception as e:  # noqa: BLE001
        handle_init_error("model_registry", e, logger=logger)
        logger.warning("降级注册异常(%s)，使用最小注册", e)

    try:
        # [P494] 最小注册同样用绝对路径（原 ..cognitive 层级错误）
        from common.L3_0_base.models_cognitive.world_model.simplified import SimplifiedWorldModel
        from common.L4_1_models.world_model.models.unified import UnifiedWorldModel
        from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
        ModelRegistry.register_model(SimplifiedWorldModel, "world_model")
        ModelRegistry.register_model(UnifiedWorldModel, "unified_world_model")
        ModelRegistry.register_model(KnowledgeGraph, "knowledge_graph")
        count = len(ModelRegistry.get_registered_models())
        logger.info("最小注册完成，共 %d 个模型", count)
        return count > 0
    except ImportError as e:
        logger.debug("_register_models_fallback 执行失败: %s", e)
    except Exception as e:  # noqa: BLE001
        handle_init_error("model_registry", e, logger=logger)
        logger.error("最小注册失败: %s", e)

    try:
        logger.info("使用空模型占位注册")
        from common.L4_1_models.base.model_interface import IWorldModel, IKnowledgeGraph

        class StubWorldModelModelRegistry(IWorldModel):
            def initialize(self, config=None): return True
            def predict(self, state, action): return state
            def simulate(self, initial, actions): return [initial]
            def get_prediction_horizon(self): return 1
            def process(self, data): return {"status": "stub", "data": data}
            def get_status(self): return {"initialized": True, "stub": True}
            def shutdown(self): return True

        class StubKnowledgeGraph(IKnowledgeGraph):
            """KG 注册回退 stub。优先委托权威 KnowledgeGraph，不可用时降级空实现。"""
            def __init__(self):
                self._real = None
                try:
                    from common.L3_0_base.models_cognitive.kg.graph import KnowledgeGraph
                    self._real = KnowledgeGraph()
                    self._real.initialize()
                except Exception as e:  # noqa: BLE001
                    handle_init_error("model_registry", e, logger=logger)
                    logger.warning("__init__ 执行失败: %s", e)
            def initialize(self, config=None): return True
            def add_entity(self, entity, attrs=None):
                if self._real: return self._real.add_entity(entity, attrs or {})
                return True
            def add_relation(self, src, rel, tgt, attrs=None):
                if self._real: return self._real.add_relation(src, rel, tgt, attrs or {})
                return True
            def query(self, q):
                if self._real: return self._real.query(q)
                return {"status": "stub", "results": [], "count": 0}
            def get_entity_count(self):
                if self._real and hasattr(self._real, "get_entity_count"): return self._real.get_entity_count()
                return 0
            def get_edge_count(self):
                if self._real and hasattr(self._real, "get_edge_count"): return self._real.get_edge_count()
                return 0
            def process(self, data): return {"status": "stub", "data": data}
            def get_status(self): return {"initialized": True, "stub": True, "delegated": self._real is not None}
            def shutdown(self): return True

        ModelRegistry.register_model(StubWorldModelModelRegistry, "world_model")
        ModelRegistry.register_model(StubKnowledgeGraph, "knowledge_graph")
        return True
    except Exception as e:  # noqa: BLE001
        handle_init_error("model_registry", e, logger=logger)
        logger.debug("_register_models_fallback 执行失败: %s", e)

    return False


def get_registered_model_types() -> List[str]:
    """获取所有注册的模型类型"""
    return list(ModelRegistry.get_registered_models().keys())


def is_model_registered(model_type: str) -> bool:
    """检查模型是否已注册"""
    return ModelRegistry.has_model(model_type)


def get_model_info(model_type: str) -> Optional[Dict[str, Any]]:
    """获取模型信息"""
    model_class = ModelRegistry.get_model_class(model_type)
    if model_class:
        return {
            "model_type": model_type,
            "class_name": model_class.__name__,
            "module": model_class.__module__
        }
    return None


def get_all_model_info() -> List[Dict[str, Any]]:
    """获取所有模型信息"""
    models = ModelRegistry.get_registered_models()
    info_list = []
    for model_type, model_class in models.items():
        info_list.append({
            "model_type": model_type,
            "class_name": model_class.__name__,
            "module": model_class.__module__
        })
    return info_list


__all__ = [
    'register_models',
    'register_models_from_config',
    'get_registered_model_types',
    'is_model_registered',
    'get_model_info',
    'get_all_model_info'
]

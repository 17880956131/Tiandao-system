# -*- coding: utf-8 -*-
"""模型分工路由器 — A类接线型（保留：路由调度）

接线模式: 管道路由
保留原因: 基于配置的动态任务路由系统，需运行时模型注册表和策略匹配

A类降解记录：
  - 2026-07-15: 标记为接线型保留
"""

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.routing.task_types import ModelRouterTaskType
import logging
from typing import Dict, Any, Optional, List, Tuple

from ..config.model_config import get_routing_config, get_integration_config
from ..model_factory import ModelFactory, ModelRegistry


logger = logging.getLogger(__name__)


class ModelRouter(BaseModule):
    """
    模型分工路由器

    根据任务类型和配置的分工策略，动态选择合适的模型处理任务。
    """

    def __init__(self):
        super().__init__(name="model_router", config=None)
        self.routing_config = {}
        self.integration_config = {}
        self.model_factory = ModelFactory()
        self.load_config()
        if not self.routing_config:
            self._build_routing_from_registry()

    def load_config(self):
        """加载路由配置"""
        try:
            self.routing_config = get_routing_config()
            self.integration_config = get_integration_config()
            logger.info("模型路由配置加载成功")
        except Exception as e:
            logger.error(f"加载路由配置失败: {e}")
            self.routing_config = {}
            self.integration_config = {}

    def _build_routing_from_registry(self):
        """Build routing config dynamically from registered models."""
        if not self.model_factory:
            return

        registered = ModelRegistry.get_registered_models()

        if len(registered) <= 1:
            try:
                from common.L4_1_models.base.registry.model_registry import _register_models_fallback
                _register_models_fallback()
                registered = ModelRegistry.get_registered_models()
                logger.info("Triggered fallback registration, now %d models", len(registered))
            except Exception as e:
                logger.warning("_build_routing_from_registry 执行失败: %s", e)

        task_model_map = {
            ModelRouterTaskType.REASONING: ['cognitive_model', 'knowledge_graph', 'mlp'],
            ModelRouterTaskType.KNOWLEDGE: ['knowledge_graph', 'cognitive_model', 'world_model'],
            ModelRouterTaskType.VISION: ['vision_model', 'world_model'],
            ModelRouterTaskType.LANGUAGE: ['transformer', 'gpt', 'rnn', 'knowledge_graph', 'multimodal_integration', 'unified_model'],
            ModelRouterTaskType.MULTIMODAL: ['multimodal_integration', 'cognitive_model', 'unified_model'],
            ModelRouterTaskType.PREDICTION: ['world_model', 'unified_world_model'],
            ModelRouterTaskType.MEMORY: ['memory_model', 'knowledge_graph'],
            ModelRouterTaskType.LEARNING: ['mlp', 'cnn', 'rnn', 'world_model', 'knowledge_graph', 'four_head_localized_transformer'],
            ModelRouterTaskType.OTHER: ['cognitive_model', 'unified_model', 'mlp', 'knowledge_graph', 'world_model', 'multimodal_integration'],
        }

        strategy_name_map = {
            ModelRouterTaskType.REASONING: "reasoning_routing",
            ModelRouterTaskType.KNOWLEDGE: "knowledge_routing",
            ModelRouterTaskType.VISION: "vision_routing",
            ModelRouterTaskType.LANGUAGE: "language_routing",
            ModelRouterTaskType.MULTIMODAL: "multimodal_routing",
            ModelRouterTaskType.PREDICTION: "prediction_routing",
            ModelRouterTaskType.MEMORY: "memory_routing",
            ModelRouterTaskType.LEARNING: "learning_routing",
            ModelRouterTaskType.OTHER: "other_routing",
        }

        routing = {}
        for task_type, candidates in task_model_map.items():
            for c in candidates:
                if c in registered:
                    strategy_name = strategy_name_map.get(task_type, "other_routing")
                    fallback = None
                    if 'unified_model' in registered:
                        fallback = 'unified_model'
                    elif len(candidates) > 1 and candidates[1] in registered:
                        fallback = candidates[1]

                    routing[strategy_name] = {
                        'default': c,
                        'fallback': fallback,
                        'enabled': True
                    }
                    break

        self.routing_config = routing
        logger.info("Built routing from %d registered models: %d routes",
                    len(registered), len(routing))

    def get_routing_strategy(self, task_type: ModelRouterTaskType) -> Optional[Dict[str, Any]]:
        """
        获取指定任务类型的路由策略

        Args:
            task_type: 任务类型

        Returns:
            路由策略配置
        """
        strategy_map = {
            ModelRouterTaskType.REASONING: "reasoning_routing",
            ModelRouterTaskType.KNOWLEDGE: "knowledge_routing",
            ModelRouterTaskType.VISION: "vision_routing",
            ModelRouterTaskType.LANGUAGE: "language_routing",
            ModelRouterTaskType.MULTIMODAL: "multimodal_routing",
            ModelRouterTaskType.PREDICTION: "prediction_routing",
            ModelRouterTaskType.MEMORY: "memory_routing",
            ModelRouterTaskType.LEARNING: "learning_routing",
            ModelRouterTaskType.OTHER: "other_routing",
        }

        strategy_name = strategy_map.get(task_type)
        if strategy_name:
            return self.routing_config.get(strategy_name)
        return None

    def select_model(self, task_type: ModelRouterTaskType,
                    inputs: Optional[Dict[str, Any]] = None) -> Tuple[str, Optional[Any]]:
        """
        根据任务类型选择最合适的模型

        Args:
            task_type: 任务类型
            inputs: 任务输入（用于更精确的模型选择）

        Returns:
            (模型ID, 模型实例)
        """
        strategy = self.get_routing_strategy(task_type)

        if not strategy:
            logger.warning(f"未找到任务类型 {task_type} 的路由策略")
            return ("unknown", None)

        default_model_id = strategy.get('default')

        try:
            model = self.model_factory.create_model(default_model_id)
            if model:
                logger.info(f"为任务 {task_type} 选择模型: {default_model_id}")
                return (default_model_id, model)
        except Exception as e:
            logger.error(f"创建默认模型失败: {default_model_id}, 错误: {e}")

        fallback_model_id = strategy.get('fallback')
        if fallback_model_id:
            try:
                model = self.model_factory.create_model(fallback_model_id)
                if model:
                    logger.warning(f"使用 fallback 模型: {fallback_model_id}")
                    return (fallback_model_id, model)
            except Exception as e:
                logger.error(f"创建 fallback 模型失败: {fallback_model_id}, 错误: {e}")

        return (default_model_id or "unknown", None)

    def route_task(self, task_type: ModelRouterTaskType,
                  inputs: Dict[str, Any],
                  **kwargs) -> Dict[str, Any]:
        """
        路由任务到合适的模型处理

        Args:
            task_type: 任务类型
            inputs: 任务输入
            **kwargs: 额外参数

        Returns:
            处理结果字典
        """
        model_id, model = self.select_model(task_type, inputs)

        if not model:
            return {
                'success': False,
                'error': f"无法找到合适的模型处理任务: {task_type}",
                'model_id': model_id
            }

        try:
            if hasattr(model, 'initialize'):
                model_config = kwargs.get('model_config', {})
                init_ok = model.initialize(model_config)
                if init_ok is False:
                    return {
                        'success': False,
                        'error': f"模型初始化失败: {model_id}",
                        'model_id': model_id
                    }

            if hasattr(model, 'process'):
                result = model.process(inputs)
            else:
                result = model(inputs)

            if self.integration_config.get('enable_universal_subspace', False):
                result = self._enhance_with_subspace(model_id, result)

            return {
                'success': True,
                'model_id': model_id,
                'result': result,
                'task_type': task_type.value
            }

        except Exception as e:
            logger.error(f"模型处理任务失败: {model_id}, 错误: {e}")
            return {
                'success': False,
                'error': str(e),
                'model_id': model_id,
                'task_type': task_type.value
            }

    def _enhance_with_subspace(self, model_id: str, result: Any) -> Any:
        """使用通用子空间增强结果"""
        try:
            from common.L4_1_models.neural.subspace.universal import get_global_subspace

            subspace = get_global_subspace()

            if hasattr(result, 'dim'):
                enhanced = subspace.project_to_subspace(result, 'unified')
                return enhanced

            return result
        except Exception as e:
            logger.warning(f"子空间增强失败: {e}")
            return result

    def get_available_models(self, task_type: ModelRouterTaskType) -> List[str]:
        """获取指定任务类型可用的模型列表"""
        strategy = self.get_routing_strategy(task_type)
        if not strategy:
            return []

        models = []
        if 'default' in strategy:
            models.append(strategy['default'])
        if 'fallback' in strategy:
            models.append(strategy['fallback'])

        return models

    def get_integration_settings(self) -> Dict[str, Any]:
        """获取集成策略设置"""
        return self.integration_config


class TaskDispatcher(BaseModule):
    """任务调度器 - 负责解析任务、选择路由、分配模型执行"""

    def __init__(self):
        self.router = get_model_router()

    def dispatch(self, task_description: str,
                 inputs: Dict[str, Any],
                 **kwargs) -> Dict[str, Any]:
        """调度任务"""
        task_type = self._parse_task_type(task_description)
        logger.info(f"解析任务类型: {task_description} -> {task_type}")
        return self.router.route_task(task_type, inputs, **kwargs)

    def _parse_task_type(self, description: str) -> ModelRouterTaskType:
        """根据任务描述解析任务类型"""
        description = description.lower()

        if any(keyword in description for keyword in ['推理', '思考', '分析', '推断']):
            return ModelRouterTaskType.REASONING
        elif any(keyword in description for keyword in ['知识', '查询', '查找']):
            return ModelRouterTaskType.KNOWLEDGE
        elif any(keyword in description for keyword in ['视觉', '图像', '图片', '看']):
            return ModelRouterTaskType.VISION
        elif any(keyword in description for keyword in ['语言', '文本', '写', '对话']):
            return ModelRouterTaskType.LANGUAGE
        elif any(keyword in description for keyword in ['多模态', '融合', '综合']):
            return ModelRouterTaskType.MULTIMODAL
        elif any(keyword in description for keyword in ['预测', '未来', '趋势']):
            return ModelRouterTaskType.PREDICTION
        elif any(keyword in description for keyword in ['记忆', '回忆', '检索']):
            return ModelRouterTaskType.MEMORY
        elif any(keyword in description for keyword in ['学习', '训练']):
            return ModelRouterTaskType.LEARNING
        else:
            return ModelRouterTaskType.OTHER


def route_task(task_type: ModelRouterTaskType, inputs: Dict[str, Any], **kwargs) -> Dict[str, Any]:
    """便捷函数：路由任务"""
    router = get_model_router()
    return router.route_task(task_type, inputs, **kwargs)


def dispatch_task(task_description: str, inputs: Dict[str, Any], **kwargs) -> Dict[str, Any]:
    """便捷函数：调度任务"""
    dispatcher = TaskDispatcher()
    return dispatcher.dispatch(task_description, inputs, **kwargs)


# 模块级单例工厂
_router_instance = None


def get_model_router() -> ModelRouter:
    """获取模型路由器单例实例"""
    global _router_instance
    if _router_instance is None:
        _router_instance = ModelRouter()
    return _router_instance


__all__ = [
    'ModelRouterTaskType',
    'ModelRouter',
    'TaskDispatcher',
    'route_task',
    'dispatch_task',
    'get_model_router'
]

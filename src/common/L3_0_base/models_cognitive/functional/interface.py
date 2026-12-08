# -*- coding: utf-8 -*-
"""核心功能模块标准化接口定义 - 感知层、记忆系统、认知系统等核心功能模块的统一接口"""

from abc import ABC, abstractmethod
from typing import Dict, Any

from common.L3_0_base import BaseModule


class CoreFunctionalModule(ABC):
    """核心功能模块抽象基类"""

    @abstractmethod
    async def initialize(self) -> bool:
        """初始化模块"""

    @abstractmethod
    async def execute(self, task_data: Dict[str, Any]) -> Dict[str, Any]:
        """执行任务"""

    @abstractmethod
    async def get_status(self) -> Dict[str, Any]:
        """获取模块状态"""

    @abstractmethod
    async def shutdown(self) -> bool:
        """关闭模块"""

    def is_initialized(self) -> bool:
        """检查模块是否已初始化"""
        return hasattr(self, '_initialized') and self._initialized


class PerceptionLayer(CoreFunctionalModule):
    """感知层接口"""

    def __init__(self):
        self._initialized = False
        self.perception_systems = {}  # 存储不同类型的感知系统

    async def initialize(self) -> bool:
        """初始化感知层"""
        try:
            # 初始化各种感知系统
            from .vision_system import VisionSystem
            from .multimodal_perception_layer import MultimodalPerceptionLayer

            # 初始化视觉系统
            self.perception_systems['vision'] = VisionSystem()
            await self.perception_systems['vision'].initialize()

            # 初始化多模态感知层
            self.perception_systems['multimodal'] = MultimodalPerceptionLayer()
            await self.perception_systems['multimodal'].initialize()

            self._initialized = True
            return True
        except Exception as e:
            print(f"感知层初始化失败: {e}")
            return False

    async def execute(self, task_data: Dict[str, Any]) -> Dict[str, Any]:
        """执行感知任务"""
        perception_type = task_data.get('perception_type', 'multimodal')

        if perception_type in self.perception_systems:
            return await self.perception_systems[perception_type].process_perception(task_data)
        else:
            return {'success': False, 'error': f"未知的感知类型: {perception_type}"}

    async def get_status(self) -> Dict[str, Any]:
        """获取感知层状态"""
        status = {
            'initialized': self._initialized,
            'perception_systems': {}
        }

        for system_name, system in self.perception_systems.items():
            status['perception_systems'][system_name] = system.get_status()

        return status

    async def shutdown(self) -> bool:
        """关闭感知层"""
        try:
            for system in self.perception_systems.values():
                await system.shutdown()
            self._initialized = False
            return True
        except Exception as e:
            print(f"感知层关闭失败: {e}")
            return False


class MemorySystemInterface(CoreFunctionalModule):
    """记忆系统接口"""

    def __init__(self):
        self._initialized = False
        self.memory_system = None

    async def initialize(self) -> bool:
        """初始化记忆系统"""
        try:
            from ..recursive_cognition.memory import MemorySystem
            self.memory_system = MemorySystem()
            self._initialized = True
            return True
        except Exception as e:
            print(f"记忆系统初始化失败: {e}")
            return False

    async def execute(self, task_data: Dict[str, Any]) -> Dict[str, Any]:
        """执行记忆系统任务"""
        operation = task_data.get('operation')

        if operation == 'add_memory':
            memory_type = task_data.get('memory_type')
            content = task_data.get('content')
            context = task_data.get('context', {})
            memory_id = self.memory_system.add_memory(
                memory_type, content, context)
            return {'success': True, 'memory_id': memory_id}

        elif operation == 'retrieve_memories':
            query = task_data.get('query')
            memory_type = task_data.get('memory_type')
            top_k = task_data.get('top_k', 5)
            memories = self.memory_system.retrieve_memories(
                query, memory_type, top_k)
            return {'success': True, 'memories': [mem.__dict__ for mem in memories]}

        elif operation == 'update_confidence':
            memory_id = task_data.get('memory_id')
            confidence_delta = task_data.get('confidence_delta')
            self.memory_system.update_memory_confidence(
                memory_id, confidence_delta)
            return {'success': True}

        elif operation == 'forget_memory':
            memory_id = task_data.get('memory_id')
            self.memory_system.forget_memory(memory_id)
            return {'success': True}

        else:
            return {'success': False, 'error': f"未知的记忆操作: {operation}"}

    async def get_status(self) -> Dict[str, Any]:
        """获取记忆系统状态"""
        if self.memory_system:
            return {
                'initialized': self._initialized,
                'statistics': self.memory_system.get_memory_statistics()
            }
        return {'initialized': self._initialized}

    async def shutdown(self) -> bool:
        """关闭记忆系统"""
        self._initialized = False
        return True


class CognitiveSystemInterface(CoreFunctionalModule):
    """认知系统接口"""

    def __init__(self):
        self._initialized = False
        self.cognitive_core = None

    async def initialize(self) -> bool:
        """初始化认知系统"""
        try:
            from ..cognitive.core import CognitiveCore
            self.cognitive_core = CognitiveCore()
            await self.cognitive_core.initialize()
            self._initialized = True
            return True
        except Exception as e:
            print(f"认知系统初始化失败: {e}")
            return False

    async def execute(self, task_data: Dict[str, Any]) -> Dict[str, Any]:
        """执行认知任务"""
        cognitive_task = task_data.get('cognitive_task')

        if cognitive_task == 'analyze':
            content = task_data.get('content')
            analysis_result = await self.cognitive_core.analyze_content(content)
            return {'success': True, 'analysis': analysis_result}

        elif cognitive_task == 'reason':
            premises = task_data.get('premises')
            conclusion = await self.cognitive_core.reason(premises)
            return {'success': True, 'conclusion': conclusion}

        elif cognitive_task == 'learn':
            data = task_data.get('data')
            learning_result = await self.cognitive_core.learn(data)
            return {'success': True, 'learning_result': learning_result}

        else:
            return {'success': False, 'error': f"未知的认知任务: {cognitive_task}"}

    async def get_status(self) -> Dict[str, Any]:
        """获取认知系统状态"""
        if self.cognitive_core:
            return {
                'initialized': self._initialized,
                'status': self.cognitive_core.get_status()
            }
        return {'initialized': self._initialized}

    async def shutdown(self) -> bool:
        """关闭认知系统"""
        try:
            if self.cognitive_core:
                await self.cognitive_core.shutdown()
            self._initialized = False
            return True
        except Exception as e:
            print(f"认知系统关闭失败: {e}")
            return False


class ValueSystemInterface(CoreFunctionalModule):
    """价值系统接口"""

    def __init__(self):
        self._initialized = False
        self.value_system = None

    async def initialize(self) -> bool:
        """初始化价值系统"""
        try:
            from .value_system import ValueSystem
            self.value_system = ValueSystem()
            await self.value_system.initialize()
            self._initialized = True
            return True
        except Exception as e:
            print(f"价值系统初始化失败: {e}")
            return False

    async def execute(self, task_data: Dict[str, Any]) -> Dict[str, Any]:
        """执行价值评估任务"""
        value_task = task_data.get('value_task')

        if value_task == 'evaluate':
            action = task_data.get('action')
            context = task_data.get('context', {})
            value_score = self.value_system.evaluate_action(action, context)
            return {'success': True, 'value_score': value_score}

        elif value_task == 'prioritize':
            actions = task_data.get('actions')
            priorities = self.value_system.prioritize_actions(actions)
            return {'success': True, 'priorities': priorities}

        else:
            return {'success': False, 'error': f"未知的价值任务: {value_task}"}

    async def get_status(self) -> Dict[str, Any]:
        """获取价值系统状态"""
        if self.value_system:
            return {
                'initialized': self._initialized,
                'value_criteria': self.value_system.get_value_criteria()
            }
        return {'initialized': self._initialized}

    async def shutdown(self) -> bool:
        """关闭价值系统"""
        self._initialized = False
        return True


class InteractionSystemInterface(CoreFunctionalModule):
    """交互系统接口"""

    def __init__(self):
        self._initialized = False
        self.interaction_system = None

    async def initialize(self) -> bool:
        """初始化交互系统"""
        try:
            from ..embodied_interaction import EmbodiedInteraction
            self.interaction_system = EmbodiedInteraction()
            await self.interaction_system.initialize()
            self._initialized = True
            return True
        except Exception as e:
            print(f"交互系统初始化失败: {e}")
            return False

    async def execute(self, task_data: Dict[str, Any]) -> Dict[str, Any]:
        """执行交互任务"""
        interaction_type = task_data.get('interaction_type')

        if interaction_type == 'process_interaction':
            observation = task_data.get('observation')
            instruction = task_data.get('instruction', '')
            result = self.interaction_system.process_interaction(
                observation, instruction)
            return {'success': True, 'result': result}

        elif interaction_type == 'generate_response':
            user_input = task_data.get('user_input')
            response = self.interaction_system.generate_response(user_input)
            return {'success': True, 'response': response}

        else:
            return {'success': False, 'error': f"未知的交互类型: {interaction_type}"}

    async def get_status(self) -> Dict[str, Any]:
        """获取交互系统状态"""
        if self.interaction_system:
            return {
                'initialized': self._initialized,
                'interaction_history': self.interaction_system.get_interaction_history()
            }
        return {'initialized': self._initialized}

    async def shutdown(self) -> bool:
        """关闭交互系统"""
        self._initialized = False
        return True


class WorldModelInterface(CoreFunctionalModule):
    """世界模型接口"""

    def __init__(self):
        self._initialized = False
        self.world_model = None

    async def initialize(self) -> bool:
        """初始化世界模型"""
        try:
            from common.L3_0_base.base.world.model import BaseWorldModel
            self.world_model = BaseWorldModel()
            self.world_model.initialize()
            self._initialized = True
            return True
        except Exception as e:
            print(f"世界模型初始化失败: {e}")
            return False

    async def execute(self, task_data: Dict[str, Any]) -> Dict[str, Any]:
        """执行世界模型任务"""
        model_task = task_data.get('model_task')

        if model_task == 'simulate':
            scenario = task_data.get('scenario', {})
            simulation_result = self.world_model.simulate_scenario(scenario)
            return {'success': True, 'simulation': simulation_result}

        elif model_task == 'predict':
            state = task_data.get('state')
            prediction = self.world_model.predict(state)
            return {'success': True, 'prediction': prediction}

        elif model_task == 'train':
            training_data = task_data.get('training_data')
            training_result = await self.world_model.train(training_data)
            return {'success': True, 'training_result': training_result}

        else:
            return {'success': False, 'error': f"未知的模型任务: {model_task}"}

    async def get_status(self) -> Dict[str, Any]:
        """获取世界模型状态"""
        if self.world_model:
            return {
                'initialized': self._initialized,
                'model_status': self.world_model.get_status()
            }
        return {'initialized': self._initialized}

    async def shutdown(self) -> bool:
        """关闭世界模型"""
        try:
            if self.world_model:
                await self.world_model.shutdown()
            self._initialized = False
            return True
        except Exception as e:
            print(f"世界模型关闭失败: {e}")
            return False


class ModuleManager(BaseModule):
    """模块管理器 - 管理所有核心功能模块"""

    def __init__(self):
        super().__init__(name='ModuleManager')
        self.modules = {}
        self.module_classes = {
            'perception': PerceptionLayer,
            'memory': MemorySystemInterface,
            'cognitive': CognitiveSystemInterface,
            'value': ValueSystemInterface,
            'interaction': InteractionSystemInterface,
            'world_model': WorldModelInterface
        }

    async def initialize_module(self, module_name: str) -> bool:
        """初始化指定模块"""
        if module_name in self.module_classes:
            module_class = self.module_classes[module_name]
            module = module_class()
            success = await module.initialize()
            if success:
                self.modules[module_name] = module
            return success
        return False

    async def initialize_all_modules(self) -> Dict[str, bool]:
        """初始化所有模块"""
        results = {}
        for module_name in self.module_classes:
            results[module_name] = await self.initialize_module(module_name)
        return results

    async def execute_module(self, module_name: str, task_data: Dict[str, Any]) -> Dict[str, Any]:
        """执行模块任务"""
        if module_name in self.modules:
            return await self.modules[module_name].execute(task_data)
        else:
            return {'success': False, 'error': f"模块未初始化: {module_name}"}

    async def get_module_status(self, module_name: str) -> Dict[str, Any]:
        """获取模块状态"""
        if module_name in self.modules:
            return await self.modules[module_name].get_status()
        else:
            return {'initialized': False}

    async def get_all_modules_status(self) -> Dict[str, Dict[str, Any]]:
        """获取所有模块状态"""
        status = {}
        for module_name, module in self.modules.items():
            status[module_name] = await module.get_status()
        return status

    async def shutdown_module(self, module_name: str) -> bool:
        """关闭指定模块"""
        if module_name in self.modules:
            success = await self.modules[module_name].shutdown()
            if success:
                del self.modules[module_name]
            return success
        return False

    async def shutdown_all_modules(self) -> Dict[str, bool]:
        """关闭所有模块"""
        results = {}
        for module_name in list(self.modules.keys()):
            results[module_name] = await self.shutdown_module(module_name)
        return results


# 全局模块管理器实例
module_manager = ModuleManager()


def get_module_manager() -> ModuleManager:
    """获取模块管理器实例"""
    return module_manager


async def initialize_module_manager() -> Dict[str, bool]:
    """初始化模块管理器"""
    return await module_manager.initialize_all_modules()


async def execute_module_task(module_name: str, task_data: Dict[str, Any]) -> Dict[str, Any]:
    """执行模块任务的便捷函数"""
    return await module_manager.execute_module(module_name, task_data)


async def get_module_manager_status() -> Dict[str, Dict[str, Any]]:
    """获取模块管理器状态的便捷函数"""
    return await module_manager.get_all_modules_status()

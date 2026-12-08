"""
STC框架核心类
Standard Template Construction Framework
"""

import logging
import asyncio
from typing import Dict, Any

from common.L1_0_definitions.types.stc_component import STCComponent
from .component_manager import ComponentManager
from .config_manager import STCConfigManager
from common.L4_0_engines.stc.engine.execution_engine import ExecutionEngine
from common.L4_0_engines.stc.tasks.manager import TaskManager
from common.L4_0_engines.stc.templates.standard_template import StandardTemplate
from common.L4_0_engines.stc.hardware.design.engine import HardwareDesignEngine
from common.L3_0_base import BaseModule


class STCFramework(BaseModule):
    """STC标准化建造模板框架核心类"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self._initialized = False
        
        # 核心组件
        self.config_manager = STCConfigManager()
        self.component_manager = ComponentManager()
        self.execution_engine = ExecutionEngine()
        self.task_manager = TaskManager()
        self.hardware_design_engine = HardwareDesignEngine()
        
        self.logger.info("STC框架初始化")
    
    async def initialize(self) -> bool:
        """初始化STC框架"""
        try:
            self.logger.info("开始初始化STC框架")
            
            # 加载配置
            await self.config_manager.load_config()
            self.logger.info("配置加载完成")
            
            # 初始化组件管理器
            await self.component_manager.initialize()
            self.logger.info("组件管理器初始化完成")
            
            # 初始化执行引擎
            await self.execution_engine.initialize()
            self.logger.info("执行引擎初始化完成")
            
            # 初始化任务管理器
            await self.task_manager.initialize()
            self.logger.info("任务管理器初始化完成")
            
            # 初始化硬件设计引擎
            await self.hardware_design_engine.initialize()
            self.logger.info("硬件设计引擎初始化完成")
            
            # 注册核心组件
            self._register_core_components()
            
            self._initialized = True
            self.logger.info("STC框架初始化完成")
            return True
            
        except Exception as e:
            self.logger.error(f"STC框架初始化失败: {str(e)}")
            return False
    
    def _register_core_components(self):
        """注册核心组件"""
        core_components = [
            STCComponent(
                name='STCFramework',
                type='core',
                status='initialized',
                metadata={'version': '1.0.0'}
            ),
            STCComponent(
                name='ConfigManager',
                type='core',
                status='initialized',
                metadata={'type': 'config'}
            ),
            STCComponent(
                name='ComponentManager',
                type='core',
                status='initialized',
                metadata={'type': 'management'}
            ),
            STCComponent(
                name='ExecutionEngine',
                type='engine',
                status='initialized',
                metadata={'type': 'execution'}
            ),
            STCComponent(
                name='TaskManager',
                type='task',
                status='initialized',
                metadata={'type': 'task_management'}
            ),
            STCComponent(
                name='HardwareDesignEngine',
                type='hardware',
                status='initialized',
                metadata={'type': 'design_engine'}
            )
        ]
        
        for component in core_components:
            self.component_manager.register_component(component)
    
    async def execute_template(self, template_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """执行标准化模板"""
        try:
            # 获取模板
            template = StandardTemplate.load_template(template_name)
            if not template:
                return {
                    'status': 'error',
                    'message': f'模板 {template_name} 不存在'
                }
            
            # 创建任务
            task_id = await self.task_manager.create_task(
                task_type='template_execution',
                data={
                    'template_name': template_name,
                    'parameters': parameters,
                    'template_definition': template.definition
                }
            )
            
            # 执行任务
            result = await self.execution_engine.execute_task(task_id)
            
            return {
                'status': 'success',
                'task_id': task_id,
                'result': result
            }
            
        except Exception as e:
            self.logger.error(f"执行模板失败: {str(e)}")
            return {
                'status': 'error',
                'message': str(e)
            }
    
    async def register_template(self, template_name: str, template_definition: Dict[str, Any]) -> bool:
        """注册新模板"""
        try:
            template = StandardTemplate(
                name=template_name,
                definition=template_definition
            )
            await template.save()
            return True
        except Exception as e:
            self.logger.error(f"注册模板失败: {str(e)}")
            return False
    
    async def design_hardware(self, requirement: str, parameters: Dict[str, Any] = None) -> Dict[str, Any]:
        """设计硬件方案"""
        try:
            if not self._initialized:
                return {'status': 'error', 'message': 'STC框架未初始化'}
                
            design = await self.hardware_design_engine.design_hardware(requirement, parameters)
            return design
            
        except Exception as e:
            self.logger.error(f"硬件设计失败: {str(e)}")
            return {'status': 'error', 'message': str(e)}
    
    async def validate_hardware_design(self, design: Dict[str, Any]) -> Dict[str, Any]:
        """验证硬件设计"""
        try:
            if not self._initialized:
                return {'status': 'error', 'message': 'STC框架未初始化'}
                
            validation = await self.hardware_design_engine.validate_design(design)
            return validation
            
        except Exception as e:
            self.logger.error(f"设计验证失败: {str(e)}")
            return {'status': 'error', 'message': str(e)}
    
    async def export_hardware_design(self, design: Dict[str, Any], format_type: str = "json") -> Any:
        """导出硬件设计"""
        try:
            if not self._initialized:
                return {'status': 'error', 'message': 'STC框架未初始化'}
                
            export = await self.hardware_design_engine.export_design(design, format_type)
            return export
            
        except Exception as e:
            self.logger.error(f"导出设计失败: {str(e)}")
            return {'status': 'error', 'message': str(e)}
    
    async def get_system_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        try:
            component_status = await self.component_manager.get_all_components()
            task_stats = await self.task_manager.get_task_stats()
            engine_status = await self.execution_engine.get_status()
            hardware_engine_status = self.hardware_design_engine.get_status()
            
            return {
                'stc_framework': {
                    'initialized': self._initialized,
                    'version': '1.0.0'
                },
                'components': component_status,
                'tasks': task_stats,
                'execution_engine': engine_status,
                'hardware_design_engine': hardware_engine_status,
                'timestamp': asyncio.get_event_loop().time()
            }
            
        except Exception as e:
            self.logger.error(f"获取系统状态失败: {str(e)}")
            return {'status': 'error', 'message': str(e)}
    
    def is_initialized(self) -> bool:
        """检查框架是否已初始化"""
        return self._initialized
    
    async def shutdown(self):
        """关闭STC框架"""
        try:
            self.logger.info("开始关闭STC框架")
            
            # 停止执行引擎
            await self.execution_engine.shutdown()
            
            # 停止任务管理器
            await self.task_manager.shutdown()
            
            # 停止硬件设计引擎
            await self.hardware_design_engine.shutdown()
            
            self._initialized = False
            self.logger.info("STC框架关闭完成")
            
        except Exception as e:
            self.logger.error(f"关闭STC框架失败: {str(e)}")


# 全局STC框架实例
stc_framework = STCFramework()


def get_stc_framework() -> STCFramework:
    """获取STC框架实例"""
    return stc_framework


async def initialize_stc_framework() -> bool:
    """初始化STC框架"""
    return await stc_framework.initialize()


async def shutdown_stc_framework():
    """关闭STC框架"""
    await stc_framework.shutdown()

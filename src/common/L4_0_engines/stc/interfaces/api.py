"""
API接口
提供编程API接口
"""

from typing import Dict, Any, Optional

from .base import BaseInterface
from common.L4_0_engines.stc.core.stc_framework import get_stc_framework
from common.L4_0_engines.stc.tasks.manager import get_task_manager, TaskStatus
from common.L1_0_definitions.types.task_types import StcTaskType
from common.L4_0_engines.stc.tasks.factory import task_factory
from common.L4_0_engines.stc.templates.template_manager import get_template_manager


class APIInterface(BaseInterface):
    """API接口"""
    
    def __init__(self):
        super().__init__()
        
        # 服务组件
        self.stc_framework = get_stc_framework()
        self.task_manager = get_task_manager()
        self.template_manager = get_template_manager()
    
    async def initialize(self) -> bool:
        """初始化接口"""
        try:
            self.logger.info("初始化API接口")
            return True
        except Exception as e:
            self.logger.error(f"API接口初始化失败: {str(e)}")
            return False
    
    async def shutdown(self):
        """关闭接口"""
        self.logger.info("关闭API接口")
    
    async def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """处理请求"""
        try:
            # 验证请求
            is_valid, message = self.validate_request(request)
            if not is_valid:
                return {'status': 'error', 'message': message}
            
            action = request['action']
            
            # 根据action执行相应操作
            if action == 'system_status':
                return await self.get_system_status()
            elif action == 'system_initialize':
                return await self.initialize_system()
            elif action == 'system_shutdown':
                return await self.shutdown_system()
            
            elif action == 'template_list':
                return await self.get_templates()
            elif action == 'template_get':
                return await self.get_template(request.get('template_name'))
            elif action == 'template_execute':
                return await self.execute_template(
                    request.get('template_name'),
                    request.get('parameters', {})
                )
            
            elif action == 'task_list':
                return await self.get_tasks(request.get('status'), request.get('task_type'))
            elif action == 'task_get':
                return await self.get_task(request.get('task_id'))
            elif action == 'task_create':
                return await self.create_task(
                    request.get('task_type'),
                    request.get('data', {}),
                    request.get('priority')
                )
            elif action == 'task_cancel':
                return await self.cancel_task(request.get('task_id'))
            
            else:
                return {'status': 'error', 'message': f'Unknown action: {action}'}
                
        except Exception as e:
            self.logger.error(f"处理API请求失败: {str(e)}")
            return {'status': 'error', 'message': str(e)}
    
    async def get_system_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        status = await self.stc_framework.get_system_status()
        return {'status': 'success', 'data': status}
    
    async def initialize_system(self) -> Dict[str, Any]:
        """初始化系统"""
        result = await self.stc_framework.initialize()
        return {'status': 'success' if result else 'error'}
    
    async def shutdown_system(self) -> Dict[str, Any]:
        """关闭系统"""
        await self.stc_framework.shutdown()
        return {'status': 'success'}
    
    async def get_templates(self) -> Dict[str, Any]:
        """获取模板列表"""
        templates = await self.template_manager.get_all_templates()
        return {
            'status': 'success',
            'data': [template.to_dict() for template in templates]
        }
    
    async def get_template(self, template_name: str) -> Dict[str, Any]:
        """获取模板"""
        template = await self.template_manager.get_template(template_name)
        if template:
            return {'status': 'success', 'data': template.to_dict()}
        else:
            return {'status': 'error', 'message': f'Template not found: {template_name}'}
    
    async def execute_template(self, template_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """执行模板"""
        result = await self.stc_framework.execute_template(template_name, parameters)
        return result
    
    async def get_tasks(self, status: Optional[str] = None, task_type: Optional[str] = None) -> Dict[str, Any]:
        """获取任务列表"""
        if status:
            tasks = await self.task_manager.get_tasks(status=TaskStatus(status))
        elif task_type:
            tasks = await self.task_manager.get_tasks(task_type=StcTaskType(task_type))
        else:
            tasks = await self.task_manager.get_tasks()
        
        return {
            'status': 'success',
            'data': [task.to_dict() for task in tasks]
        }
    
    async def get_task(self, task_id: str) -> Dict[str, Any]:
        """获取任务"""
        task = await self.task_manager.get_task(task_id)
        if task:
            return {'status': 'success', 'data': task.to_dict()}
        else:
            return {'status': 'error', 'message': f'Task not found: {task_id}'}
    
    async def create_task(self, task_type: str, data: Dict[str, Any], priority: Optional[int] = None) -> Dict[str, Any]:
        """创建任务"""
        task_id = await task_factory.create_task(
            task_type=task_type,
            data=data,
            priority=priority
        )
        return {'status': 'success', 'task_id': task_id}
    
    async def cancel_task(self, task_id: str) -> Dict[str, Any]:
        """取消任务"""
        success = await self.task_manager.cancel_task(task_id)
        return {'status': 'success' if success else 'error'}
    
    async def start(self):
        """启动接口服务"""
        self.logger.info("API接口启动")
    
    async def stop(self):
        """停止接口服务"""
        self.logger.info("API接口停止")

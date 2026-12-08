"""
HTTP接口
提供HTTP REST API接口
"""

from typing import Dict, Any
from aiohttp import web

from .base import BaseInterface
from common.L4_0_engines.stc.core.stc_framework import get_stc_framework
from common.L4_0_engines.stc.tasks.manager import get_task_manager, TaskStatus
from common.L4_0_engines.stc.tasks.factory import task_factory
from common.L1_0_definitions.types.task_types import StcTaskType
from common.L4_0_engines.stc.templates.standard_template import StandardTemplate
from common.L4_0_engines.stc.templates.template_manager import get_template_manager


class HTTPInterface(BaseInterface):
    """HTTP接口"""
    
    def __init__(self, host: str = '127.0.0.1', port: int = 8000):
        super().__init__()
        self.host = host
        self.port = port
        self.app = None
        self.runner = None
        
        # 服务组件
        self.stc_framework = get_stc_framework()
        self.task_manager = get_task_manager()
        self.template_manager = get_template_manager()
    
    async def initialize(self) -> bool:
        """初始化接口"""
        try:
            self.logger.info("初始化HTTP接口")
            
            # 创建aiohttp应用
            self.app = web.Application()
            
            # 设置路由
            self._setup_routes()
            
            return True
            
        except Exception as e:
            self.logger.error(f"HTTP接口初始化失败: {str(e)}")
            return False
    
    def _setup_routes(self):
        """设置路由"""
        # 系统路由
        self.app.add_routes([
            web.get('/api/system/status', self.handle_system_status),
            web.post('/api/system/initialize', self.handle_system_initialize),
            web.post('/api/system/shutdown', self.handle_system_shutdown)
        ])
        
        # 模板路由
        self.app.add_routes([
            web.get('/api/templates', self.handle_template_list),
            web.get('/api/templates/{template_name}', self.handle_template_show),
            web.post('/api/templates/{template_name}/execute', self.handle_template_execute),
            web.post('/api/templates', self.handle_template_create),
            web.put('/api/templates/{template_name}', self.handle_template_update),
            web.delete('/api/templates/{template_name}', self.handle_template_delete)
        ])
        
        # 任务路由
        self.app.add_routes([
            web.get('/api/tasks', self.handle_task_list),
            web.get('/api/tasks/{task_id}', self.handle_task_show),
            web.post('/api/tasks', self.handle_task_create),
            web.post('/api/tasks/{task_id}/cancel', self.handle_task_cancel)
        ])
    
    async def shutdown(self):
        """关闭接口"""
        if self.runner:
            await self.runner.cleanup()
        self.logger.info("HTTP接口关闭")
    
    async def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """处理请求"""
        # HTTP接口通过aiohttp处理,这个方法主要用于兼容
        return {'status': 'success', 'message': 'HTTP interface handled through aiohttp'}
    
    async def start(self):
        """启动接口服务"""
        try:
            self.logger.info(f"启动HTTP接口服务: {self.host}:{self.port}")
            
            # 创建runner
            self.runner = web.AppRunner(self.app)
            await self.runner.setup()
            
            # 创建site
            site = web.TCPSite(self.runner, self.host, self.port)
            await site.start()
            
            self.logger.info(f"HTTP接口服务已启动: http://{self.host}:{self.port}")
            
        except Exception as e:
            self.logger.error(f"启动HTTP接口服务失败: {str(e)}")
            raise
    
    async def stop(self):
        """停止接口服务"""
        if self.runner:
            await self.runner.cleanup()
        self.logger.info("HTTP接口服务已停止")
    
    # 系统处理方法
    async def handle_system_status(self, request):
        status = await self.stc_framework.get_system_status()
        return web.json_response({'status': 'success', 'data': status})
    
    async def handle_system_initialize(self, request):
        result = await self.stc_framework.initialize()
        return web.json_response({'status': 'success' if result else 'error'})
    
    async def handle_system_shutdown(self, request):
        await self.stc_framework.shutdown()
        return web.json_response({'status': 'success'})
    
    # 模板处理方法
    async def handle_template_list(self, request):
        templates = await self.template_manager.get_all_templates()
        return web.json_response({
            'status': 'success',
            'data': [template.to_dict() for template in templates]
        })
    
    async def handle_template_show(self, request):
        template_name = request.match_info['template_name']
        template = await self.template_manager.get_template(template_name)
        
        if template:
            return web.json_response({'status': 'success', 'data': template.to_dict()})
        else:
            return web.json_response({'status': 'error', 'message': 'Template not found'}, status=404)
    
    async def handle_template_execute(self, request):
        template_name = request.match_info['template_name']
        data = await request.json()
        params = data.get('parameters', {})
        
        result = await self.stc_framework.execute_template(template_name, params)
        return web.json_response(result)
    
    async def handle_template_create(self, request):
        data = await request.json()

        template = StandardTemplate(
            name=data.get('name'),
            definition=data.get('definition'),
            description=data.get('description', ''),
            version=data.get('version', '1.0.0'),
            author=data.get('author', 'STC Framework'),
            tags=data.get('tags', [])
        )
        
        success = await self.template_manager.register_template(template)
        return web.json_response({'status': 'success' if success else 'error'})
    
    async def handle_template_update(self, request):
        template_name = request.match_info['template_name']
        data = await request.json()
        
        success = await self.template_manager.update_template(template_name, data)
        if success:
            return web.json_response({'status': 'success'})
        else:
            return web.json_response({'status': 'error', 'message': 'Template not found'}, status=404)
    
    async def handle_template_delete(self, request):
        template_name = request.match_info['template_name']
        
        success = await self.template_manager.unregister_template(template_name)
        if success:
            return web.json_response({'status': 'success'})
        else:
            return web.json_response({'status': 'error', 'message': 'Template not found'}, status=404)
    
    # 任务处理方法
    async def handle_task_list(self, request):
        status = request.query.get('status')
        task_type = request.query.get('type')
        
        if status:
            tasks = await self.task_manager.get_tasks(status=TaskStatus(status))
        elif task_type:
            tasks = await self.task_manager.get_tasks(task_type=StcTaskType(task_type))
        else:
            tasks = await self.task_manager.get_tasks()
        
        return web.json_response({
            'status': 'success',
            'data': [task.to_dict() for task in tasks]
        })
    
    async def handle_task_show(self, request):
        task_id = request.match_info['task_id']
        task = await self.task_manager.get_task(task_id)
        
        if task:
            return web.json_response({'status': 'success', 'data': task.to_dict()})
        else:
            return web.json_response({'status': 'error', 'message': 'Task not found'}, status=404)
    
    async def handle_task_create(self, request):
        data = await request.json()
        
        task_id = await task_factory.create_task(
            task_type=data.get('task_type'),
            data=data.get('data', {}),
            priority=data.get('priority')
        )
        
        return web.json_response({'status': 'success', 'task_id': task_id})
    
    async def handle_task_cancel(self, request):
        task_id = request.match_info['task_id']
        success = await self.task_manager.cancel_task(task_id)
        
        if success:
            return web.json_response({'status': 'success'})
        else:
            return web.json_response({'status': 'error', 'message': 'Task not found'}, status=404)

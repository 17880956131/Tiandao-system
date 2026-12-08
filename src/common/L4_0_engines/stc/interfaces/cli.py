"""
CLI接口
提供命令行交互接口
"""

import argparse
from typing import Dict, Any

from .base import BaseInterface
from common.L4_0_engines.stc.core.stc_framework import get_stc_framework
from common.L4_0_engines.stc.tasks.manager import get_task_manager
from common.L4_0_engines.stc.tasks.factory import task_factory
from common.L4_0_engines.stc.templates.template_manager import get_template_manager
import logging
_logger = logging.getLogger(__name__)


class CLIInterface(BaseInterface):
    """CLI接口"""
    
    def __init__(self):
        super().__init__()
        self.stc_framework = get_stc_framework()
        self.task_manager = get_task_manager()
        self.template_manager = get_template_manager()
        
        # 命令行参数解析器
        self.parser = argparse.ArgumentParser(
            description='STC Standard Template Construction Framework',
            formatter_class=argparse.RawDescriptionHelpFormatter
        )
        
        # 创建子命令解析器
        self.subparsers = self.parser.add_subparsers(
            dest='command',
            help='Available commands'
        )
        
        # 添加命令
        self._setup_commands()
    
    def _setup_commands(self):
        """设置命令"""
        # 系统命令
        system_parser = self.subparsers.add_parser('system', help='System management commands')
        system_subparsers = system_parser.add_subparsers(dest='system_command')
        
        system_subparsers.add_parser('status', help='Show system status')
        system_subparsers.add_parser('initialize', help='Initialize STC framework')
        system_subparsers.add_parser('shutdown', help='Shutdown STC framework')
        
        # 模板命令
        template_parser = self.subparsers.add_parser('template', help='Template management commands')
        template_subparsers = template_parser.add_subparsers(dest='template_command')
        
        template_subparsers.add_parser('list', help='List all templates')
        template_show = template_subparsers.add_parser('show', help='Show template details')
        template_show.add_argument('template_name', help='Template name')
        
        template_execute = template_subparsers.add_parser('execute', help='Execute template')
        template_execute.add_argument('template_name', help='Template name')
        template_execute.add_argument('--params', help='Parameters in JSON format')
        
        # 任务命令
        task_parser = self.subparsers.add_parser('task', help='Task management commands')
        task_subparsers = task_parser.add_subparsers(dest='task_command')
        
        task_subparsers.add_parser('list', help='List all tasks')
        task_show = task_subparsers.add_parser('show', help='Show task details')
        task_show.add_argument('task_id', help='Task ID')
        
        task_cancel = task_subparsers.add_parser('cancel', help='Cancel task')
        task_cancel.add_argument('task_id', help='Task ID')
        
        task_create = task_subparsers.add_parser('create', help='Create task')
        task_create.add_argument('task_type', help='Task type')
        task_create.add_argument('--params', help='Task parameters in JSON format')
        task_create.add_argument('--priority', choices=['low', 'normal', 'high', 'urgent'], default='normal', help='Task priority')
    
    async def initialize(self) -> bool:
        """初始化接口"""
        try:
            self.logger.info("初始化CLI接口")
            return True
        except Exception as e:
            self.logger.error(f"CLI接口初始化失败: {str(e)}")
            return False
    
    async def shutdown(self):
        """关闭接口"""
        self.logger.info("关闭CLI接口")
    
    async def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """处理请求"""
        try:
            # 解析命令行参数
            args = self.parser.parse_args(request.get('args', []))
            
            # 根据命令执行相应操作
            if args.command == 'system':
                return await self._handle_system_command(args)
            elif args.command == 'template':
                return await self._handle_template_command(args)
            elif args.command == 'task':
                return await self._handle_task_command(args)
            else:
                return {
                    'status': 'error',
                    'message': f'Unknown command: {args.command}'
                }
                
        except SystemExit as e:
            _logger.warning("handle_request 执行失败: %s", e)
            return {'status': 'error', 'message': 'Command execution failed'}
        except Exception as e:
            self.logger.error(f"处理CLI请求失败: {str(e)}")
            return {'status': 'error', 'message': str(e)}
    
    async def _handle_system_command(self, args):
        """处理系统命令"""
        if args.system_command == 'status':
            status = await self.stc_framework.get_system_status()
            return {'status': 'success', 'data': status}
        
        elif args.system_command == 'initialize':
            result = await self.stc_framework.initialize()
            return {'status': 'success' if result else 'error'}
        
        elif args.system_command == 'shutdown':
            await self.stc_framework.shutdown()
            return {'status': 'success'}
        
        else:
            return {'status': 'error', 'message': f'Unknown system command: {args.system_command}'}
    
    async def _handle_template_command(self, args):
        """处理模板命令"""
        if args.template_command == 'list':
            templates = await self.template_manager.get_all_templates()
            return {
                'status': 'success',
                'data': [template.to_dict() for template in templates]
            }
        
        elif args.template_command == 'show':
            template = await self.template_manager.get_template(args.template_name)
            if template:
                return {'status': 'success', 'data': template.to_dict()}
            else:
                return {'status': 'error', 'message': f'Template not found: {args.template_name}'}
        
        elif args.template_command == 'execute':
            import json
            params = json.loads(args.params) if args.params else {}
            
            result = await self.stc_framework.execute_template(args.template_name, params)
            return result
        
        else:
            return {'status': 'error', 'message': f'Unknown template command: {args.template_command}'}
    
    async def _handle_task_command(self, args):
        """处理任务命令"""
        if args.task_command == 'list':
            tasks = await self.task_manager.get_tasks()
            return {
                'status': 'success',
                'data': [task.to_dict() for task in tasks]
            }
        
        elif args.task_command == 'show':
            task = await self.task_manager.get_task(args.task_id)
            if task:
                return {'status': 'success', 'data': task.to_dict()}
            else:
                return {'status': 'error', 'message': f'Task not found: {args.task_id}'}
        
        elif args.task_command == 'cancel':
            result = await self.task_manager.cancel_task(args.task_id)
            return {'status': 'success' if result else 'error'}
        
        elif args.task_command == 'create':
            import json
            params = json.loads(args.params) if args.params else {}
            
            priority_map = {
                'low': 0,
                'normal': 1,
                'high': 2,
                'urgent': 3
            }
            
            task_id = await task_factory.create_task(
                task_type=args.task_type,
                data=params,
                priority=priority_map[args.priority]
            )
            
            return {'status': 'success', 'task_id': task_id}
        
        else:
            return {'status': 'error', 'message': f'Unknown task command: {args.task_command}'}
    
    async def start(self):
        """启动接口服务"""
        self.logger.info("CLI接口启动")
    
    async def stop(self):
        """停止接口服务"""
        self.logger.info("CLI接口停止")

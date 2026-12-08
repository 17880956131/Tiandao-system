"""执行层适配器 — A类接线型（保留：适配接线）

接线模式: 适配接线
保留原因: 将外部ExecutionLayer适配到STC框架，适配逻辑需运行时绑定

A类降解记录：
  - 2026-07-15: 标记为接线型保留
"""

from common.L3_0_base import BaseModule
import sys
import os
import logging
from typing import Dict, Any, List

from common.L4_0_engines.stc.core.config_manager import get_config_manager
from common.L4_0_engines.stc.tasks.manager import get_task_manager


class ExecutionAdapter(BaseModule):
    """执行层适配器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.config_manager = get_config_manager()
        self.task_manager = get_task_manager()
        
        # 执行层组件
        self.execution_layer = None
        self.system = None
    
    async def initialize(self) -> bool:
        """初始化执行层适配器

        注意: ExecutionLayer 原位于 L5_0_core.execution_layer，该模块已不存在。
        此适配器当前处于不可用状态，待 ExecutionLayer 在 L4/L5 重新实现后恢复。
        """
        self.logger.warning(
            "执行层适配器不可用: ExecutionLayer 模块尚未实现")
        return False
    
    async def execute_task(self, task_type: str, data: Dict[str, Any], priority: int = 0) -> Dict[str, Any]:
        """执行任务

        注意: ExecutionLayer/TaskType 原位于 L5_0_core.execution_layer，该模块已不存在。
        """
        return {
            'status': 'error',
            'message': '执行层适配器不可用: ExecutionLayer 模块尚未实现'
        }

    async def get_task_status(self, task_id: str) -> Dict[str, Any]:
        """获取任务状态"""
        try:
            task = self.execution_layer.get_task_status(task_id)
            
            if task:
                return {
                    'status': 'success',
                    'task_id': task_id,
                    'task_status': task.status,
                    'created_at': task.created_at,
                    'completed_at': task.completed_at,
                    'result': task.result,
                    'error': task.error,
                    'progress': 100.0 if task.status == 'completed' else 0.0
                }
            else:
                return {
                    'status': 'error',
                    'message': f'任务不存在: {task_id}'
                }
                
        except Exception as e:
            self.logger.error(f"获取任务状态失败: {str(e)}")
            return {
                'status': 'error',
                'message': str(e)
            }
    
    async def get_all_tasks(self) -> List[Dict[str, Any]]:
        """获取所有任务"""
        try:
            tasks = self.execution_layer.get_all_tasks()
            
            return [
                {
                    'task_id': task.task_id,
                    'task_type': task.task_type.value,
                    'status': task.status,
                    'created_at': task.created_at,
                    'completed_at': task.completed_at,
                    'priority': task.priority,
                    'result': task.result,
                    'error': task.error
                }
                for task in tasks
            ]
            
        except Exception as e:
            self.logger.error(f"获取所有任务失败: {str(e)}")
            return []
    
    async def get_task_stats(self) -> Dict[str, Any]:
        """获取任务统计"""
        try:
            stats = self.execution_layer.get_task_stats()
            
            return {
                'total_tasks': stats['total_tasks'],
                'completed_tasks': stats['completed_tasks'],
                'failed_tasks': stats['failed_tasks'],
                'pending_tasks': stats['pending_tasks'],
                'processing_tasks': stats['processing_tasks'],
                'avg_processing_time': stats['avg_processing_time'],
                'total_processing_time': stats['total_processing_time'],
                'energy_used': stats['energy_used'],
                'risk_events': stats['risk_events']
            }
            
        except Exception as e:
            self.logger.error(f"获取任务统计失败: {str(e)}")
            return {}
    
    async def get_system_status(self) -> Dict[str, Any]:
        """获取执行层状态"""
        try:
            stats = self.execution_layer.get_task_stats()
            
            return {
                'execution_layer': {
                    'running': True,
                    'workers': self.execution_layer.max_workers,
                    'energy_level': self.execution_layer.energy_level,
                    'risk_level': self.execution_layer.risk_assessment['system_risk'],
                    'stats': stats
                }
            }
            
        except Exception as e:
            self.logger.error(f"获取执行层状态失败: {str(e)}")
            return {'error': str(e)}
    
    async def shutdown(self):
        """关闭执行层适配器"""
        try:
            self.logger.info("开始关闭执行层适配器")
            
            if self.execution_layer:
                self.execution_layer.stop()
            
            self.logger.info("执行层适配器关闭完成")
            
        except Exception as e:
            self.logger.error(f"关闭执行层适配器失败: {str(e)}")


# 全局执行层适配器实例
execution_adapter = ExecutionAdapter()


def get_execution_adapter() -> ExecutionAdapter:
    """获取执行层适配器实例"""
    return execution_adapter

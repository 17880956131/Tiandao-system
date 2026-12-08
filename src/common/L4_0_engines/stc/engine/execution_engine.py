"""
执行引擎
负责执行各种任务和模板
"""

import logging
import asyncio
from typing import Dict, Any, Optional

from ._types import ExecutionStatus, ExecutionResult
from .task_scheduler import STCTaskScheduler  # [修复 2026-08-17 代码内部死引用专项] TaskScheduler → STCTaskScheduler
from .resource_manager import ResourceManager
from common.L4_0_engines.stc.core.config_manager import get_config_manager
from ..monitoring import get_monitoring_manager
from common.L3_0_base import BaseModule


class ExecutionEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。ExecutionEngine是STC执行引擎，任务调度+资源管理，属于STC(Standard Template Construct)执行子系统。)
    执行引擎"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self._initialized = False
        self._running = False
        
        # 组件
        self.config_manager = get_config_manager()
        self.task_scheduler = STCTaskScheduler()
        self.resource_manager = ResourceManager()
        self.monitoring_manager = get_monitoring_manager()
        
        # 执行状态
        self.execution_results: Dict[str, ExecutionResult] = {}
        self.active_executions: Dict[str, asyncio.Task] = {}
        
        # 统计信息
        self.stats = {
            'total_executions': 0,
            'completed_executions': 0,
            'failed_executions': 0,
            'running_executions': 0,
            'cancelled_executions': 0,
            'total_execution_time': 0.0
        }
    
    async def initialize(self) -> bool:
        """初始化执行引擎"""
        try:
            self.logger.info("开始初始化执行引擎")
            
            # 初始化任务调度器
            await self.task_scheduler.initialize()
            self.logger.info("任务调度器初始化完成")
            
            # 初始化资源管理器
            await self.resource_manager.initialize()
            self.logger.info("资源管理器初始化完成")
            
            # 初始化监控管理器
            await self.monitoring_manager.initialize()
            self.logger.info("监控管理器初始化完成")
            
            # 启动执行引擎
            self._running = True
            self._initialized = True
            
            self.logger.info("执行引擎初始化完成")
            return True
            
        except Exception as e:
            self.logger.error(f"执行引擎初始化失败: {str(e)}")
            return False
    
    async def execute_task(self, task_id: str, priority: int = 0, task_type: str = None) -> Dict[str, Any]:
        """执行任务"""
        try:
            self.logger.info(f"开始执行任务: {task_id}")
            
            # 更新统计
            self.stats['total_executions'] += 1
            self.stats['running_executions'] += 1
            
            # 创建执行结果
            execution_result = ExecutionResult(
                task_id=task_id,
                status=ExecutionStatus.RUNNING
            )
            self.execution_results[task_id] = execution_result
            
            # 创建执行任务
            execution_task = asyncio.create_task(
                self._execute_task_impl(task_id, priority, task_type)
            )
            self.active_executions[task_id] = execution_task
            
            # 等待执行完成
            result = await execution_task
            
            return {
                'status': 'success',
                'task_id': task_id,
                'result': result
            }
            
        except Exception as e:
            self.logger.error(f"执行任务失败: {str(e)}")
            return {
                'status': 'error',
                'task_id': task_id,
                'error': str(e)
            }
    
    async def _execute_task_impl(self, task_id: str, priority: int, task_type: str = None) -> Any:
        """执行任务实现"""
        start_time = asyncio.get_event_loop().time()
        status = "completed"
        error = None
        
        try:
            # 检查资源是否足够
            if not await self.resource_manager.acquire_resources(task_id, priority, task_type):
                raise Exception("资源不足,无法执行任务")
            
            # 通过任务调度器执行任务
            result = await self.task_scheduler.schedule_task(task_id, priority, task_type)
            
            # 更新执行结果
            execution_time = asyncio.get_event_loop().time() - start_time
            execution_result = self.execution_results[task_id]
            execution_result.status = ExecutionStatus.COMPLETED
            execution_result.result = result
            execution_result.execution_time = execution_time
            
            # 更新统计
            self.stats['completed_executions'] += 1
            self.stats['total_execution_time'] += execution_time
            
            return result
            
        except Exception as e:
            # 更新执行结果
            execution_time = asyncio.get_event_loop().time() - start_time
            execution_result = self.execution_results[task_id]
            execution_result.status = ExecutionStatus.FAILED
            execution_result.error = str(e)
            execution_result.execution_time = execution_time
            
            # 更新统计
            self.stats['failed_executions'] += 1
            
            status = "failed"
            error = str(e)
            raise
        
        finally:
            # 释放资源
            await self.resource_manager.release_resources(task_id)
            self.stats['running_executions'] -= 1
            
            # 移除活跃执行
            if task_id in self.active_executions:
                del self.active_executions[task_id]
            
            # 记录任务性能
            end_time = asyncio.get_event_loop().time()
            await self.monitoring_manager.record_task_performance(
                task_id=task_id,
                task_type=task_type or "unknown",
                priority=priority,
                start_time=start_time,
                end_time=end_time,
                status=status,
                error=error
            )
    
    async def cancel_execution(self, task_id: str) -> bool:
        """取消执行"""
        if task_id in self.active_executions:
            task = self.active_executions[task_id]
            task.cancel()
            
            # 更新执行结果
            execution_result = self.execution_results.get(task_id)
            if execution_result:
                execution_result.status = ExecutionStatus.CANCELLED
            
            # 更新统计
            self.stats['cancelled_executions'] += 1
            self.stats['running_executions'] -= 1
            
            # 释放资源
            await self.resource_manager.release_resources(task_id)
            
            return True
        return False
    
    async def get_execution_status(self, task_id: str) -> Optional[ExecutionResult]:
        """获取执行状态"""
        return self.execution_results.get(task_id)
    
    async def get_status(self) -> Dict[str, Any]:
        """获取执行引擎状态"""
        return {
            'initialized': self._initialized,
            'running': self._running,
            'stats': self.stats.copy(),
            'active_executions': len(self.active_executions),
            'resource_status': await self.resource_manager.get_status()
        }
    
    async def shutdown(self):
        """关闭执行引擎"""
        try:
            self.logger.info("开始关闭执行引擎")
            
            # 取消所有活跃执行
            for task_id in list(self.active_executions.keys()):
                await self.cancel_execution(task_id)
            
            # 停止任务调度器
            await self.task_scheduler.shutdown()
            
            # 停止资源管理器
            await self.resource_manager.shutdown()
            
            # 停止监控管理器
            await self.monitoring_manager.shutdown()
            
            self._running = False
            self._initialized = False
            
            self.logger.info("执行引擎关闭完成")
            
        except Exception as e:
            self.logger.error(f"关闭执行引擎失败: {str(e)}")


# 全局执行引擎实例
execution_engine = ExecutionEngine()


def get_execution_engine() -> ExecutionEngine:
    """获取执行引擎实例"""
    return execution_engine

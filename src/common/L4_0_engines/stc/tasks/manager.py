"""
任务管理器
管理所有任务的创建、执行和监控
"""

from common.L3_0_base import BaseModule
import logging
import asyncio
import uuid
from typing import Dict, Any, Optional, List

from .task_types import StcTaskType, TaskPriority
from common.L4_0_engines.stc.core.config_manager import get_config_manager

from ._types import TaskStatus, Task
_logger = logging.getLogger(__name__)


class TaskManager(BaseModule):
    """任务管理器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self._initialized = False
        
        # 配置
        self.config_manager = get_config_manager()
        
        # 任务存储
        self.tasks: Dict[str, Task] = {}
        
        # 任务状态索引
        self.tasks_by_status: Dict[TaskStatus, List[str]] = {
            status: [] for status in TaskStatus
        }
        
        # 任务类型索引
        self.tasks_by_type: Dict[StcTaskType, List[str]] = {
            task_type: [] for task_type in StcTaskType
        }
        
        # 统计信息
        self.stats = {
            'total_tasks': 0,
            'completed_tasks': 0,
            'failed_tasks': 0,
            'running_tasks': 0,
            'pending_tasks': 0,
            'cancelled_tasks': 0,
            'tasks_by_type': {task_type.value: 0 for task_type in StcTaskType}
        }
    
    async def initialize(self) -> bool:
        """初始化任务管理器"""
        try:
            self.logger.info("开始初始化任务管理器")
            
            # 加载配置
            self.config_manager.get_tasks_config()
            
            self._initialized = True
            self.logger.info("任务管理器初始化完成")
            return True
            
        except Exception as e:
            self.logger.error(f"任务管理器初始化失败: {str(e)}")
            return False
    
    async def create_task(self, task_type: str, data: Dict[str, Any], priority: TaskPriority = TaskPriority.NORMAL) -> str:
        """创建任务"""
        try:
            # 验证任务类型
            task_type_enum = StcTaskType(task_type)
            
            # 生成任务ID
            task_id = f"task_{uuid.uuid4().hex[:8]}"
            
            # 创建任务
            task = Task(
                task_id=task_id,
                task_type=task_type_enum,
                data=data,
                priority=priority
            )
            
            # 存储任务
            self.tasks[task_id] = task
            self.tasks_by_status[TaskStatus.CREATED].append(task_id)
            self.tasks_by_type[task_type_enum].append(task_id)
            
            # 更新统计
            self.stats['total_tasks'] += 1
            self.stats['tasks_by_type'][task_type] += 1
            
            self.logger.info(f"任务创建成功: {task_id}, 类型: {task_type}, 优先级: {priority.name}")
            
            return task_id
            
        except ValueError as e:
            self.logger.error(f"创建任务失败: 无效的任务类型 - {str(e)}")
            raise
        except Exception as e:
            self.logger.error(f"创建任务失败: {str(e)}")
            raise
    
    async def get_task(self, task_id: str) -> Optional[Task]:
        """获取任务"""
        return self.tasks.get(task_id)
    
    async def get_tasks(self, status: Optional[TaskStatus] = None, task_type: Optional[StcTaskType] = None) -> List[Task]:
        """获取任务列表"""
        if status:
            task_ids = self.tasks_by_status.get(status, [])
        elif task_type:
            task_ids = self.tasks_by_type.get(task_type, [])
        else:
            task_ids = list(self.tasks.keys())
        
        return [self.tasks[task_id] for task_id in task_ids]
    
    async def update_task_status(self, task_id: str, status: TaskStatus) -> bool:
        """更新任务状态"""
        if task_id not in self.tasks:
            self.logger.warning(f"任务 {task_id} 不存在")
            return False
        
        task = self.tasks[task_id]
        
        # 从旧状态列表中移除
        if task.status in self.tasks_by_status:
            try:
                self.tasks_by_status[task.status].remove(task_id)
            except ValueError as e:
                _logger.warning("update_task_status 执行失败: %s", e)
        
        # 更新状态
        old_status = task.status
        task.status = status
        
        # 添加到新状态列表
        self.tasks_by_status[status].append(task_id)
        
        # 更新时间戳
        if status == TaskStatus.RUNNING:
            task.started_at = asyncio.get_event_loop().time()
        elif status in [TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED]:
            task.completed_at = asyncio.get_event_loop().time()
        
        # 更新统计
        self._update_stats(old_status, status)
        
        self.logger.info(f"任务 {task_id} 状态更新: {old_status.name} -> {status.name}")
        return True
    
    async def update_task_progress(self, task_id: str, progress: float) -> bool:
        """更新任务进度"""
        if task_id not in self.tasks:
            self.logger.warning(f"任务 {task_id} 不存在")
            return False
        
        task = self.tasks[task_id]
        task.progress = max(0.0, min(100.0, progress))
        
        return True
    
    async def set_task_result(self, task_id: str, result: Any) -> bool:
        """设置任务结果"""
        if task_id not in self.tasks:
            self.logger.warning(f"任务 {task_id} 不存在")
            return False
        
        task = self.tasks[task_id]
        task.result = result
        await self.update_task_status(task_id, TaskStatus.COMPLETED)
        
        return True
    
    async def set_task_error(self, task_id: str, error: str) -> bool:
        """设置任务错误"""
        if task_id not in self.tasks:
            self.logger.warning(f"任务 {task_id} 不存在")
            return False
        
        task = self.tasks[task_id]
        task.error = error
        await self.update_task_status(task_id, TaskStatus.FAILED)
        
        return True
    
    async def cancel_task(self, task_id: str) -> bool:
        """取消任务"""
        if task_id not in self.tasks:
            self.logger.warning(f"任务 {task_id} 不存在")
            return False
        
        task = self.tasks[task_id]
        if task.status in [TaskStatus.CREATED, TaskStatus.PENDING, TaskStatus.RUNNING]:
            await self.update_task_status(task_id, TaskStatus.CANCELLED)
            return True
        
        self.logger.warning(f"任务 {task_id} 无法取消,当前状态: {task.status.name}")
        return False
    
    # ── 调度原语委托 (T1/T2/T3, AGC JOBSLEEP/JOBWAKE/CHANG1/CHANG2/PRIOCHNG) ──
    # 默认关闭 (scheduling_primitives_enabled=False) → 零回归。

    def _get_scheduler(self):
        from common.L4_0_engines.stc.engine.task_scheduler import get_task_scheduler
        return get_task_scheduler()

    async def suspend_task(self, task_id: str) -> bool:
        """挂起任务 (T1) — 委托调度器"""
        return await self._get_scheduler().suspend_task(task_id)

    async def resume_task(self, task_id: str) -> bool:
        """唤醒任务 (T1) — 委托调度器"""
        return await self._get_scheduler().resume_task(task_id)

    async def reschedule_task(self, task_id: str, delay: float) -> bool:
        """延时重排 (T2) — 委托调度器"""
        return await self._get_scheduler().reschedule_task(task_id, delay)

    async def change_task_priority(self, task_id: str, priority: Any) -> bool:
        """动态改优先级 (T3) — 委托调度器"""
        return await self._get_scheduler().change_task_priority(task_id, priority)

    async def get_task_stats(self) -> Dict[str, Any]:
        """获取任务统计"""
        # 更新统计信息
        self._refresh_stats()
        
        return {
            'total': self.stats['total_tasks'],
            'completed': self.stats['completed_tasks'],
            'failed': self.stats['failed_tasks'],
            'running': self.stats['running_tasks'],
            'pending': self.stats['pending_tasks'],
            'cancelled': self.stats['cancelled_tasks'],
            'by_type': self.stats['tasks_by_type'].copy()
        }
    
    async def cleanup_tasks(self, keep_recent: int = 100):
        """清理任务记录"""
        try:
            # 获取已完成的任务
            completed_tasks = await self.get_tasks(status=TaskStatus.COMPLETED)
            
            # 按创建时间排序
            completed_tasks.sort(key=lambda t: t.created_at)
            
            # 删除旧任务
            tasks_to_delete = completed_tasks[:-keep_recent]
            
            for task in tasks_to_delete:
                await self._delete_task(task.task_id)
            
            self.logger.info(f"清理了 {len(tasks_to_delete)} 个已完成任务")
            
        except Exception as e:
            self.logger.error(f"清理任务失败: {str(e)}")
    
    async def _delete_task(self, task_id: str):
        """删除任务"""
        if task_id not in self.tasks:
            return
        
        task = self.tasks[task_id]
        
        # 从所有索引中移除
        if task.status in self.tasks_by_status:
            try:
                self.tasks_by_status[task.status].remove(task_id)
            except ValueError as e:
                _logger.warning("_delete_task 执行失败: %s", e)
        
        if task.task_type in self.tasks_by_type:
            try:
                self.tasks_by_type[task.task_type].remove(task_id)
            except ValueError as e:
                _logger.warning("_delete_task 执行失败: %s", e)
        
        # 从任务存储中移除
        del self.tasks[task_id]
    
    def _update_stats(self, old_status: TaskStatus, new_status: TaskStatus):
        """更新统计信息"""
        # 减少旧状态计数
        if old_status == TaskStatus.COMPLETED:
            self.stats['completed_tasks'] -= 1
        elif old_status == TaskStatus.FAILED:
            self.stats['failed_tasks'] -= 1
        elif old_status == TaskStatus.RUNNING:
            self.stats['running_tasks'] -= 1
        elif old_status == TaskStatus.PENDING:
            self.stats['pending_tasks'] -= 1
        elif old_status == TaskStatus.CANCELLED:
            self.stats['cancelled_tasks'] -= 1
        
        # 增加新状态计数
        if new_status == TaskStatus.COMPLETED:
            self.stats['completed_tasks'] += 1
        elif new_status == TaskStatus.FAILED:
            self.stats['failed_tasks'] += 1
        elif new_status == TaskStatus.RUNNING:
            self.stats['running_tasks'] += 1
        elif new_status == TaskStatus.PENDING:
            self.stats['pending_tasks'] += 1
        elif new_status == TaskStatus.CANCELLED:
            self.stats['cancelled_tasks'] += 1
    
    def _refresh_stats(self):
        """刷新统计信息"""
        self.stats['completed_tasks'] = len(self.tasks_by_status.get(TaskStatus.COMPLETED, []))
        self.stats['failed_tasks'] = len(self.tasks_by_status.get(TaskStatus.FAILED, []))
        self.stats['running_tasks'] = len(self.tasks_by_status.get(TaskStatus.RUNNING, []))
        self.stats['pending_tasks'] = len(self.tasks_by_status.get(TaskStatus.PENDING, []))
        self.stats['cancelled_tasks'] = len(self.tasks_by_status.get(TaskStatus.CANCELLED, []))
    
    async def shutdown(self):
        """关闭任务管理器"""
        try:
            self.logger.info("开始关闭任务管理器")
            
            # 取消所有运行中的任务
            running_tasks = await self.get_tasks(status=TaskStatus.RUNNING)
            for task in running_tasks:
                await self.cancel_task(task.task_id)
            
            self._initialized = False
            self.logger.info("任务管理器关闭完成")
            
        except Exception as e:
            self.logger.error(f"关闭任务管理器失败: {str(e)}")


# 全局任务管理器实例
task_manager = TaskManager()


def get_task_manager() -> TaskManager:
    """获取任务管理器实例"""
    return task_manager

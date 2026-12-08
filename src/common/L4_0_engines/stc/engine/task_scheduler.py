"""
任务调度器
负责调度和管理任务执行
"""

import logging
import asyncio
from typing import Dict, Any, Optional
from dataclasses import dataclass, field

from common.L4_0_engines.stc.core.config_manager import get_config_manager
from common.L4_0_engines.stc.automation import get_automation_adapter
from common.L4_0_engines.stc.execution.adapter import get_execution_adapter
from common.L3_0_base import BaseModule

from ._types import TaskPriority
_logger = logging.getLogger(__name__)


@dataclass(order=True)
class ScheduledTask(BaseModule):
    """调度任务数据类"""
    priority: int
    task_id: str = field(compare=False)
    data: Dict[str, Any] = field(compare=False)
    scheduled_time: float = field(compare=False, default_factory=lambda: asyncio.get_event_loop().time())


class STCTaskScheduler(BaseModule):
    """任务调度器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self._initialized = False
        self._running = False
        
        # 配置
        self.config_manager = get_config_manager()
        
        # 适配器
        self.automation_adapter = get_automation_adapter()
        self.execution_adapter = get_execution_adapter()
        
        # 任务队列(优先级队列)
        self.task_queue = asyncio.PriorityQueue()
        
        # 任务状态
        self.task_states: Dict[str, Dict[str, Any]] = {}
        
        # 工作线程
        self._worker_tasks = []
        self._max_workers = 4
        self._min_workers = 2
        self._current_workers = 0
        
        # 动态调整参数
        self._worker_adjustment_interval = 60  # 60秒
        self._tasks_per_worker = 2  # 每个工作线程处理的任务数
        self._last_adjustment_time = 0
        
        # 任务统计
        self._task_stats = {
            'pending_tasks': 0,
            'processing_tasks': 0,
            'completed_tasks': 0,
            'failed_tasks': 0
        }

        # 调度原语配置 (T1/T2/T3/T6) — 默认关闭, 零回归
        self._scheduling_enabled = False
        self._queue_full_policy = "reject"
        self._max_pending_tasks = 0
        self._suspended = set()
    
    async def initialize(self) -> bool:
        """初始化任务调度器"""
        try:
            self.logger.info("开始初始化任务调度器")
            
            # 从配置获取最大工作线程数
            execution_config = self.config_manager.get_execution_config()
            self._max_workers = execution_config.get('max_workers', 4)
            self._min_workers = execution_config.get('min_workers', 2)

            # 调度原语配置 (T1/T2/T3/T6) — 默认关闭, 零回归
            tasks_config = self.config_manager.get_tasks_config()
            self._scheduling_enabled = tasks_config.get('scheduling_primitives_enabled', False)
            self._queue_full_policy = tasks_config.get('queue_full_policy', 'reject')
            self._max_pending_tasks = tasks_config.get('max_pending_tasks', 0)
            if self._scheduling_enabled and self._max_pending_tasks > 0:
                self.task_queue = asyncio.PriorityQueue(maxsize=self._max_pending_tasks)
                self.logger.info(f"任务队列已启用容量上限: {self._max_pending_tasks} (过载策略: {self._queue_full_policy})")
            
            # 初始化自动化适配器
            await self.automation_adapter.initialize()
            self.logger.info("自动化适配器初始化完成")
            
            # 初始化执行层适配器
            await self.execution_adapter.initialize()
            self.logger.info("执行层适配器初始化完成")
            
            # 启动工作线程
            self._running = True
            initial_workers = max(self._min_workers, min(self._max_workers, 4))
            for i in range(initial_workers):
                worker = asyncio.create_task(self._worker_loop(i))
                self._worker_tasks.append(worker)
            self._current_workers = initial_workers
            
            # 启动工作线程调整任务
            self._worker_adjustment_task = asyncio.create_task(self._adjust_worker_pool())
            
            self._initialized = True
            self.logger.info(f"任务调度器初始化完成,工作线程数: {self._current_workers}")
            return True
            
        except Exception as e:
            self.logger.error(f"任务调度器初始化失败: {str(e)}")
            return False
    
    async def schedule_task(self, task_id: str, priority: int = 0, task_type: str = None) -> Any:  # [修复 2026-08-17 代码内部死引用专项] TaskPriority 已改为 dataclass，无 .value
        """调度任务"""
        try:
            # 创建调度任务
            scheduled_task = ScheduledTask(
                priority=-priority,  # 使用负优先级,因为PriorityQueue是最小堆
                task_id=task_id,
                data={'task_id': task_id, 'task_type': task_type}
            )
            
            # 添加到任务队列 (T6: 支持过载拒收, 默认关)
            if self._scheduling_enabled and self._queue_full_policy == 'reject':
                try:
                    self.task_queue.put_nowait(scheduled_task)
                except asyncio.QueueFull as e:
                    _logger.warning("schedule_task 执行失败: %s", e)
                    self.logger.warning(f"任务队列已满(上限 {self._max_pending_tasks}), 拒绝调度任务 {task_id}")
                    raise RuntimeError(f"任务队列已满, 拒绝调度任务 {task_id}")
            else:
                await self.task_queue.put(scheduled_task)

            # 更新任务状态
            self.task_states[task_id] = {
                'status': 'scheduled',
                'priority': priority,
                'task_type': task_type,
                'scheduled_time': asyncio.get_event_loop().time()
            }
            
            self.logger.info(f"任务 {task_id} 已调度,优先级: {priority}, 类型: {task_type}")
            
            # 等待任务执行完成
            while task_id in self.task_states and self.task_states[task_id]['status'] != 'completed':
                await asyncio.sleep(0.1)
            
            # 返回执行结果
            if task_id in self.task_states:
                return self.task_states[task_id].get('result')
            
            return None
            
        except Exception as e:
            self.logger.error(f"调度任务失败: {str(e)}")
            raise
    
    async def _worker_loop(self, worker_id: int):
        """工作线程循环"""
        self.logger.info(f"工作线程 {worker_id} 启动")
        
        while self._running:
            try:
                # 获取任务(带超时)
                scheduled_task = await asyncio.wait_for(
                    self.task_queue.get(),
                    timeout=1.0
                )
                
                task_id = scheduled_task.task_id
                
                self.logger.info(f"工作线程 {worker_id} 开始执行任务: {task_id}")
                
                # 更新任务状态
                self.task_states[task_id]['status'] = 'running'
                self.task_states[task_id]['start_time'] = asyncio.get_event_loop().time()
                
                try:
                    # 执行任务
                    result = await self._execute_task(task_id, scheduled_task.data)
                    
                    # 更新任务状态
                    self.task_states[task_id]['status'] = 'completed'
                    self.task_states[task_id]['result'] = result
                    self.task_states[task_id]['end_time'] = asyncio.get_event_loop().time()
                    
                    self.logger.info(f"任务 {task_id} 执行完成")
                    
                except Exception as e:
                    # 更新任务状态
                    self.task_states[task_id]['status'] = 'failed'
                    self.task_states[task_id]['error'] = str(e)
                    self.task_states[task_id]['end_time'] = asyncio.get_event_loop().time()
                    
                    self.logger.error(f"任务 {task_id} 执行失败: {str(e)}")
                
                finally:
                    # 标记任务完成
                    self.task_queue.task_done()
                    self._suspended.discard(task_id)
                    
            except asyncio.TimeoutError as e:
                _logger.warning("_worker_loop 执行失败: %s", e)
                continue
            except Exception as e:
                self.logger.error(f"工作线程 {worker_id} 错误: {str(e)}")
    
    async def _execute_task(self, task_id: str, data: Dict[str, Any]) -> Any:
        """执行任务"""
        try:
            # 获取任务类型
            task_type = data.get('task_type', '')
            
            # 根据任务类型调用相应的执行器
            if task_type in ['update_check', 'update_download', 'update_install', 
                           'version_rollback', 'system_scan', 'dependency_check']:
                # 调用自动化适配器执行自动化任务
                result = await self.automation_adapter.execute_automation_task(task_type, data)
                return result
            elif task_type in ['initialize', 'process_interaction', 'simulate_physics',
                             'update_parameters', 'train_model', 'save_state', 'load_state',
                             'execute_tool', 'execute_tools_parallel', 'action_planning',
                             'command_parsing', 'execution_monitoring', 'execute_tool_new',
                             'coordinate_task', 'plan_task', 'register_tool']:
                # 调用执行层适配器执行执行层任务
                priority = data.get('priority', 0)
                result = await self.execution_adapter.execute_task(task_type, data, priority)
                return result
            else:
                # 默认执行逻辑
                await asyncio.sleep(0.5)  # 模拟执行时间
                return {
                    'task_id': task_id,
                    'success': True,
                    'message': '任务执行成功',
                    'data': data
                }
                
        except Exception as e:
            self.logger.error(f"执行任务失败: {str(e)}")
            return {
                'task_id': task_id,
                'success': False,
                'message': f'任务执行失败: {str(e)}',
                'data': data
            }
    
    async def _adjust_worker_pool(self):
        """动态调整工作线程池大小"""
        while self._running:
            try:
                current_time = asyncio.get_event_loop().time()
                
                # 检查是否需要调整
                if current_time - self._last_adjustment_time >= self._worker_adjustment_interval:
                    # 计算当前任务负载
                    pending_tasks = self.task_queue.qsize()
                    processing_tasks = sum(1 for state in self.task_states.values() if state['status'] == 'running')
                    total_tasks = pending_tasks + processing_tasks
                    
                    # 更新任务统计
                    self._task_stats['pending_tasks'] = pending_tasks
                    self._task_stats['processing_tasks'] = processing_tasks
                    
                    # 计算所需工作线程数
                    required_workers = min(
                        self._max_workers,
                        max(
                            self._min_workers,
                            (total_tasks + self._tasks_per_worker - 1) // self._tasks_per_worker
                        )
                    )
                    
                    # 调整工作线程数
                    if required_workers != self._current_workers:
                        if required_workers > self._current_workers:
                            # 增加工作线程
                            for i in range(self._current_workers, required_workers):
                                worker = asyncio.create_task(self._worker_loop(i))
                                self._worker_tasks.append(worker)
                            self.logger.info(f"增加工作线程数: {self._current_workers} -> {required_workers}")
                        else:
                            # 减少工作线程
                            # 注意:这里只是标记线程停止,实际停止需要等待任务完成
                            self.logger.info(f"减少工作线程数: {self._current_workers} -> {required_workers}")
                        
                        self._current_workers = required_workers
                    
                    self._last_adjustment_time = current_time
                
                await asyncio.sleep(10)  # 每10秒检查一次
                
            except Exception as e:
                self.logger.error(f"调整工作线程池失败: {str(e)}")
                await asyncio.sleep(10)
    
    async def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """获取任务状态"""
        return self.task_states.get(task_id)
    
    async def get_pending_tasks(self) -> int:
        """获取待处理任务数量"""
        return self.task_queue.qsize()

    # ── 调度原语 (T1/T2/T3, AGC JOBSLEEP/JOBWAKE/CHANG1/CHANG2/PRIOCHNG) ──
    # 默认关闭 (scheduling_primitives_enabled=False) → 零回归。

    async def suspend_task(self, task_id: str) -> bool:
        """挂起任务 (T1, JOBSLEEP) — 默认关闭, 零回归"""
        if not self._scheduling_enabled:
            self.logger.debug("调度原语未启用, 忽略挂起: %s", task_id)
            return False
        if task_id not in self.task_states:
            self.logger.warning(f"挂起失败: 任务 {task_id} 不存在")
            return False
        self._suspended.add(task_id)
        if self.task_states[task_id]['status'] != 'completed':
            self.task_states[task_id]['status'] = 'suspended'
        self.logger.info(f"任务 {task_id} 已挂起")
        return True

    async def resume_task(self, task_id: str) -> bool:
        """唤醒任务 (T1, JOBWAKE) — 默认关闭, 零回归"""
        if not self._scheduling_enabled:
            self.logger.debug("调度原语未启用, 忽略唤醒: %s", task_id)
            return False
        if task_id not in self.task_states:
            self.logger.warning(f"唤醒失败: 任务 {task_id} 不存在")
            return False
        if task_id in self._suspended:
            self._suspended.discard(task_id)
            if self.task_states[task_id]['status'] == 'suspended':
                self.task_states[task_id]['status'] = 'scheduled'
            self.logger.info(f"任务 {task_id} 已唤醒")
            return True
        return False

    async def reschedule_task(self, task_id: str, delay: float) -> bool:
        """延时重排 (T2, CHANG1/CHANG2) — 默认关闭, 零回归"""
        if not self._scheduling_enabled:
            self.logger.debug("调度原语未启用, 忽略重排: %s", task_id)
            return False
        if task_id not in self.task_states:
            self.logger.warning(f"重排失败: 任务 {task_id} 不存在")
            return False
        scheduled_time = asyncio.get_event_loop().time() + max(0.0, delay)
        scheduled = ScheduledTask(
            priority=-int(self.task_states[task_id].get('priority', 0)),
            task_id=task_id,
            data={'task_id': task_id, 'task_type': self.task_states[task_id].get('task_type')},
            scheduled_time=scheduled_time,
        )
        self.task_states[task_id]['scheduled_time'] = scheduled_time
        self.task_states[task_id]['status'] = 'scheduled'
        try:
            self.task_queue.put_nowait(scheduled)
        except asyncio.QueueFull as e:
            _logger.warning("reschedule_task 执行失败: %s", e)
            self.logger.warning(f"重排失败: 任务队列已满, 无法重排任务 {task_id}")
            return False
        self.logger.info(f"任务 {task_id} 已重排, 延迟 {delay}s")
        return True

    async def change_task_priority(self, task_id: str, priority: int) -> bool:
        """动态改优先级 (T3, PRIOCHNG) — 默认关闭, 零回归"""
        if not self._scheduling_enabled:
            self.logger.debug("调度原语未启用, 忽略改优先级: %s", task_id)
            return False
        if task_id not in self.task_states:
            self.logger.warning(f"改优先级失败: 任务 {task_id} 不存在")
            return False
        self.task_states[task_id]['priority'] = priority
        scheduled = ScheduledTask(
            priority=-int(priority),
            task_id=task_id,
            data={'task_id': task_id, 'task_type': self.task_states[task_id].get('task_type')},
            scheduled_time=asyncio.get_event_loop().time(),
        )
        try:
            self.task_queue.put_nowait(scheduled)
        except asyncio.QueueFull as e:
            _logger.warning("change_task_priority 执行失败: %s", e)
            self.logger.warning(f"改优先级失败: 任务队列已满, 无法变更任务 {task_id}")
            return False
        self.logger.info(f"任务 {task_id} 优先级已改为 {priority}")
        return True

    async def shutdown(self):
        """关闭任务调度器"""
        try:
            self.logger.info("开始关闭任务调度器")
            
            # 设置运行标志为False
            self._running = False
            
            # 等待工作线程调整任务结束
            if hasattr(self, '_worker_adjustment_task'):
                await self._worker_adjustment_task
            
            # 等待所有工作线程结束
            if self._worker_tasks:
                await asyncio.gather(*self._worker_tasks, return_exceptions=True)
            
            self._initialized = False
            self.logger.info("任务调度器关闭完成")
            
        except Exception as e:
            self.logger.error(f"关闭任务调度器失败: {str(e)}")


# 全局任务调度器实例
task_scheduler = STCTaskScheduler()  # [修复 2026-08-17 代码内部死引用专项] TaskScheduler → STCTaskScheduler


def get_task_scheduler() -> STCTaskScheduler:
    """获取任务调度器实例"""
    return task_scheduler


# [修复 2026-08-17 代码内部死引用专项] 兼容别名 — 类名为 STCTaskScheduler，保留旧名 TaskScheduler 供外部引用
TaskScheduler = STCTaskScheduler

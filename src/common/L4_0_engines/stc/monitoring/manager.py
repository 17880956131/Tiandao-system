"""监控管理器 — A类接线型（保留：消息调度）

接线模式: 消息调度
保留原因: 含异步监控循环和资源收集管线，需运行时动态采集

A类降解记录：
  - 2026-07-15: 标记为接线型保留
"""

from common.L3_0_base import BaseModule
import logging
import asyncio
import time
import psutil
from typing import Dict, Any, List

from common.L4_0_engines.stc.core.config_manager import get_config_manager
from common.L4_0_engines.stc.engine.resource_manager import get_resource_manager
from common.L4_0_engines.stc.engine.task_scheduler import get_task_scheduler
from ._types import ResourceUsage, TaskPerformance
_logger = logging.getLogger(__name__)


class MonitoringManager(BaseModule):
    """监控管理器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.config_manager = get_config_manager()
        self.resource_manager = get_resource_manager()
        self.task_scheduler = get_task_scheduler()
        self.execution_engine = None
        
        # 监控数据
        self.resource_usage_history: List[ResourceUsage] = []
        self.task_performance_history: List[TaskPerformance] = []
        
        # 配置
        self.monitoring_interval = 5  # 5秒
        self.history_size = 1000  # 保存最近1000条记录
        
        # 运行状态
        self._running = False
        self._monitoring_task = None
        
    async def initialize(self) -> bool:
        """初始化监控管理器"""
        try:
            self.logger.info("开始初始化监控管理器")
            
            # 导入执行引擎(避免循环导入)
            from common.L4_0_engines.stc.engine.execution_engine import get_execution_engine
            self.execution_engine = get_execution_engine()
            
            # 从配置获取监控参数
            monitoring_config = self.config_manager.get_monitoring_config()
            self.monitoring_interval = monitoring_config.get('interval', 5)
            self.history_size = monitoring_config.get('history_size', 1000)
            
            # 启动监控任务
            self._running = True
            self._monitoring_task = asyncio.create_task(self._monitoring_loop())
            
            self.logger.info("监控管理器初始化完成")
            return True
            
        except Exception as e:
            self.logger.error(f"监控管理器初始化失败: {str(e)}")
            return False
    
    async def _monitoring_loop(self):
        """监控循环"""
        while self._running:
            try:
                # 收集资源使用情况
                await self._collect_resource_usage()
                
                # 等待下一次监控
                await asyncio.sleep(self.monitoring_interval)
                
            except Exception as e:
                self.logger.error(f"监控循环错误: {str(e)}")
                await asyncio.sleep(self.monitoring_interval)
    
    async def _collect_resource_usage(self):
        """收集资源使用情况"""
        try:
            # 获取CPU使用率
            cpu_usage = psutil.cpu_percent(interval=0.1)
            
            # 获取内存使用情况
            memory = psutil.virtual_memory()
            memory_usage = memory.percent
            memory_total = memory.total / (1024 ** 3)  # GB
            memory_available = memory.available / (1024 ** 3)  # GB
            
            # 获取网络使用情况
            network = psutil.net_io_counters()
            network_sent = network.bytes_sent
            network_recv = network.bytes_recv
            
            # 获取GPU使用情况
            gpu_usage = []
            
            # 检测NVIDIA GPU
            try:
                import torch
                if torch.cuda.is_available():
                    for i in range(torch.cuda.device_count()):
                        gpu_mem = torch.cuda.memory_allocated(i) / (1024 ** 3)  # GB
                        gpu_total = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)  # GB
                        gpu_usage.append({
                            'id': i,
                            'name': torch.cuda.get_device_name(i),
                            'type': 'NVIDIA',
                            'usage': gpu_mem / gpu_total * 100,
                            'memory_used': gpu_mem,
                            'memory_total': gpu_total
                        })
            except ImportError as e:
                _logger.debug("_collect_resource_usage 执行失败: %s", e)
            
            # 检测Intel GPU
            try:
                import pyopencl as cl
                platforms = cl.get_platforms()
                for platform in platforms:
                    if 'Intel' in platform.name:
                        devices = platform.get_devices(cl.device_type.GPU)
                        for i, device in enumerate(devices):
                            gpu_usage.append({
                                'id': i,
                                'name': device.name,
                                'type': 'Intel',
                                'usage': 0,  # OpenCL不直接提供使用率
                                'memory_used': 0,
                                'memory_total': device.global_mem_size / (1024 ** 3)
                            })
            except ImportError as e:
                _logger.debug("_collect_resource_usage 执行失败: %s", e)
            
            # 获取NPU使用情况
            npu_usage = []
            
            # 检测Intel NPU
            try:
                if platform.system() == 'Windows':
                    import wmi
                    wmi_service = wmi.WMI()
                    for device in wmi_service.Win32_PnPEntity():
                        if device.Name and ('NPU' in device.Name or 'AI Boost' in device.Name):
                            npu_usage.append({
                                'id': 0,
                                'name': device.Name,
                                'type': 'Intel',
                                'status': device.Status if device.Status else 'N/A'
                            })
            except ImportError as e:
                _logger.debug("_collect_resource_usage 执行失败: %s", e)
            
            # 检测华为Ascend NPU
            try:
                import torch
                import torch_npu
                if torch.npu.is_available():
                    for i in range(torch.npu.device_count()):
                        npu_mem = torch.npu.memory_allocated(i) / (1024 ** 3)  # GB
                        npu_total = torch.npu.get_device_properties(i).total_memory / (1024 ** 3)  # GB
                        npu_usage.append({
                            'id': i,
                            'name': torch.npu.get_device_name(i),
                            'type': 'Huawei',
                            'usage': npu_mem / npu_total * 100,
                            'memory_used': npu_mem,
                            'memory_total': npu_total
                        })
            except ImportError as e:
                _logger.debug("_collect_resource_usage 执行失败: %s", e)
            
            # 创建资源使用记录
            resource_usage = ResourceUsage(
                timestamp=time.time(),
                cpu_usage=cpu_usage,
                memory_usage=memory_usage,
                memory_total=memory_total,
                memory_available=memory_available,
                gpu_usage=gpu_usage,
                network_sent=network_sent,
                network_recv=network_recv
            )
            
            # 添加NPU使用情况
            resource_usage.npu_usage = npu_usage
            
            # 添加到历史记录
            self.resource_usage_history.append(resource_usage)
            
            # 限制历史记录大小
            if len(self.resource_usage_history) > self.history_size:
                self.resource_usage_history = self.resource_usage_history[-self.history_size:]
            
        except Exception as e:
            self.logger.error(f"收集资源使用情况失败: {str(e)}")
    
    async def record_task_performance(self, task_id: str, task_type: str, priority: int, 
                                    start_time: float, end_time: float, 
                                    status: str, error: str = None):
        """记录任务性能"""
        try:
            execution_time = end_time - start_time
            
            task_performance = TaskPerformance(
                task_id=task_id,
                task_type=task_type,
                priority=priority,
                start_time=start_time,
                end_time=end_time,
                execution_time=execution_time,
                status=status,
                error=error
            )
            
            # 添加到历史记录
            self.task_performance_history.append(task_performance)
            
            # 限制历史记录大小
            if len(self.task_performance_history) > self.history_size:
                self.task_performance_history = self.task_performance_history[-self.history_size:]
            
        except Exception as e:
            self.logger.error(f"记录任务性能失败: {str(e)}")
    
    async def get_resource_usage(self, minutes: int = 5) -> List[ResourceUsage]:
        """获取指定时间范围内的资源使用情况"""
        try:
            cutoff_time = time.time() - (minutes * 60)
            return [ru for ru in self.resource_usage_history if ru.timestamp >= cutoff_time]
        except Exception as e:
            self.logger.error(f"获取资源使用情况失败: {str(e)}")
            return []
    
    async def get_task_performance(self, minutes: int = 60) -> List[TaskPerformance]:
        """获取指定时间范围内的任务性能"""
        try:
            cutoff_time = time.time() - (minutes * 60)
            return [tp for tp in self.task_performance_history if tp.start_time >= cutoff_time]
        except Exception as e:
            self.logger.error(f"获取任务性能失败: {str(e)}")
            return []
    
    async def get_system_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        try:
            # 获取资源管理器状态
            resource_status = await self.resource_manager.get_status()
            
            # 获取执行引擎状态
            execution_status = await self.execution_engine.get_status()
            
            # 获取任务调度器状态
            pending_tasks = await self.task_scheduler.get_pending_tasks()
            
            # 获取最近的资源使用情况
            recent_usage = self.resource_usage_history[-1] if self.resource_usage_history else None
            
            return {
                'timestamp': time.time(),
                'resource_status': resource_status,
                'execution_status': execution_status,
                'pending_tasks': pending_tasks,
                'recent_resource_usage': {
                    'cpu_usage': recent_usage.cpu_usage if recent_usage else 0,
                    'memory_usage': recent_usage.memory_usage if recent_usage else 0,
                    'gpu_usage': recent_usage.gpu_usage if recent_usage else [],
                    'npu_usage': recent_usage.npu_usage if recent_usage else []
                }
            }
        except Exception as e:
            self.logger.error(f"获取系统状态失败: {str(e)}")
            return {'error': str(e)}
    
    async def get_performance_stats(self) -> Dict[str, Any]:
        """获取性能统计信息"""
        try:
            # 计算任务执行统计
            tasks = self.task_performance_history
            if not tasks:
                return {
                    'total_tasks': 0,
                    'completed_tasks': 0,
                    'failed_tasks': 0,
                    'avg_execution_time': 0,
                    'total_execution_time': 0
                }
            
            total_tasks = len(tasks)
            completed_tasks = sum(1 for t in tasks if t.status == 'completed')
            failed_tasks = sum(1 for t in tasks if t.status == 'failed')
            total_execution_time = sum(t.execution_time for t in tasks)
            avg_execution_time = total_execution_time / total_tasks if total_tasks > 0 else 0
            
            # 按任务类型统计
            task_type_stats = {}
            for task in tasks:
                if task.task_type not in task_type_stats:
                    task_type_stats[task.task_type] = {
                        'count': 0,
                        'total_execution_time': 0,
                        'avg_execution_time': 0
                    }
                task_type_stats[task.task_type]['count'] += 1
                task_type_stats[task.task_type]['total_execution_time'] += task.execution_time
            
            # 计算每种任务类型的平均执行时间
            for task_type, stats in task_type_stats.items():
                stats['avg_execution_time'] = stats['total_execution_time'] / stats['count']
            
            return {
                'total_tasks': total_tasks,
                'completed_tasks': completed_tasks,
                'failed_tasks': failed_tasks,
                'avg_execution_time': avg_execution_time,
                'total_execution_time': total_execution_time,
                'task_type_stats': task_type_stats
            }
        except Exception as e:
            self.logger.error(f"获取性能统计信息失败: {str(e)}")
            return {'error': str(e)}
    
    async def shutdown(self):
        """关闭监控管理器"""
        try:
            self.logger.info("开始关闭监控管理器")
            
            # 停止监控任务
            self._running = False
            if self._monitoring_task:
                await self._monitoring_task
            
            self.logger.info("监控管理器关闭完成")
            
        except Exception as e:
            self.logger.error(f"关闭监控管理器失败: {str(e)}")


# 全局监控管理器实例
monitoring_manager = MonitoringManager()


def get_monitoring_manager() -> MonitoringManager:
    """获取监控管理器实例"""
    return monitoring_manager

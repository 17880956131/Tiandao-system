"""
资源管理器
管理系统资源分配和使用
"""
from common.L3_0_base.os_abstraction import get_os_adapter
from common.L3_0_base import BaseModule

import logging
import asyncio
from typing import Dict, Any

from common.L4_0_engines.stc.core.config_manager import get_config_manager
from ._types import ResourceAllocation
_logger = logging.getLogger(__name__)


class ResourceManager(BaseModule):
    """资源管理器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self._initialized = False
        
        # 配置
        self.config_manager = get_config_manager()
        
        # 资源状态
        self.total_resources = {
            'cpu_cores': 4,
            'memory_mb': 8192,
            'gpu_memory_mb': 0  # 如果有GPU,这里应该设置实际值
        }
        
        # 已分配资源
        self.allocated_resources: Dict[str, ResourceAllocation] = {}
        
        # 资源锁
        self._resource_lock = asyncio.Lock()
        
        # 任务执行时间预测
        self.task_execution_times = {
            'model_training': 300,  # 5分钟
            'model_evaluation': 60,  # 1分钟
            'data_processing': 120,  # 2分钟
            'tools_parallel_execution': 30,  # 30秒
            'simulate_physics': 180,  # 3分钟
            'system_scan': 60,  # 1分钟
            'update_check': 10,  # 10秒
            'initialize': 5,  # 5秒
            'shutdown': 3  # 3秒
        }
        
        # 资源预留
        self.resource_reservations = {}
    
    async def initialize(self) -> bool:
        """初始化资源管理器"""
        try:
            self.logger.info("开始初始化资源管理器")
            
            # 获取系统资源信息
            await self._detect_system_resources()
            
            self._initialized = True
            self.logger.info("资源管理器初始化完成")
            return True
            
        except Exception as e:
            self.logger.error(f"资源管理器初始化失败: {str(e)}")
            return False
    
    async def _detect_system_resources(self):
        """检测系统资源"""
        try:
            import psutil
            
            # 获取CPU核心数
            self.total_resources['cpu_cores'] = psutil.cpu_count(logical=True)
            
            # 获取总内存(MB)
            self.total_resources['memory_mb'] = int(psutil.virtual_memory().total / (1024 * 1024))
            
            # 检测GPU资源
            self._detect_gpu_resources()
            
            # 检测NPU资源
            self._detect_npu_resources()
            
            self.logger.info(f"检测到系统资源 - CPU: {self.total_resources['cpu_cores']} cores, Memory: {self.total_resources['memory_mb']} MB")
            if 'gpu_count' in self.total_resources and self.total_resources['gpu_count'] > 0:
                self.logger.info(f"检测到GPU资源 - {self.total_resources['gpu_count']} GPUs, 总内存: {self.total_resources['gpu_memory_mb']} MB")
            if 'npu_count' in self.total_resources and self.total_resources['npu_count'] > 0:
                self.logger.info(f"检测到NPU资源 - {self.total_resources['npu_count']} NPUs")
            
        except ImportError as e:
            _logger.debug("_detect_system_resources 执行失败: %s", e)
            self.logger.warning("psutil未安装,使用默认资源配置")
        
    def _detect_gpu_resources(self):
        """检测GPU资源"""
        try:
            # 检测NVIDIA GPU
            try:
                import torch
                if torch.cuda.is_available():
                    gpu_count = torch.cuda.device_count()
                    total_gpu_memory = 0
                    gpu_details = []
                    
                    for i in range(gpu_count):
                        gpu_mem = torch.cuda.get_device_properties(i).total_memory / (1024 * 1024)
                        total_gpu_memory += gpu_mem
                        gpu_details.append({
                            'id': i,
                            'name': torch.cuda.get_device_name(i),
                            'type': 'NVIDIA',
                            'memory_mb': int(gpu_mem),
                            'capability': torch.cuda.get_device_capability(i)
                        })
                    
                    self.total_resources['gpu_count'] = gpu_count
                    self.total_resources['gpu_memory_mb'] = int(total_gpu_memory)
                    self.total_resources['gpu_details'] = gpu_details
                    self.total_resources['available_gpus'] = list(range(gpu_count))
                else:
                    # 如果没有NVIDIA GPU,尝试检测Intel GPU
                    self._detect_intel_gpu()
            except ImportError as e:
                _logger.debug("_detect_gpu_resources 执行失败: %s", e)
                # torch未安装,尝试检测Intel GPU
                self._detect_intel_gpu()
        except Exception as e:
            self.logger.error(f"检测GPU资源失败: {str(e)}")
            self.total_resources['gpu_count'] = 0
            self.total_resources['gpu_memory_mb'] = 0
            self.total_resources['gpu_details'] = []
            self.total_resources['available_gpus'] = []
    
    def _detect_intel_gpu(self):
        """检测Intel GPU资源"""
        try:
            import pyopencl as cl
            platforms = cl.get_platforms()
            intel_gpus = []
            total_memory = 0
            
            for platform in platforms:
                if 'Intel' in platform.name:
                    devices = platform.get_devices(cl.device_type.GPU)
                    for i, device in enumerate(devices):
                        memory_mb = device.global_mem_size / (1024 * 1024)
                        total_memory += memory_mb
                        intel_gpus.append({
                            'id': i,
                            'name': device.name,
                            'type': 'Intel',
                            'memory_mb': int(memory_mb),
                            'compute_units': device.max_compute_units
                        })
            
            if intel_gpus:
                self.total_resources['gpu_count'] = len(intel_gpus)
                self.total_resources['gpu_memory_mb'] = int(total_memory)
                self.total_resources['gpu_details'] = intel_gpus
                self.total_resources['available_gpus'] = list(range(len(intel_gpus)))
            else:
                self.total_resources['gpu_count'] = 0
                self.total_resources['gpu_memory_mb'] = 0
                self.total_resources['gpu_details'] = []
                self.total_resources['available_gpus'] = []
        except ImportError as e:
            _logger.debug("_detect_intel_gpu 执行失败: %s", e)
            self.logger.warning("pyopencl未安装,无法检测Intel GPU资源")
            self.total_resources['gpu_count'] = 0
            self.total_resources['gpu_memory_mb'] = 0
            self.total_resources['gpu_details'] = []
            self.total_resources['available_gpus'] = []
        except Exception as e:
            self.logger.error(f"检测Intel GPU资源失败: {str(e)}")
            self.total_resources['gpu_count'] = 0
            self.total_resources['gpu_memory_mb'] = 0
            self.total_resources['gpu_details'] = []
            self.total_resources['available_gpus'] = []
    
    def _detect_npu_resources(self):
        """检测NPU资源"""
        try:
            npu_count = 0
            npu_details = []
            
            # 检测Intel NPU
            try:
                import platform
                if get_os_adapter().is_windows():
                    import wmi
                    wmi_service = wmi.WMI()
                    for device in wmi_service.Win32_PnPEntity():
                        if device.Name and ('NPU' in device.Name or 'AI Boost' in device.Name):
                            npu_count += 1
                            npu_details.append({
                                'id': npu_count - 1,
                                'name': device.Name,
                                'type': 'Intel',
                                'status': device.Status if device.Status else 'N/A'
                            })
            except ImportError as e:
                _logger.debug("_detect_npu_resources 执行失败: %s", e)
                self.logger.warning("wmi未安装,无法检测Intel NPU资源")
            
            # 检测华为Ascend NPU
            try:
                import torch
                import torch_npu
                if torch.npu.is_available():
                    for i in range(torch.npu.device_count()):
                        npu_count += 1
                        npu_details.append({
                            'id': npu_count - 1,
                            'name': torch.npu.get_device_name(i),
                            'type': 'Huawei',
                            'memory_mb': int(torch.npu.get_device_properties(i).total_memory / (1024 * 1024))
                        })
            except ImportError as e:
                _logger.debug("_detect_npu_resources 执行失败: %s", e)
            
            self.total_resources['npu_count'] = npu_count
            self.total_resources['npu_details'] = npu_details
            self.total_resources['available_npus'] = list(range(npu_count)) if npu_count > 0 else []
        except Exception as e:
            self.logger.error(f"检测NPU资源失败: {str(e)}")
            self.total_resources['npu_count'] = 0
            self.total_resources['npu_details'] = []
            self.total_resources['available_npus'] = []
    
    async def acquire_resources(self, task_id: str, priority: int, task_type: str = None) -> bool:
        """获取资源"""
        async with self._resource_lock:
            try:
                # 计算所需资源(根据优先级和任务类型)
                required_resources = self._calculate_required_resources(priority, task_type)
                
                # 检查资源是否足够
                available_resources = self._calculate_available_resources()
                
                if (available_resources['cpu_cores'] >= required_resources['cpu_cores'] and
                    available_resources['memory_mb'] >= required_resources['memory_mb'] and
                    available_resources['gpu_memory_mb'] >= required_resources['gpu_memory_mb']):
                    
                    # 分配资源
                    allocation = ResourceAllocation(
                        task_id=task_id,
                        cpu_cores=required_resources['cpu_cores'],
                        memory_mb=required_resources['memory_mb'],
                        gpu_memory_mb=required_resources['gpu_memory_mb'],
                        allocated_at=asyncio.get_event_loop().time(),
                        priority=priority
                    )
                    
                    self.allocated_resources[task_id] = allocation
                    log_message = f"任务 {task_id} 分配资源: CPU={required_resources['cpu_cores']}, Memory={required_resources['memory_mb']}MB"
                    if required_resources['gpu_memory_mb'] > 0:
                        log_message += f", GPU Memory={required_resources['gpu_memory_mb']}MB"
                    self.logger.info(log_message)
                    
                    return True
                else:
                    self.logger.warning(f"资源不足,无法分配给任务 {task_id}")
                    return False
                    
            except Exception as e:
                self.logger.error(f"分配资源失败: {str(e)}")
                return False
    
    async def release_resources(self, task_id: str):
        """释放资源"""
        async with self._resource_lock:
            try:
                if task_id in self.allocated_resources:
                    allocation = self.allocated_resources[task_id]
                    del self.allocated_resources[task_id]
                    self.logger.info(f"任务 {task_id} 释放资源: CPU={allocation.cpu_cores}, Memory={allocation.memory_mb}MB")
            except Exception as e:
                self.logger.error(f"释放资源失败: {str(e)}")
    
    def _calculate_required_resources(self, priority: int, task_type: str = None) -> Dict[str, int]:
        """计算所需资源"""
        # 根据优先级计算资源需求
        base_cpu = 1
        base_memory = 512
        base_gpu_memory = 0
        
        # 根据任务类型调整资源需求
        if task_type:
            if task_type in ['model_training', 'model_evaluation', 'simulate_physics']:
                # 计算密集型任务,需要更多GPU资源
                base_gpu_memory = 1024  # 1GB
                base_cpu = 2
                base_memory = 1024  # 1GB
            elif task_type in ['data_processing', 'tools_parallel_execution']:
                # 数据处理任务,可能需要GPU
                base_gpu_memory = 512  # 512MB
                base_cpu = 1.5
                base_memory = 768  # 768MB
            elif task_type in ['system_scan', 'update_check']:
                # 系统任务,资源需求较低
                base_cpu = 1
                base_memory = 256  # 256MB
        
        if priority >= 3:  # URGENT
            cpu_cores = min(self.total_resources['cpu_cores'], base_cpu * 2)
            memory_mb = min(self.total_resources['memory_mb'], base_memory * 2)
            gpu_memory_mb = min(self.total_resources.get('gpu_memory_mb', 0), base_gpu_memory * 2)
        elif priority >= 2:  # HIGH
            cpu_cores = min(self.total_resources['cpu_cores'], base_cpu * 1.5)
            memory_mb = min(self.total_resources['memory_mb'], base_memory * 1.5)
            gpu_memory_mb = min(self.total_resources.get('gpu_memory_mb', 0), base_gpu_memory * 1.5)
        else:  # NORMAL, LOW
            cpu_cores = base_cpu
            memory_mb = base_memory
            gpu_memory_mb = base_gpu_memory
        
        return {
            'cpu_cores': int(cpu_cores),
            'memory_mb': int(memory_mb),
            'gpu_memory_mb': int(gpu_memory_mb)
        }
    
    def _predict_task_execution_time(self, task_type: str) -> float:
        """预测任务执行时间"""
        return self.task_execution_times.get(task_type, 60)  # 默认1分钟
    
    async def reserve_resources(self, task_id: str, priority: int, task_type: str = None) -> bool:
        """预留资源"""
        async with self._resource_lock:
            try:
                required_resources = self._calculate_required_resources(priority, task_type)
                available_resources = self._calculate_available_resources()
                
                if (available_resources['cpu_cores'] >= required_resources['cpu_cores'] and
                    available_resources['memory_mb'] >= required_resources['memory_mb'] and
                    available_resources['gpu_memory_mb'] >= required_resources['gpu_memory_mb']):
                    
                    # 预留资源
                    execution_time = self._predict_task_execution_time(task_type)
                    self.resource_reservations[task_id] = {
                        'required_resources': required_resources,
                        'priority': priority,
                        'reserved_at': asyncio.get_event_loop().time(),
                        'execution_time': execution_time
                    }
                    
                    self.logger.info(f"任务 {task_id} 预留资源: CPU={required_resources['cpu_cores']}, Memory={required_resources['memory_mb']}MB")
                    return True
                else:
                    self.logger.warning(f"资源不足,无法预留资源给任务 {task_id}")
                    return False
                    
            except Exception as e:
                self.logger.error(f"预留资源失败: {str(e)}")
                return False
    
    async def release_reservation(self, task_id: str):
        """释放预留资源"""
        async with self._resource_lock:
            try:
                if task_id in self.resource_reservations:
                    del self.resource_reservations[task_id]
                    self.logger.info(f"任务 {task_id} 释放预留资源")
            except Exception as e:
                self.logger.error(f"释放预留资源失败: {str(e)}")
    
    def _calculate_available_resources(self) -> Dict[str, int]:
        """计算可用资源"""
        # 计算已分配的资源
        used_cpu = sum(a.cpu_cores for a in self.allocated_resources.values())
        used_memory = sum(a.memory_mb for a in self.allocated_resources.values())
        used_gpu_memory = sum(a.gpu_memory_mb for a in self.allocated_resources.values())
        
        # 计算已预留的资源
        reserved_cpu = sum(r['required_resources']['cpu_cores'] for r in self.resource_reservations.values())
        reserved_memory = sum(r['required_resources']['memory_mb'] for r in self.resource_reservations.values())
        reserved_gpu_memory = sum(r['required_resources']['gpu_memory_mb'] for r in self.resource_reservations.values())
        
        # 计算可用资源
        available_cpu = self.total_resources['cpu_cores'] - used_cpu - reserved_cpu
        available_memory = self.total_resources['memory_mb'] - used_memory - reserved_memory
        available_gpu_memory = self.total_resources.get('gpu_memory_mb', 0) - used_gpu_memory - reserved_gpu_memory
        
        return {
            'cpu_cores': max(0, available_cpu),
            'memory_mb': max(0, available_memory),
            'gpu_memory_mb': max(0, available_gpu_memory)
        }
    
    async def get_status(self) -> Dict[str, Any]:
        """获取资源状态"""
        available = self._calculate_available_resources()
        
        # 计算已分配的资源总量
        allocated_cpu = sum(a.cpu_cores for a in self.allocated_resources.values())
        allocated_memory = sum(a.memory_mb for a in self.allocated_resources.values())
        allocated_gpu_memory = sum(a.gpu_memory_mb for a in self.allocated_resources.values())
        
        # 计算已预留的资源总量
        reserved_cpu = sum(r['required_resources']['cpu_cores'] for r in self.resource_reservations.values())
        reserved_memory = sum(r['required_resources']['memory_mb'] for r in self.resource_reservations.values())
        reserved_gpu_memory = sum(r['required_resources']['gpu_memory_mb'] for r in self.resource_reservations.values())
        
        return {
            'total': self.total_resources.copy(),
            'available': available,
            'allocated': {
                'count': len(self.allocated_resources),
                'cpu_cores': allocated_cpu,
                'memory_mb': allocated_memory,
                'gpu_memory_mb': allocated_gpu_memory
            },
            'reserved': {
                'count': len(self.resource_reservations),
                'cpu_cores': reserved_cpu,
                'memory_mb': reserved_memory,
                'gpu_memory_mb': reserved_gpu_memory
            },
            'allocation_details': {
                task_id: {
                    'cpu_cores': alloc.cpu_cores,
                    'memory_mb': alloc.memory_mb,
                    'gpu_memory_mb': alloc.gpu_memory_mb,
                    'priority': alloc.priority,
                    'allocated_at': alloc.allocated_at
                }
                for task_id, alloc in self.allocated_resources.items()
            },
            'reservation_details': {
                task_id: {
                    'cpu_cores': r['required_resources']['cpu_cores'],
                    'memory_mb': r['required_resources']['memory_mb'],
                    'gpu_memory_mb': r['required_resources']['gpu_memory_mb'],
                    'priority': r['priority'],
                    'reserved_at': r['reserved_at'],
                    'execution_time': r['execution_time']
                }
                for task_id, r in self.resource_reservations.items()
            }
        }
    
    async def shutdown(self):
        """关闭资源管理器"""
        try:
            self.logger.info("开始关闭资源管理器")
            
            # 释放所有资源
            for task_id in list(self.allocated_resources.keys()):
                await self.release_resources(task_id)
            
            self._initialized = False
            self.logger.info("资源管理器关闭完成")
            
        except Exception as e:
            self.logger.error(f"关闭资源管理器失败: {str(e)}")


# 全局资源管理器实例
resource_manager = ResourceManager()


def get_resource_manager() -> ResourceManager:
    """获取资源管理器实例"""
    return resource_manager



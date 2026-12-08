# -*- coding: utf-8 -*-
"""
资源调度器 - Resource Scheduler
负责管理和调度GPU/NPU等计算资源
支持多设备并行处理和负载均衡
"""

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.scheduling.resource_types import (
    ComputeDeviceType, DeviceType, DeviceStatus,
    SchedulableDevice, ComputeTask, TaskResult,
)
import logging
from typing import Dict, Any, Optional, List, Callable
import time
import threading
import queue

logger = logging.getLogger(__name__)


class ResourceScheduler(BaseModule):
    """资源调度器"""

    def __init__(self):
        super().__init__(name="resource_scheduler", config=None)
        self._devices: Dict[int, SchedulableDevice] = {}
        self._task_queue = queue.PriorityQueue()
        self._running_tasks: Dict[str, ComputeTask] = {}
        self._workers: List[threading.Thread] = []
        self._max_workers = 4
        self._running = False
        self._lock = threading.Lock()
        self._detect_devices()
        self._initialize_workers()
        logger.info("资源调度器初始化完成")

    def _detect_devices(self):
        """检测可用设备"""
        self._devices = {}
        self._devices[0] = SchedulableDevice(
            device_id=0, device_type=ComputeDeviceType.CPU, name='CPU',
            memory_total=self._get_total_memory(), memory_used=0,
            status=DeviceStatus.IDLE, utilization=0.0
        )
        gpu_count = self._detect_gpu_count()
        for i in range(gpu_count):
            self._devices[i + 1] = SchedulableDevice(
                device_id=i + 1, device_type=ComputeDeviceType.GPU, name=f'GPU {i}',
                memory_total=self._get_gpu_memory(i), memory_used=0,
                status=DeviceStatus.IDLE, utilization=0.0
            )
        npu_count = self._detect_npu_count()
        for i in range(npu_count):
            self._devices[gpu_count + i + 1] = SchedulableDevice(
                device_id=gpu_count + i + 1, device_type=ComputeDeviceType.NPU, name=f'NPU {i}',
                memory_total=self._get_npu_memory(i), memory_used=0,
                status=DeviceStatus.IDLE, utilization=0.0
            )
        logger.info("检测到设备: %s 个", len(self._devices))

    def _get_total_memory(self) -> int:
        """获取总内存"""
        try:
            if os.name == "nt":
                # [P515 修复] Windows ctypes 直读（去 psutil）
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                return int(_st[0] // (1024 ** 2)) if _st else 8192
            import psutil
            return psutil.virtual_memory().total // (1024 ** 2)
        except ImportError as e:
            logger.debug("_get_total_memory 执行失败: %s", e)
            return 8192

    def _detect_gpu_count(self) -> int:
        """检测GPU数量"""
        try:
            import torch
            return torch.cuda.device_count()
        except ImportError as e:
            logger.debug("_detect_gpu_count 执行失败: %s", e)
            return 0

    def _get_gpu_memory(self, gpu_id: int) -> int:
        """获取GPU内存"""
        try:
            import torch
            if torch.cuda.is_available():
                return torch.cuda.get_device_properties(gpu_id).total_memory // (1024 ** 2)
        except ImportError as e:
            logger.debug("_get_gpu_memory 执行失败: %s", e)
        return 0

    def _detect_npu_count(self) -> int:
        """检测NPU数量"""
        try:
            import openvino.runtime as ov
            core = ov.Core()
            devices = core.available_devices
            npu_devices = [d for d in devices if 'NPU' in d or 'MYRIAD' in d]
            return len(npu_devices)
        except ImportError as e:
            logger.debug("_detect_npu_count 执行失败: %s", e)
            return 0

    def _get_npu_memory(self, npu_id: int) -> int:
        """获取NPU内存"""
        return 4096

    def _initialize_workers(self):
        """初始化工作线程"""
        for _ in range(self._max_workers):
            worker = threading.Thread(target=self._worker_loop, daemon=True)
            self._workers.append(worker)

    def start(self):
        """启动调度器"""
        if self._running:
            return
        self._running = True
        for worker in self._workers:
            worker.start()
        logger.info("资源调度器已启动")

    def stop(self):
        """停止调度器"""
        self._running = False
        while not self._task_queue.empty():
            try:
                self._task_queue.get_nowait()
            except queue.Empty as e:
                logger.warning("stop 执行失败: %s", e)
        logger.info("资源调度器已停止")

    def _worker_loop(self):
        """工作线程循环"""
        while self._running:
            try:
                task = self._task_queue.get(timeout=1.0)
                priority, task_id, task_obj = task
                device = self._select_device(task_obj)
                if device is None:
                    logger.warning("没有可用设备执行任务: %s", task_id)
                    self._task_queue.put(task)
                    continue
                result = self._execute_task(task_obj, device)
                if task_obj.callback:
                    try:
                        task_obj.callback(result)
                    except Exception as e:
                        logger.error("任务回调失败: %s", e)
                self._task_queue.task_done()
            except queue.Empty as e:
                logger.warning("_worker_loop 执行失败: %s", e)
                continue
            except Exception as e:
                logger.error("工作线程错误: %s", e)

    def _select_device(self, task: ComputeTask) -> Optional[SchedulableDevice]:
        """选择合适的设备"""
        with self._lock:
            candidates = []
            for device in self._devices.values():
                if device.status != DeviceStatus.IDLE:
                    continue
                if task.device_type and device.device_type != task.device_type:
                    continue
                candidates.append(device)
            if not candidates:
                return None
            if task.device_type:
                for device in candidates:
                    if device.device_type == task.device_type:
                        return device
            return max(candidates, key=lambda d: d.memory_total - d.memory_used)

    def _execute_task(self, task: ComputeTask, device: SchedulableDevice) -> TaskResult:
        """执行任务"""
        start_time = time.time()
        with self._lock:
            device.status = DeviceStatus.BUSY
            self._running_tasks[task.task_id] = task
        try:
            self._set_device_context(device)
            result = task.func(*task.args, **(task.kwargs or {}))
            return TaskResult(
                task_id=task.task_id, success=True, result=result,
                device_id=device.device_id, duration=time.time() - start_time
            )
        except Exception as e:
            return TaskResult(
                task_id=task.task_id, success=False, error=str(e),
                device_id=device.device_id, duration=time.time() - start_time
            )
        finally:
            with self._lock:
                device.status = DeviceStatus.IDLE
                if task.task_id in self._running_tasks:
                    del self._running_tasks[task.task_id]

    def _set_device_context(self, device: SchedulableDevice):
        """设置设备上下文"""
        if device.device_type == ComputeDeviceType.GPU:
            try:
                import torch
                torch.cuda.set_device(device.device_id)
            except ImportError as e:
                logger.debug("_set_device_context 执行失败: %s", e)
        elif device.device_type == ComputeDeviceType.NPU:
            try:
                import openvino.runtime as ov
                core = ov.Core()
                core.set_property(device.name, {'CACHE_DIR': './cache'})
            except ImportError as e:
                logger.debug("_set_device_context 执行失败: %s", e)

    def submit_task(self, func: Callable, *args, priority: int = 0,
                    device_type: Optional[ComputeDeviceType] = None,
                    callback: Optional[Callable] = None,
                    **kwargs) -> str:
        """提交任务"""
        task_id = f"task_{int(time.time() * 1000)}_{id(func)}"
        task = ComputeTask(
            task_id=task_id, func=func, args=args, kwargs=kwargs,
            priority=priority, device_type=device_type,
            callback=callback, timestamp=time.time()
        )
        self._task_queue.put((-priority, task_id, task))
        return task_id

    def get_device_info(self, device_id: int) -> Optional[SchedulableDevice]:
        """获取设备信息"""
        return self._devices.get(device_id)

    def get_all_devices(self) -> List[SchedulableDevice]:
        """获取所有设备"""
        return list(self._devices.values())

    def get_device_by_type(self, device_type: ComputeDeviceType) -> List[SchedulableDevice]:
        """按类型获取设备"""
        return [d for d in self._devices.values() if d.device_type == device_type]

    def get_status(self) -> Dict[str, Any]:
        """获取状态"""
        device_status = {}
        for device in self._devices.values():
            device_status[device.device_id] = {
                'type': device.device_type.value,
                'name': device.name,
                'status': device.status.value,
                'utilization': device.utilization,
                'memory_total': device.memory_total,
                'memory_used': device.memory_used
            }
        return {
            'devices': device_status,
            'pending_tasks': self._task_queue.qsize(),
            'running_tasks': len(self._running_tasks),
            'workers': self._max_workers
        }


_instance = None


def get_resource_scheduler() -> ResourceScheduler:
    """获取全局资源调度器单例"""
    global _instance
    if _instance is None:
        _instance = ResourceScheduler()
    return _instance


__all__ = [
    'ComputeDeviceType', 'DeviceStatus', 'SchedulableDevice', 'ComputeTask', 'TaskResult',
    'ResourceScheduler', 'get_resource_scheduler'
]

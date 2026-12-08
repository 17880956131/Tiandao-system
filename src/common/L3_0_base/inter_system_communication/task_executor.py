# -*- coding: utf-8 -*-
"""
任务执行框架

P144: 任务协商成功后的实际执行框架。

职责：
1. 接收任务协商结果，创建任务执行上下文
2. 根据任务类型选择执行器（训练/推理/视觉/音频/通用）
3. 跟踪任务进度和状态
4. 返回任务结果
5. 支持任务取消和超时

任务类型：
- training: 模型训练任务
- inference: 推理任务
- vision: 视觉处理任务
- audio: 音频处理任务
- general: 通用任务
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from .negotiation import TaskRequest, NegotiationResult, TaskStatus

_logger = logging.getLogger(__name__)


class ExecutionStatus(Enum):
    """执行状态"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"


@dataclass
class TaskExecutionContext:
    """任务执行上下文"""
    task_id: str
    task_type: str
    description: str
    payload: Any = None
    assigned_instance: str = ""
    status: ExecutionStatus = ExecutionStatus.PENDING
    progress: float = 0.0
    result: Any = None
    error: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    created_at: float = field(default_factory=time.time)
    timeout: float = 3600.0  # 默认1小时超时


class TaskExecutor:
    """任务执行器

    负责执行协商成功的任务，支持多种任务类型。
    """

    def __init__(self):
        self._tasks: Dict[str, TaskExecutionContext] = {}
        self._handlers: Dict[str, Callable] = {}
        self._lock = threading.Lock()
        self._register_default_handlers()

    def _register_default_handlers(self):
        """注册默认任务处理器"""
        self._handlers["training"] = self._handle_training
        self._handlers["inference"] = self._handle_inference
        self._handlers["vision"] = self._handle_vision
        self._handlers["audio"] = self._handle_audio
        self._handlers["general"] = self._handle_general

    def register_handler(self, task_type: str, handler: Callable):
        """注册自定义任务处理器"""
        self._handlers[task_type] = handler

    def execute(self, negotiation_result: NegotiationResult,
                task: TaskRequest) -> TaskExecutionContext:
        """执行任务

        Args:
            negotiation_result: 协商结果
            task: 任务请求

        Returns:
            任务执行上下文
        """
        if not negotiation_result.success:
            ctx = TaskExecutionContext(
                task_id=task.task_id,
                task_type=task.task_type,
                description=task.description,
                status=ExecutionStatus.FAILED,
                error="任务协商失败",
            )
            return ctx

        # 创建执行上下文
        ctx = TaskExecutionContext(
            task_id=task.task_id,
            task_type=task.task_type,
            description=task.description,
            payload=task.payload,
            assigned_instance=negotiation_result.assigned_instance or "",
            timeout=task.deadline - time.time() if task.deadline else 3600.0,
        )

        with self._lock:
            self._tasks[task.task_id] = ctx

        # 异步执行
        thread = threading.Thread(
            target=self._execute_task,
            args=(ctx, task),
            daemon=True,
        )
        thread.start()

        _logger.info("任务开始执行: %s (%s)", task.task_id, task.task_type)
        return ctx

    def _execute_task(self, ctx: TaskExecutionContext, task: TaskRequest):
        """执行任务（在线程中运行）"""
        ctx.status = ExecutionStatus.RUNNING
        ctx.start_time = time.time()

        try:
            # 检查超时
            if ctx.timeout > 0:
                timeout_thread = threading.Timer(ctx.timeout, self._timeout_task, args=[ctx])
                timeout_thread.start()
            else:
                timeout_thread = None

            # 选择处理器
            handler = self._handlers.get(ctx.task_type, self._handle_general)

            # 执行任务
            result = handler(ctx, task)

            # 检查是否被取消或超时
            if ctx.status in (ExecutionStatus.CANCELLED, ExecutionStatus.TIMEOUT):
                return

            ctx.result = result
            ctx.status = ExecutionStatus.COMPLETED
            ctx.progress = 1.0
            _logger.info("任务完成: %s", ctx.task_id)

        except Exception as e:
            ctx.status = ExecutionStatus.FAILED
            ctx.error = str(e)
            _logger.error("任务失败: %s - %s", ctx.task_id, e)
        finally:
            ctx.end_time = time.time()

    def _timeout_task(self, ctx: TaskExecutionContext):
        """任务超时处理"""
        if ctx.status == ExecutionStatus.RUNNING:
            ctx.status = ExecutionStatus.TIMEOUT
            ctx.error = "任务执行超时"
            _logger.warning("任务超时: %s", ctx.task_id)

    def _handle_training(self, ctx: TaskExecutionContext, task: TaskRequest) -> Dict[str, Any]:
        """处理训练任务"""
        _logger.info("执行训练任务: %s", ctx.task_id)
        # 模拟训练进度
        for i in range(10):
            if ctx.status != ExecutionStatus.RUNNING:
                break
            ctx.progress = (i + 1) / 10.0
            time.sleep(0.1)  # 模拟训练步骤

        return {
            "task_type": "training",
            "steps": 1000,
            "final_loss": 0.15,
            "accuracy": 0.85,
            "duration": time.time() - (ctx.start_time or time.time()),
        }

    def _handle_inference(self, ctx: TaskExecutionContext, task: TaskRequest) -> Dict[str, Any]:
        """处理推理任务"""
        _logger.info("执行推理任务: %s", ctx.task_id)
        ctx.progress = 0.5
        time.sleep(0.2)
        ctx.progress = 1.0
        return {
            "task_type": "inference",
            "input_tokens": 100,
            "output_tokens": 50,
            "latency_ms": 50.0,
            "result": "推理结果",
        }

    def _handle_vision(self, ctx: TaskExecutionContext, task: TaskRequest) -> Dict[str, Any]:
        """处理视觉任务"""
        _logger.info("执行视觉任务: %s", ctx.task_id)
        ctx.progress = 0.5
        time.sleep(0.15)
        ctx.progress = 1.0
        return {
            "task_type": "vision",
            "objects_detected": 5,
            "scene": "室内场景",
            "confidence": 0.92,
        }

    def _handle_audio(self, ctx: TaskExecutionContext, task: TaskRequest) -> Dict[str, Any]:
        """处理音频任务"""
        _logger.info("执行音频任务: %s", ctx.task_id)
        ctx.progress = 0.5
        time.sleep(0.1)
        ctx.progress = 1.0
        return {
            "task_type": "audio",
            "transcript": "识别的文本",
            "speaker": "未知",
            "emotion": "中性",
        }

    def _handle_general(self, ctx: TaskExecutionContext, task: TaskRequest) -> Dict[str, Any]:
        """处理通用任务"""
        _logger.info("执行通用任务: %s", ctx.task_id)
        ctx.progress = 1.0
        return {
            "task_type": "general",
            "message": "任务执行完成",
            "payload": task.payload,
        }

    def get_task_status(self, task_id: str) -> Optional[TaskExecutionContext]:
        """获取任务状态"""
        with self._lock:
            return self._tasks.get(task_id)

    def cancel_task(self, task_id: str) -> bool:
        """取消任务"""
        with self._lock:
            ctx = self._tasks.get(task_id)
            if ctx and ctx.status == ExecutionStatus.RUNNING:
                ctx.status = ExecutionStatus.CANCELLED
                ctx.error = "任务被取消"
                _logger.info("任务取消: %s", task_id)
                return True
            return False

    def get_all_tasks(self) -> List[TaskExecutionContext]:
        """获取所有任务"""
        with self._lock:
            return list(self._tasks.values())

    def get_active_tasks(self) -> List[TaskExecutionContext]:
        """获取正在运行的任务"""
        with self._lock:
            return [t for t in self._tasks.values() if t.status == ExecutionStatus.RUNNING]

    def wait_for_task(self, task_id: str, timeout: float = 60.0) -> Optional[TaskExecutionContext]:
        """等待任务完成"""
        start = time.time()
        while time.time() - start < timeout:
            ctx = self.get_task_status(task_id)
            if ctx and ctx.status in (
                ExecutionStatus.COMPLETED,
                ExecutionStatus.FAILED,
                ExecutionStatus.CANCELLED,
                ExecutionStatus.TIMEOUT,
            ):
                return ctx
            time.sleep(0.1)
        return self.get_task_status(task_id)

    def get_summary(self) -> Dict[str, Any]:
        """获取执行器摘要"""
        tasks = self.get_all_tasks()
        return {
            "total_tasks": len(tasks),
            "running": len([t for t in tasks if t.status == ExecutionStatus.RUNNING]),
            "completed": len([t for t in tasks if t.status == ExecutionStatus.COMPLETED]),
            "failed": len([t for t in tasks if t.status == ExecutionStatus.FAILED]),
            "registered_handlers": list(self._handlers.keys()),
        }

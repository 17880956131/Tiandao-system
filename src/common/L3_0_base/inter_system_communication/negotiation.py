# -*- coding: utf-8 -*-
"""
任务协商（Task Negotiation）

P144: 多实例协同工作时的任务分配机制。

协商流程：
1. 任务发起者广播任务需求
2. 各实例根据自身能力和负载投标
3. 发起者选择最合适的实例分配任务
4. 执行过程中定期汇报进度
5. 完成后返回结果，更新能力评分
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from .capability import SystemCapability
from .discovery import ServiceDiscovery


import logging
_logger = logging.getLogger(__name__)
class TaskStatus(Enum):
    """任务状态"""
    PENDING = "pending"
    NEGOTIATING = "negotiating"
    ASSIGNED = "assigned"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TaskRequest:
    """任务请求"""
    task_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    task_type: str = "general"  # general/training/inference/vision/audio
    description: str = ""
    requirements: Dict[str, Any] = field(default_factory=dict)
    priority: int = 5  # 1-10, 10最高
    deadline: Optional[float] = None  # 截止时间戳
    payload: Any = None  # 任务数据
    created_at: float = field(default_factory=time.time)
    status: TaskStatus = TaskStatus.PENDING


@dataclass
class TaskBid:
    """任务投标"""
    instance_id: str
    task_id: str
    capability_score: float  # 能力匹配度 0-1
    estimated_time: float  # 预估完成时间（秒）
    current_load: float  # 当前负载 0-1
    bid_time: float = field(default_factory=time.time)
    message: str = ""


@dataclass
class NegotiationResult:
    """协商结果"""
    task_id: str
    success: bool
    assigned_instance: Optional[str] = None
    bids_received: int = 0
    selected_bid: Optional[TaskBid] = None
    reason: str = ""
    negotiation_time: float = 0.0


class TaskNegotiator:
    """任务协商器

    负责：
    1. 发起任务协商
    2. 收集投标
    3. 选择最优实例
    4. 分配任务
    5. 跟踪任务状态
    """

    def __init__(self, discovery: ServiceDiscovery,
                 negotiation_timeout: float = 5.0,
                 min_bids: int = 1):
        self._discovery = discovery
        self._negotiation_timeout = negotiation_timeout
        self._min_bids = min_bids
        self._tasks: Dict[str, TaskRequest] = {}
        self._bids: Dict[str, List[TaskBid]] = {}
        self._on_assign_callbacks: List[Callable] = []

    def create_task(self, task_type: str, description: str = "",
                    requirements: Optional[Dict[str, Any]] = None,
                    priority: int = 5, payload: Any = None) -> TaskRequest:
        """创建任务请求"""
        task = TaskRequest(
            task_type=task_type,
            description=description,
            requirements=requirements or {},
            priority=priority,
            payload=payload,
        )
        self._tasks[task.task_id] = task
        self._bids[task.task_id] = []
        return task

    def negotiate(self, task: TaskRequest) -> NegotiationResult:
        """执行任务协商

        1. 发现满足需求的实例
        2. 收集投标（本地直接计算，远程需要等待）
        3. 选择最优实例
        4. 返回协商结果
        """
        start_time = time.time()
        task.status = TaskStatus.NEGOTIATING

        # 发现匹配的实例
        candidates = self._discovery.discover(task.requirements)
        if not candidates:
            task.status = TaskStatus.FAILED
            return NegotiationResult(
                task_id=task.task_id,
                success=False,
                reason="没有找到满足需求的实例",
                negotiation_time=time.time() - start_time,
            )

        # 收集投标（本地模式：直接计算每个候选的投标）
        bids = []
        for cap in candidates:
            score = cap.get_capability_score(task.requirements)
            bid = TaskBid(
                instance_id=cap.instance_id,
                task_id=task.task_id,
                capability_score=score,
                estimated_time=self._estimate_time(cap, task),
                current_load=(cap.cpu_usage + cap.gpu_usage + cap.memory_usage) / 3,
            )
            bids.append(bid)

        self._bids[task.task_id] = bids

        if len(bids) < self._min_bids:
            task.status = TaskStatus.FAILED
            return NegotiationResult(
                task_id=task.task_id,
                success=False,
                bids_received=len(bids),
                reason=f"投标数量不足（需要{self._min_bids}，实际{len(bids)}）",
                negotiation_time=time.time() - start_time,
            )

        # 选择最优投标（综合考虑能力匹配度、预估时间、当前负载）
        selected = self._select_best_bid(bids, task.priority)

        if selected is None:
            task.status = TaskStatus.FAILED
            return NegotiationResult(
                task_id=task.task_id,
                success=False,
                bids_received=len(bids),
                reason="没有合适的投标",
                negotiation_time=time.time() - start_time,
            )

        # 分配任务
        task.status = TaskStatus.ASSIGNED
        result = NegotiationResult(
            task_id=task.task_id,
            success=True,
            assigned_instance=selected.instance_id,
            bids_received=len(bids),
            selected_bid=selected,
            reason="协商成功",
            negotiation_time=time.time() - start_time,
        )

        # 触发分配回调
        for callback in self._on_assign_callbacks:
            try:
                callback(task, selected)
            except Exception as e:
                _logger.debug("negotiate 操作失败: %s", e)

        return result

    def _select_best_bid(self, bids: List[TaskBid], priority: int) -> Optional[TaskBid]:
        """选择最优投标

        综合评分 = 能力匹配度 * 0.5 + (1 - 归一化预估时间) * 0.3 + (1 - 当前负载) * 0.2
        高优先级任务更看重能力匹配度，低优先级更看重负载均衡
        """
        if not bids:
            return None

        # 归一化预估时间
        max_time = max(b.estimated_time for b in bids) or 1.0
        min_time = min(b.estimated_time for b in bids)

        scored = []
        for bid in bids:
            # 能力匹配度权重随优先级增加
            cap_weight = 0.3 + (priority / 10.0) * 0.4  # 0.3-0.7
            time_weight = 0.5 - (priority / 10.0) * 0.2  # 0.3-0.5
            load_weight = 1.0 - cap_weight - time_weight  # 剩余权重

            # 归一化时间（越小越好）
            if max_time > min_time:
                norm_time = (bid.estimated_time - min_time) / (max_time - min_time)
            else:
                norm_time = 0.5

            score = (bid.capability_score * cap_weight +
                     (1 - norm_time) * time_weight +
                     (1 - bid.current_load) * load_weight)
            scored.append((score, bid))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1]

    def _estimate_time(self, cap: SystemCapability, task: TaskRequest) -> float:
        """预估任务完成时间（简化模型）"""
        base_time = {
            "training": 300.0,
            "inference": 5.0,
            "vision": 10.0,
            "audio": 8.0,
            "general": 30.0,
        }.get(task.task_type, 60.0)

        # 能力越强，时间越短
        capability_factor = max(0.2, 1.0 - cap.d_model / 1024.0)
        # 负载越高，时间越长
        load_factor = 1.0 + (cap.cpu_usage + cap.gpu_usage + cap.memory_usage) / 3

        return base_time * capability_factor * load_factor

    def submit_bid(self, bid: TaskBid):
        """提交投标（远程实例调用）"""
        if bid.task_id in self._bids:
            self._bids[bid.task_id].append(bid)

    def get_task_status(self, task_id: str) -> Optional[TaskStatus]:
        """获取任务状态"""
        task = self._tasks.get(task_id)
        return task.status if task else None

    def complete_task(self, task_id: str, success: bool, result: Any = None):
        """标记任务完成"""
        task = self._tasks.get(task_id)
        if task:
            task.status = TaskStatus.COMPLETED if success else TaskStatus.FAILED

    def on_assign(self, callback: Callable):
        """注册任务分配回调"""
        self._on_assign_callbacks.append(callback)

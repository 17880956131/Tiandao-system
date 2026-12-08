# -*- coding: utf-8 -*-
"""
冲突解决（Conflict Resolution）

P144: 多个实例请求同一资源时的协商机制。

冲突类型：
1. 资源冲突：多个实例请求同一硬件资源（GPU/CPU/内存）
2. 任务冲突：多个实例被分配了相同的任务
3. 数据冲突：多个实例同时读写同一数据
4. 优先级冲突：高优先级任务需要抢占低优先级任务的资源

解决策略：
1. 优先级：任务紧急度 > 实例能力匹配度 > 负载均衡
2. 协商：通过竞价/投票/仲裁机制解决
3. 降级：资源不足时自动降级到次优方案
4. 排队：资源暂时不可用时排队等待
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


import logging
_logger = logging.getLogger(__name__)
class ConflictType(Enum):
    """冲突类型"""
    RESOURCE = "resource"  # 资源冲突
    TASK = "task"  # 任务冲突
    DATA = "data"  # 数据冲突
    PRIORITY = "priority"  # 优先级冲突


class ResolutionStrategy(Enum):
    """解决策略"""
    PRIORITY = "priority"  # 优先级优先
    NEGOTIATION = "negotiation"  # 协商解决
    DEGRADATION = "degradation"  # 降级方案
    QUEUE = "queue"  # 排队等待
    ARBITRATION = "arbitration"  # 仲裁


@dataclass
class ConflictRequest:
    """冲突请求"""
    conflict_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    conflict_type: ConflictType = ConflictType.RESOURCE
    resource: str = ""  # 冲突的资源标识
    requester_id: str = ""
    requester_priority: int = 5  # 1-10
    requester_capability: float = 0.5  # 请求者的能力匹配度
    requester_load: float = 0.0  # 请求者的当前负载
    timestamp: float = field(default_factory=time.time)
    description: str = ""


@dataclass
class ConflictResolution:
    """冲突解决结果"""
    conflict_id: str
    success: bool
    strategy: ResolutionStrategy
    winner: Optional[str] = None  # 获胜的请求者
    losers: List[str] = field(default_factory=list)  # 失败的请求者
    degraded: bool = False  # 是否降级
    queue_position: Optional[int] = None  # 排队位置
    reason: str = ""
    resolution_time: float = 0.0


class ConflictResolver:
    """冲突解决器

    负责：
    1. 检测冲突
    2. 选择解决策略
    3. 执行解决
    4. 通知相关方
    """

    def __init__(self, default_strategy: ResolutionStrategy = ResolutionStrategy.PRIORITY):
        self._default_strategy = default_strategy
        self._pending_conflicts: Dict[str, List[ConflictRequest]] = {}
        self._resolution_history: List[ConflictResolution] = []
        self._on_resolve_callbacks: List[Callable] = []

    def request_resource(self, conflict_type: ConflictType, resource: str,
                         requester_id: str, priority: int = 5,
                         capability: float = 0.5, load: float = 0.0,
                         description: str = "") -> ConflictResolution:
        """请求资源，检测并解决冲突

        Args:
            conflict_type: 冲突类型
            resource: 资源标识
            requester_id: 请求者ID
            priority: 优先级（1-10）
            capability: 能力匹配度（0-1）
            load: 当前负载（0-1）
            description: 描述

        Returns:
            冲突解决结果
        """
        start_time = time.time()

        request = ConflictRequest(
            conflict_type=conflict_type,
            resource=resource,
            requester_id=requester_id,
            requester_priority=priority,
            requester_capability=capability,
            requester_load=load,
            description=description,
        )

        # 检查是否有冲突
        if resource not in self._pending_conflicts or not self._pending_conflicts[resource]:
            # 没有冲突，直接授予
            self._pending_conflicts[resource] = [request]
            result = ConflictResolution(
                conflict_id=request.conflict_id,
                success=True,
                strategy=ResolutionStrategy.PRIORITY,
                winner=requester_id,
                reason="无冲突，直接授予",
                resolution_time=time.time() - start_time,
            )
            self._resolution_history.append(result)
            return result

        # 有冲突，添加到等待列表
        self._pending_conflicts[resource].append(request)

        # 解决冲突
        result = self._resolve(resource)
        self._resolution_history.append(result)

        # 触发回调
        for callback in self._on_resolve_callbacks:
            try:
                callback(result)
            except Exception as e:
                _logger.debug("request_resource 操作失败: %s", e)

        return result

    def release_resource(self, resource: str, requester_id: str):
        """释放资源"""
        if resource in self._pending_conflicts:
            self._pending_conflicts[resource] = [
                req for req in self._pending_conflicts[resource]
                if req.requester_id != requester_id
            ]
            if not self._pending_conflicts[resource]:
                del self._pending_conflicts[resource]

    def _resolve(self, resource: str) -> ConflictResolution:
        """解决资源冲突"""
        requests = self._pending_conflicts.get(resource, [])
        if not requests:
            return ConflictResolution(
                conflict_id="",
                success=False,
                strategy=self._default_strategy,
                reason="没有冲突请求",
            )

        start_time = time.time()

        # 选择解决策略
        strategy = self._select_strategy(requests)

        if strategy == ResolutionStrategy.PRIORITY:
            return self._resolve_by_priority(resource, requests, start_time)
        elif strategy == ResolutionStrategy.NEGOTIATION:
            return self._resolve_by_negotiation(resource, requests, start_time)
        elif strategy == ResolutionStrategy.DEGRADATION:
            return self._resolve_by_degradation(resource, requests, start_time)
        elif strategy == ResolutionStrategy.QUEUE:
            return self._resolve_by_queue(resource, requests, start_time)
        else:
            return self._resolve_by_priority(resource, requests, start_time)

    def _select_strategy(self, requests: List[ConflictRequest]) -> ResolutionStrategy:
        """选择解决策略"""
        # 如果有高优先级任务，使用优先级策略
        if any(req.requester_priority >= 8 for req in requests):
            return ResolutionStrategy.PRIORITY

        # 如果冲突类型是数据冲突，使用协商策略
        if requests[0].conflict_type == ConflictType.DATA:
            return ResolutionStrategy.NEGOTIATION

        # 如果所有请求者能力都较低，使用降级策略
        if all(req.requester_capability < 0.3 for req in requests):
            return ResolutionStrategy.DEGRADATION

        # 默认使用优先级策略
        return ResolutionStrategy.PRIORITY

    def _resolve_by_priority(self, resource: str, requests: List[ConflictRequest],
                             start_time: float) -> ConflictResolution:
        """按优先级解决"""
        # 综合评分 = 优先级 * 0.5 + 能力 * 0.3 + (1 - 负载) * 0.2
        scored = []
        for req in requests:
            score = (req.requester_priority / 10.0 * 0.5 +
                     req.requester_capability * 0.3 +
                     (1 - req.requester_load) * 0.2)
            scored.append((score, req))

        scored.sort(key=lambda x: x[0], reverse=True)
        winner = scored[0][1]
        losers = [req.requester_id for _, req in scored[1:]]

        # 只保留获胜者
        self._pending_conflicts[resource] = [winner]

        return ConflictResolution(
            conflict_id=winner.conflict_id,
            success=True,
            strategy=ResolutionStrategy.PRIORITY,
            winner=winner.requester_id,
            losers=losers,
            reason=f"优先级解决：{winner.requester_id}获胜",
            resolution_time=time.time() - start_time,
        )

    def _resolve_by_negotiation(self, resource: str, requests: List[ConflictRequest],
                                start_time: float) -> ConflictResolution:
        """协商解决（简化版：轮流使用）"""
        # 按时间戳排序，最早的请求者获胜
        sorted_requests = sorted(requests, key=lambda x: x.timestamp)
        winner = sorted_requests[0]
        losers = [req.requester_id for req in sorted_requests[1:]]

        self._pending_conflicts[resource] = [winner]

        return ConflictResolution(
            conflict_id=winner.conflict_id,
            success=True,
            strategy=ResolutionStrategy.NEGOTIATION,
            winner=winner.requester_id,
            losers=losers,
            reason="协商解决：最早请求者获胜",
            resolution_time=time.time() - start_time,
        )

    def _resolve_by_degradation(self, resource: str, requests: List[ConflictRequest],
                                start_time: float) -> ConflictResolution:
        """降级解决（所有请求者都降级使用）"""
        winner = requests[0].requester_id
        losers = [req.requester_id for req in requests[1:]]

        return ConflictResolution(
            conflict_id=requests[0].conflict_id,
            success=True,
            strategy=ResolutionStrategy.DEGRADATION,
            winner=winner,
            losers=losers,
            degraded=True,
            reason="降级解决：所有请求者降级使用资源",
            resolution_time=time.time() - start_time,
        )

    def _resolve_by_queue(self, resource: str, requests: List[ConflictRequest],
                          start_time: float) -> ConflictResolution:
        """排队解决"""
        sorted_requests = sorted(requests, key=lambda x: x.timestamp)
        winner = sorted_requests[0]
        queue_position = len(sorted_requests) - 1

        return ConflictResolution(
            conflict_id=winner.conflict_id,
            success=False,
            strategy=ResolutionStrategy.QUEUE,
            winner=winner.requester_id,
            queue_position=queue_position,
            reason=f"排队等待：位置{queue_position}",
            resolution_time=time.time() - start_time,
        )

    def get_pending_conflicts(self) -> Dict[str, List[ConflictRequest]]:
        """获取所有待解决冲突"""
        return dict(self._pending_conflicts)

    def get_resolution_history(self, limit: int = 10) -> List[ConflictResolution]:
        """获取解决历史"""
        return self._resolution_history[-limit:]

    def on_resolve(self, callback: Callable):
        """注册冲突解决回调"""
        self._on_resolve_callbacks.append(callback)

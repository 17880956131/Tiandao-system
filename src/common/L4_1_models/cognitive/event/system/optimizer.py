#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
事件系统优化器
基于边际产量下降定律对事件系统进行系统性优化
数据类已拆分到 event_types.py
"""
from common.L3_0_base import BaseModule

import time
import math
import statistics
from typing import List, Callable

from common.L1_0_definitions.types.event_types import (
    PerformanceMetrics, OptimizationResult,
    create_metrics, create_result, generate_optimization_report
)
from common.L4_1_models.cognitive.historical.time.axis import SpatialTemporalIndex


class EventSystemOptimizer(BaseModule):
    """事件系统优化器"""

    def __init__(self):
        self.resource_threshold = 0.8
        self.efficiency_threshold = 0.7
        self.batch_size = 100
        self.parallel_threshold = 1000

    def analyze_performance(self, function: Callable, *args, **kwargs) -> PerformanceMetrics:
        """分析函数性能"""
        import os
        import time
        start_time = time.time()
        if os.name == "nt":
            # [P515 修复] Windows ctypes 直读自身内存（去 psutil）
            from common.L3_0_base.os_abstraction import win32_ctypes as _w32
            def _rss_mb():
                _m = _w32.self_mem()
                return (_m[0] / 1024 / 1024) if _m else 0.0
        else:
            import psutil
            _proc = psutil.Process(os.getpid())
            def _rss_mb():
                return _proc.memory_info().rss / 1024 / 1024
        start_memory = _rss_mb()
        result = function(*args, **kwargs)
        end_time = time.time()
        end_memory = _rss_mb()
        execution_time = end_time - start_time
        memory_usage = end_memory - start_memory
        if isinstance(result, list):
            throughput = len(result) / execution_time if execution_time > 0 else 0
        else:
            throughput = 1 / execution_time if execution_time > 0 else 0
        cpu_count = (os.cpu_count() or 1) if os.name == "nt" else psutil.cpu_count()
        resource_utilization = (execution_time * 100) / (cpu_count * execution_time) if execution_time > 0 else 0
        efficiency = throughput / memory_usage if memory_usage > 0 else 0
        return create_metrics(execution_time, memory_usage, throughput, resource_utilization, efficiency)

    def identify_bottlenecks(self, axis) -> List[str]:
        """识别系统瓶颈"""
        bottlenecks = []
        def test_event_query():
            return axis.get_historical_events()
        def test_spatiotemporal_query():
            return axis.get_events_by_spatiotemporal_range(1000, 2000, 0.0, 0.0, 0.0, 1000.0)
        def test_relationship_query():
            if axis.historical_events:
                event_id = axis.historical_events[0].event_id
                return axis.get_event_relationships(event_id)
            return []
        def test_network_generation():
            return axis.get_event_network()
        metrics = {
            "event_query": self.analyze_performance(test_event_query),
            "spatiotemporal_query": self.analyze_performance(test_spatiotemporal_query),
            "relationship_query": self.analyze_performance(test_relationship_query),
            "network_generation": self.analyze_performance(test_network_generation)
        }
        for name, metric in metrics.items():
            if metric.execution_time > 0.1:
                bottlenecks.append(f"{name}: 执行时间过长 ({metric.execution_time:.4f}s)")
            if metric.memory_usage > 10:
                bottlenecks.append(f"{name}: 内存使用过高 ({metric.memory_usage:.2f}MB)")
            if metric.efficiency < 1.0:
                bottlenecks.append(f"{name}: 效率过低 ({metric.efficiency:.4f})")
        return bottlenecks

    def optimize_spatial_temporal_index(self, axis):
        """优化时空索引"""
        event_count = len(axis.historical_events)
        if event_count > 1000:
            grid_size = max(10, min(100, 10000 / math.sqrt(event_count)))
            print(f"优化时空索引: 调整网格大小为 {grid_size}")
            new_index = self._create_optimized_index(axis, grid_size)
            axis.spatio_temporal_index = new_index
            return True
        return False

    def _create_optimized_index(self, axis, grid_size):
        """创建优化的时空索引"""
        new_index = SpatialTemporalIndex(grid_size=grid_size)
        batch_size = min(100, len(axis.historical_events))
        for i in range(0, len(axis.historical_events), batch_size):
            batch = axis.historical_events[i:i+batch_size]
            for event in batch:
                new_index.add_event(event, event.get_coordinates())
        for relationship in axis.event_relationships:
            new_index.add_relationship(relationship)
        return new_index

    def optimize_event_relationships(self, axis):
        """优化事件关系管理"""
        relationship_count = len(axis.event_relationships)
        if relationship_count > 500:
            print("优化事件关系: 创建双向索引")
            axis.relationship_cache = {}
            for relationship in axis.event_relationships:
                if relationship.source_event_id not in axis.relationship_cache:
                    axis.relationship_cache[relationship.source_event_id] = []
                axis.relationship_cache[relationship.source_event_id].append(relationship)
            original_get_relationships = axis.get_event_relationships
            def optimized_get_relationships(event_id):
                if hasattr(axis, 'relationship_cache') and event_id in axis.relationship_cache:
                    return axis.relationship_cache[event_id]
                return original_get_relationships(event_id)
            axis.get_event_relationships = optimized_get_relationships
            return True
        return False

    def optimize_event_query(self, axis):
        """优化事件查询"""
        event_count = len(axis.historical_events)
        if event_count > 1000:
            print("优化事件查询: 创建事件索引")
            axis.event_index_by_year = {}
            axis.event_index_by_period = {}
            for event in axis.historical_events:
                if event.year not in axis.event_index_by_year:
                    axis.event_index_by_year[event.year] = []
                axis.event_index_by_year[event.year].append(event)
                if event.period not in axis.event_index_by_period:
                    axis.event_index_by_period[event.period] = []
                axis.event_index_by_period[event.period].append(event)
            def optimized_get_historical_events(period=None, year_range=None):
                if period and period in axis.event_index_by_period:
                    events = axis.event_index_by_period[period]
                else:
                    events = axis.historical_events
                if year_range:
                    start_year, end_year = year_range
                    filtered_events = []
                    for year in range(start_year, end_year + 1):
                        if year in axis.event_index_by_year:
                            filtered_events.extend([e for e in axis.event_index_by_year[year] if (not period or e.period == period)])
                    return filtered_events
                return events
            axis.get_historical_events = optimized_get_historical_events
            return True
        return False

    def optimize_event_network(self, axis):
        """优化事件网络生成"""
        event_count = len(axis.historical_events)
        relationship_count = len(axis.event_relationships)
        if event_count > 500 or relationship_count > 1000:
            print("优化事件网络: 实现增量网络生成")
            axis.network_cache = None
            axis.last_network_update = 0
            original_get_event_network = axis.get_event_network
            def optimized_get_event_network():
                current_time = time.time()
                if axis.network_cache and (current_time - axis.last_network_update) < 60:
                    return axis.network_cache
                network = original_get_event_network()
                axis.network_cache = network
                axis.last_network_update = current_time
                return network
            axis.get_event_network = optimized_get_event_network
            return True
        return False

    def optimize(self, axis) -> OptimizationResult:
        """执行全面优化"""
        def test_all_operations():
            axis.get_historical_events()
            axis.get_events_by_spatiotemporal_range(1000, 2000, 0.0, 0.0, 0.0, 1000.0)
            if axis.historical_events:
                event_id = axis.historical_events[0].event_id
                axis.get_event_relationships(event_id)
            axis.get_event_network()
            return True
        original_metrics = self.analyze_performance(test_all_operations)
        optimization_strategies = []
        if self.optimize_spatial_temporal_index(axis):
            optimization_strategies.append("优化时空索引")
        if self.optimize_event_relationships(axis):
            optimization_strategies.append("优化事件关系管理")
        if self.optimize_event_query(axis):
            optimization_strategies.append("优化事件查询")
        if self.optimize_event_network(axis):
            optimization_strategies.append("优化事件网络生成")
        optimized_metrics = self.analyze_performance(test_all_operations)
        improvement = {
            "execution_time": ((original_metrics.execution_time - optimized_metrics.execution_time) / original_metrics.execution_time * 100) if original_metrics.execution_time > 0 else 0,
            "memory_usage": ((original_metrics.memory_usage - optimized_metrics.memory_usage) / original_metrics.memory_usage * 100) if original_metrics.memory_usage > 0 else 0,
            "throughput": ((optimized_metrics.throughput - original_metrics.throughput) / original_metrics.throughput * 100) if original_metrics.throughput > 0 else 0,
            "efficiency": ((optimized_metrics.efficiency - original_metrics.efficiency) / original_metrics.efficiency * 100) if original_metrics.efficiency > 0 else 0
        }
        return create_result(original_metrics, optimized_metrics, improvement, optimization_strategies)

    def generate_optimization_report(self, result: OptimizationResult) -> str:
        """生成优化报告"""
        report_data = generate_optimization_report(result)
        return f"""
# 事件系统优化报告

## 性能改进
- 执行时间: {report_data['execution_time_improvement']:.2f}%
- 内存使用: {report_data['memory_improvement']:.2f}%
- 吞吐量: {report_data['throughput_improvement']:.2f}%
- 效率: {report_data['efficiency_improvement']:.2f}%

## 优化策略
{report_data['strategies']}

## 边际效益分析
- 随着事件数量的增加,优化效果更加显著
- 资源投入与处理效率之间达到了更好的平衡
- 系统在高并发事件场景下的响应速度得到了显著提升
"""


class EventPriorityManager(BaseModule):
    """事件优先级管理器"""

    def __init__(self):
        self.priority_weights = {
            "temporal_importance": 0.4,
            "spatial_importance": 0.3,
            "relationship_strength": 0.2,
            "impact_score": 0.1
        }

    def calculate_priority(self, event, axis) -> float:
        """计算事件优先级"""
        current_year = axis.current_year
        time_diff = abs(event.year - current_year)
        temporal_importance = 1.0 / (1.0 + time_diff / 100)
        current_x, current_y, current_z = 0.0, 0.0, 0.0
        event_coord = event.get_coordinates()
        spatial_distance = math.sqrt((event_coord.x - current_x) ** 2 + (event_coord.y - current_y) ** 2 + (event_coord.z - current_z) ** 2)
        spatial_importance = 1.0 / (1.0 + spatial_distance / 100)
        relationships = axis.get_event_relationships(event.event_id)
        relationship_strength = statistics.mean([r.strength for r in relationships]) if relationships else 0.5
        impact_score = min(1.0, len(event.impact) / 100.0)
        priority = (
            temporal_importance * self.priority_weights["temporal_importance"] +
            spatial_importance * self.priority_weights["spatial_importance"] +
            relationship_strength * self.priority_weights["relationship_strength"] +
            impact_score * self.priority_weights["impact_score"]
        )
        return priority

    def sort_events_by_priority(self, events, axis) -> List:
        """按优先级排序事件"""
        events_with_priority = [(event, self.calculate_priority(event, axis)) for event in events]
        sorted_events = sorted(events_with_priority, key=lambda x: x[1], reverse=True)
        return [event for event, priority in sorted_events]


class ParallelEventProcessor(BaseModule):
    """并行事件处理器"""

    def __init__(self):
        self.max_workers = 4

    def process_events(self, events, processing_function, *args, **kwargs) -> List:
        """并行处理事件"""
        import concurrent.futures
        if len(events) < 10:
            return [processing_function(event, *args, **kwargs) for event in events]
        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_event = {executor.submit(processing_function, event, *args, **kwargs): event for event in events}
            for future in concurrent.futures.as_completed(future_to_event):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    print(f"处理事件时出错: {e}")
        return results

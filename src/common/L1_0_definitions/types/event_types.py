# -*- coding: utf-8 -*-
"""事件系统优化器类型定义"""

from dataclasses import dataclass
from typing import Dict, List, Any


@dataclass
class PerformanceMetrics:
    """性能指标"""
    execution_time: float
    memory_usage: float
    throughput: float
    resource_utilization: float
    efficiency: float


@dataclass
class OptimizationResult:
    """优化结果"""
    original_metrics: 'PerformanceMetrics'
    optimized_metrics: 'PerformanceMetrics'
    improvement: Dict[str, float]
    optimization_strategies: List[str]


@dataclass
class OptimizationConfig:
    """优化配置"""
    resource_threshold: float = 0.8
    efficiency_threshold: float = 0.7
    batch_size: int = 100
    parallel_threshold: int = 1000


@dataclass
class BottleneckReport:
    """瓶颈报告"""
    bottleneck_type: str
    severity: str
    description: str
    recommendation: str


def create_metrics(execution_time: float, memory_usage: float,
                   throughput: float, resource_utilization: float,
                   efficiency: float) -> PerformanceMetrics:
    """创建性能指标"""
    return PerformanceMetrics(
        execution_time=execution_time,
        memory_usage=memory_usage,
        throughput=throughput,
        resource_utilization=resource_utilization,
        efficiency=efficiency
    )


def create_result(original: PerformanceMetrics, optimized: PerformanceMetrics,
                  improvement: Dict[str, float],
                  strategies: List[str]) -> OptimizationResult:
    """创建优化结果"""
    return OptimizationResult(
        original_metrics=original,
        optimized_metrics=optimized,
        improvement=improvement,
        optimization_strategies=strategies
    )


def generate_optimization_report(result: OptimizationResult) -> Dict[str, Any]:
    """生成优化报告"""
    return {
        'execution_time_improvement': result.improvement.get("execution_time", 0),
        'memory_improvement': result.improvement.get("memory_usage", 0),
        'throughput_improvement': result.improvement.get("throughput", 0),
        'efficiency_improvement': result.improvement.get("efficiency", 0),
        'strategies': "\n".join([f"- {s}" for s in result.optimization_strategies])
    }

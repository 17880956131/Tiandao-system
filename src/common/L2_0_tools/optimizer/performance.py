# -*- coding: utf-8 -*-
"""性能优化器模块 - Performance Optimizer"""

import time
from typing import Dict, Any, Callable, List
from functools import wraps
import cProfile
import pstats
import io


from common.L2_0_tools.tools_core.tool_base import ToolBase
class PerformanceOptimizer(ToolBase):
    """性能优化器:监控和优化系统性能"""

    def __init__(self):
        self.metrics = {}
        self.optimization_rules = []
        self.pr = cProfile.Profile()
        self._is_profiling = False
        self.profile_count = 0
        self.max_profiles = 10
        self.profile_history = []

    def start_profiling(self):
        """启动性能分析"""
        if not self._is_profiling:
            self.pr.enable()
            self._is_profiling = True

    def stop_profiling(self) -> Dict[str, Any]:
        """停止性能分析"""
        if self._is_profiling:
            self.pr.disable()
            self._is_profiling = False

            self.profile_count += 1
            if self.profile_count > self.max_profiles:
                self.profile_history.pop(0)
                self.profile_count -= 1

            stream = io.StringIO()
            ps = pstats.Stats(self.pr, stream=stream).sort_stats('cumulative')
            ps.print_stats(20)

            return {
                'count': self.profile_count,
                'stats': stream.getvalue()
            }
        return {}

    def add_optimization_rule(self, rule_name: str, condition: Callable,
                              action: Callable):
        """添加优化规则"""
        self.optimization_rules.append({
            'name': rule_name,
            'condition': condition,
            'action': action,
        })

    def apply_optimizations(self):
        """应用所有优化规则"""
        results = []
        for rule in self.optimization_rules:
            try:
                if rule['condition']():
                    rule['action']()
                    results.append({'rule': rule['name'], 'status': 'applied'})
            except Exception as e:
                results.append({
                    'rule': rule['name'],
                    'status': 'failed',
                    'error': str(e)
                })
        return results

    def measure(self, func_name: str = None):
        """装饰器:测量函数执行性能""",
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                name = func_name or func.__name__
                start_time = time.perf_counter()
                try:
                    result = func(*args, **kwargs)
                    success = True
                except Exception:
                    result = None
                    success = False
                    raise
                finally:
                    elapsed = time.perf_counter() - start_time
                    self._record_metric(name, elapsed, success)
                return result
            return wrapper
        return decorator

    def _record_metric(self, func_name: str, elapsed: float, success: bool):
        """记录性能指标"""
        if func_name not in self.metrics:
            self.metrics[func_name] = {
                'count': 0,
                'total_time': 0.0,
                'min_time': float('inf'),
                'max_time': 0.0,
                'failures': 0,
            }

        m = self.metrics[func_name]
        m['count'] += 1
        m['total_time'] += elapsed
        m['min_time'] = min(m['min_time'], elapsed)
        m['max_time'] = max(m['max_time'], elapsed)
        if not success:
            m['failures'] += 1

    def get_metrics(self) -> Dict[str, Any]:
        """获取性能指标"""
        result = {}
        for func_name, m in self.metrics.items():
            if m['count'] > 0:
                result[func_name] = {
                    'count': m['count'],
                    'avg_time': m['total_time'] / m['count'],
                    'min_time': m['min_time'],
                    'max_time': m['max_time'],
                    'failures': m['failures'],
                }
        return result

    def reset_metrics(self):
        """重置性能指标"""
        self.metrics.clear()

    def suggest_optimizations(self) -> List[Dict[str, Any]]:
        """建议优化方案"""
        suggestions = []
        metrics = self.get_metrics()

        for func_name, m in metrics.items():
            if m['avg_time'] > 1.0:
                suggestions.append({
                    'function': func_name,
                    'avg_time': m['avg_time'],
                    'suggestion': '考虑使用缓存或异步处理',
                })
            if m['failures'] > 0:
                suggestions.append({
                    'function': func_name,
                    'failures': m['failures'],
                    'suggestion': '检查错误处理逻辑',
                })

        return suggestions

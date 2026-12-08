# -*- coding: utf-8 -*-
"""元认知监控 Mixin — 认知模块监控、全局监控循环、动态调节"""

import time
import asyncio
from typing import Dict, Any, List


from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)
class MonitoringMixin(BaseModule):
    """监控能力 — 模块监控 + 全局异步监控循环 + 动态调节"""

    def monitor_cognitive_modules(self, module_states: Dict[str, Any]) -> Dict[str, Any]:
        """监控认知模块状态"""
        monitoring_results = {
            'modules_monitored': list(module_states.keys()),
            'timestamp': time.time(), 'issues_detected': []}
        for module_name, module_state in module_states.items():
            if module_name == 'memory_system':
                if module_state and 'memory_stats' in module_state:
                    memory_stats = module_state['memory_stats']
                    if memory_stats.get('semantic', {}).get('count', 0) == 0:
                        monitoring_results['issues_detected'].append({
                            'module': module_name, 'issue': '语义记忆为空', 'severity': 0.5})
            elif module_name == 'self_model':
                if module_state and 'self_evaluation' in module_state:
                    self_eval = module_state['self_evaluation']
                    if self_eval.get('system_health', 1.0) < 0.6:
                        monitoring_results['issues_detected'].append({
                            'module': module_name, 'issue': '系统健康度低', 'severity': 0.7})
        return monitoring_results

    def generate_regulation_actions(self, monitoring_results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """生成调节指令"""
        actions = []
        for issue in monitoring_results.get('issues_detected', []):
            if issue['severity'] > 0.6:
                actions.append({'type': 'memory_cleanup', 'module': issue['module'],
                                'description': f"处理{issue['module']}的{issue['issue']}问题"})
            elif issue['severity'] > 0.4:
                actions.append({'type': 'knowledge_consolidation', 'module': issue['module'],
                                'description': f"优化{issue['module']}的性能"})
        return actions

    async def start_global_monitoring(self):
        """启动全局元认知监控"""
        if not self.monitoring_enabled:
            self.monitoring_enabled = True
            self.monitoring_task = asyncio.create_task(self._monitoring_loop())

    async def stop_global_monitoring(self):
        """停止全局元认知监控"""
        if self.monitoring_enabled and self.monitoring_task:
            self.monitoring_enabled = False
            self.monitoring_task.cancel()
            try:
                await self.monitoring_task
            except asyncio.CancelledError as e:
                _logger.warning("stop_global_monitoring 执行失败: %s", e)
            self.monitoring_task = None

    async def dynamic_adjustment(self, component_name: str, adjustments: Dict[str, Any]) -> Dict[str, Any]:
        """动态调节组件参数"""
        try:
            if component_name not in self.component_states:
                return {'success': False, 'error': f'组件不存在 {component_name}'}
            component_state = self.component_states[component_name]['state']
            component_state.update(adjustments)
            self.sync_component_state(component_name, component_state)
            return {'success': True, 'component': component_name,
                    'adjustments': adjustments, 'timestamp': time.time()}
        except Exception as e:
            return {'success': False, 'error': str(e)}

    async def _monitoring_loop(self):
        """监控循环"""
        try:
            while self.monitoring_enabled:
                await self._perform_global_evaluation()
                await self._check_adaptation_needs()
                await asyncio.sleep(5.0)
        except asyncio.CancelledError as e:
            _logger.warning("_monitoring_loop 执行失败: %s", e)
        except Exception as e:
            print(f"元认知监控循环错误: {str(e)}")

    async def _perform_global_evaluation(self):
        """执行全局评估"""
        component_healths = []
        for component_name, component_info in self.component_states.items():
            component_state = component_info['state']
            health_score = component_state.get('health_score', 0.5)
            component_healths.append(health_score)
        if component_healths:
            avg_health = sum(component_healths) / len(component_healths)
            self.system_state['system_health'] = avg_health
        recent_evaluations = self.get_self_evaluations(limit=5)
        if recent_evaluations:
            avg_lr = sum(eval.performance_metrics.get('learning_rate', 0)
                         for eval in recent_evaluations) / len(recent_evaluations)
            self.system_state['learning_rate'] = avg_lr

    async def _check_adaptation_needs(self):
        """检查适应需求并执行调节"""
        if self.system_state.get('efficiency', 1.0) < 0.6:
            await self.dynamic_adjustment('parallel_coordinator', {
                'max_concurrent_tasks': 8, 'priority_adjustment': True})
        if self.system_state.get('safety_level', 1.0) < 0.5:
            await self.dynamic_adjustment('rule_engine', {
                'strict_mode': True, 'additional_safety_checks': True})
        if self.system_state.get('adaptability_score', 1.0) < 0.4:
            await self.dynamic_adjustment('cognitive_core', {
                'learning_rate': 0.2, 'exploration_rate': 0.3})
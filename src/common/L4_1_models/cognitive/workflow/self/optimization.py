# -*- coding: utf-8 -*-
"""
workflow_self_optimization.py
从成功操作中提炼逻辑数据，优化执行参数
"""


import numpy as np
import json
import time
import hashlib
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime


# ==================== 1. 工作流成功记录 ====================

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.cognitive.workflow_optimization_types import OptimizedParameters
import logging
_logger = logging.getLogger(__name__)

@dataclass
class WorkflowSuccessRecord:
    """
    工作流成功记录
    记录一次成功操作的所有参数和上下文
    """
    record_id: str
    workflow_name: str
    workflow_type: str
    timestamp: float
    datetime_str: str
    
    # 输入参数
    input_params: Dict[str, Any]
    
    # 执行过程
    execution_steps: List[Dict[str, Any]]
    step_durations: List[float]
    total_duration_ms: float
    
    # 结果
    output: Dict[str, Any]
    success_score: float  # 0-1，成功质量评分
    
    # 环境上下文
    context: Dict[str, Any]
    consciousness_state: Dict[str, Any]  # 当时的意识状态
    
    # 提炼的逻辑数据
    extracted_logic: Dict[str, Any] = field(default_factory=dict)
    key_patterns: Dict[str, Any] = field(default_factory=dict)
    
    def compute_checksum(self) -> str:
        data = f"{self.record_id}{self.workflow_name}{self.timestamp}"
        return hashlib.sha256(data.encode()).hexdigest()[:16]


# ==================== 2. 逻辑数据提炼器 ====================

class LogicExtractor(BaseModule):
    """
    从成功操作中提炼逻辑数据
    """
    
    def __init__(self):
        self.extracted_patterns = {}
        self.parameter_importance = {}
    
    def extract(self, record: WorkflowSuccessRecord) -> Dict[str, Any]:
        """
        从成功记录中提炼逻辑
        """
        extracted = {
            'parameter_combinations': self._extract_param_combinations(record),
            'step_sequences': self._extract_step_sequences(record),
            'timing_patterns': self._extract_timing_patterns(record),
            'context_conditions': self._extract_context_conditions(record),
            'success_factors': self._compute_success_factors(record),
            'parameter_sensitivity': self._compute_parameter_sensitivity(record)
        }
        
        record.extracted_logic = extracted
        return extracted
    
    def _extract_param_combinations(self, record: WorkflowSuccessRecord) -> Dict:
        """提取有效的参数组合"""
        combinations = {}
        
        # 对于单个记录，我们只需要记录值信息
        for key, value in record.input_params.items():
            # 对于不可哈希类型，转换为字符串表示
            if isinstance(value, (list, dict, set)):
                import json
                try:
                    str_value = json.dumps(value, ensure_ascii=False)
                except Exception as e:
                    _logger.warning("_extract_param_combinations 执行失败: %s", e)
                    str_value = repr(value)
                combinations[key] = {
                    'value_type': type(value).__name__,
                    'value_str': str_value,
                    'value': value
                }
            else:
                combinations[key] = {
                    'value_type': type(value).__name__,
                    'value': value
                }
        
        return combinations
    
    def _extract_step_sequences(self, record: WorkflowSuccessRecord) -> Dict:
        """提取有效的步骤序列"""
        steps = record.execution_steps
        
        if len(steps) < 2:
            return {}
        
        # 提取步骤序列模式
        step_names = [s.get('name', s.get('type', 'unknown')) for s in steps]
        [s.get('type', 'unknown') for s in steps]
        
        # 序列指纹
        sequence_fingerprint = '→'.join(step_names)
        
        # 步骤依赖关系
        dependencies = []
        for i in range(len(steps) - 1):
            dependencies.append({
                'from': step_names[i],
                'to': step_names[i+1],
                'frequency': 1
            })
        
        return {
            'sequence': step_names,
            'fingerprint': sequence_fingerprint,
            'dependencies': dependencies,
            'length': len(steps)
        }
    
    def _extract_timing_patterns(self, record: WorkflowSuccessRecord) -> Dict:
        """提取时间模式"""
        durations = record.step_durations
        
        if not durations:
            return {}
        
        return {
            'total_ms': record.total_duration_ms,
            'step_avg_ms': float(np.mean(durations)),
            'step_std_ms': float(np.std(durations)),
            'fastest_step_ms': float(np.min(durations)),
            'slowest_step_ms': float(np.max(durations)),
            'bottleneck_step': int(np.argmax(durations)) if durations else -1
        }
    
    def _extract_context_conditions(self, record: WorkflowSuccessRecord) -> Dict:
        """提取有效的上下文条件"""
        context = record.context
        consciousness = record.consciousness_state
        
        conditions = {}
        
        # 意识状态条件
        if consciousness:
            conditions['consciousness_energy'] = consciousness.get('energy', 0.5)
            conditions['consciousness_entropy'] = consciousness.get('entropy', 0.5)
        
        # 环境条件
        conditions.update(context)
        
        return conditions
    
    def _compute_success_factors(self, record: WorkflowSuccessRecord) -> Dict:
        """计算成功因素权重"""
        factors = {}
        
        # 参数数量 vs 成功率
        param_count = len(record.input_params)
        factors['param_count_efficiency'] = 1.0 / (1.0 + param_count * 0.1)
        
        # 步骤效率
        step_count = len(record.execution_steps)
        factors['step_efficiency'] = 1.0 / (1.0 + step_count * 0.05)
        
        # 时间效率
        if record.total_duration_ms > 0:
            factors['time_efficiency'] = 1.0 / (1.0 + record.total_duration_ms / 1000)
        else:
            factors['time_efficiency'] = 0.5
        
        # 综合因素
        factors['overall'] = float(np.mean(list(factors.values())))
        
        return factors
    
    def _compute_parameter_sensitivity(self, record: WorkflowSuccessRecord) -> Dict:
        """计算参数敏感性"""
        sensitivity = {}
        
        for key, value in record.input_params.items():
            # 根据参数类型估算敏感性
            if isinstance(value, (int, float)):
                # 数值参数：值的大小可能影响结果
                sensitivity[key] = min(1.0, abs(value) / 10.0)
            elif isinstance(value, str):
                # 字符串参数：长度可能影响
                sensitivity[key] = min(1.0, len(value) / 100.0)
            elif isinstance(value, list):
                sensitivity[key] = min(1.0, len(value) / 20.0)
            else:
                sensitivity[key] = 0.5
        
        return sensitivity


# ==================== 3. 执行参数优化器 ====================

class ParameterOptimizer(BaseModule):
    """
    执行参数优化器
    基于成功记录优化参数
    """
    
    def __init__(self):
        self.optimized_params: Dict[str, OptimizedParameters] = {}
        self.param_history: Dict[str, List[Dict]] = {}
        self.optimization_log: List[Dict] = []
        
        # 优化策略权重
        self.strategy_weights = {
            'frequency': 0.3,      # 高频参数
            'recent': 0.25,        # 最近成功
            'stability': 0.2,      # 稳定性
            'efficiency': 0.25     # 效率
        }
    
    def optimize(self, records: List[WorkflowSuccessRecord]) -> Dict[str, OptimizedParameters]:
        """
        优化所有工作流的参数
        """
        # 按工作流分组
        by_workflow = {}
        for record in records:
            if record.workflow_name not in by_workflow:
                by_workflow[record.workflow_name] = []
            by_workflow[record.workflow_name].append(record)
        
        # 逐工作流优化
        for workflow_name, workflow_records in by_workflow.items():
            self._optimize_workflow(workflow_name, workflow_records)
        
        return self.optimized_params
    
    def _optimize_workflow(self, workflow_name: str, records: List[WorkflowSuccessRecord]):
        """
        优化单个工作流的参数
        """
        if not records:
            return
        
        # 1. 聚合所有参数
        all_params = {}
        param_weights = {}
        
        for record in records:
            for key, value in record.input_params.items():
                if key not in all_params:
                    all_params[key] = []
                    param_weights[key] = []
                
                all_params[key].append(value)
                
                # 计算权重（基于成功分数和时效性）
                recency_weight = np.exp(-(time.time() - record.timestamp) / 86400)  # 1天衰减
                weight = record.success_score * recency_weight
                param_weights[key].append(weight)
        
        # 2. 计算优化值
        optimized = {}
        confidence_scores = {}
        
        for key, values in all_params.items():
            weights = param_weights[key]
            
            if not values:
                continue
            
            # 根据参数类型选择优化策略
            first_val = values[0]
            
            if isinstance(first_val, (int, float)):
                # 数值参数：加权平均
                total_weight = sum(weights)
                if total_weight > 0:
                    weighted_sum = sum(v * w for v, w in zip(values, weights))
                    optimized[key] = weighted_sum / total_weight
                else:
                    optimized[key] = float(np.mean(values))
                
                # 置信度：基于值的稳定性
                value_std = float(np.std(values)) if len(values) > 1 else 0
                confidence_scores[key] = 1.0 / (1.0 + value_std)
                
            elif isinstance(first_val, str):
                # 字符串参数：选择最常出现的
                from collections import Counter
                weighted_counts = {}
                for v, w in zip(values, weights):
                    if v not in weighted_counts:
                        weighted_counts[v] = 0
                    weighted_counts[v] += w
                
                if weighted_counts:
                    optimized[key] = max(weighted_counts, key=weighted_counts.get)
                    confidence_scores[key] = weighted_counts[optimized[key]] / sum(weighted_counts.values())
                else:
                    optimized[key] = first_val
                    confidence_scores[key] = 0.5
                    
            elif isinstance(first_val, bool):
                # 布尔参数：多数决
                true_count = sum(1 for v, w in zip(values, weights) if v)
                false_count = len(values) - true_count
                optimized[key] = true_count > false_count
                confidence_scores[key] = max(true_count, false_count) / len(values)
                
            elif isinstance(first_val, list):
                # 列表参数：取最常见的模式
                from collections import Counter
                str_values = [json.dumps(v) for v in values]
                counter = Counter(str_values)
                optimized[key] = json.loads(counter.most_common(1)[0][0])
                confidence_scores[key] = counter.most_common(1)[0][1] / len(values)
                
            else:
                # 其他类型：取第一个
                optimized[key] = first_val
                confidence_scores[key] = 0.3
        
        # 3. 计算整体置信度
        overall_confidence = float(np.mean(list(confidence_scores.values()))) if confidence_scores else 0.5
        
        # 4. 版本号
        if workflow_name in self.optimized_params:
            version = self.optimized_params[workflow_name].version + 1
        else:
            version = 1
        
        # 5. 保存优化结果
        self.optimized_params[workflow_name] = OptimizedParameters(
            workflow_name=workflow_name,
            parameters=optimized,
            confidence=overall_confidence,
            source_records=[r.record_id for r in records[-10:]],
            optimized_at=time.time(),
            version=version
        )
        
        # 记录历史
        self.optimization_log.append({
            'workflow': workflow_name,
            'version': version,
            'confidence': overall_confidence,
            'param_count': len(optimized),
            'timestamp': time.time()
        })
    
    def get_optimized_params(self, workflow_name: str) -> Optional[OptimizedParameters]:
        """获取优化后的参数"""
        return self.optimized_params.get(workflow_name)
    
    def apply_to_workflow(self, workflow_name: str, base_params: Dict) -> Dict:
        """
        将优化参数应用到工作流
        合并优化参数与基础参数
        """
        optimized = self.get_optimized_params(workflow_name)
        if not optimized:
            return base_params
        
        result = base_params.copy()
        result.update(optimized.parameters)
        
        return result
    
    def get_optimization_report(self) -> Dict:
        """获取优化报告"""
        return {
            'optimized_workflows': len(self.optimized_params),
            'workflows': [
                {
                    'name': w,
                    'version': p.version,
                    'confidence': p.confidence,
                    'param_count': len(p.parameters),
                    'optimized_at': p.optimized_at
                }
                for w, p in self.optimized_params.items()
            ],
            'optimization_history': self.optimization_log[-20:]
        }


# ==================== 4. 工作流执行器（自优化版） ====================

class SelfOptimizingWorkflowExecutor(BaseModule):
    """
    自优化工作流执行器
    记录成功操作，自动优化参数
    """
    
    def __init__(self):
        self.success_records: List[WorkflowSuccessRecord] = []
        self.failure_records: List[Dict] = []
        
        self.logic_extractor = LogicExtractor()
        self.parameter_optimizer = ParameterOptimizer()
        
        self.record_limit = 1000
        self.auto_optimize_threshold = 10  # 每10次成功触发优化
        
        self.execution_count = 0
        self.success_count = 0
        
        print("🚀 自优化工作流执行器初始化")
    
    def execute(self, workflow_name: str, params: Dict, 
                context: Dict = None, consciousness_state: Dict = None) -> Dict:
        """
        执行工作流（带自优化）
        """
        start_time = time.time()
        self.execution_count += 1
        
        # 应用优化参数
        optimized_params = self.parameter_optimizer.apply_to_workflow(workflow_name, params)
        
        # 模拟执行（实际应调用真实工作流）
        result, steps, step_durations = self._simulate_execution(
            workflow_name, optimized_params, context
        )
        
        total_duration = (time.time() - start_time) * 1000
        
        # 计算成功分数
        success_score = self._compute_success_score(result)
        
        if success_score > 0.7:
            self.success_count += 1
            
            # 记录成功
            record = WorkflowSuccessRecord(
                record_id=self._generate_id(),
                workflow_name=workflow_name,
                workflow_type=self._get_workflow_type(workflow_name),
                timestamp=time.time(),
                datetime_str=datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
                input_params=optimized_params,
                execution_steps=steps,
                step_durations=step_durations,
                total_duration_ms=total_duration,
                output=result,
                success_score=success_score,
                context=context or {},
                consciousness_state=consciousness_state or {}
            )
            
            # 提炼逻辑
            extracted = self.logic_extractor.extract(record)
            record.extracted_logic = extracted
            record.key_patterns = self._extract_key_patterns(extracted)
            
            self.success_records.append(record)
            
            # 自动优化
            if len(self.success_records) % self.auto_optimize_threshold == 0:
                self.optimize()
            
            return {
                'success': True,
                'result': result,
                'optimized_params_used': optimized_params != params,
                'success_score': success_score,
                'record_id': record.record_id,
                'duration_ms': total_duration
            }
        else:
            # 记录失败
            self.failure_records.append({
                'workflow': workflow_name,
                'params': optimized_params,
                'result': result,
                'timestamp': time.time(),
                'success_score': success_score
            })
            
            return {
                'success': False,
                'result': result,
                'success_score': success_score,
                'error': '执行结果未达到成功阈值'
            }
    
    def _simulate_execution(self, workflow_name: str, params: Dict, 
                            context: Dict) -> Tuple[Dict, List[Dict], List[float]]:
        """
        模拟工作流执行
        实际使用时应替换为真实工作流调用
        """
        steps = []
        step_durations = []
        
        # 模拟步骤
        step_names = ['init', 'process', 'validate', 'finalize']
        
        for i, step_name in enumerate(step_names):
            time.time()
            
            # 模拟处理时间
            import random
            duration = random.uniform(10, 50)
            step_durations.append(duration)
            
            steps.append({
                'name': step_name,
                'type': 'step',
                'duration_ms': duration,
                'status': 'success'
            })
            
            time.sleep(duration / 1000)  # 模拟耗时
        
        # 模拟结果
        result = {
            'status': 'success',
            'output': f"执行{workflow_name}完成",
            'params_used': params
        }
        
        return result, steps, step_durations
    
    def _compute_success_score(self, result: Dict) -> float:
        """计算成功分数"""
        if result.get('status') == 'success':
            base_score = 0.8
            # 根据输出质量调整
            if 'output' in result and len(str(result['output'])) > 10:
                base_score += 0.1
            return min(1.0, base_score)
        return 0.0
    
    def _get_workflow_type(self, workflow_name: str) -> str:
        """获取工作流类型"""
        if 'draw' in workflow_name.lower():
            return 'creative'
        elif 'analyze' in workflow_name.lower():
            return 'analytic'
        elif 'process' in workflow_name.lower():
            return 'data'
        else:
            return 'general'
    
    def _extract_key_patterns(self, extracted: Dict) -> Dict:
        """提取关键模式"""
        patterns = {}
        
        # 步骤序列模式
        if 'step_sequences' in extracted:
            seq = extracted['step_sequences']
            patterns['sequence_length'] = seq.get('length', 0)
            patterns['sequence_fingerprint'] = seq.get('fingerprint', '')
        
        # 时间模式
        if 'timing_patterns' in extracted:
            timing = extracted['timing_patterns']
            patterns['efficiency'] = 1.0 / (1.0 + timing.get('total_ms', 1000) / 1000)
        
        return patterns
    
    def _generate_id(self) -> str:
        """生成记录ID"""
        return f"wf_success_{int(time.time()*1000)}_{hashlib.md5(str(time.time()).encode()).hexdigest()[:8]}"
    
    def optimize(self) -> Dict:
        """
        执行优化
        """
        if not self.success_records:
            return {'optimized': False, 'reason': '无成功记录'}
        
        self.parameter_optimizer.optimize(self.success_records)
        
        return {
            'optimized': True,
            'workflows_optimized': len(self.parameter_optimizer.optimized_params),
            'report': self.parameter_optimizer.get_optimization_report()
        }
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        return {
            'total_executions': self.execution_count,
            'success_count': self.success_count,
            'success_rate': self.success_count / max(1, self.execution_count),
            'records_stored': len(self.success_records),
            'failures': len(self.failure_records),
            'optimized_workflows': len(self.parameter_optimizer.optimized_params),
            'last_optimization': self.parameter_optimizer.optimization_log[-1] if self.parameter_optimizer.optimization_log else None
        }
    
    def export_logic_data(self) -> Dict:
        """
        导出提炼的逻辑数据
        """
        logic_data = {
            'workflows': {},
            'patterns': {},
            'optimized_params': {}
        }
        
        for record in self.success_records[-50:]:
            if record.workflow_name not in logic_data['workflows']:
                logic_data['workflows'][record.workflow_name] = []
            
            logic_data['workflows'][record.workflow_name].append({
                'timestamp': record.timestamp,
                'success_score': record.success_score,
                'extracted_logic': record.extracted_logic,
                'key_patterns': record.key_patterns
            })
        
        for wf, params in self.parameter_optimizer.optimized_params.items():
            logic_data['optimized_params'][wf] = {
                'parameters': params.parameters,
                'confidence': params.confidence,
                'version': params.version
            }
        
        return logic_data


# ==================== 5. 使用示例 ====================

if __name__ == "__main__":
    print("=" * 70)
    print("工作流自优化系统 - 从成功操作中提炼逻辑数据")
    print("=" * 70)
    
    # 创建执行器
    executor = SelfOptimizingWorkflowExecutor()
    
    # 模拟多种工作流执行
    print("\n📡 模拟工作流执行...")
    
    workflows = [
        ('draw_workflow', {'concept': '苹果', 'style': '油画', 'size': 512}),
        ('draw_workflow', {'concept': '苹果', 'style': '水彩', 'size': 512}),
        ('analyze_workflow', {'data': [1,2,3,4,5], 'method': 'statistics'}),
        ('draw_workflow', {'concept': '猫', 'style': '素描', 'size': 1024}),
        ('process_workflow', {'operation': 'normalize', 'data': [10,20,30]}),
        ('draw_workflow', {'concept': '苹果', 'style': '油画', 'size': 1024}),
        ('analyze_workflow', {'data': [1,2,3,4,5], 'method': 'trend'}),
        ('draw_workflow', {'concept': '苹果', 'style': '油画', 'size': 512}),
        ('draw_workflow', {'concept': '苹果', 'style': '水彩', 'size': 1024}),
        ('draw_workflow', {'concept': '苹果', 'style': '油画', 'size': 512}),
        ('draw_workflow', {'concept': '苹果', 'style': '油画', 'size': 512}),
        ('draw_workflow', {'concept': '苹果', 'style': '油画', 'size': 512}),
    ]
    
    for i, (wf_name, params) in enumerate(workflows):
        result = executor.execute(wf_name, params)
        if result['success']:
            print(f"   [{i+1}] {wf_name}: 成功 (分数={result['success_score']:.2f}, "
                  f"优化参数={result['optimized_params_used']})")
        else:
            print(f"   [{i+1}] {wf_name}: 失败 (分数={result['success_score']:.2f})")
    
    # 查看统计
    print("\n📊 执行统计:")
    stats = executor.get_statistics()
    print(f"   总执行次数: {stats['total_executions']}")
    print(f"   成功次数: {stats['success_count']}")
    print(f"   成功率: {stats['success_rate']:.2%}")
    print(f"   已优化工作流数: {stats['optimized_workflows']}")
    
    # 查看优化报告
    print("\n🔧 优化报告:")
    report = executor.parameter_optimizer.get_optimization_report()
    for wf in report['workflows']:
        print(f"   {wf['name']}: 版本{wf['version']}, 置信度{wf['confidence']:.2%}, "
              f"参数数{wf['param_count']}")
    
    # 查看优化后的参数
    print("\n⚙️ 优化后的参数:")
    for wf_name in executor.parameter_optimizer.optimized_params:
        params = executor.parameter_optimizer.get_optimized_params(wf_name)
        print(f"   {wf_name}:")
        for key, value in params.parameters.items():
            print(f"      {key}: {value}")
    
    # 导出逻辑数据
    print("\n💾 导出逻辑数据:")
    logic_data = executor.export_logic_data()
    print(f"   工作流数: {len(logic_data['workflows'])}")
    print(f"   优化参数: {len(logic_data['optimized_params'])}")
    
    print("\n✅ 工作流自优化系统演示完成")

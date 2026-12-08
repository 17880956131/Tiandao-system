# -*- coding: utf-8 -*-
# DEPRECATED(Mock): MockCognitiveMatrix 为 __main__ 演示块中的内嵌测试桩，
# 不应随生产模块加载。新代码请使用：common.L4_1_models.matrix.core.CognitiveMatrixCore
# 重导出：common.L4_1_models.matrix.MockCognitiveMatrix → CognitiveMatrixCore
# 整治计划：见 configs/model/wiring/concepts/optimization_cognitive_matrix.yaml
"""
meta_cognition_layer.py
元认知层协调器 - 整合反思算法、深度思考、认知矩阵

架构位置：
┌─────────────────────────────────────────────────────────────────┐
│                      元认知层                                   │
│  ┌─────────────────┐    ┌─────────────────────────────────┐    │
│  │   反思算法      │◄───│       深度思考（推理链）         │    │
│  │  (事后验证)     │    │         (事前推理)              │    │
│  └────────┬────────┘    └───────────────┬─────────────────┘    │
│           │                             │                      │
│           └──────────────┬──────────────┘                      │
│                          ↓                                     │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │              认知矩阵 (意识状态、频率波动)               │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                      执行层                                     │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │           工作流执行器 (自优化版本)                      │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
"""

import numpy as np
import time
import json
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from enum import Enum
from collections import deque

from common.L1_0_definitions.constants.path_constants import REFLECTIONS_DIR
from common.L1_0_definitions.types.cognitive.meta_cognition_types import (
    MetaCognitionState,
    MetaCognitionSnapshot
)


from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)


class MetaCognitionLayer(BaseModule):
    """
    元认知层协调器
    负责协调：反思算法、深度思考、认知矩阵、工作流优化器
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if getattr(self, '_initialized', False):
            return
        self._initialized = True
        self.state = MetaCognitionState.IDLE
        self.snapshots = deque(maxlen=100)
        
        # 组件引用（延迟加载）
        self.reflection_engine = None
        self.deep_thinking = None
        self.cognitive_matrix = None
        self.workflow_optimizer = None
        
        # 性能统计
        self.reasoning_count = 0
        self.reflection_count = 0
        self.optimization_count = 0
        self.total_corrections = 0
        
        # 集成配置
        self.auto_reflect_after_reasoning = True
        self.auto_optimize_after_reflection = True
        self.confidence_threshold = 0.7
        self.reflection_trigger_threshold = 0.5

        # [P450] 认知偏差/自我催眠监测探针（补 P445 G3 断点：元认知随环监测）
        self._bias_probe = None
        self._bias_alerts: List[Dict[str, Any]] = []
        self._init_bias_probe()
        
        print("🧠 元认知层协调器初始化")

    def initialize_components(self, **components):
        """
        初始化组件引用
        :param components: 包含 reflection_engine, deep_thinking, cognitive_matrix, workflow_optimizer
        """
        if 'reflection_engine' in components:
            self.reflection_engine = components['reflection_engine']
        if 'deep_thinking' in components:
            self.deep_thinking = components['deep_thinking']
        if 'cognitive_matrix' in components:
            self.cognitive_matrix = components['cognitive_matrix']
        if 'workflow_optimizer' in components:
            self.workflow_optimizer = components['workflow_optimizer']
        
        print("✅ 元认知层组件初始化完成")

    def get_consciousness_state(self) -> Dict[str, float]:
        """获取当前意识状态"""
        if self.cognitive_matrix:
            return {
                'energy': getattr(self.cognitive_matrix, 'energy', 0.5),
                'entropy': getattr(self.cognitive_matrix, 'entropy', 0.5),
                'attention': getattr(self.cognitive_matrix, 'attention', 0.5)
            }
        return {'energy': 0.5, 'entropy': 0.5, 'attention': 0.5}

    def take_snapshot(self):
        """记录当前元认知状态快照"""
        state = self.get_consciousness_state()
        snapshot = MetaCognitionSnapshot(
            timestamp=time.time(),
            state=self.state,
            consciousness_energy=state['energy'],
            consciousness_entropy=state['entropy'],
            reasoning_confidence=self._get_reasoning_confidence(),
            reflection_count=self.reflection_count,
            optimization_score=self._get_optimization_score()
        )
        self.snapshots.append(snapshot)
        return snapshot

    def _get_reasoning_confidence(self) -> float:
        """获取推理置信度"""
        if self.deep_thinking:
            return getattr(self.deep_thinking, 'confidence', 0.5)
        return 0.5

    def _get_optimization_score(self) -> float:
        """获取优化分数"""
        if self.workflow_optimizer:
            return getattr(self.workflow_optimizer, 'optimization_score', 0.5)
        return 0.5

    def reasoning_with_reflection(self, goal: str, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        完整的推理+反思闭环
        1. 深度思考生成推理链
        2. 执行推理
        3. 反思验证结果
        4. 如果发现问题，修正并重新推理
        """
        self.state = MetaCognitionState.REASONING
        
        # Step 1: 深度思考生成推理链
        reasoning_result = self._perform_deep_thinking(goal, inputs)
        self.reasoning_count += 1
        
        if not reasoning_result.get('success'):
            return reasoning_result
        
        # Step 2: 获取执行结果
        execution_result = reasoning_result.get('execution_result', {})
        expected_output = reasoning_result.get('expected_output')
        actual_output = execution_result.get('output')
        
        # Step 3: 反思验证（如果启用）
        if self.auto_reflect_after_reasoning:
            self.state = MetaCognitionState.REFLECTING
            reflection = self._perform_reflection(
                expected=expected_output,
                actual=actual_output,
                reasoning_chain=reasoning_result.get('reasoning_chain'),
                context=self.get_consciousness_state()
            )
            
            if reflection:
                self.reflection_count += 1
                
                # Step 4: 如果发现问题，修正并重新推理
                if reflection.get('needs_correction'):
                    return self._correct_and_retry(goal, inputs, reflection)
        
        self.state = MetaCognitionState.IDLE
        self.take_snapshot()
        
        return {
            'success': True,
            'reasoning': reasoning_result,
            'reflection': reflection if 'reflection' in locals() else None,
            'final_output': actual_output,
            'meta_state': self.get_meta_state()
        }

    def _perform_deep_thinking(self, goal: str, inputs: Dict) -> Dict:
        """执行深度思考"""
        if not self.deep_thinking:
            return {'success': False, 'error': '深度思考模块未初始化'}
        
        # 调用深度思考模块
        try:
            result = self.deep_thinking.reason(goal, inputs)
            return {
                'success': True,
                'reasoning_chain': result.get('steps', []),
                'expected_output': result.get('expected'),
                'confidence': result.get('confidence', 0.5),
                'execution_result': result.get('execution_result', {})
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}

    def _perform_reflection(self, expected: Any, actual: Any, 
                           reasoning_chain: List[Any], context: Dict) -> Optional[Dict]:
        """执行反思验证"""
        if not self.reflection_engine:
            return None
        
        if expected is None or actual is None:
            return None
        
        # 检测是否需要反思（基于置信度阈值）
        if self._is_confident_enough(expected, actual):
            return None
        
        # 记录执行轨迹到因果图
        step_id = self.reflection_engine.record_execution(
            operation='reasoning',
            inputs=context,
            outputs={'expected': expected, 'actual': actual},
            duration_ms=0
        )
        
        # 执行反思
        reflection = self.reflection_engine.reflect(
            expected=expected,
            actual=actual,
            error_step_id=step_id,
            context={'reasoning_chain': reasoning_chain, **context}
        )
        
        if reflection:
            # 保存反思报告
            md_path = self.reflection_engine.save_reflection_as_md(reflection)
            
            return {
                'reflection_id': reflection.reflection_id,
                'needs_correction': reflection.root_cause.confidence > self.reflection_trigger_threshold,
                'suggestion': reflection.suggestion,
                'root_cause': reflection.root_cause.hypothesis,
                'confidence': reflection.root_cause.confidence,
                'md_report_path': md_path,
                'reasoning_chain_length': len(reasoning_chain)
            }
        
        return None

    def _is_confident_enough(self, expected: Any, actual: Any) -> bool:
        """判断是否足够自信（不需要反思）"""
        # 简化的置信度判断
        if isinstance(expected, dict) and isinstance(actual, dict):
            if expected.get('confidence') and expected['confidence'] > self.confidence_threshold:
                return True
        return False

    def _correct_and_retry(self, goal: str, inputs: Dict, reflection: Dict) -> Dict:
        """根据反思结果修正并重新推理"""
        self.total_corrections += 1
        
        # 根据反思建议调整输入
        adjusted_inputs = self._adjust_inputs_based_on_reflection(inputs, reflection)
        
        # 更新工作流优化器的参数
        if self.workflow_optimizer and self.auto_optimize_after_reflection:
            self.state = MetaCognitionState.OPTIMIZING
            self.workflow_optimizer.optimize_params(
                reflection.get('suggestion', ''),
                adjusted_inputs
            )
            self.optimization_count += 1
        
        # 重新推理
        return self.reasoning_with_reflection(goal, adjusted_inputs)

    def _adjust_inputs_based_on_reflection(self, inputs: Dict, reflection: Dict) -> Dict:
        """根据反思调整输入参数"""
        suggestion = reflection.get('suggestion', '')
        adjusted = inputs.copy()
        
        # 根据建议类型调整
        if '检查输入' in suggestion or '输入数据' in suggestion:
            adjusted['__reflection_adjusted'] = True
            adjusted['__reflection_suggestion'] = suggestion
        
        return adjusted

    def reflect_on_history(self, recent_count: int = 10) -> List[Dict]:
        """对最近的推理历史进行反思"""
        reflections = []
        
        if not self.reflection_engine or not self.reflection_engine.reflection_memory:
            return reflections
        
        recent_memories = self.reflection_engine.reflection_memory[-recent_count:]
        
        for memory in recent_memories:
            reflection = self._perform_reflection(
                expected=memory.error_record.expected,
                actual=memory.error_record.actual,
                reasoning_chain=[],
                context={}
            )
            if reflection:
                reflections.append(reflection)
        
        return reflections

    def integrate_with_knowledge_base(self):
        """将反思结果集成到知识库"""
        if not self.reflection_engine:
            return None
        
        # 导出所有反思记录
        reflections = self.reflection_engine.export_reflections()
        
        # 保存到数据目录（结构化格式供检索）
        import os
        data_path = os.path.join(str(REFLECTIONS_DIR), "reflection_knowledge.json")
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        
        knowledge_entry = {
            'timestamp': time.time(),
            'reflections': reflections,
            'statistics': self.get_meta_state()
        }
        
        with open(data_path, 'w', encoding='utf-8') as f:
            json.dump(knowledge_entry, f, ensure_ascii=False, indent=2)
        
        return data_path

    def _init_bias_probe(self) -> None:
        """[P450] 初始化认知偏差/自我催眠探针（L8 自护：不可用不阻断认知循环）。"""
        try:
            from common.L3_0_base.base.monitor.variants.cognitive_bias_monitor import (
                CognitiveBiasMonitor)
            self._bias_probe = CognitiveBiasMonitor.get_instance()
        except Exception as e:  # noqa: BLE001 — L8
            _logger.debug("_init_bias_probe 执行失败: %s", e)
            self._bias_probe = None

    def _monitor_cognition(self, text: str) -> None:
        """[P450] 元认知随环监测认知偏差/自我催眠，命中累积提醒事件。"""
        if not text or self._bias_probe is None:
            return
        try:
            ev = self._bias_probe.monitor(text=text)
            if ev["detected"]:
                self._bias_alerts.append({
                    "module": "cognitive_bias", "severity": ev["severity"],
                    "issue": ev["issue"], "timestamp": time.time()})
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("_monitor_cognition 执行失败: %s", e)

    def get_monitoring_report(self) -> Dict[str, Any]:
        """[P450] 返回元认知随环监测的认知偏差/自我催眠提醒报告（供调节消费）。"""
        return {
            "bias_alerts": list(self._bias_alerts),
            "bias_alert_count": len(self._bias_alerts),
            "bias_probe_active": self._bias_probe is not None,
        }

    def get_meta_state(self) -> Dict[str, Any]:
        """获取元认知状态汇总"""
        state = self.get_consciousness_state()
        return {
            'state': self.state.value,
            'reasoning_count': self.reasoning_count,
            'reflection_count': self.reflection_count,
            'optimization_count': self.optimization_count,
            'corrections_made': self.total_corrections,
            'consciousness': state,
            'snapshot_count': len(self.snapshots),
            'last_snapshot': self.snapshots[-1].timestamp if self.snapshots else None
        }

    def run_cognitive_cycle(self, sensory_input: np.ndarray, user_input: str = "") -> Dict:
        """
        完整的认知循环
        1. 更新认知矩阵（意识状态）
        2. 生成需求
        3. 执行推理+反思闭环
        4. 存储记忆
        """
        # 更新意识状态
        if self.cognitive_matrix:
            self.cognitive_matrix.update(sensory_input)
        
        # 获取当前状态
        state = self.get_consciousness_state()
        
        # 生成需求（简化版）
        demands = self._generate_demands(state, user_input)
        
        # 对每个需求执行推理+反思
        results = []
        for demand in demands:
            result = self.reasoning_with_reflection(
                goal=demand.get('goal', ''),
                inputs=demand.get('inputs', {})
            )
            results.append(result)
        
        # 存储到记忆系统（如果有）
        self.take_snapshot()

        # [P450] 元认知随环监测认知偏差/自我催眠（补 P445 G3 断点）
        if user_input:
            self._monitor_cognition(user_input)
        for r in results:
            fo = r.get('final_output')
            if isinstance(fo, str):
                self._monitor_cognition(fo)

        return {
            'state': state,
            'demands': demands,
            'results': results,
            'meta_state': self.get_meta_state()
        }

    def _generate_demands(self, state: Dict, user_input: str) -> List[Dict]:
        """生成需求（简化版）"""
        demands = []
        
        if user_input:
            demands.append({
                'type': 'user_request',
                'goal': user_input,
                'urgency': 1.0,
                'inputs': {'user_input': user_input}
            })
        
        if state.get('energy', 0.5) < 0.3:
            demands.append({
                'type': 'exploration',
                'goal': '探索以获取更多信息',
                'urgency': 0.8,
                'inputs': {'energy_level': state['energy']}
            })
        
        return demands


# ==================== 集成示例 ====================
if __name__ == "__main__":
    print("=" * 70)
    print("🧠 元认知层协调器 - 集成演示")
    print("=" * 70)

    # 创建元认知层
    meta_layer = MetaCognitionLayer()
    
    # 创建模拟组件
    from reflection_engine import ReflectionEngine
    
    reflection_engine = ReflectionEngine()
    
    class MockDeepThinking(BaseModule):
        def reason(self, goal, inputs):
            return {
                'steps': [{'step': 1, 'thought': f"思考: {goal}"},
                         {'step': 2, 'thought': "生成计划"}],
                'expected': {'status': 'success', 'output': goal},
                'confidence': 0.75,
                'execution_result': {'output': {'status': 'success', 'result': goal}}
            }
    
    class MockCognitiveMatrix(BaseModule):
        def __init__(self):
            self.energy = 0.7
            self.entropy = 0.3
            self.attention = 0.8
        
        def update(self, sensory):
            self.energy = np.clip(self.energy + np.random.randn() * 0.05, 0.1, 0.9)
    
    class MockWorkflowOptimizer(BaseModule):
        def __init__(self):
            self.optimization_score = 0.6
        
        def optimize_params(self, suggestion, inputs):
            self.optimization_score = min(1.0, self.optimization_score + 0.05)
    
    # 初始化组件
    meta_layer.initialize_components(
        reflection_engine=reflection_engine,
        deep_thinking=MockDeepThinking(),
        cognitive_matrix=MockCognitiveMatrix(),
        workflow_optimizer=MockWorkflowOptimizer()
    )
    
    print("\n🔄 运行认知循环...")
    
    # 模拟多次认知循环
    for i in range(3):
        sensory_input = np.random.randn(64)
        result = meta_layer.run_cognitive_cycle(
            sensory_input,
            user_input=f"用户请求 #{i+1}: 分析当前状态"
        )
        
        print(f"\n循环 {i+1}:")
        print(f"   意识能量: {result['state']['energy']:.2f}")
        print(f"   需求数量: {len(result['demands'])}")
        print(f"   成功推理: {sum(1 for r in result['results'] if r.get('success'))}")
    
    print("\n📊 元认知状态总结:")
    meta_state = meta_layer.get_meta_state()
    for key, value in meta_state.items():
        print(f"   {key}: {value}")
    
    print("\n💾 集成到知识库:")
    kb_path = meta_layer.integrate_with_knowledge_base()
    print(f"   ✅ 反思知识已保存到: {kb_path}")
    
    print("\n✅ 元认知层集成演示完成")

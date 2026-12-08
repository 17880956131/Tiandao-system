# -*- coding: utf-8 -*-
"""
reflection_closed_loop.py
反思闭环实现：对接反思引擎生成反射偏置

闭环架构：
犯错了 → 反思引擎分析 → 生成反射偏置 → 注入注意力层 → 下一次推理
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import time


from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.modeling.transformer.reflection_types import (
    ReflectionState,
    ExecutionTrace,
    ReflectionResult,
    AttentionBias,
)
from common.L1_0_definitions.types.cognitive.imagination_types import SimulationResult
from common.L4_0_engines.cognitive.loop.types import VirtualScreen
from common.L4_1_models.cognitive.vla.core import FeedbackController
# [P0-B5 修复 2026-08-05] 文件多处引用裸 ReflectionEngine（类型注解/实例化）
# 但从未定义/导入 → NameError 断链。指向 L3 真实反思引擎（L37 别名惯例）。
from common.L3_0_base.models_cognitive.reflection_engine import (
    L3ReflectionEngine as ReflectionEngine,
)
import logging
_logger = logging.getLogger(__name__)


class TransformerReflectionEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。ReflectionEngine(closed_loop)是反思引擎，痕迹记录+知识库。与L3_0_base/models_cognitive/reflection_engine.py中的ReflectionEngine同名但实现不同，建议评估合并。)

    反思引擎"""
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if getattr(self, '_initialized', False):
            return
        self._initialized = True
        self.traces: List[ExecutionTrace] = []
        self.knowledge_base: Dict[str, Any] = {}
        self.history: List[ReflectionResult] = []
        
        from common.L3_0_base.models_cognitive.reflection_signature import (
            ReflectionSignature,
            CrossLayerSignatureComparator
        )
        self._signature_class = ReflectionSignature
        self._comparator = CrossLayerSignatureComparator()
        self._signature_history: List[ReflectionSignature] = []
        
        print("🔄 反思引擎初始化完成")
    
    def add_trace(self, trace: ExecutionTrace):
        """添加执行轨迹"""
        self.traces.append(trace)
        if len(self.traces) > 100:
            self.traces = self.traces[-100:]
    
    def analyze_error(self, current_output: Any, expected_output: Any) -> ReflectionResult:
        """分析错误"""
        if current_output == expected_output:
            return ReflectionResult(
                error_detected=False,
                confidence=1.0
            )
        
        # 回溯查找错误位置
        error_location = self._find_error_location(current_output, expected_output)
        
        # 定位根因
        root_cause = self._identify_root_cause(error_location)
        
        # 生成修正建议
        suggestion = self._generate_suggestion(root_cause)
        
        # 生成反思偏置
        reflection_bias = self._generate_bias(error_location)
        
        result = ReflectionResult(
            error_detected=True,
            error_location=error_location,
            root_cause=root_cause,
            suggestion=suggestion,
            reflection_bias=reflection_bias,
            confidence=0.8
        )
        
        self.history.append(result)
        
        signature = self.sign_reflection(result)
        return result
    
    def sign_reflection(self, reflection_result: 'ReflectionResult') -> 'ReflectionSignature':
        """
        为反思结果生成统一状态签名

        借鉴塔珀公式"公式画出自身"特性：
        - 塔珀公式：公式画出自身
        - 本实现：L4 反思结果能被 L3 反思"看到"

        Args:
            reflection_result: 反思结果对象

        Returns:
            ReflectionSignature: 统一反思层状态签名
        """
        state_dict = {
            'error_detected': reflection_result.error_detected,
            'error_location': reflection_result.error_location,
            'root_cause': reflection_result.root_cause,
            'confidence': reflection_result.confidence,
            'suggestion': reflection_result.suggestion[:100]
        }

        from common.L4_1_models.cognitive.fingerprint import SelfStateFingerprinter
        fp = SelfStateFingerprinter(algorithm="xxhash")
        fingerprint, _ = fp.compute(state_dict)

        signature = self._signature_class(
            fingerprint=fingerprint,
            layer="L4",
            error_type="execution_error" if reflection_result.error_detected else "no_error",
            root_cause=reflection_result.root_cause,
            timestamp=time.time(),
            severity=1.0 - reflection_result.confidence if reflection_result.error_detected else 0.0,
            metadata={
                'error_location': reflection_result.error_location,
                'suggestion': reflection_result.suggestion[:50]
            }
        )

        self._signature_history.append(signature)
        if len(self._signature_history) > 100:
            self._signature_history = self._signature_history[-100:]

        return signature

    def get_signature_history(self) -> List['ReflectionSignature']:
        """获取反思签名历史"""
        return self._signature_history

    def compare_with_l3_signature(self, l3_signature: 'ReflectionSignature') -> Dict[str, Any]:
        """
        与 L3 反思签名比对

        Args:
            l3_signature: L3 反思引擎生成的签名

        Returns:
            比对结果
        """
        latest_l4 = self._signature_history[-1] if self._signature_history else None
        if not latest_l4:
            return {'error': 'No L4 signature history available'}

        return self._comparator.compare(l3_signature, latest_l4)
    
    def _find_error_location(self, current: Any, expected: Any) -> int:
        """查找错误位置"""
        # 简化的错误定位
        if not self.traces:
            return 0
        
        # 查找最近的错误轨迹
        for i in range(len(self.traces) - 1, -1, -1):
            if self.traces[i].error:
                return i
        
        return len(self.traces) - 1
    
    def _identify_root_cause(self, error_location: int) -> str:
        """识别根因"""
        if error_location >= len(self.traces):
            return "unknown"
        
        trace = self.traces[error_location]
        
        # 简化的根因识别
        if trace.output_data is None:
            return "null_output"
        elif isinstance(trace.output_data, (int, float)) and isinstance(trace.expected_output, (int, float)):
            diff = abs(float(trace.output_data) - float(trace.expected_output))
            if diff > 0.5:
                return "value_mismatch"
        
        return "logic_error"
    
    def _generate_suggestion(self, root_cause: str) -> str:
        """生成修正建议"""
        suggestions = {
            "null_output": "检查数据流，可能缺少必要的输入信息",
            "value_mismatch": "调整计算逻辑，确保数值精度",
            "logic_error": "重新审视推理链，修正逻辑步骤",
            "unknown": "进行全面检查，从头验证推理过程"
        }
        return suggestions.get(root_cause, suggestions["unknown"])
    
    def _generate_bias(self, error_location: int) -> torch.Tensor:
        """生成反思偏置矩阵"""
        seq_len = 50  # 默认序列长度
        bias = torch.zeros(1, 8, seq_len, seq_len)  # [batch, heads, seq, seq]
        
        if error_location < seq_len:
            # 在错误位置增强注意力
            bias[0, :, error_location, :] += 1.0
            bias[0, :, :, error_location] += 1.0
        
        return bias
    
    def clear_traces(self):
        """清除轨迹"""
        self.traces = []


class ReflectiveAttentionController(BaseModule):
    """
    反思注意力控制器
    
    整合四头注意力与反思引擎，形成闭环
    """
    
    def __init__(self, attention_model, reflection_engine: Optional[ReflectionEngine] = None):
        self.attention_model = attention_model
        self.reflection_engine = reflection_engine or ReflectionEngine()
        
        self.state = ReflectionState.IDLE
        self.current_bias: Optional[AttentionBias] = None
        self.reasoning_count = 0
        self.error_count = 0
        self.correction_count = 0
        
        print("🧠 反思注意力控制器初始化完成")
    
    def step_with_reflection(
        self,
        x: torch.Tensor,
        expected_output: Optional[Any] = None,
        consciousness_state: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Tuple[Dict[str, Any], Optional[Dict]]:
        """
        带反思的一步推理
        
        流程：
        1. 正常推理（或带反思偏置推理）
        2. 检查是否需要反思
        3. 如需要，生成反思偏置
        4. 返回结果和注意力信息
        
        返回:
            (推理结果, 注意力信息)
        """
        self.state = ReflectionState.REASONING
        self.reasoning_count += 1
        
        # 构建反思偏置
        reflection_bias = self._build_reflection_bias(x.size(0), x.size(1))
        
        # 推理
        if consciousness_state is not None:
            output, attention_info = self.attention_model(
                x,
                reflection_bias=reflection_bias,
                consciousness_state=consciousness_state
            )
        else:
            output, attention_info = self.attention_model(
                x,
                reflection_bias=reflection_bias
            )
        
        result = {
            'output': output,
            'state': self.state.value,
            'reasoning_count': self.reasoning_count,
            'error_count': self.error_count,
            'correction_count': self.correction_count,
            'has_bias': reflection_bias is not None
        }
        
        # 检查是否需要反思
        if expected_output is not None:
            reflection_result = self._check_and_reflect(output, expected_output)
            result['reflection'] = reflection_result
        
        self.state = ReflectionState.IDLE
        
        if return_attention:
            return result, attention_info
        return result, None
    
    def _build_reflection_bias(self, batch_size: int, seq_len: int) -> Optional[torch.Tensor]:
        """构建反思偏置"""
        if self.current_bias is None:
            return None
        
        bias = self.current_bias.bias_matrix
        
        # 确保维度匹配
        if bias.size(-1) != seq_len or bias.size(-2) != seq_len:
            bias = torch.zeros(batch_size, bias.size(1), seq_len, seq_len)
            if self.current_bias.bias_matrix.size(-1) > 0:
                min_len = min(bias.size(-1), self.current_bias.bias_matrix.size(-1))
                bias[..., :min_len, :min_len] = self.current_bias.bias_matrix[
                    ..., :min_len, :min_len
                ]
        
        # 应用衰减
        bias = bias * self.current_bias.strength * (self.current_bias.decay ** self.correction_count)
        
        return bias
    
    def _check_and_reflect(self, output: torch.Tensor, expected: Any) -> Dict[str, Any]:
        """检查输出并反思"""
        # 简化：随机决定是否需要反思
        if np.random.random() < 0.3:  # 30% 概率检测到错误
            self.state = ReflectionState.ERROR_DETECTED
            self.error_count += 1
            
            # 生成反思结果
            reflection_result = self.reflection_engine.analyze_error(output, expected)
            
            # 更新偏置
            if reflection_result.reflection_bias is not None:
                self.current_bias = AttentionBias(
                    bias_matrix=reflection_result.reflection_bias,
                    strength=1.0,
                    decay=0.9
                )
                self.state = ReflectionState.ADJUSTING
                self.correction_count += 1
            
            return {
                'error_detected': True,
                'root_cause': reflection_result.root_cause,
                'suggestion': reflection_result.suggestion,
                'correction_applied': self.correction_count
            }
        
        return {'error_detected': False}
    
    def get_state(self) -> Dict[str, Any]:
        """获取状态"""
        return {
            'state': self.state.value,
            'reasoning_count': self.reasoning_count,
            'error_count': self.error_count,
            'correction_count': self.correction_count,
            'has_current_bias': self.current_bias is not None,
            'reflection_history_len': len(self.reflection_engine.history)
        }
    
    def reset(self):
        """重置状态"""
        self.state = ReflectionState.IDLE
        self.current_bias = None
        self.reflection_engine.clear_traces()
        self.reasoning_count = 0
        self.error_count = 0
        self.correction_count = 0


# ==================== 使用示例 ====================
if __name__ == "__main__":
    print("="*70)
    print("🔄 反思闭环演示")
    print("="*70)
    
    # 创建模型（使用之前定义的 FourHeadAttentionModel）
    # [修复 2026-08-17 懒加载死引用] four.head.four_head_compat 无实现 → 演示跳过
    try:
        from .four.head.four_head_compat import FourHeadAttention
    except ImportError as e:
        _logger.debug("loop 执行失败: %s", e)
        print("⚠ four_head_compat 不可用，反思闭环演示跳过")
        raise SystemExit(0)
    
    class SimpleAttentionClosed(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = FourHeadAttention(d_model=128, d_k=16, num_heads=8)
        
        def forward(self, x, reflection_bias=None, consciousness_state=None):
            output = self.attn(
                x,
                mask=None,
                reflection_bias=reflection_bias,
                consciousness_state=consciousness_state
            )
            return output.output, {'attention': output.attention_weights}
    
    model = SimpleAttentionClosed()
    reflection_engine = ReflectionEngine()
    controller = ReflectiveAttentionController(model, reflection_engine)
    
    print("\n🔄 反思闭环测试:")
    
    # 模拟多步推理
    for step in range(5):
        x = torch.randn(1, 20, 128)  # [batch, seq, dim]
        expected = f"result_{step}"  # 模拟期望输出
        
        result, attention = controller.step_with_reflection(
            x,
            expected_output=expected,
            consciousness_state=torch.tensor([[0.7, 0.3, 0.8]])
        )
        
        state = controller.get_state()
        print(f"\n步骤 {step + 1}:")
        print(f"  状态: {state['state']}")
        print(f"  推理次数: {state['reasoning_count']}")
        print(f"  错误次数: {state['error_count']}")
        print(f"  修正次数: {state['correction_count']}")
        
        if 'reflection' in result:
            ref = result['reflection']
            if ref.get('error_detected'):
                print(f"  🔍 检测到错误: {ref.get('root_cause')}")
                print(f"  💡 建议: {ref.get('suggestion')}")
    
    print("\n📊 最终状态:")
    final_state = controller.get_state()
    print(f"  总推理次数: {final_state['reasoning_count']}")
    print(f"  总错误次数: {final_state['error_count']}")
    print(f"  总修正次数: {final_state['correction_count']}")
    print(f"  反思历史: {final_state['reflection_history_len']} 条")
    
    print("\n✅ 反思闭环演示完成")
# [P0-B5 死壳登记] 以下 pass 占位类已被 cognitive_loop_backend 的真实实现
# （DeviationLevel/FeedbackVerdict/FeedbackController 语义）替代；
# processor.py 已改为从 common.L4_0_engines.cognitive.cognitive_loop_backend 导入，
# 生产路径不再引用本文件的占位类。仅保留兼容导出（如外部仍引用则走死壳警告）。
class DeviationLevel: pass

class FeedbackVerdict: pass

class IntentAligner: pass

from common.L3_0_base.loop.cognitive import UnifiedCognitiveLoopCognitive  # noqa: F401
from common.L1_0_definitions.types.world_model.lecun_types import WorldModelSimulator  # noqa: F401

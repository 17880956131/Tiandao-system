# -*- coding: utf-8 -*-
# DEPRECATED(Mock): MockConsciousnessMatrix 为演示用测试桩（与 emergence.py 中同名），
# 不应存在于生产代码路径。新代码请使用：common.L4_1_models.matrix.core.CognitiveMatrixCore
# 重导出：common.L4_1_models.matrix.MockConsciousnessMatrix → CognitiveMatrixCore
# 整治计划：见 configs/model/wiring/concepts/optimization_cognitive_matrix.yaml
"""
cognitive_system_with_transformer.py
集成 Transformer 的认知系统

将语言理解中枢与认知意识矩阵、世界模型、反思引擎、工作流执行器整合在一起，
形成完整的认知架构。
"""
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.modeling.transformer.consciousness_snapshot_types import ConsciousnessSnapshot
from common.L1_0_definitions.brand import get_logger

import torch
import numpy as np
import os
from typing import Dict, Any
import time

from common.L1_0_definitions.constants.path_constants import WEIGHTS_DIR
from common.L4_1_models.transformer import create_transformer_component
import logging
_logger = logging.getLogger(__name__)


try:
    from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
except ImportError as e:
    _logger.debug("transformer 执行失败: %s", e)
    WeightRegistry = None


class CognitiveSystemWithTransformer(BaseModule):
    """
    集成 Transformer 的认知系统

    架构：
    ┌─────────────────────────────────────────────────────────────┐
    │                    用户自然语言输入                          │
    └─────────────────────────────────────────────────────────────┘
                                   ↓
    ┌─────────────────────────────────────────────────────────────┐
    │                    Transformer 语言理解中枢                  │
    └─────────────────────────────────────────────────────────────┘
           ↓                        ↓                        ↓
    ┌───────────────┐      ┌───────────────┐      ┌───────────────┐
    │ 认知意识矩阵  │      │   世界模型    │      │   深度思考    │
    └───────────────┘      └───────────────┘      └───────────────┘
                                   ↓
    ┌─────────────────────────────────────────────────────────────┐
    │                        执行器 & 反馈系统                     │
    └─────────────────────────────────────────────────────────────┘
    """

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(name='CognitiveSystemWithTransformer')
        self.config = config or {}
        
        self.language_hub = None
        self.consciousness = None
        self.world_model = None
        self.reflection = None
        self.executor = None
        
        self.system_state = ConsciousnessSnapshot()
        self.conversation_history = []
        
        self._initialize_components()
        
        print("🧠 集成 Transformer 的认知系统初始化完成")
    
    def _initialize_components(self):
        """初始化各组件"""
        hub_config = self.config.get('transformer', {})
        # v2.0: 配置驱动工厂，消除硬编码变体接线
        self.language_hub = create_transformer_component(
            "language_understanding_hub", config=hub_config)
        
        self.consciousness_dim = hub_config.get('consciousness_dim', 512)
        self.world_params_dim = hub_config.get('world_params_dim', 256)
        
        self.consciousness = MockConsciousnessMatrix(dim=self.consciousness_dim)
        self.world_model = MockWorldModel(dim=self.world_params_dim)
        self.reflection = MockReflectionEngine()
        self.executor = MockWorkflowExecutor()
    
    def process_user_input(self, text: str) -> str:
        """处理自然语言输入，更新认知状态和世界模型，并返回回复"""
        self.system_state.timestamp = time.time()
        
        input_ids = self._tokenize(text)
        
        hub_output = self.language_hub.forward(
            input_ids, 
            attention_mask=torch.ones_like(input_ids)
        )
        
        consciousness_update = hub_output.consciousness_input.detach().numpy()[0]
        self.consciousness.update_from_language(consciousness_update)
        
        world_params = hub_output.world_params.detach().numpy()[0]
        self.world_model.set_language_parameters(world_params)
        
        world_state = self.world_model.step()
        
        cog_state = torch.tensor([self.consciousness.get_state_vector()], dtype=torch.float32)
        world_state_tensor = torch.tensor([world_state], dtype=torch.float32)
        
        response = self._generate_response(cog_state, world_state_tensor, text)
        
        self.conversation_history.append({
            'input': text,
            'response': response,
            'timestamp': self.system_state.timestamp,
            'energy': self.consciousness.energy,
            'temperature': self.world_model.temperature
        })
        
        self._perform_reflection(text, response)
        self._update_system_state()
        
        return response
    
    def _tokenize(self, text: str) -> torch.Tensor:
        """简化的 tokenization"""
        tokens = [1]
        tokens.extend([min(ord(c) % 32000, 31999) for c in text][:510])
        tokens.append(2)
        return torch.tensor([tokens])
    
    def _detokenize(self, tokens: torch.Tensor) -> str:
        """简化的 detokenization"""
        token_list = tokens.squeeze().tolist()
        return ''.join([chr(t % 0xFFFF) for t in token_list if t not in [0, 1, 2]])
    
    def _generate_response(self, cog_state: torch.Tensor, 
                           world_state: torch.Tensor, input_text: str) -> str:
        """生成自然语言回复"""
        response = f"理解: {input_text} | 能量: {self.consciousness.energy:.2f} | 温度: {self.world_model.temperature:.2f}"
        return response
    
    def _perform_reflection(self, input_text: str, response: str):
        """执行反思"""
        reflection_result = self.reflection.analyze(
            input_text, 
            response,
            self.consciousness.get_state_vector(),
            self.world_model.get_state_vector()
        )
        
        if reflection_result.get('needs_correction'):
            self.executor.optimize_parameters(reflection_result['suggestion'])
            self.system_state.reflection_count += 1
    
    def _update_system_state(self):
        """更新系统状态"""
        self.system_state.consciousness_energy = self.consciousness.energy
        self.system_state.consciousness_entropy = self.consciousness.entropy
        self.system_state.world_temperature = self.world_model.temperature
        self.system_state.world_position = self.world_model.position
    
    def get_system_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        return {
            'timestamp': self.system_state.timestamp,
            'consciousness': {
                'energy': self.system_state.consciousness_energy,
                'entropy': self.system_state.consciousness_entropy,
                'attention': self.consciousness.attention
            },
            'world': {
                'temperature': self.system_state.world_temperature,
                'position': self.system_state.world_position,
                'velocity': self.world_model.velocity
            },
            'reflection_count': self.system_state.reflection_count,
            'conversation_count': len(self.conversation_history)
        }
    
    def _resolve_weight_path(self) -> str:
        try:
            if WeightRegistry is None:
                raise ImportError("WeightRegistry 不可用")
            wr = WeightRegistry()
            wr.load()
            path = wr.resolve_model_path("cognitive_system")
            if path:
                return path
        except Exception as e:
            _logger.debug("_resolve_weight_path 执行失败: %s", e)
            import traceback; import logging
            get_logger("cognitive_system_with_transformer").debug('skip: %s', traceback.format_exc()[-120:])
        return str(WEIGHTS_DIR / "cognitive_system.pth")

    def save_weights(self, path: str = None):
        if path is None:
            path = self._resolve_weight_path()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({
            'language_hub': self.language_hub.state_dict(),
            'config': self.config
        }, path)
        print(f"✅ 认知系统权重已保存到: {path}")

    def load_weights(self, path: str = None):
        if path is None:
            path = self._resolve_weight_path()
        checkpoint = torch.load(path)
        self.language_hub.load_state_dict(checkpoint['language_hub'])
        self.config = checkpoint.get('config', {})
        print(f"✅ 认知系统权重已从: {path} 加载")


# ==================== 模拟组件 ====================

class MockConsciousnessMatrix(BaseModule):
    """模拟认知意识矩阵"""
    def __init__(self, dim: int = 512):
        self.dim = dim
        self.energy = 0.5
        self.entropy = 0.5
        self.attention = 0.5
        self._state_vector = np.random.randn(dim) * 0.1
    
    def update_from_language(self, semantic_vector: np.ndarray):
        """从语言语义向量更新"""
        if len(semantic_vector) >= 3:
            self.energy = np.clip(self.energy + semantic_vector[0] * 0.1, 0.0, 1.0)
            self.entropy = np.clip(self.entropy + semantic_vector[1] * 0.1, 0.0, 1.0)
            self.attention = np.clip(self.attention + semantic_vector[2] * 0.1, 0.0, 1.0)
        self._state_vector = semantic_vector[:self.dim]
    
    def get_state_vector(self) -> np.ndarray:
        """获取状态向量"""
        return self._state_vector


class MockWorldModel(BaseModule):
    """模拟世界模型"""
    def __init__(self, dim: int = 256):
        self.dim = dim
        self.temperature = 25.0
        self.position = (0.0, 0.0, 0.0)
        self.velocity = (0.1, 0.0, 0.0)
        self._state_vector = np.random.randn(dim) * 0.1
    
    def set_language_parameters(self, params: np.ndarray):
        """从语言参数设置"""
        if len(params) >= 4:
            self.temperature += params[0] * 0.5
            self.velocity = (
                self.velocity[0] + params[1] * 0.1,
                self.velocity[1] + params[2] * 0.1,
                self.velocity[2] + params[3] * 0.1
            )
        self._state_vector = params[:self.dim]
    
    def step(self) -> np.ndarray:
        """执行一步模拟"""
        self.position = (
            self.position[0] + self.velocity[0],
            self.position[1] + self.velocity[1],
            self.position[2] + self.velocity[2]
        )
        return self.get_state_vector()
    
    def get_state_vector(self) -> np.ndarray:
        """获取状态向量"""
        return self._state_vector


class MockReflectionEngine(BaseModule):
    """(P37 审计：此 Engine 是 ImprovedReflectionEngine 的 mock 变体，仅用于测试桩。)
    模拟反思引擎"""
    def analyze(self, input_text: str, response: str, 
                cog_state: np.ndarray, world_state: np.ndarray) -> Dict[str, Any]:
        """分析对话并生成反思"""
        return {
            'needs_correction': False,
            'suggestion': None,
            'confidence': 0.8
        }


class MockWorkflowExecutor(BaseModule):
    """模拟工作流执行器"""
    def optimize_parameters(self, suggestion: str):
        """优化参数"""
        pass


# ==================== 使用示例 ====================
if __name__ == "__main__":
    print("=" * 70)
    print("🧠 集成 Transformer 的认知系统")
    print("=" * 70)
    
    config = {
        'transformer': {
            'hidden_size': 512,
            'vocab_size': 32000,
            'num_heads': 8,
            'num_layers': 6,
            'ff_dim': 2048,
            'dropout': 0.1,
            'consciousness_dim': 512,
            'world_params_dim': 256
        }
    }
    
    system = CognitiveSystemWithTransformer(config)
    
    print("\n🤖 对话测试:")
    
    queries = [
        "你好，我想了解当前状态",
        "描述一下这个世界",
        "让温度升高",
        "移动到位置 (1, 2, 0)"
    ]
    
    for query in queries:
        print(f"\n用户: {query}")
        response = system.process_user_input(query)
        print(f"系统: {response}")
        
        status = system.get_system_status()
        print(f"   能量: {status['consciousness']['energy']:.2f}")
        print(f"   温度: {status['world']['temperature']:.2f}")
        print(f"   位置: {status['world']['position']}")
    
    print("\n📊 系统状态汇总:")
    status = system.get_system_status()
    print(f"   对话次数: {status['conversation_count']}")
    print(f"   反思次数: {status['reflection_count']}")
    print(f"   最终能量: {status['consciousness']['energy']:.2f}")
    
    print("\n✅ 集成认知系统测试完成")

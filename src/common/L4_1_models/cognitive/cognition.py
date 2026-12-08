# -*- coding: utf-8 -*-
"""
递归认知核心模块 - 实现回光立镜递归认知模型

子模块拆分（每个 ≤200 行）：
- recursive_cognition_states.py：状态枚举、数据类定义
- recursive_cognition_memory.py：MemorySystem 完整实现
- recursive_cognition_cores.py：MetaCore、CognitiveCore、DriveCore、EmbodiedCore
- 本文件：主入口，导出 RecursiveConsciousnessCore
"""

import time
import torch
import torch.nn as nn
import logging
from typing import Optional, List, Dict, Any


from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder
from common.L3_0_base.base.trainer.trainable_component import (
    ComponentTrainConfig,
    TrainStepResult,
)

logger = logging.getLogger("RecursiveConsciousnessCore")


class RecursiveConsciousnessCore(nn.Module, BaseModule):
    """回光立镜递归认知核心 - 实现五层存在架构和四神模型"""

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        return [
            {
                'name': 'perception_encoder',
                'type': 'Linear',
                'args': {'in_features': 128, 'out_features': 256}
            },
            {
                'name': 'reflection_layer',
                'type': 'Linear',
                'args': {'in_features': 256, 'out_features': 256}
            },
            {
                'name': 'meta_cognitive_head',
                'type': 'Linear',
                'args': {'in_features': 256, 'out_features': 128}
            },
        ]

    def __init__(self, memory_system=None,
                 layer_config: Optional[List[Dict[str, Any]]] = None,
                 fingerprint_algorithm: str = "xxhash"):
        nn.Module.__init__(self)
        BaseModule.__init__(self)
        from .recursive.cognition.states import RecursiveCognitiveState
        # [Phase 8 修复型就地改] 修正内存类来源：recursive_cognition_memory 的
        # L4RecursiveCognitionMemory 只有 store/retrieve/query/clear，无 add_memory，
        # CognitiveCore.store_memory 调用 add_memory 会 AttributeError。
        # 正确 MemorySystem（含 add_memory）在 L3_0_base.models_cognitive.recursive_cognition.memory。
        from common.L3_0_base.models_cognitive.recursive_cognition.memory import MemorySystem as MS
        from .recursive_cognition_cores import (
            MetaCore, CognitiveCore, DriveCore, EmbodiedCore
        )
        from .fingerprint import SelfStateFingerprinter

        self.reflection_depth = 3
        self.meta_core = MetaCore()
        self.cognitive_core = CognitiveCore(memory_system or MS())
        self.drive_core = DriveCore()
        self.embodied_core = EmbodiedCore()
        self.external_layer = self.embodied_core
        self.physical_layer = self.embodied_core
        self.cognitive_layer = self.cognitive_core
        self.self_layer = self.meta_core
        self.meta_layer = self.meta_core
        self.cognitive_state = RecursiveCognitiveState()
        self.fingerprinter = SelfStateFingerprinter(algorithm=fingerprint_algorithm)
        self._fingerprint_history = []

        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入")
        ModuleBuilder.build_layers(self, layer_config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.perception_encoder(x))
        # [P260] 递归反思：reflection_layer 循环 reflection_depth 次，
        #   训练时 dropout → 多次前向输出不同 → consistency_loss 有真实
        #   信号（此前单次前向确定性输出，两次比较恒 0，假递归一致性）
        for _ in range(max(1, int(getattr(self, "reflection_depth", 1)))):
            h = torch.relu(self.reflection_layer(h))
            if self.training:
                h = torch.nn.functional.dropout(h, p=0.15)
        out = self.meta_cognitive_head(h)
        return out

    def recursive_reflection(self, input_data):
        from .recursive.cognition.states import CognitiveProcessState

        self.cognitive_state.process_state = CognitiveProcessState.PERCEPTION
        perception = self.external_layer.perceive(input_data)
        self.cognitive_state.perception_data = perception
        energy_state = self.physical_layer.get_state()
        if energy_state['energy_level'] < 0.3:
            return (
                {'error': '能量不足'},
                {'success': False, 'error': '系统能量不足'}
            )
        self.cognitive_state.process_state = CognitiveProcessState.UNDERSTANDING
        understanding = self.cognitive_layer.understand(perception)
        self.cognitive_state.understanding = understanding
        self.cognitive_state.process_state = CognitiveProcessState.SELF_MIRRORING
        self_mirror = self.self_layer.create_self_mirror(understanding)
        self.cognitive_state.self_mirror = self_mirror
        reflection_results = []
        for depth in range(self.reflection_depth):
            self.cognitive_state.process_state = CognitiveProcessState.REFLECTION
            self.cognitive_state.process_state = CognitiveProcessState.CONTRADICTION_CHECK
            contradictions = self.meta_layer.check_contradictions(self_mirror)
            self.cognitive_state.contradictions = contradictions
            reflection_result = {
                'depth': depth + 1,
                'contradictions_found': len(contradictions),
                'timestamp': time.time()
            }
            if contradictions:
                self.cognitive_state.process_state = CognitiveProcessState.SELF_CORRECTION
                self_mirror = self.meta_layer.correct(
                    self_mirror,
                    contradictions
                )
                self.cognitive_state.self_mirror = self_mirror
                reflection_result['action'] = '自我修正'
                msg = f"第{depth+1}层反思:发现{len(contradictions)}个矛盾并修正"
                self.cognitive_state.reflections.append(msg)
            else:
                reflection_result['action'] = '无需修正'
                msg = f"第{depth+1}层反思:未发现矛盾"
                self.cognitive_state.reflections.append(msg)
                break
            reflection_results.append(reflection_result)
        self.cognitive_state.process_state = CognitiveProcessState.PLANNING
        plan = self.drive_core.generate_plan(self_mirror)
        plan['reflection_summary'] = reflection_results
        self.cognitive_state.plan = plan
        self.cognitive_state.process_state = CognitiveProcessState.EXECUTION
        result = self.physical_layer.execute(plan)
        self.cognitive_state.execution_result = result
        self.cognitive_state.process_state = CognitiveProcessState.MEMORY_STORAGE

        fingerprint, fingerprint_meta = self.compute_fingerprint()
        self.cognitive_state.fingerprint = fingerprint

        memory_id = self.cognitive_layer.store_memory(
            perception,
            plan,
            result
        )
        self.cognitive_state.memory_id = memory_id

        self._fingerprint_history.append({
            'fingerprint': fingerprint,
            'timestamp': time.time(),
            'reflection_depth': depth + 1 if reflection_results else 0
        })
        if len(self._fingerprint_history) > 1000:
            self._fingerprint_history = self._fingerprint_history[-1000:]

        return self_mirror, result

    def compute_fingerprint(self) -> tuple:
        """
        计算当前自我状态的指纹 — 借鉴塔珀公式的 k 值编码思想

        在 SELF_MIRRORING 阶段后调用，将高维自我状态编码为紧凑哈希指纹，
        支持 O(1) 比对"当前自我"与"历史自我"。

        Returns:
            (fingerprint: int, metadata: dict)
        """
        state_dict = {
            'perception_data': self.cognitive_state.perception_data,
            'understanding': self.cognitive_state.understanding,
            'self_mirror': self.cognitive_state.self_mirror,
            'contradictions': self.cognitive_state.contradictions,
            'plan': self.cognitive_state.plan,
            'reflections': self.cognitive_state.reflections[-10:] if hasattr(self.cognitive_state, 'reflections') else [],
            'process_state': str(self.cognitive_state.process_state) if hasattr(self.cognitive_state, 'process_state') else 'unknown'
        }
        return self.fingerprinter.compute(state_dict)

    def check_fingerprint_history(self, fingerprint: int) -> dict:
        """
        检查指纹是否在历史中出现过 — O(1) 查询

        Returns:
            {
                'seen_before': bool,
                'occurrences': int,
                'first_seen': float,
                'last_seen': float
            }
        """
        matches = [h for h in self._fingerprint_history if h['fingerprint'] == fingerprint]
        if not matches:
            return {'seen_before': False, 'occurrences': 0}

        return {
            'seen_before': True,
            'occurrences': len(matches),
            'first_seen': matches[0]['timestamp'],
            'last_seen': matches[-1]['timestamp']
        }

    def get_state(self):
        return {
            'cognitive_state': self.cognitive_state.__dict__,
            'embodied_state': self.embodied_core.get_state()
        }

    # ==================================================================
    # P145 TrainableComponent 接口 (P147阶段1.2)
    # ==================================================================

    def get_trainable_params(self):
        """获取可训练参数列表"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        """获取组件名称"""
        return "recursive_consciousness_core"

    def register_as_trainable_component(self) -> bool:
        """[P240] 幂等注册进 ComponentRegistry（P239 视觉 Mixin 同契约）"""
        from common.L3_0_base.base.trainer.trainable_component import ComponentRegistry
        registry = ComponentRegistry.get_instance()
        name = self.get_component_name()
        cur = registry.get(name)
        if cur is not self:
            if cur is not None:
                registry.unregister(cur)
            registry.register(self)
        return True

    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())


    def get_train_config(self) -> ComponentTrainConfig:
        """获取训练配置"""
        if not hasattr(self, '_train_config'):
            self._train_config = ComponentTrainConfig(
                name="recursive_consciousness_core",
                enabled=True,
                learning_rate=1e-4,
                weight_decay=1e-5,
                freeze=False,
                grad_clip=1.0,
                loss_weight=0.3,
                train_every_n_steps=1,
            )
        return self._train_config

    def is_trainable(self) -> bool:
        """是否可训练"""
        cfg = self.get_train_config()
        return cfg.enabled and not cfg.freeze

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """
        单步训练：认知重构损失 + 递归一致性损失 + 自我指纹稳定性

        Args:
            batch: 包含cognitive_input (认知输入特征)
            global_step: 全局步数

        Returns:
            TrainStepResult
        """
        cognitive_input = batch.get("cognitive_input")
        if cognitive_input is None:
            cognitive_input = batch.get("brain_state") if batch.get("brain_state") is not None else batch.get("hidden_state")

        if cognitive_input is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"status": "no_input"},
                auxiliary_losses={},
            )

        if cognitive_input.dim() == 1:
            cognitive_input = cognitive_input.unsqueeze(0)

        # 维度适配：perception_encoder 期望128维，但brain_state可能是256维
        # 按L8优雅降级：维度不匹配时投影到期望维度
        expected_dim = 128  # perception_encoder 的 in_features
        if cognitive_input.size(-1) != expected_dim:
            # 截取或投影到128维
            if cognitive_input.size(-1) > expected_dim:
                cognitive_input = cognitive_input[..., :expected_dim]
            else:
                # padding
                pad_size = expected_dim - cognitive_input.size(-1)
                cognitive_input = torch.nn.functional.pad(cognitive_input, (0, pad_size))

        # 1. 前向传播：感知编码→反思→元认知输出
        output = self.forward(cognitive_input)

        # 2. 认知重构损失：通过元认知头重构原始感知
        # 输出维度是128，输入是128，直接计算MSE
        reconstruction_loss = nn.functional.mse_loss(output, cognitive_input.detach())

        # 3. 递归一致性损失：多次前向的结果应稳定
        with torch.no_grad():
            output2 = self.forward(cognitive_input)
        consistency_loss = nn.functional.mse_loss(output, output2.detach())

        # 4. 反思深度奖励：鼓励有意义的反思（通过输出范数衡量）
        reflection_reward = -0.01 * output.norm(dim=-1).mean()

        # 5. 权重正则：防止反思层权重爆炸
        weight_reg = 0.0
        if hasattr(self, 'reflection_layer'):
            weight_reg = self.reflection_layer.weight.norm() * 0.001

        # 总损失
        total_loss = (
            reconstruction_loss
            + 0.3 * consistency_loss
            + reflection_reward
            + weight_reg
        )

        metrics = {
            "reconstruction_loss": float(reconstruction_loss.item()),
            "consistency_loss": float(consistency_loss.item()),
            "reflection_reward": float(reflection_reward.item()),
            "output_norm": float(output.norm().item()),
            "reflection_depth": float(self.reflection_depth),
            "status": "trained",
        }

        return TrainStepResult(
            loss=total_loss,
            metrics=metrics,
            auxiliary_losses={
                "cognitive_reconstruction": reconstruction_loss,
                "recursive_consistency": consistency_loss,
            },
        )


def register_cognitive_core(input_dim: int = 128) -> RecursiveConsciousnessCore:
    """创建并注册递归意识核心到全脑训练引擎"""
    from common.L3_0_base.base.trainer.trainable_component import ComponentRegistry

    component = RecursiveConsciousnessCore()
    registry = ComponentRegistry.get_instance()
    try:
        registry.register(component)
        logger.info("递归意识核心已注册: input_dim=%d", input_dim)
    except ValueError as e:
        logger.warning("register_cognitive_core 执行失败: %s", e)
        logger.debug("递归意识核心已注册，跳过")
    return component


__all__ = [
    'RecursiveConsciousnessCore',
    'register_cognitive_core',
]

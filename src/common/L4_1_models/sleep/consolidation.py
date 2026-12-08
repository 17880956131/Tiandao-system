# -*- coding: utf-8 -*-
"""
睡眠巩固系统 — EWC + 记忆回放 + 突触缩放

算法:
  - NREM (慢波睡眠): EWC Fisher 保护 + 不重要权重指数衰减
  - REM (快速眼动): 经验缓冲回放 → 记忆巩固
  - 突触修剪: |weight| < threshold → 归零

基类: BaseSleepSystem (L3_0_base.base.sleep)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import logging
from typing import Any, Dict, Optional, List

from common.L3_0_base.base.sleep.system import (
    BaseSleepSystem, WeightImportance, SleepCycleState,
)
from common.L3_0_base.models_neural.module_builder import ModuleBuilder

logger = logging.getLogger("SleepConsolidationSystem")


class SleepConsolidationSystem(nn.Module, BaseSleepSystem):
    """睡眠巩固系统 — EWC 保护 + 回放 + 修剪

    参数:
        sleep_duration: 每次睡眠持续 tick（默认 20）
        awake_threshold: 触发睡眠的清醒 tick 阈值（默认 100）
        ewc_lambda: EWC 正则化强度（默认 0.1）
        decay_rate: 不重要权重衰减因子（默认 0.9）
        prune_threshold: 权重剪枝阈值（默认 0.001）
        replay_ratio: REM 回放时从 buffer 抽取的比例（默认 0.3）
    """

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        return [
            {
                'name': 'input_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${input_dim}',
                    'out_features': '${hidden_dim}',
                }
            },
            {
                'name': 'activation',
                'type': 'ReLU',
                'args': {}
            },
            {
                'name': 'output_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${hidden_dim}',
                    'out_features': '${output_dim}',
                }
            },
        ]

    def __init__(self, name: str = "SleepConsolidationSystem",
                 sleep_duration: int = 20,
                 awake_threshold: int = 100,
                 ewc_lambda: float = 0.1,
                 decay_rate: float = 0.9,
                 prune_threshold: float = 0.001,
                 replay_ratio: float = 0.3,
                 layer_config: Optional[List[Dict[str, Any]]] = None,
                 **kwargs):
        nn.Module.__init__(self)

        config = {
            "sleep_duration": sleep_duration,
            "awake_threshold": awake_threshold,
            "ewc_lambda": ewc_lambda,
            "decay_rate": decay_rate,
            "prune_threshold": prune_threshold,
        }
        BaseSleepSystem.__init__(self, name=name, config=config)

        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入")

        input_dim = 64
        hidden_dim = 128
        output_dim = 64
        context = {
            'input_dim': input_dim,
            'hidden_dim': hidden_dim,
            'output_dim': output_dim,
        }
        self._layer_config = layer_config
        self._built_layers = ModuleBuilder.build_layers(self, layer_config, context)

        self._replay_ratio = replay_ratio

        # 统计
        self._total_decayed = 0
        self._total_protected = 0
        self._total_replayed = 0

        logger.info("睡眠系统初始化: sleep=%d awake=%d ewc=%.2f decay=%.2f",
                  sleep_duration, awake_threshold, ewc_lambda, decay_rate)

    # ═══════════════════════════════════════════
    # 抽象方法实现
    # ═══════════════════════════════════════════

    def _consolidate_weights(self):
        """NREM: EWC 保护 + 衰减

        对每套注册的权重：
          1. 用 Fisher 信息矩阵生成保护掩码
          2. 受保护的权重：拉回参考值（保持知识）
          3. 不受保护的权重：指数衰减 × decay_rate（突触缩放）
        """
        protected = 0
        decayed = 0

        for name, wi in self._weight_importance.items():
            if wi.fisher is None or wi.value is None:
                continue

            # 1. 保护掩码
            mask = wi.to_protection_mask()
            protected_count = int(np.sum(mask))
            unprotected_count = len(mask) - protected_count
            protected += protected_count
            decayed += unprotected_count

            # 2. EWC: 受保护权重 → 拉回参考值
            if protected_count > 0:
                # EWC loss gradient: d/dw [λ × (w - w*)^2 × F] = 2λF(w - w*)
                ewc_grad = (2 * self._ewc_lambda * mask *
                            (wi.value - wi.reference))
                wi.value -= ewc_grad

            # 3. 衰减: 不受保护权重 → 指数衰减
            if unprotected_count > 0:
                inv_mask = 1.0 - mask
                wi.value = wi.value * (1.0 - inv_mask * (1.0 - self._decay_rate))

            # 限制范围
            wi.value = np.clip(wi.value, -5.0, 5.0)

        self._total_protected += protected
        self._total_decayed += decayed

    def _replay_memories(self):
        """REM: 记忆回放

        从经验缓冲中抽取样本→在"梦境"中重新训练
        这里做一个轻量版：
        对抽取的样本做一次 virtual forward + back 模拟巩固
        """
        buffer = self._experience_buffer
        if len(buffer) < 2:
            return

        replay_count = max(2, int(len(buffer) * self._replay_ratio))
        indices = np.random.choice(len(buffer), size=replay_count, replace=False)

        for idx in indices:
            state, target = buffer[idx]
            # 虚拟训练：更新"已学过的模式"的 Fisher（增加其重要性）
            if state is not None and len(state) > 0:
                self._consolidate_single_sample(state)

            self._cycle.total_replays += 1
            self._total_replayed += 1

    def _prune_synapses(self):
        """突触修剪：清除低于阈值的权重"""
        pruned = 0
        for name, wi in self._weight_importance.items():
            if wi.value is None:
                continue
            # 找出低于阈值的权重索引
            prune_mask = np.abs(wi.value) < self._prune_threshold
            pruned += int(np.sum(prune_mask))
            wi.value[prune_mask] = 0.0

        self._cycle.total_pruned += pruned

    # ═══════════════════════════════════════════
    # 扩展方法
    # ═══════════════════════════════════════════

    def _consolidate_single_sample(self, state: np.ndarray):
        """对单个样本做虚拟巩固 — 增加对应权重的 Fisher"""
        for name, wi in self._weight_importance.items():
            if wi.fisher is None or wi.value is None:
                continue
            # 样本相关的维度获得更高的 Fisher（模拟"被回放的记忆变得更重要"）
            sample_dim = min(len(state), len(wi.fisher))
            correlation = np.abs(state[:sample_dim]) > np.mean(np.abs(state[:sample_dim]))
            boost = correlation.astype(np.float32) * 0.01
            if len(boost) <= len(wi.fisher):
                wi.fisher[:len(boost)] += boost

    def _initialize(self):
        """初始化睡眠巩固系统 — 清空经验回放缓冲区和统计计数器"""
        self._experience_buffer = []
        self._total_decayed = 0
        self._total_protected = 0
        self._total_replayed = 0
        if hasattr(self, '_cycle'):
            self._cycle.total_replays = 0
            self._cycle.total_pruned = 0
        logger.debug("睡眠巩固系统已初始化: 缓冲区清空, 计数器重置")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：使用动态构建的层进行简单的前向传播

        Args:
            x: 输入张量 [batch_size, input_dim]

        Returns:
            输出张量 [batch_size, output_dim]
        """
        for name, layer in self._built_layers.items():
            x = layer(x)
        return x


    # ==================================================================
    # P179 标准TrainableComponent接口适配
    # ==================================================================

    def get_trainable_params(self):
        """获取可训练参数列表"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        """获取组件名称"""
        return "sleep_consolidation"

    def get_train_config(self):
        """[P368] TrainableComponent 接口：返回当前训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if not hasattr(self, '_train_config') or self._train_config is None:
            try:
                self._train_config = self.get_default_train_config()
            except Exception as e:
                logger.warning("get_train_config 执行失败: %s", e)
                self._train_config = ComponentTrainConfig(name=getattr(self, 'get_component_name', lambda: 'unknown')())
        return self._train_config


    def is_trainable(self) -> bool:
        """是否可训练"""
        return True

    def _consolidate_forward(self, memory_batch: torch.Tensor) -> Optional[torch.Tensor]:
        """统一的巩固前向传播：优先 consolidation_network，fallback到 _built_layers dict

        _built_layers 是 ModuleBuilder.build_layers 返回的 dict{name: layer}，
        不是 callable，需按顺序迭代调用（与 forward() 方法一致）。
        """
        # 路径1: consolidation_network（直接callable的nn.Module）
        consolidation_net = getattr(self, 'consolidation_network', None)
        if consolidation_net is not None:
            return consolidation_net(memory_batch)

        # 路径2: _built_layers dict — 按顺序迭代
        if hasattr(self, '_built_layers') and self._built_layers is not None:
            x = memory_batch
            for layer in self._built_layers.values():
                x = layer(x)
            return x

        return None

    def train_step_standard(self, batch: dict, global_step: int):
        """标准训练步接口适配：睡眠记忆巩固损失

        Returns:
            (loss_tensor, metrics_dict)
        """
        import torch
        memory_batch = batch.get("memory")
        if memory_batch is None:
            memory_batch = batch.get("consolidation_input")
        if memory_batch is None:
            return torch.tensor(0.0, requires_grad=True), {"status": "no_input"}
        if memory_batch.dim() == 1:
            memory_batch = memory_batch.unsqueeze(0)

        # 维度适配：_built_layers 第一层 input_projection 期望 input_dim=64
        expected_in = 64
        if memory_batch.size(-1) != expected_in:
            if memory_batch.size(-1) > expected_in:
                memory_batch = memory_batch[..., :expected_in]
            else:
                pad_size = expected_in - memory_batch.size(-1)
                memory_batch = torch.nn.functional.pad(memory_batch, (0, pad_size))

        consolidated = self._consolidate_forward(memory_batch)
        if consolidated is None:
            return torch.tensor(0.0, requires_grad=True), {"status": "no_consolidation_net"}

        # 维度对齐：输出与输入对齐计算重构损失
        if consolidated.size(-1) != memory_batch.size(-1):
            min_dim = min(consolidated.size(-1), memory_batch.size(-1))
            consolidated = consolidated[..., :min_dim]
            memory_batch = memory_batch[..., :min_dim]
        loss = torch.nn.functional.mse_loss(consolidated, memory_batch.detach())
        return loss, {"sleep_consolidation_loss": loss.item()}

    def train_step(self, batch: dict, global_step: int):
        """TrainableComponent 标准接口 — 包装 train_step_standard 返回 TrainStepResult

        训练引擎 WholeBrainTrainingEngine 统一调用此方法，
        返回 TrainStepResult 后由引擎执行 backward + optimizer.step。
        """
        from common.L3_0_base.base.trainer.trainable_component import TrainStepResult

        loss, metrics = self.train_step_standard(batch, global_step)
        return TrainStepResult(loss=loss, metrics=metrics)

    def get_default_train_config(self):
        """获取默认训练配置（TrainableComponent 协议要求）"""
        from common.L3_0_base.base.trainer.trainable_component import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())

__all__ = [
    "SleepConsolidationSystem",
]


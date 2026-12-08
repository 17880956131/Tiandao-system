# -*- coding: utf-8 -*-
"""
自适应维度训练集成模块

P144: 将OSAL自适应配置、DimensionalEvolution维度演化与全脑训练引擎对接。

职责：
1. 初始化自适应维度桥接器，获取硬件适配的维度参数
2. 将维度参数注入训练配置
3. 在训练循环中调用DimensionalEvolution进行维度演化
4. 提供统一的训练接口，封装维度自适应逻辑

使用方式：

    from common.L4_0_engines.training.adaptive_dimension_integration import AdaptiveDimensionTrainingIntegration

    integration = AdaptiveDimensionTrainingIntegration()
    integration.initialize()

    # 获取适配后的训练配置
    config = integration.get_training_config()

    # 训练步骤中调用维度演化
    for step in range(1000):
        loss = train_step(...)
        evolution_state = integration.step_dimension_evolution(
            gradient_heatmap={"gradient_norm": 0.6, "top_active_dims": [1, 5, 10]},
            integral_state=None,
        )
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from common.L3_0_base.models_cognitive.adaptive_dimension_bridge import (
    AdaptiveDimensionBridge,
    get_adaptive_dimension_bridge,
)

_logger = logging.getLogger(__name__)


class AdaptiveDimensionTrainingIntegration:
    """自适应维度训练集成器

    连接OSAL自适应配置、DimensionalEvolution和全脑训练引擎。
    """

    def __init__(self, bridge: Optional[AdaptiveDimensionBridge] = None):
        self._bridge = bridge or get_adaptive_dimension_bridge()
        self._dimensional_evolution = None
        self._training_config: Dict[str, Any] = {}
        self._evolution_stats: Dict[str, Any] = {
            "total_steps": 0,
            "expansions": 0,
            "prunings": 0,
            "current_dim": 0,
            "last_change_step": 0,
            "phase_history": [],
        }
        self._initialized = False

    def initialize(self) -> bool:
        """初始化集成器

        1. 初始化自适应维度桥接器
        2. 创建DimensionalEvolution实例
        3. 生成训练配置

        Returns:
            是否初始化成功
        """
        try:
            # 初始化桥接器
            evolution_params = self._bridge.initialize()

            # 创建DimensionalEvolution实例
            self._dimensional_evolution = self._bridge.create_dimensional_evolution()

            # 生成训练配置
            self._training_config = self._build_training_config()

            # 记录初始维度
            self._evolution_stats["current_dim"] = evolution_params["initial_dim"]

            self._initialized = True
            _logger.info(
                "[P144] 自适应维度训练集成初始化: initial_dim=%d, max_dim=%d",
                evolution_params["initial_dim"],
                evolution_params["max_dim"],
            )
            return True
        except Exception as e:
            _logger.error("[P144] 自适应维度训练集成初始化失败: %s", e)
            return False

    def _build_training_config(self) -> Dict[str, Any]:
        """构建适配后的训练配置"""
        model_config = self._bridge.get_model_config()
        evolution_params = self._bridge.get_evolution_params()

        return {
            # 模型架构参数（来自OSAL自适应配置）
            "d_model": model_config["d_model"],
            "num_layers": model_config["num_layers"],
            "num_heads": model_config["num_heads"],
            "batch_size": model_config["batch_size"],
            "primary_device": model_config["primary_device"],
            "max_context_length": model_config["max_context_length"],
            "run_mode": model_config["run_mode"],
            "active_brain_regions": model_config["active_brain_regions"],
            "enable_training": model_config["enable_training"],

            # 维度演化参数（来自运行模式）
            "dimension_evolution": {
                "enabled": True,
                "initial_dim": evolution_params["initial_dim"],
                "max_dim": evolution_params["max_dim"],
                "min_dim": evolution_params["min_dim"],
                "expansion_delta": evolution_params["expansion_delta"],
                "cool_down_steps": evolution_params["cool_down_steps"],
                "pruning_patience": evolution_params["pruning_patience"],
            },

            # 训练优化参数（根据硬件自适应）
            "optimizer": {
                "type": "adamw",
                "lr": self._get_adaptive_lr(),
                "weight_decay": 0.01,
                "grad_clip": 1.0,
            },
            "scheduler": {
                "type": "cosine",
                "warmup_steps": 100,
                "total_steps": 10000,
            },
        }

    def _get_adaptive_lr(self) -> float:
        """根据运行模式获取自适应学习率"""
        mode = self._bridge.get_adaptive_config().run_mode
        lr_map = {
            "full": 1e-4,
            "standard": 5e-4,
            "light": 1e-3,
            "minimal": 2e-3,
            "mobile": 5e-4,
        }
        return lr_map.get(mode, 5e-4)

    def get_training_config(self) -> Dict[str, Any]:
        """获取适配后的训练配置"""
        if not self._initialized:
            self.initialize()
        return self._training_config

    def step_dimension_evolution(
        self,
        gradient_heatmap: Dict[str, Any],
        integral_state: Any = None,
        force_no_change: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """执行一步维度演化

        在训练循环中调用，根据梯度热度和积分状态决定是否扩展/剪枝维度。

        Args:
            gradient_heatmap: 梯度热度图，包含gradient_norm和top_active_dims
            integral_state: 积分状态，包含explained_variance和effective_dim
            force_no_change: 强制不改变维度（用于稳定期）

        Returns:
            演化状态字典，或None如果未初始化
        """
        if not self._initialized or self._dimensional_evolution is None:
            return None

        try:
            state = self._dimensional_evolution.step(
                gradient_heatmap=gradient_heatmap,
                integral_state=integral_state,
                force_no_change=force_no_change,
            )

            # 更新统计
            self._evolution_stats["total_steps"] += 1
            old_dim = self._evolution_stats["current_dim"]

            if state.current_dim > old_dim:
                self._evolution_stats["expansions"] += 1
                self._evolution_stats["last_change_step"] = self._evolution_stats["total_steps"]
                self._evolution_stats["phase_history"].append({
                    "step": self._evolution_stats["total_steps"],
                    "type": "expansion",
                    "from": old_dim,
                    "to": state.current_dim,
                })
                _logger.info(
                    "[P144] 维度扩展: %d → %d (step %d)",
                    old_dim, state.current_dim, self._evolution_stats["total_steps"],
                )
            elif state.current_dim < old_dim:
                self._evolution_stats["prunings"] += 1
                self._evolution_stats["last_change_step"] = self._evolution_stats["total_steps"]
                self._evolution_stats["phase_history"].append({
                    "step": self._evolution_stats["total_steps"],
                    "type": "pruning",
                    "from": old_dim,
                    "to": state.current_dim,
                })
                _logger.info(
                    "[P144] 维度剪枝: %d → %d (step %d)",
                    old_dim, state.current_dim, self._evolution_stats["total_steps"],
                )

            self._evolution_stats["current_dim"] = state.current_dim

            return {
                "current_dim": state.current_dim,
                "phase": state.phase.value,
                "expansion_count": state.expansion_count,
                "pruning_count": state.pruning_count,
                "step": state.step,
            }
        except Exception as e:
            _logger.debug("[P144] 维度演化步骤失败: %s", e)
            return None

    def get_evolution_stats(self) -> Dict[str, Any]:
        """获取维度演化统计"""
        return dict(self._evolution_stats)

    def get_current_dim(self) -> int:
        """获取当前维度"""
        return self._evolution_stats["current_dim"]

    def should_expand(self, gradient_norm: float, active_ratio: float) -> bool:
        """判断是否应该扩展维度（简化判断）

        Args:
            gradient_norm: 梯度范数
            active_ratio: 活跃维度比例

        Returns:
            是否应该扩展
        """
        if not self._initialized:
            return False
        current = self._evolution_stats["current_dim"]
        max_dim = self._training_config["dimension_evolution"]["max_dim"]
        if current >= max_dim:
            return False
        return gradient_norm > 0.5 and active_ratio > 0.9

    def get_summary(self) -> str:
        """获取集成器摘要"""
        if not self._initialized:
            return "未初始化"

        cfg = self._training_config
        stats = self._evolution_stats
        return (
            f"运行模式: {cfg['run_mode']}\n"
            f"d_model: {cfg['d_model']}\n"
            f"层数: {cfg['num_layers']}\n"
            f"头数: {cfg['num_heads']}\n"
            f"批大小: {cfg['batch_size']}\n"
            f"主设备: {cfg['primary_device']}\n"
            f"当前维度: {stats['current_dim']}\n"
            f"扩展次数: {stats['expansions']}\n"
            f"剪枝次数: {stats['prunings']}\n"
            f"总训练步数: {stats['total_steps']}"
        )

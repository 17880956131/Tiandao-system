# -*- coding: utf-8 -*-
"""
OSAL自适应配置与DimensionalEvolution对接模块

P144: 将OSAL启动时的自适应配置与运行时的维度演化机制对接。

机制分层：
1. 启动时（OSAL AdaptiveConfig）：根据硬件选择初始d_model/层数/头数
2. 运行时（DimensionalEvolution）：根据训练状态动态扩展/剪枝维度

两者互补，不冲突：
- OSAL决定"从哪里开始"
- DimensionalEvolution决定"如何成长"

对接方式：
- OSAL的d_model → DimensionalEvolution的initial_dim
- OSAL的max_context_length → DimensionalEvolution的max_dim（按比例）
- OSAL的run_mode → DimensionalEvolution的扩展策略参数
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from common.L3_0_base.os_abstraction import (
    get_os_adapter, AdaptiveConfig, HardwareInfo,
)

_logger = logging.getLogger(__name__)


class AdaptiveDimensionBridge:
    """自适应维度桥接器

    连接OSAL自适应配置和DimensionalEvolution维度演化引擎。
    """

    # 运行模式对应的维度演化参数
    MODE_PARAMS = {
        "full": {
            "expansion_delta": 32,
            "cool_down_steps": 100,
            "pruning_patience": 300,
            "max_dim_ratio": 8.0,  # max_dim = initial_dim * ratio
        },
        "standard": {
            "expansion_delta": 16,
            "cool_down_steps": 150,
            "pruning_patience": 400,
            "max_dim_ratio": 6.0,
        },
        "light": {
            "expansion_delta": 8,
            "cool_down_steps": 200,
            "pruning_patience": 500,
            "max_dim_ratio": 4.0,
        },
        "minimal": {
            "expansion_delta": 4,
            "cool_down_steps": 300,
            "pruning_patience": 600,
            "max_dim_ratio": 2.0,
        },
        "mobile": {
            "expansion_delta": 8,
            "cool_down_steps": 250,
            "pruning_patience": 500,
            "max_dim_ratio": 3.0,
        },
    }

    def __init__(self):
        self._osal = None
        self._adaptive_config: Optional[AdaptiveConfig] = None
        self._hardware_info: Optional[HardwareInfo] = None
        self._evolution_params: Dict[str, Any] = {}
        self._initialized = False

    def initialize(self) -> Dict[str, Any]:
        """初始化桥接器，从OSAL获取配置并生成维度演化参数

        Returns:
            DimensionalEvolution的初始化参数字典
        """
        if self._initialized:
            return self._evolution_params

        # 获取OSAL配置
        self._osal = get_os_adapter()
        self._hardware_info = self._osal.scan_hardware()
        self._adaptive_config = self._osal.generate_adaptive_config(self._hardware_info)

        # 生成维度演化参数
        self._evolution_params = self._generate_evolution_params()
        self._initialized = True

        _logger.info(
            "[P144] 自适应维度桥接初始化: mode=%s, initial_dim=%d, max_dim=%d",
            self._adaptive_config.run_mode,
            self._evolution_params["initial_dim"],
            self._evolution_params["max_dim"],
        )
        return self._evolution_params

    def _generate_evolution_params(self) -> Dict[str, Any]:
        """根据OSAL配置生成DimensionalEvolution参数"""
        cfg = self._adaptive_config
        mode_params = self.MODE_PARAMS.get(cfg.run_mode, self.MODE_PARAMS["standard"])

        initial_dim = cfg.d_model
        max_dim = min(
            int(initial_dim * mode_params["max_dim_ratio"]),
            4096,  # 硬上限
        )
        min_dim = max(32, initial_dim // 4)

        return {
            "initial_dim": initial_dim,
            "max_dim": max_dim,
            "min_dim": min_dim,
            "expansion_delta": mode_params["expansion_delta"],
            "cool_down_steps": mode_params["cool_down_steps"],
            "pruning_patience": mode_params["pruning_patience"],
            "min_importance_threshold": 0.001,
            "energy_decay": 0.99,
        }

    def get_evolution_params(self) -> Dict[str, Any]:
        """获取维度演化参数（如果未初始化则自动初始化）"""
        if not self._initialized:
            self.initialize()
        return self._evolution_params

    def get_adaptive_config(self) -> Optional[AdaptiveConfig]:
        """获取OSAL自适应配置"""
        if not self._initialized:
            self.initialize()
        return self._adaptive_config

    def get_hardware_info(self) -> Optional[HardwareInfo]:
        """获取硬件信息"""
        if not self._initialized:
            self.initialize()
        return self._hardware_info

    def create_dimensional_evolution(self):
        """创建DimensionalEvolution实例

        Returns:
            DimensionalEvolution实例，参数来自OSAL自适应配置
        """
        from common.L3_0_base.models_cognitive.dimensional_evolution import DimensionalEvolution

        params = self.get_evolution_params()
        return DimensionalEvolution(**params)

    def get_model_config(self) -> Dict[str, Any]:
        """获取完整的模型配置（OSAL + 维度演化）

        Returns:
            包含d_model/num_layers/num_heads/num_loops/evolution_params的完整配置
        """
        cfg = self.get_adaptive_config()
        return {
            "d_model": cfg.d_model,
            "num_layers": cfg.transformer_layers,
            "num_heads": cfg.transformer_heads,
            # [P169] 循环Transformer配置：循环次数
            # 有效计算深度 = num_layers * num_loops
            # 在不增加参数量的情况下提高有效计算深度
            "num_loops": cfg.transformer_num_loops,
            "effective_depth": cfg.transformer_layers * cfg.transformer_num_loops,
            "batch_size": cfg.batch_size,
            "primary_device": cfg.primary_device,
            "max_context_length": cfg.max_context_length,
            "run_mode": cfg.run_mode,
            "active_brain_regions": cfg.active_brain_regions,
            "enable_training": cfg.enable_training,
            "evolution_params": self.get_evolution_params(),
        }

    def get_summary(self) -> str:
        """获取桥接器摘要"""
        if not self._initialized:
            return "未初始化"

        cfg = self._adaptive_config
        params = self._evolution_params
        return (
            f"运行模式: {cfg.run_mode}\n"
            f"初始维度: {params['initial_dim']}\n"
            f"最大维度: {params['max_dim']}\n"
            f"最小维度: {params['min_dim']}\n"
            f"扩展增量: {params['expansion_delta']}\n"
            f"冷却步数: {params['cool_down_steps']}\n"
            f"剪枝耐心: {params['pruning_patience']}\n"
            f"Transformer层数: {cfg.transformer_layers}\n"
            f"注意力头数: {cfg.transformer_heads}\n"
            f"主设备: {cfg.primary_device}"
        )


# 全局单例
_bridge_instance: Optional[AdaptiveDimensionBridge] = None


def get_adaptive_dimension_bridge() -> AdaptiveDimensionBridge:
    """获取自适应维度桥接器单例"""
    global _bridge_instance
    if _bridge_instance is None:
        _bridge_instance = AdaptiveDimensionBridge()
    return _bridge_instance

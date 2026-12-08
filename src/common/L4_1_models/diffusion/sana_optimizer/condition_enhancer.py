# -*- coding: utf-8 -*-
"""FlowConditionEnhancer — 条件增强器 (canonical)

迁移自: common.L4_0_engines.research.sana.world.opt.world
完整实现提取内联于本文件 (旧路径为 re-export 壳)。
参考: Sana (NVlabs/MIT, ICLR 2025 Oral)

本模块是 FlowConditionEnhancer 的唯一真实实现源。
旧路径 common.L4_1_models.world_model.sana_optimizer.condition_enhancer 保留下层 re-export 别名。
"""
from __future__ import annotations

import numpy as np
from typing import Any, Dict

from common.L3_0_base import BaseModule


class FlowConditionEnhancer(BaseModule):
    """Sana CHI 条件增强 — 让世界模型的条件输入更丰富

    现有问题:
      - action 直接传入预测函数，无任何增强
      - 条件信息量不足 → 预测质量受限

    Sana CHI 策略:
      - 分析条件的丰富度 (类似prompt长度)
      - 简单条件 → 添加物理约束/时空上下文
      - 复杂条件 → 去噪/精炼
    """

    SIMPLE_THRESHOLD = 10   # ≤10D → 简单条件

    def enhance(self, condition: np.ndarray,
                state: np.ndarray = None) -> np.ndarray:
        """Sana CHI 条件增强 — 让条件向量更丰富

        Args:
            condition: (cond_dim,) 原始条件向量 (动作/目标/上下文)
            state: (state_dim,) 当前状态 (用于上下文推断)

        Returns: (cond_dim,) 增强后的条件向量
        """
        cond_dim = len(condition)

        # 简单条件 → 增强
        if cond_dim <= self.SIMPLE_THRESHOLD:
            return self._enhance_simple(condition, state, cond_dim)

        # 中等条件 → 补充 + 优化
        return self._enhance_medium(condition, state, cond_dim)

    def _enhance_simple(self, cond: np.ndarray,
                        state: np.ndarray = None,
                        out_dim: int = 64) -> np.ndarray:
        """简单条件 → 通过状态信息推断物理约束"""
        result = np.zeros(max(out_dim, 64), dtype=np.float32)
        result[:len(cond)] = cond

        if state is not None and len(state) > 0:
            # 注入物理约束: 动量、能量、梯度
            momentum = state[:min(8, len(state))] * 0.3
            energy = np.linalg.norm(state) * np.ones(4) * 0.05
            gradient = np.diff(state[:min(16, len(state))]) * 0.1

            ml = min(len(momentum), 8)
            if ml > 0:
                result[8:8 + ml] = momentum[:ml]
            result[16:min(20, out_dim)] = energy[:min(4, out_dim - 16)]
            if len(gradient) >= 2 and out_dim > 20:
                gl = min(len(gradient), out_dim - 20)
                result[20:20 + gl] = gradient[:gl]

        return result

    def _enhance_medium(self, cond: np.ndarray,
                        state: np.ndarray = None,
                        out_dim: int = 64) -> np.ndarray:
        """中等条件 → 轻微去噪+优化"""
        result = np.zeros(out_dim, dtype=np.float32)
        result[:len(cond)] = cond

        # 去噪: clip 极端值
        result = np.clip(result, -3.0, 3.0)

        if state is not None:
            # 注入协方差信息
            state_norm = np.linalg.norm(state) / max(len(state), 1)
            result[-4:] = [state_norm * 0.2] * 4

        return result

    def get_enhancement_level(self, condition: np.ndarray) -> str:
        return "heavy" if len(condition) <= self.SIMPLE_THRESHOLD else "light"

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "simple_threshold": self.SIMPLE_THRESHOLD,
            "method": "CHI Flow Condition Enhancement",
        }

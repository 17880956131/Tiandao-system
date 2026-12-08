# -*- coding: utf-8 -*-
"""
天道系统 — 自适应迭代策略 Mixin
================================================
LoopIterationStrategyMixin: 自适应迭代策略

P347 Loop Transformer 自适应迭代专项
创建时间：2026-09-20

功能：
- 包装 DeepTransformerStack 的前向计算
- 根据配置决定迭代次数
- 每次迭代后检测是否收敛
- 收敛则停止，未收敛则继续
- 和好奇心引擎联动：好奇心高 → 增加迭代次数
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch

from common.L3_0_base.config.config_router import load_yaml_config

# [P585 S0 下沉] 原位置在 L4_0_engines.cognitive.convergence；下沉到 L3_0_base 后
# 不再保留 L3→L4 上行依赖，改为方法内懒加载（运行到 _init_loop_iteration 时才 import）。
_logger = logging.getLogger("LoopIterationStrategy")


class LoopIterationStrategyMixin:
    """自适应迭代策略 Mixin

    通过配置启用，不硬编码到 trainer_step.py。

    使用方法：
        class MyTrainer(LoopIterationStrategyMixin, ...):
            def train_step(self, batch, step):
                # 自动使用自适应迭代
                hidden = self.run_loop_iteration(...)
    """

    def _init_loop_iteration(self) -> None:
        """初始化自适应迭代策略（从配置加载）"""
        # 从配置路由加载配置
        try:
            cfg = load_yaml_config("loop_iteration")
            loop_cfg = cfg.get("loop_iteration", {})
        except Exception:
            loop_cfg = {}

        self._loop_enabled = loop_cfg.get("enabled", False)
        self._loop_max_iterations = loop_cfg.get("max_iterations", 10)
        self._loop_min_iterations = loop_cfg.get("min_iterations", 2)

        # 收敛检测配置
        conv_cfg = loop_cfg.get("convergence", {})
        self._loop_conv_enabled = conv_cfg.get("enabled", True)
        self._loop_conv_threshold = conv_cfg.get("threshold", 0.01)
        self._loop_conv_window = conv_cfg.get("window_size", 3)

        # 错误吸引子检测配置
        err_cfg = loop_cfg.get("error_attractor", {})
        self._loop_err_enabled = err_cfg.get("enabled", True)
        self._loop_err_threshold = err_cfg.get("oscillation_threshold", 0.1)

        # 好奇心联动配置
        curiosity_cfg = loop_cfg.get("curiosity_link", {})
        self._loop_curiosity_link_enabled = curiosity_cfg.get("enabled", True)
        self._loop_novelty_weight = curiosity_cfg.get("novelty_weight", 0.5)
        self._loop_exploration_weight = curiosity_cfg.get("exploration_drive_weight", 0.3)

        # 初始化检测器（懒加载 L4 收敛组件，避免 L3→L4 上行依赖）
        from common.L4_0_engines.cognitive.convergence.detector import ConvergenceDetector
        from common.L4_0_engines.cognitive.convergence.error_attractor import ErrorAttractorDetector
        if self._loop_conv_enabled:
            self._convergence_detector = ConvergenceDetector(
                threshold=self._loop_conv_threshold,
                window_size=self._loop_conv_window,
            )
        else:
            self._convergence_detector = None

        if self._loop_err_enabled:
            self._error_attractor_detector = ErrorAttractorDetector(
                oscillation_threshold=self._loop_err_threshold,
            )
        else:
            self._error_attractor_detector = None

        _logger.debug(
            "[LoopIteration] 初始化完成: enabled=%s, max_iter=%d, conv_thresh=%.4f",
            self._loop_enabled,
            self._loop_max_iterations,
            self._loop_conv_threshold,
        )

    def run_loop_iteration(
        self,
        hidden: torch.Tensor,
        context_state: Optional[torch.Tensor] = None,
        cur_state: Optional[Any] = None,
        deep_transformer: Optional[Any] = None,
        step: int = 0,
    ) -> Tuple[torch.Tensor, int, bool]:
        """运行自适应迭代

        Args:
            hidden: 初始隐藏状态
            context_state: 意识上下文状态
            cur_state: 好奇心状态（用于联动调整迭代次数）
            deep_transformer: DeepTransformerStack 实例
            step: 当前训练步数

        Returns:
            (hidden, iterations_used, converged)
        """
        # 如果未启用，直接前向一次
        if not getattr(self, '_loop_enabled', False) or deep_transformer is None:
            # 普通模式：直接前向一次
            try:
                result = deep_transformer(
                    hidden,
                    consciousness_state=context_state,
                    step=step,
                )
                if isinstance(result, tuple):
                    return result[0], 1, False
                return result, 1, False
            except Exception as _e:
                _logger.debug("[LoopIteration] 普通前向失败: %s", _e)
                return hidden, 0, False

        # 自适应迭代模式
        # 根据好奇心调整最大迭代次数
        max_iter = self._loop_max_iterations
        if self._loop_curiosity_link_enabled and cur_state is not None:
            novelty = getattr(cur_state, 'novelty_score', 0.0)
            exploration = getattr(cur_state, 'exploration_drive', 0.0)
            adjustment = novelty * self._loop_novelty_weight + exploration * self._loop_exploration_weight
            max_iter = int(max_iter * (1 + adjustment))
            max_iter = max(self._loop_min_iterations, min(max_iter, self._loop_max_iterations * 2))

        # 重置检测器
        if self._convergence_detector is not None:
            self._convergence_detector.reset()

        # 迭代循环
        states_history: List[torch.Tensor] = [hidden.detach()]
        current_hidden = hidden
        converged = False

        for i in range(max_iter):
            # 至少迭代 min_iterations 次
            if i < self._loop_min_iterations:
                pass  # 继续迭代
            else:
                # 检查收敛
                if self._convergence_detector is not None:
                    if self._convergence_detector.is_converged(current_hidden):
                        converged = True
                        _logger.debug(
                            "[LoopIteration] 第%d次迭代后收敛",
                            i + 1,
                        )
                        break

                # 检查错误吸引子
                if self._error_attractor_detector is not None and len(states_history) >= 3:
                    if self._error_attractor_detector.is_in_error_attractor(states_history[-5:]):
                        _logger.debug(
                            "[LoopIteration] 第%d次迭代检测到错误吸引子，停止",
                            i + 1,
                        )
                        break

            # 执行一次前向
            try:
                result = deep_transformer(
                    current_hidden,
                    consciousness_state=context_state,
                    step=step,
                )
                if isinstance(result, tuple):
                    current_hidden = result[0]
                else:
                    current_hidden = result

                states_history.append(current_hidden.detach())
            except Exception as _e:
                _logger.debug("[LoopIteration] 第%d次迭代失败: %s", i + 1, _e)
                break

        iterations_used = len(states_history) - 1

        # 保存迭代统计
        if not hasattr(self, '_loop_stats'):
            self._loop_stats = []
        self._loop_stats.append({
            'iterations': iterations_used,
            'converged': converged,
            'max_iter': max_iter,
        })
        # 只保留最近100条
        if len(self._loop_stats) > 100:
            self._loop_stats = self._loop_stats[-100:]

        return current_hidden, iterations_used, converged

    def get_loop_stats(self) -> Dict[str, Any]:
        """获取迭代统计信息"""
        if not hasattr(self, '_loop_stats') or not self._loop_stats:
            return {"enabled": getattr(self, '_loop_enabled', False), "stats": None}

        total = len(self._loop_stats)
        avg_iter = sum(s['iterations'] for s in self._loop_stats) / total
        converged_count = sum(1 for s in self._loop_stats if s['converged'])

        return {
            "enabled": getattr(self, '_loop_enabled', False),
            "total_runs": total,
            "avg_iterations": round(avg_iter, 2),
            "converged_ratio": round(converged_count / total, 2),
            "max_iterations_config": self._loop_max_iterations,
        }

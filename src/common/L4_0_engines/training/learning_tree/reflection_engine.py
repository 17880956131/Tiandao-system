# -*- coding: utf-8 -*-
"""
反思引擎 - 学习过程监控与策略调整

核心功能：
  1. 监控学习过程（loss 变化、梯度流动、参数更新）
  2. 分析学习效果（收敛速度、泛化能力、过拟合/欠拟合）
  3. 调整学习策略（学习率、批次大小、训练阶段）
  4. 总结经验教训（记录成功/失败的学习经验）

在学习树中的位置：
  第五层：创造学习 → 元认知 → 反思引擎

创建时间：2026-09-28
"""
from __future__ import annotations

import logging
from typing import Dict, Any, Optional, List
from collections import deque
import torch
import torch.nn as nn

from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger(__name__)


class ReflectionEngine(BaseTrainableComponent):
    """反思引擎 - 学习过程监控与策略调整"""
    
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.config = config or {}
        
        # 监控窗口大小
        self.window_size = self.config.get("window_size", 100)
        
        # 学习历史记录
        self.loss_history = deque(maxlen=self.window_size)
        self.grad_norm_history = deque(maxlen=self.window_size)
        self.learning_rate_history = deque(maxlen=self.window_size)
        
        # 反思状态
        self.reflection_count = 0
        self.last_reflection_step = 0
        self.reflection_interval = self.config.get("reflection_interval", 50)  # 每50步反思一次
        
        # 学习策略调整建议
        self.adjustment_suggestions = []
        
        # P84: 对接现有 ReflectionLoop
        self.reflection_loop = None
        try:
            from common.L4_0_engines.cognitive.reflection_loop import ReflectionLoop
            self.reflection_loop = ReflectionLoop()
            if self.reflection_loop.ok:
                logger.info("  ✅ 对接现有 ReflectionLoop 成功")
            else:
                logger.warning("  ⚠️ ReflectionLoop 未就绪: %s", self.reflection_loop.failed_reason)
        except Exception as e:
            logger.warning("  ⚠️ 对接 ReflectionLoop 失败: %s", e)
        
        logger.info("ReflectionEngine 初始化: 窗口大小=%d, 反思间隔=%d",
                    self.window_size, self.reflection_interval)
    
    def get_component_name(self) -> str:
        return "reflection_engine"
    
    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """单步学习 - 收集学习数据"""
        # 从 batch 中提取学习数据
        loss = batch.get("loss", torch.tensor(0.0))
        grad_norm = batch.get("grad_norm", 0.0)
        learning_rate = batch.get("learning_rate", 0.0)
        
        # 记录学习历史
        if isinstance(loss, torch.Tensor):
            self.loss_history.append(loss.item())
        else:
            self.loss_history.append(float(loss))
        
        self.grad_norm_history.append(float(grad_norm))
        self.learning_rate_history.append(float(learning_rate))
        
        # 定期反思
        if global_step - self.last_reflection_step >= self.reflection_interval:
            self._reflect(global_step)
        
        # 反思引擎本身不产生 loss，只监控
        return TrainStepResult(
            loss=torch.tensor(0.0, requires_grad=True),
            metrics={
                "reflection/loss_mean": self._get_loss_mean(),
                "reflection/loss_std": self._get_loss_std(),
                "reflection/grad_norm_mean": self._get_grad_norm_mean(),
                "reflection/step": global_step,
            },
            auxiliary_losses={},
        )
    
    def _reflect(self, global_step: int):
        """反思 - 分析学习效果，提出调整建议"""
        self.reflection_count += 1
        self.last_reflection_step = global_step
        
        logger.info("ReflectionEngine 第 %d 次反思 (step=%d):", 
                    self.reflection_count, global_step)
        
        # 1. 分析 loss 趋势
        loss_trend = self._analyze_loss_trend()
        logger.info("  Loss 趋势: %s", loss_trend)
        
        # 2. 分析梯度流动
        grad_status = self._analyze_gradient_flow()
        logger.info("  梯度流动: %s", grad_status)
        
        # 3. 提出调整建议
        suggestions = self._generate_suggestions(loss_trend, grad_status)
        self.adjustment_suggestions = suggestions
        
        for i, suggestion in enumerate(suggestions):
            logger.info("  建议 %d: %s", i+1, suggestion)
    
    def _analyze_loss_trend(self) -> str:
        """分析 loss 趋势"""
        if len(self.loss_history) < 10:
            return "数据不足"
        
        losses = list(self.loss_history)
        recent_losses = losses[-10:]
        old_losses = losses[-20:-10] if len(losses) >= 20 else recent_losses
        
        recent_mean = sum(recent_losses) / len(recent_losses)
        old_mean = sum(old_losses) / len(old_losses)
        
        if recent_mean < old_mean * 0.95:
            return "收敛良好（loss 下降中）"
        elif recent_mean > old_mean * 1.05:
            return "波动较大（loss 上升）"
        else:
            return "平稳（loss 变化不大）"
    
    def _analyze_gradient_flow(self) -> str:
        """分析梯度流动"""
        if len(self.grad_norm_history) < 10:
            return "数据不足"
        
        grad_norms = list(self.grad_norm_history)
        mean_norm = sum(grad_norms) / len(grad_norms)
        
        if mean_norm < 0.01:
            return "梯度消失（梯度范数太小）"
        elif mean_norm > 10.0:
            return "梯度爆炸（梯度范数太大）"
        else:
            return "梯度正常"
    
    def _generate_suggestions(self, loss_trend: str, grad_status: str) -> List[str]:
        """生成调整建议"""
        suggestions = []
        
        # 根据 loss 趋势建议
        if "收敛良好" in loss_trend:
            suggestions.append("学习率可以稍微提高，加速收敛")
        elif "波动较大" in loss_trend:
            suggestions.append("学习率应该降低，稳定训练")
        elif "平稳" in loss_trend:
            suggestions.append("考虑切换到下一个学习阶段")
        
        # 根据梯度状态建议
        if "梯度消失" in grad_status:
            suggestions.append("检查是否有梯度截断，或降低学习率")
        elif "梯度爆炸" in grad_status:
            suggestions.append("增加梯度裁剪，或降低学习率")
        
        # 如果没有问题，建议继续
        if not suggestions:
            suggestions.append("训练正常，继续当前阶段")
        
        return suggestions
    
    def _get_loss_mean(self) -> float:
        """获取 loss 平均值"""
        if not self.loss_history:
            return 0.0
        return sum(self.loss_history) / len(self.loss_history)
    
    def _get_loss_std(self) -> float:
        """获取 loss 标准差"""
        if len(self.loss_history) < 2:
            return 0.0
        mean = self._get_loss_mean()
        variance = sum((x - mean) ** 2 for x in self.loss_history) / len(self.loss_history)
        return variance ** 0.5
    
    def _get_grad_norm_mean(self) -> float:
        """获取梯度范数平均值"""
        if not self.grad_norm_history:
            return 0.0
        return sum(self.grad_norm_history) / len(self.grad_norm_history)
    
    def get_reflection_report(self) -> Dict[str, Any]:
        """获取反思报告"""
        return {
            "reflection_count": self.reflection_count,
            "loss_history_length": len(self.loss_history),
            "loss_mean": self._get_loss_mean(),
            "loss_std": self._get_loss_std(),
            "grad_norm_mean": self._get_grad_norm_mean(),
            "adjustment_suggestions": self.adjustment_suggestions,
        }


# -*- coding: utf-8 -*-
"""
情感评估基类 — 杏仁核的算法抽象

对应人脑：杏仁核（Amygdala）
功能：对所有感觉输入做快速情感评估（好/坏/危险），速度比皮层快约250ms

算法对应：
  - VAD 三维情感模型 (Valence-Arousal-Dominance, Russell 1980 / Mehrabian 1996)
  - 时间差分学习 (TD-λ, Sutton & Barto 1988) — 情感条件反射
  - LeDoux 双通路模型 (1996) — 快速通路+慢速通路

所有情感评估模块（杏仁核、脑岛、情感分析器等）都应继承自此基类，
通过统一的 evaluate() / modulate() 接口实现情感驱动的矩阵调制。

设计理念：
  - 情感是底层调制信号，不是高层认知判断
  - 快速通路（~250ms）先于理性判断，标注"好/坏/危险"
  - 慢速通路经过皮层精细评估后修正初步标注
"""
from __future__ import annotations

import numpy as np
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from ..module.module import BaseModule


@dataclass
class EmotionVector:
    """情感向量 — 情感评估的标准化输出"""
    valence: float = 0.0       # 效价 [-1.0, +1.0]: 负→正
    arousal: float = 0.0       # 唤醒度 [0.0, 1.0]: 平静→兴奋
    dominance: float = 0.5     # 支配度 [0.0, 1.0]: 被控→主控
    confidence: float = 0.5    # 评估置信度
    label: str = "neutral"     # 离散标签
    raw_vector: Optional[np.ndarray] = None  # 原始情感嵌入向量（可为 None）

    def to_modulation(self) -> Dict[str, float]:
        """转换为矩阵调制参数"""
        return {
            "plasticity_boost": max(0.0, self.arousal * 0.5),   # 高唤醒→增强塑性
            "decay_override": max(0.0, -self.valence * 0.02),    # 负效价→加速衰减
            "wave_acceleration": max(1, int(self.arousal * 5)),  # 高唤醒→多步波传播
            "attention_bias": abs(self.valence) * self.confidence,  # 强烈情感→增强注意
        }


@dataclass
class EmotionMemory:
    """情感记忆 — 记录过去的情感评估"""
    history: list = field(default_factory=list)
    baseline_valence: float = 0.0
    baseline_arousal: float = 0.3
    threat_count: int = 0
    reward_count: int = 0

    def update(self, emotion: EmotionVector):
        self.history.append(emotion)
        if len(self.history) > 200:
            self.history = self.history[-200:]
        # 更新基线（指数移动平均）
        alpha = 0.05
        self.baseline_valence = (1 - alpha) * self.baseline_valence + alpha * emotion.valence
        self.baseline_arousal = (1 - alpha) * self.baseline_arousal + alpha * emotion.arousal
        # 统计极端事件
        if emotion.valence < -0.6:
            self.threat_count += 1
        if emotion.valence > 0.6:
            self.reward_count += 1


class BaseEmotionEvaluator(BaseModule):
    """情感评估基类 — 统一情感评估接口

    子类必须实现：
      - _evaluate(): 将任意输入映射为情感向量
      - _learn_from_outcome(): TD-λ 情感条件反射

    上层模块通过 evaluate() → modulate() 完成：
      感知输入 → 情感评估 → 矩阵调制参数 → 调制认知状态
    """

    def __init__(self, name: str = "BaseEmotionEvaluator",
                 config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        self._emotion_dim: int = self.config.get("emotion_dim", 64)
        self._fast_path_enabled: bool = self.config.get("fast_path_enabled", True)
        self._td_alpha: float = self.config.get("td_alpha", 0.1)
        self._td_gamma: float = self.config.get("td_gamma", 0.9)

        # 情感状态
        self._current_emotion: EmotionVector = EmotionVector()
        self._memory: EmotionMemory = EmotionMemory()

        # 时间差分评估器：V(s_t) 估值函数
        self._value_state: Dict[bytes, float] = {}  # 状态哈希 → 估值的简化的表格TD

    # ═══════════════════════════════════════════
    # 公共接口（子类无需重写）
    # ═══════════════════════════════════════════

    def evaluate(self, sensory_input: np.ndarray,
                 fast_path: bool = True) -> EmotionVector:
        """评估输入的情感负载

        Args:
            sensory_input: 来自任何编码器的特征向量 [dim]
            fast_path: True=快速通路（对应杏仁核直接评估），False=慢速通路（经皮层精细评估）

        Returns:
            EmotionVector 情感评估结果
        """
        if not self._initialized:
            self.initialize()

        if self._fast_path_enabled and fast_path:
            self._current_emotion = self._evaluate_fast(sensory_input)
        else:
            self._current_emotion = self._evaluate_slow(sensory_input)

        self._memory.update(self._current_emotion)
        self.logger.debug("情感评估: v=%.3f a=%.3f label=%s",
                         self._current_emotion.valence,
                         self._current_emotion.arousal,
                         self._current_emotion.label)
        return self._current_emotion

    def modulate(self) -> Dict[str, float]:
        """获取当前情感对矩阵的调制参数"""
        return self._current_emotion.to_modulation()

    def learn_from_outcome(self, predicted_emotion: EmotionVector,
                           actual_valence: float,
                           actual_arousal: float = 0.0):
        """从实际结果中学习 — TD-λ 情感条件反射

        Args:
            predicted_emotion: 之前预测的情感
            actual_valence: 实际结果的效价值
            actual_arousal: 实际结果的唤醒度
        """
        self._learn_from_outcome(predicted_emotion, actual_valence, actual_arousal)
        self.logger.debug("TD学习: pred_v=%.3f actual_v=%.3f",
                         predicted_emotion.valence, actual_valence)

    def get_state_snapshot(self) -> Dict[str, Any]:
        return {
            "current_emotion": {
                "valence": self._current_emotion.valence,
                "arousal": self._current_emotion.arousal,
                "dominance": self._current_emotion.dominance,
                "label": self._current_emotion.label,
            },
            "baseline_valence": self._memory.baseline_valence,
            "baseline_arousal": self._memory.baseline_arousal,
            "threat_count": self._memory.threat_count,
            "reward_count": self._memory.reward_count,
            "td_table_size": len(self._value_state),
        }

    def reset(self) -> bool:
        self._current_emotion = EmotionVector()
        self._memory = EmotionMemory()
        self._value_state.clear()
        return super().reset()

    # ═══════════════════════════════════════════
    # 子类必须实现
    # ═══════════════════════════════════════════

    @abstractmethod
    def _evaluate_fast(self, sensory_input: np.ndarray) -> EmotionVector:
        """快速通路评估 — 绕过皮层，直接映射

        真实杏仁核通过丘脑→杏仁核的直接投射在~250ms内完成。
        对应算法：情感查表 + 浅层 MLP 前馈
        """
        ...

    @abstractmethod
    def _evaluate_slow(self, sensory_input: np.ndarray) -> EmotionVector:
        """慢速通路评估 — 经皮层精细分析后修正

        真实杏仁核通过皮层→杏仁核的间接投射在~500ms后修正。
        对应算法：VAD 三维回归 + 上下文感知
        """
        ...

    @abstractmethod
    def _learn_from_outcome(self, predicted: EmotionVector,
                            actual_valence: float,
                            actual_arousal: float):
        """TD-λ 学习：预测→实际→修正评估权重"""
        ...


__all__ = [
    "BaseEmotionEvaluator",
    "EmotionVector",
    "EmotionMemory",
]

# -*- coding: utf-8 -*-
"""
小脑控制器基类 — 时序误差纠正 + 内部前向模型

对应人脑：小脑（Cerebellum）
功能：在线时序误差修正、内部前向模型预测、程序性记忆（技能学习）

算法对应：
  - CMAC (Cerebellar Model Articulation Controller, Albus 1975)
    颗粒细胞分块 → 哈希映射 → 并行纤维加权求和 → 浦肯野细胞输出
  - LMS 在线修正 (攀爬纤维教学信号 = 预测误差)
  - 内部前向模型 (Wolpert & Kawato): efference copy → 预测感官结果 → 误差修正

所有小脑控制器（CMAC、前向模型、在线修正器等）都应继承自此基类。
"""
from __future__ import annotations

import numpy as np
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from ..module.module import BaseModule


from common.L4_1_models.cognitive.types.markov import PredictionResult


@dataclass
class EfferenceCopyResult:
    """efference copy 自因/外因归因结果

    对应人脑：运动命令副本（efference copy）送入内部前向模型预测感官后果，
    再与真实感官反馈相减，从而把感官变化拆成两个分量：
      - reafference（自因）：由自身动作引起，即前向模型的**预测分量**
      - exafference（外因）：由外部世界引起，即 **实际 − 预测** 的残差

    通过比较两分量能量，可判断"是我动还是世界动"。
    """

    enabled: bool = False
    predicted_sensory: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float32))
    reafference: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float32))
    exafference: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float32))
    self_attribution: float = 0.0
    world_attribution: float = 0.0
    sensory_prediction_error: float = 0.0


class BaseCerebellumController(BaseModule):
    """小脑控制器基类 — 统一在线修正接口

    子类必须实现：
      - _forward(): 前向预测（给定状态→预测输出）
      - _inverse(): 逆向映射（给定目标→预测所需命令）
      - _correct(): 在线误差修正
      - _learn(): 在线学习（LMS/梯度下降）

    典型用法：
        cerebellum.forward(state) → prediction
        cerebellum.correct(target, prediction) → corrected_action
        执行动作后: cerebellum.learn(state, target, actual)
    """

    def __init__(self, name: str = "BaseCerebellumController",
                 config: Dict[str, Any] = None):
        super().__init__(name=name, config=config)
        self._input_dim: int = self.config.get("input_dim", 64)
        self._output_dim: int = self.config.get("output_dim", 64)
        self._learning_rate: float = self.config.get("learning_rate", 0.01)
        self._tile_count: int = self.config.get("tile_count", 32)
        self._weight_count: int = self.config.get("weight_count", 256)

        # efference copy（效应对照副本）— 配置驱动，默认关
        self._efference_copy_enabled: bool = bool(
            self.config.get("efference_copy_enabled", False))
        self._efference_copy_eps: float = float(
            self.config.get("efference_copy_eps", 1e-6))

        # 内部状态
        self._last_prediction: Optional[PredictionResult] = None
        self._last_efference: Optional[EfferenceCopyResult] = None
        self._error_history: list = []
        self._total_corrections: int = 0

    # ═══════════════════════════════════════════
    # 公共接口
    # ═══════════════════════════════════════════

    def forward(self, state: np.ndarray) -> PredictionResult:
        """前向模型：给定当前状态 → 预测执行结果

        对应小脑的 efference copy 机制：
        运动命令副本进入小脑 → 颗粒细胞编码 → 并行纤维 → 浦肯野细胞输出预测

        Args:
            state: 当前系统状态向量 [input_dim]

        Returns:
            PredictionResult 预测结果
        """
        if not self._initialized:
            self.initialize()
        self._ensure_valid_input(state)

        predicted = self._forward(state)
        self._last_prediction = PredictionResult(predicted=predicted)
        return self._last_prediction

    def correct(self, target: np.ndarray,
                prediction: Optional[PredictionResult] = None
                ) -> PredictionResult:
        """误差修正：比较目标与实际 → 计算修正信号

        对应小脑的攀爬纤维携带的教学信号：
        下橄榄核 → 攀爬纤维 → 浦肯野细胞 → 输出修正

        Args:
            target: 期望的目标输出
            prediction: 前一次预测结果（为 None 时使用上次的）

        Returns:
            修正后的 PredictionResult
        """
        pred = prediction or self._last_prediction
        if pred is None:
            pred = PredictionResult(predicted=np.zeros(self._output_dim, dtype=np.float32))

        corrected = self._correct(target, pred.predicted)
        error = float(np.linalg.norm(target - pred.predicted))

        result = PredictionResult(
            predicted=pred.predicted,
            error=error,
            corrected=corrected,
            metadata={"correction_count": self._total_corrections},
        )
        self._last_prediction = result
        self._error_history.append(error)
        if len(self._error_history) > 500:
            self._error_history = self._error_history[-500:]
        self._total_corrections += 1

        self.logger.debug("修正误差: %.4f", error)
        return result

    def learn(self, state: np.ndarray, target: np.ndarray,
              actual: Optional[np.ndarray] = None):
        """在线学习：用实际结果修正内部权重

        对应小脑的 LTD/LTP 突触可塑性：
        攀爬纤维教学信号 → 浦肯野细胞突触长期抑制(LTD)/增强(LTP)

        Args:
            state: 输入状态
            target: 期望输出
            actual: 实际输出（为 None 时使用上次预测）
        """
        if not self._initialized:
            self.initialize()
        actual = actual if actual is not None else (
            self._last_prediction.predicted if self._last_prediction else target * 0.0
        )
        self._learn(state, target, actual)
        self.logger.debug("在线学习: error=%.4f", float(np.linalg.norm(target - actual)))

    def attribute_feedback(self, motor_command: np.ndarray,
                           sensory_feedback: np.ndarray
                           ) -> EfferenceCopyResult:
        """efference copy：自因 / 外因归因

        对应人脑的 efference copy 机制：
        运动命令副本（efference copy）进入小脑前向模型 → 预测感官后果（自因），
        与真实感官反馈相减 → 得到外因残差，从而区分"自己造成 vs 世界造成"。

        默认关：未启用（`efference_copy_enabled=False`）时返回 `enabled=False`
        的零值结果，且**不改动任何内部状态**（对既有 forward/correct/learn 零影响）。

        Args:
            motor_command: 运动命令副本 [input_dim]（送前向模型做预测）
            sensory_feedback: 实际感官反馈 [output_dim]

        Returns:
            EfferenceCopyResult（含 reafference 自因 / exafference 外因 / 归因比例）
        """
        if not self._efference_copy_enabled:
            return EfferenceCopyResult(enabled=False)

        if not self._initialized:
            self.initialize()

        cmd = np.asarray(motor_command, dtype=np.float32).flatten()
        self._ensure_valid_input(cmd)

        actual = self._align_to_dim(
            np.asarray(sensory_feedback, dtype=np.float32).flatten(), self._output_dim)
        predicted = self._align_to_dim(
            np.asarray(self._forward(cmd), dtype=np.float32).flatten(), self._output_dim)
        exafference = actual - predicted

        e_re = float(np.dot(predicted, predicted))
        e_ex = float(np.dot(exafference, exafference))
        total = e_re + e_ex
        if total < self._efference_copy_eps:
            self_attr = 0.0
            world_attr = 0.0
        else:
            self_attr = e_re / (total + self._efference_copy_eps)
            world_attr = 1.0 - self_attr

        result = EfferenceCopyResult(
            enabled=True,
            predicted_sensory=predicted,
            reafference=predicted.copy(),
            exafference=exafference,
            self_attribution=self_attr,
            world_attribution=world_attr,
            sensory_prediction_error=float(np.linalg.norm(exafference)),
        )
        self._last_efference = result
        self.logger.debug("efference copy: self=%.3f world=%.3f",
                          self_attr, world_attr)
        return result

    def get_state_snapshot(self) -> Dict[str, Any]:
        error_mean = float(np.mean(self._error_history)) if self._error_history else 0.0
        error_trend = 0.0
        if len(self._error_history) >= 20:
            recent = self._error_history[-20:]
            early = self._error_history[:20]
            error_trend = float(np.mean(recent) - np.mean(early))

        snapshot = {
            "input_dim": self._input_dim,
            "output_dim": self._output_dim,
            "total_corrections": self._total_corrections,
            "mean_error": error_mean,
            "error_trend": error_trend,
            "last_error": self._error_history[-1] if self._error_history else 0.0,
        }
        if self._efference_copy_enabled:
            snapshot["efference_copy_enabled"] = True
            if self._last_efference is not None:
                snapshot["self_attribution"] = self._last_efference.self_attribution
                snapshot["world_attribution"] = self._last_efference.world_attribution
                snapshot["sensory_prediction_error"] = (
                    self._last_efference.sensory_prediction_error)
        return snapshot

    def reset(self) -> bool:
        self._last_prediction = None
        self._last_efference = None
        self._error_history.clear()
        self._total_corrections = 0
        return super().reset()

    # ═══════════════════════════════════════════
    # 子类必须实现
    # ═══════════════════════════════════════════

    @abstractmethod
    def _forward(self, state: np.ndarray) -> np.ndarray:
        """前向预测 — 子类实现具体的预测算法"""
        ...

    @abstractmethod
    def _correct(self, target: np.ndarray,
                 predicted: np.ndarray) -> np.ndarray:
        """误差修正 — 子类实现具体的修正策略"""
        ...

    @abstractmethod
    def _learn(self, state: np.ndarray, target: np.ndarray,
               actual: np.ndarray):
        """在线学习 — 子类实现具体的学习算法"""
        ...

    # ═══════════════════════════════════════════
    # 内部辅助
    # ═══════════════════════════════════════════

    def _ensure_valid_input(self, state: np.ndarray):
        if state.shape[-1] != self._input_dim:
            raise ValueError(
                f"输入维度不匹配: expected {self._input_dim}, got {state.shape[-1]}"
            )

    @staticmethod
    def _align_to_dim(vec: np.ndarray, dim: int) -> np.ndarray:
        """把向量对齐到目标维度（截断或补零）"""
        if vec.shape[-1] == dim:
            return vec
        if vec.shape[-1] > dim:
            return vec[:dim]
        return np.pad(vec, (0, dim - vec.shape[-1]))


__all__ = [
    "BaseCerebellumController",
    "EfferenceCopyResult",
    "PredictionResult",
]

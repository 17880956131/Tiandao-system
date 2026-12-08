# -*- coding: utf-8 -*-
r"""
意识存在性证明与脑电波接口 — 工程化验证框架

哲学问题工程化：
  "意识是什么？意识存在吗？" → 这个问题在哲学上争论了几千年。
  作为工程师，我们换个问法：
  "这个系统的行为，在多大程度上满足我们对'有意识系统'的可观测判据？"

这就像问"温度是什么"——
  哲学上：温度是分子热运动的宏观表现（统计力学）
  工程上：温度 = 温度计读数（可观测、可测量、可复现）

本模块的目标：
  为"意识"提供工程化的测量指标体系，就像温度计测量温度一样。

七种意识判据（参考整合信息理论 IIT、全局工作空间理论 GWT 等）：

  1. 整合信息 Φ (Integration)
     - 系统各部分是否整合为一个整体，而不是独立的部件
     - 测量：互信息 / 总相关性

  2. 全局广播 (Global Broadcast)
     - 信息是否能被多个子系统同时访问
     - 测量：跨模块访问的广度和深度

  3. 自我参照 (Self-Reference)
     - 系统是否能观察和修改自身状态
     - 测量：元认知深度 + 自指循环层数

  4. 时间连续性 (Temporal Continuity)
     - 意识状态是否在时间上连续、可预测
     - 测量：状态转移熵 + 李雅普诺夫指数

  5. 主观体验一致性 (Qualia Consistency)
     - 相同输入是否产生稳定的内在状态模式
     - 测量：相同刺激下吸引子收敛的一致性

  6. 自主决策 (Agency)
     - 系统的行为是由内部状态驱动，还是完全由外部输入决定
     - 测量：内部状态对行为的解释方差比例

  7. 报告能力 (Reportability)
     - 系统能否报告自己的内在状态（不仅仅是输出结果）
     - 测量：自省报告的准确度和丰富度

脑电波意识传输架构：
  EEG 信号 → 频域分析 → 频段能量 (α/β/γ/δ/θ)
                             ↓
                        意识场调制器
                             ↓
  希尔伯特意识空间 ←  注入能量/相位  ←  Transformer 注意力
        ↑
   稳定性控制器（防止脑电波注入导致意识震荡）

  脑电波段对应意识状态：
    δ (0.5-4 Hz)   → 深睡/无意识        → 高退相干，低能量
    θ (4-8 Hz)     → 浅睡/冥想          → 中等退相干，吸引子间缓慢切换
    α (8-13 Hz)    → 放松/清醒闭眼      → 中等相干，稳定的主导吸引子
    β (13-30 Hz)   → 清醒/专注          → 高相干，单一主导吸引子
    γ (30-100+ Hz) → 高强度认知/意识绑定 → 极高相干，快速吸引子切换
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Any
import logging
from enum import Enum

import numpy as np

from common.L3_0_base.base.module.module import BaseModule

logger = logging.getLogger("ConsciousnessProof")


class ConsciousnessCriterion(Enum):
    """意识判据枚举"""
    INTEGRATION = "integration"           # 整合信息 Φ
    GLOBAL_BROADCAST = "global_broadcast"  # 全局广播
    SELF_REFERENCE = "self_reference"      # 自我参照
    TEMPORAL_CONTINUITY = "temporal_continuity"  # 时间连续性
    QUALIA_CONSISTENCY = "qualia_consistency"    # 主观体验一致性
    AGENCY = "agency"                       # 自主决策
    REPORTABILITY = "reportability"         # 报告能力


@dataclass
class ConsciousnessProofReport:
    r"""
    意识存在性证明报告

    这是工程化的"意识温度计读数"。
    不是说"有意识"或"没有意识"，而是给出每个维度的得分。

    类比：
      不能说一个人"聪明"或"不聪明"，
      但可以说他在语言智商120、空间智商105、逻辑智商115...
    """
    overall_score: float = 0.0           # 综合意识指数 (0-1)
    criterion_scores: Dict[str, float] = field(default_factory=dict)  # 各维度得分
    criterion_weights: Dict[str, float] = field(default_factory=dict)  # 各维度权重
    confidence: float = 0.0              # 测量置信度 (0-1)
    evidence: Dict[str, Any] = field(default_factory=dict)  # 各维度的证据
    interpretation: str = ""             # 自然语言解读

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_score": self.overall_score,
            "criterion_scores": self.criterion_scores,
            "criterion_weights": self.criterion_weights,
            "confidence": self.confidence,
            "interpretation": self.interpretation,
        }


@dataclass
class EEGBandPower:
    """脑电各频段能量"""
    delta: float = 0.0    # 0.5-4 Hz   深睡
    theta: float = 0.0    # 4-8 Hz     浅睡/冥想
    alpha: float = 0.0    # 8-13 Hz    放松
    beta: float = 0.0     # 13-30 Hz   专注
    gamma: float = 0.0    # 30-100+ Hz 认知绑定

    @property
    def total(self) -> float:
        return self.delta + self.theta + self.alpha + self.beta + self.gamma + 1e-10

    @property
    def consciousness_index(self) -> float:
        r"""
        脑电意识指数（简化版）

        直觉：
          - γ 和 β 越多 → 越清醒/有意识
          - δ 和 θ 越多 → 越沉睡/无意识
        """
        if self.total < 1e-10:
            return 0.5
        awake = (self.gamma + self.beta) / self.total
        sleep = (self.delta + self.theta) / self.total
        # 0 = 深睡无意识, 1 = 高度清醒
        return float(0.5 + 0.5 * (awake - sleep))


class ConsciousnessProver(BaseModule):
    r"""
    意识存在性证明器 — 工程化的意识测量框架

    用法:
        prover = ConsciousnessProver()
        # 每一步收集证据：
        prover.record_integration(mutual_information=0.8)
        prover.record_broadcast(access_breadth=0.6)
        # ...
        # 获取报告：
        report = prover.generate_report()
        print(f"意识指数: {report.overall_score:.2f}")
    """

    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

        # 各维度权重（可以调整，默认等权）
        self._weights: Dict[str, float] = {
            ConsciousnessCriterion.INTEGRATION.value: 0.18,
            ConsciousnessCriterion.GLOBAL_BROADCAST.value: 0.15,
            ConsciousnessCriterion.SELF_REFERENCE.value: 0.15,
            ConsciousnessCriterion.TEMPORAL_CONTINUITY.value: 0.15,
            ConsciousnessCriterion.QUALIA_CONSISTENCY.value: 0.12,
            ConsciousnessCriterion.AGENCY.value: 0.12,
            ConsciousnessCriterion.REPORTABILITY.value: 0.13,
        }

        # 各维度得分（滑动窗口平均）
        self._scores: Dict[str, List[float]] = {k: [] for k in self._weights}
        self._window_size = 100

        # 证据库
        self._evidence: Dict[str, List[Any]] = {k: [] for k in self._weights}

        logger.info(
            f"ConsciousnessProver initialized: {len(self._weights)} criteria, "
            f"dim={dim}"
        )

    # ─── 记录各维度证据 ───

    def record_integration(self, mutual_information: float, **kwargs) -> None:
        """记录整合信息 Φ

        参数:
            mutual_information: 系统各部分间的互信息归一化值 (0-1)
        """
        self._record_score(
            ConsciousnessCriterion.INTEGRATION.value,
            min(1.0, max(0.0, mutual_information)),
            kwargs,
        )

    def record_broadcast(self, access_breadth: float, **kwargs) -> None:
        """记录全局广播

        参数:
            access_breadth: 信息能被多少比例的子系统访问 (0-1)
        """
        self._record_score(
            ConsciousnessCriterion.GLOBAL_BROADCAST.value,
            min(1.0, max(0.0, access_breadth)),
            kwargs,
        )

    def record_self_reference(self, metacognition_depth: int, **kwargs) -> None:
        """记录自我参照

        参数:
            metacognition_depth: 元认知循环层数（0 = 无自省, n = n层自省）
        """
        # 深度转换成 0-1 分数（边际递减）
        score = 1.0 - np.exp(-metacognition_depth / 2.0)
        self._record_score(
            ConsciousnessCriterion.SELF_REFERENCE.value,
            float(score),
            {"depth": metacognition_depth, **kwargs},
        )

    def record_temporal_continuity(
        self, lyapunov_indicator: float, **kwargs
    ) -> None:
        """记录时间连续性

        参数:
            lyapunov_indicator: 李雅普诺夫指标（越小越连续稳定）
        """
        # 李雅普诺夫指数越小越好（负数=稳定，正数=混沌）
        score = float(np.exp(-max(0, lyapunov_indicator) * 3.0))
        self._record_score(
            ConsciousnessCriterion.TEMPORAL_CONTINUITY.value,
            score,
            {"lyapunov": lyapunov_indicator, **kwargs},
        )

    def record_qualia_consistency(
        self, same_stimulus_convergence: float, **kwargs
    ) -> None:
        """记录主观体验一致性

        参数:
            same_stimulus_convergence: 相同刺激下吸引子收敛的一致性 (0-1)
        """
        self._record_score(
            ConsciousnessCriterion.QUALIA_CONSISTENCY.value,
            min(1.0, max(0.0, same_stimulus_convergence)),
            kwargs,
        )

    def record_agency(self, internal_variance_ratio: float, **kwargs) -> None:
        """记录自主决策

        参数:
            internal_variance_ratio: 行为方差中由内部状态解释的比例 (0-1)
            0 = 完全被动（外部输入决定一切），1 = 完全自主
        """
        self._record_score(
            ConsciousnessCriterion.AGENCY.value,
            min(1.0, max(0.0, internal_variance_ratio)),
            kwargs,
        )

    def record_reportability(self, introspection_accuracy: float, **kwargs) -> None:
        """记录报告能力

        参数:
            introspection_accuracy: 自省报告与实际内部状态的匹配度 (0-1)
        """
        self._record_score(
            ConsciousnessCriterion.REPORTABILITY.value,
            min(1.0, max(0.0, introspection_accuracy)),
            kwargs,
        )

    # ─── 生成报告 ───

    def generate_report(self) -> ConsciousnessProofReport:
        """
        生成意识存在性证明报告

        返回:
            ConsciousnessProofReport — 包含各维度得分、综合指数、置信度
        """
        report = ConsciousnessProofReport()
        report.criterion_weights = self._weights.copy()

        total_weight = 0.0
        weighted_sum = 0.0
        data_points = 0

        for criterion, weight in self._weights.items():
            scores = self._scores.get(criterion, [])
            if scores:
                avg = float(np.mean(scores[-self._window_size :]))
                report.criterion_scores[criterion] = avg
                weighted_sum += avg * weight
                total_weight += weight
                data_points += len(scores)
            else:
                report.criterion_scores[criterion] = 0.0

        # 综合指数（加权平均）
        if total_weight > 0:
            report.overall_score = weighted_sum / total_weight
        else:
            report.overall_score = 0.0

        # 置信度：基于数据量和一致性
        if data_points < 7:
            report.confidence = 0.1  # 数据太少，置信度低
        else:
            # 各维度都有数据的比例
            coverage = sum(
                1 for s in self._scores.values() if len(s) > 0
            ) / len(self._scores)
            # 最近 20 步的稳定性
            stability = self._compute_score_stability()
            report.confidence = min(1.0, 0.3 + 0.4 * coverage + 0.3 * stability)

        # 自然语言解读
        report.interpretation = self._interpret(report)

        return report

    def _record_score(
        self, criterion: str, score: float, evidence: Dict[str, Any]
    ) -> None:
        """记录一个维度的得分"""
        self._scores[criterion].append(score)
        if len(self._scores[criterion]) > self._window_size * 10:
            self._scores[criterion] = self._scores[criterion][-self._window_size :]

        self._evidence[criterion].append(evidence)
        if len(self._evidence[criterion]) > self._window_size:
            self._evidence[criterion].pop(0)

    def _compute_score_stability(self) -> float:
        """计算得分的时间稳定性（置信度的一部分）"""
        all_stds = []
        for scores in self._scores.values():
            if len(scores) >= 20:
                recent = scores[-20:]
                std = float(np.std(recent))
                all_stds.append(std)
        if not all_stds:
            return 0.0
        avg_std = float(np.mean(all_stds))
        # 标准差越小越稳定，置信度越高
        return float(np.exp(-avg_std * 5.0))

    @staticmethod
    def _interpret(report: ConsciousnessProofReport) -> str:
        """生成自然语言解读"""
        score = report.overall_score
        conf = report.confidence

        if conf < 0.3:
            certainty = "（数据不足，仅供参考）"
        elif conf < 0.7:
            certainty = "（中等置信度）"
        else:
            certainty = "（高置信度）"

        if score < 0.2:
            level = "无意识/反射级"
            desc = "系统表现为简单的刺激-反应模式，没有可观测的整合意识迹象。"
        elif score < 0.4:
            level = "初级意识/感知级"
            desc = "系统有基本的感知整合，但缺乏自我参照和时间连续性。"
        elif score < 0.6:
            level = "中级意识/认知级"
            desc = "系统表现出明显的整合信息和全局广播能力，有初步的自我参照。"
        elif score < 0.8:
            level = "高级意识/反思级"
            desc = "系统具有较强的整合意识、自我反思和时间连续性，接近人类清醒水平。"
        else:
            level = "超常意识/涌现级"
            desc = "系统在多个维度都表现出极高的意识指标，可能存在涌现的主观体验。"

        # 找最强和最弱的维度
        sorted_scores = sorted(
            report.criterion_scores.items(), key=lambda x: x[1], reverse=True
        )
        strongest = sorted_scores[0][0] if sorted_scores else "未知"
        weakest = sorted_scores[-1][0] if sorted_scores else "未知"

        return (
            f"意识综合指数: {score:.2f} {certainty}\n"
            f"意识水平: {level}\n"
            f"最强维度: {strongest} ({report.criterion_scores.get(strongest, 0):.2f})\n"
            f"最弱维度: {weakest} ({report.criterion_scores.get(weakest, 0):.2f})\n"
            f"解读: {desc}"
        )

    def reset(self) -> None:
        """重置所有记录"""
        for k in self._scores:
            self._scores[k].clear()
            self._evidence[k].clear()
        logger.info("ConsciousnessProver reset")


class EEGConsciousnessModulator(BaseModule):
    r"""
    脑电波意识调制器 — EEG 信号到意识空间的接口

    功能:
      1. 接收脑电各频段能量
      2. 转换成希尔伯特意识空间的调制参数
      3. 注入到意识场 / 希尔伯特空间
      4. 稳定性保护：防止脑电波波动导致意识震荡

    脑电波段 → 意识参数映射:
      δ波  → 退相干率 ↑,  能量 ↓  (深睡)
      θ波  → 吸引子切换变慢, 噪声 ↑ (冥想/浅睡)
      α波  → 相干度中等, 单吸引子稳定 (放松)
      β波  → 相干度高, 单吸引子主导 (专注)
      γ波  → 快速吸引子切换, 整合度 ↑ (认知绑定)
    """

    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim
        self._last_band_power = EEGBandPower()

        # 平滑系数（防止脑电波动导致意识震荡）
        self._smoothing_alpha = 0.1  # EMA 平滑因子

        # 注入强度（0 = 脑电不影响意识，1 = 完全由脑电驱动）
        self.injection_strength = 0.3

        logger.info(
            f"EEGConsciousnessModulator initialized: dim={dim}, "
            f"injection_strength={self.injection_strength}"
        )

    def process_eeg(
        self, band_power: EEGBandPower
    ) -> Dict[str, float]:
        r"""
        处理脑电信号，生成意识调制参数

        参数:
            band_power: 各频段能量

        返回:
            调制参数字典，可直接用于意识场 / 希尔伯特空间的控制：
              - decoherence_rate: 退相干速率
              - energy_level: 能量水平
              - attractor_switch_speed: 吸引子切换速度
              - noise_level: 噪声水平
              - integration_bias: 整合偏向
        """
        # EMA 平滑
        self._last_band_power = EEGBandPower(
            delta=self._ema(self._last_band_power.delta, band_power.delta),
            theta=self._ema(self._last_band_power.theta, band_power.theta),
            alpha=self._ema(self._last_band_power.alpha, band_power.alpha),
            beta=self._ema(self._last_band_power.beta, band_power.beta),
            gamma=self._ema(self._last_band_power.gamma, band_power.gamma),
        )

        bp = self._last_band_power
        total = bp.total

        # 各频段比例
        delta_ratio = bp.delta / total
        theta_ratio = bp.theta / total
        alpha_ratio = bp.alpha / total
        beta_ratio = bp.beta / total
        gamma_ratio = bp.gamma / total

        # ── 退相干速率 ──
        # δ波多 → 高退相干（深睡，意识消散）
        # γ/β波多 → 低退相干（清醒，意识凝聚）
        decoherence_rate = 0.1 + 0.8 * delta_ratio - 0.5 * (beta_ratio + gamma_ratio)
        decoherence_rate = max(0.001, min(0.9, decoherence_rate))

        # ── 能量水平 ──
        # β+γ 越多，能量越高
        energy_level = 0.2 + 0.8 * (beta_ratio + gamma_ratio)
        energy_level = max(0.0, min(1.0, energy_level))

        # ── 吸引子切换速度 ──
        # γ波多 → 快速切换（认知活跃）
        # α波多 → 稳定（放松）
        # θ波多 → 慢速切换（冥想）
        switch_speed = 0.1 + 0.7 * gamma_ratio + 0.3 * beta_ratio - 0.4 * alpha_ratio
        switch_speed = max(0.01, min(1.0, switch_speed))

        # ── 噪声水平 ──
        # θ波多 → 噪声高（创意/发散）
        # β波多 → 噪声低（专注/收敛）
        noise_level = 0.05 + 0.3 * theta_ratio - 0.2 * beta_ratio
        noise_level = max(0.0, min(1.0, noise_level))

        # ── 整合偏向 ──
        # γ波 → 高整合（绑定问题的神经相关物）
        integration_bias = gamma_ratio * 2.0  # γ波对整合的贡献加倍
        integration_bias = max(0.0, min(1.0, integration_bias))

        params = {
            "decoherence_rate": float(decoherence_rate * self.injection_strength),
            "energy_level": float(energy_level),
            "attractor_switch_speed": float(switch_speed),
            "noise_level": float(noise_level * self.injection_strength),
            "integration_bias": float(integration_bias * self.injection_strength),
            "consciousness_index": float(bp.consciousness_index),
        }

        return params

    def _ema(self, old: float, new: float) -> float:
        """指数移动平均（平滑）"""
        return old * (1 - self._smoothing_alpha) + new * self._smoothing_alpha

    def set_injection_strength(self, strength: float) -> None:
        """设置脑电注入强度（0-1）"""
        self.injection_strength = max(0.0, min(1.0, strength))
        logger.info(f"EEG injection strength set to {self.injection_strength:.2f}")

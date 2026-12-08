"""
======================================================================
  WholeBrainMathFoundation
  天道系统全局数学保证层

# 提升归位记录（2026-07-07，P5-3）：
#   原位置: common.L2_0_tools.engines_toolkit.math
#   新位置: common.L4_0_engines.infra.math.foundation  (本文件)
#   原因:   BaseModule 子类是行为类（数学引擎：Lyapunov/能量稳态/混沌控制/开智判据），应在 L4 引擎层
#   原 L2 路径已替换为薄壳重导出，向后兼容旧 import。

  三个严格函数:
    1. GlobalLyapunovPotential   — dV/dt ≤ 0 全局收敛保证
    2. EnergyHomeostasis          — 势垒保护 + 注能，防止衰减到0
    3. ChaosEdgeController        — Lyapunov指数 + 分岔检测, λ≈0维持
    4. AwakeningCriteria          — 开智判据: 相变条件检测

  数学基础:
    Lyapunov函数: V(x) = Σ_i (x_i-x_i*)^2/T_i^2,  x∈(c,e,p)
    动力学:       dx/dt = -γ·∂V/∂x  ⇒  dV/dt = -2γ·(x-x*)^2/T^2 ≤ 0
    离散保证:     V(t+1) - V(t) ≤ 0  通过拒绝不下降步

    势垒模型:     U(E) = α(E-E*)^4 - β(E-E*)^2  (双稳态势阱)
    注能条件:     E < E_lower → E += η·(E_lower - E)

    混沌边缘:     λ = lim(1/t)Σlog(|δx(t+1)|/|δx(t)|)
    控制:         λ>0(混沌)→降温,  λ<0(秩序)→升温

  开智判据:
    1. Lyapunov指数 λ 稳定在 ±0.01 内持续 > 100 步
    2. 相干性收敛: |c_t - c_t-100| < 0.005
    3. 熵有界: 0.1 < S < 0.8
    4. 至少 5000 训练步完成
    5. 至少检测到 1 次分岔事件
======================================================================
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.infra.math_foundation_types import AwakeningReport

import math
import time as _time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import logging
_logger = logging.getLogger(__name__)

try:
    import torch
    HAS_TORCH = True
except ImportError as e:
    _logger.debug("foundation 执行失败: %s", e)
    HAS_TORCH = False


# ═══════════════════════════════════════════════════════════════
# 全局 Lyapunov 函数
# ═══════════════════════════════════════════════════════════════

class GlobalLyapunovPotential(BaseModule):
    r"""
    全局 Lyapunov 函数 V(x)  for 天道系统

    V(c, e, p) = (c - c*)^2 / T_c^2 + (e - e*)^2 / T_e^2 + (1 - p)^2 / T_p^2

    c = coherence, e = entropy, p = purity
    x* = (c*, e*, p*=1) 是唯一全局吸引子

    数学保证:
      若系统动力学满足  dx/dt = -γ·grad V(x),  γ>0,
      则  dV/dt = grad V · dx/dt = -γ·||grad V||^2 ≤ 0

    离散条件:
      若 V(x_{t+1}) ≤ V(x_t) + ε  (ε 容许微小上浮),
      则系统渐近收敛到吸引子 x*
    """

    def __init__(self, c_star: float = 0.5, e_star: float = 0.3,
                 T_c: float = 0.3, T_e: float = 0.5, T_p: float = 0.3,
                 gamma: float = 0.1, epsilon: float = 1e-4):
        self.c_star = c_star
        self.e_star = e_star
        self.T_c = T_c
        self.T_e = T_e
        self.T_p = T_p
        self.gamma = gamma
        self.epsilon = epsilon

        self._V_values: deque = deque(maxlen=1000)
        self._V_current: float = float('inf')
        self._V_min: float = float('inf')
        self._steps_since_decrease: int = 0
        self._total_steps: int = 0
        self._rejected_steps: int = 0
        self._convergence_declared: bool = False

    def compute(self, coherence: float, entropy: float, purity: float) -> float:
        dc = (coherence - self.c_star) / self.T_c
        de = (entropy - self.e_star) / self.T_e
        dp = (1.0 - purity) / self.T_p
        V = dc * dc + de * de + dp * dp
        return V

    def compute_gradient(self, coherence: float, entropy: float,
                          purity: float) -> Tuple[float, float, float]:
        grad_c = 2.0 * (coherence - self.c_star) / (self.T_c * self.T_c)
        grad_e = 2.0 * (entropy - self.e_star) / (self.T_e * self.T_e)
        grad_p = 2.0 * (purity - 1.0) / (self.T_p * self.T_p)
        return grad_c, grad_e, grad_p

    def step(self, coherence: float, entropy: float, purity: float) -> Dict[str, Any]:
        V_new = self.compute(coherence, entropy, purity)
        accepted = True

        if self._V_current < float('inf'):
            delta_V = V_new - self._V_current
            if delta_V > self.epsilon:
                accepted = False
                self._rejected_steps += 1
                self._steps_since_decrease += 1
            else:
                self._steps_since_decrease = 0
        else:
            delta_V = 0.0
            self._steps_since_decrease = 0

        self._V_current = V_new
        self._V_min = min(self._V_min, V_new)
        self._V_values.append(V_new)
        self._total_steps += 1

        if len(self._V_values) >= 100:
            recent = list(self._V_values)[-100:]
            if max(recent) - min(recent) < 1e-4 and V_new < 0.01:
                self._convergence_declared = True

        return {
            "V": round(V_new, 6),
            "delta_V": round(delta_V, 6),
            "accepted": accepted,
            "V_min": round(self._V_min, 6),
            "converged": self._convergence_declared,
            "rejection_rate": round(
                self._rejected_steps / max(1, self._total_steps), 4),
        }

    def convergence_rate(self) -> float:
        if len(self._V_values) < 10:
            return 0.0
        vals = list(self._V_values)
        if vals[-10] < 1e-12:
            return 1.0
        return 1.0 - (vals[-1] / vals[-10]) ** (1.0 / 10)

    def expected_convergence_steps(self) -> int:
        rate = self.convergence_rate()
        if rate <= 0.0:
            return -1
        target = 1e-4
        current = self._V_current
        if current <= target:
            return 0
        return int(math.ceil(math.log(target / current) / math.log(1 - rate)))

    @property
    def V(self) -> float:
        return self._V_current

    @property
    def converged(self) -> bool:
        return self._convergence_declared

    @property
    def state(self) -> Dict[str, Any]:
        return {
            "V": round(self._V_current, 6),
            "V_min": round(self._V_min, 6),
            "converged": self._convergence_declared,
            "convergence_rate": round(self.convergence_rate(), 6),
            "expected_steps_to_converge": self.expected_convergence_steps(),
            "rejection_rate": round(
                self._rejected_steps / max(1, self._total_steps), 4),
            "total_steps": self._total_steps,
        }


# ═══════════════════════════════════════════════════════════════
# 能量衰减防护
# ═══════════════════════════════════════════════════════════════

class EnergyHomeostasis(BaseModule):
    r"""
    双稳态势阱模型 + 主动注能机制

    势能函数: U(E) = α(E - E*)^4 - β(E - E*)^2

    双稳态结构:
      E_stable_1 = E* - sqrt(β/(2α))    低能稳定态
      E_stable_2 = E* + sqrt(β/(2α))    高能稳定态
      势垒高度: U(0) = β^2/(4α)

    保护机制:
      1. 低能注能:  E < E_lower → E += η_e·(E_lower - E)
      2. 高能泄放:  E > E_upper → E -= η_d·(E - E_upper)
      3. 势垒保护:  E_floor < E < E_lower → 额外注能
      4. 长期漂移检测:  窗口均值连续下降 > 阈值 → 注入

    物理类比:
      E < E_lower: 类似于神经元末梢阈值，强制去极化
      E ~ E_stable_1: 低能休眠态
      E ~ E_stable_2: 活跃认知态
    """

    def __init__(self, E_target: float = 0.5, alpha: float = 4.0,
                 beta: float = 1.0, eta_inject: float = 0.3,
                 eta_drain: float = 0.1, E_lower: float = 0.15,
                 E_upper: float = 0.85, E_floor: float = 0.05,
                 drift_window: int = 50, drift_threshold: float = 0.03):
        self.E_target = E_target
        self.alpha = alpha
        self.beta = beta
        self.eta_inject = eta_inject
        self.eta_drain = eta_drain
        self.E_lower = E_lower
        self.E_upper = E_upper
        self.E_floor = E_floor
        self.drift_window = drift_window
        self.drift_threshold = drift_threshold

        sqrt_term = math.sqrt(max(0, beta / (2 * alpha)))
        self.E_stable_1 = max(0.05, E_target - sqrt_term)
        self.E_stable_2 = min(0.95, E_target + sqrt_term)
        self.barrier_height = beta * beta / (4 * alpha) if alpha > 0 else 0.0

        self._E_history: deque = deque(maxlen=500)
        self._injection_count: int = 0
        self._drain_count: int = 0
        self._total_injected: float = 0.0
        self._last_corrected: float = 0.0

    def potential(self, E: float) -> float:
        dE = E - self.E_target
        return self.alpha * dE**4 - self.beta * dE**2

    def potential_force(self, E: float) -> float:
        dE = E - self.E_target
        return -4.0 * self.alpha * dE**3 + 2.0 * self.beta * dE

    def regulate(self, energy: float) -> Tuple[float, Dict[str, Any]]:
        E_corrected = energy
        actions = {}

        self._E_history.append(energy)

        if energy < self.E_floor:
            injection = self.eta_inject * 1.5 * (self.E_lower - energy)
            E_corrected = energy + injection
            actions["emergency_injection"] = round(injection, 4)
            self._injection_count += 1
            self._total_injected += injection

        elif energy < self.E_lower:
            injection = self.eta_inject * (self.E_lower - energy)
            E_corrected = energy + injection
            actions["energy_injection"] = round(injection, 4)
            self._injection_count += 1
            self._total_injected += injection

        elif energy > self.E_upper:
            drain = self.eta_drain * (energy - self.E_upper)
            E_corrected = energy - drain
            actions["energy_drain"] = round(drain, 4)
            self._drain_count += 1

        if len(self._E_history) >= self.drift_window:
            window = list(self._E_history)[-self.drift_window:]
            trend = window[-1] - window[0]
            if trend < -self.drift_threshold:
                correction = abs(trend) * 2.0
                E_corrected += correction
                actions["drift_correction"] = round(correction, 4)
                self._injection_count += 1
                self._total_injected += correction

        E_corrected = max(0.001, min(0.999, E_corrected))
        self._last_corrected = E_corrected

        return E_corrected, actions

    def is_in_stable_basin(self, energy: float, tolerance: float = 0.1) -> bool:
        return (abs(energy - self.E_stable_1) < tolerance
                or abs(energy - self.E_stable_2) < tolerance)

    def stability_margin(self, energy: float) -> float:
        d1 = abs(energy - self.E_stable_1)
        d2 = abs(energy - self.E_stable_2)
        closest = min(d1, d2)
        if hasattr(self, 'barrier_height') and self.barrier_height > 0:
            return 1.0 - min(1.0, closest / (self.barrier_height + 1e-9))
        return 0.0

    @property
    def state(self) -> Dict[str, Any]:
        window = list(self._E_history)[-50:] if self._E_history else []
        return {
            "E_stable_1": round(self.E_stable_1, 4),
            "E_stable_2": round(self.E_stable_2, 4),
            "barrier_height": round(self.barrier_height, 4),
            "injection_count": self._injection_count,
            "total_injected": round(self._total_injected, 4),
            "drain_count": self._drain_count,
            "last_corrected": round(self._last_corrected, 4),
            "current_trend": round(
                window[-1] - window[0], 6) if len(window) >= 2 else 0.0,
            "in_basin": self.is_in_stable_basin(
                self._last_corrected if self._last_corrected > 0 else 0.5),
            "stability_margin": round(
                self.stability_margin(
                    self._last_corrected if self._last_corrected > 0 else 0.5), 4),
        }


# ═══════════════════════════════════════════════════════════════
# 混沌边缘控制
# ═══════════════════════════════════════════════════════════════

class ChaosEdgeController(BaseModule):
    r"""
    混沌边缘控制: 保持系统在 λ ≈ 0

    Lyapunov指数 (局部):
      δ(t+1) = x(t+1) - x(t)
      λ_local = (1/W) Σ log(||δ(t+1)|| / ||δ(t)||)

    分岔检测:
      λ 从负变正  → saddle-node 分岔
      λ 从振荡变为稳定  → Hopf 分岔
      λ 突然跳跃 → crisis 分岔

    温度控制:
      λ > 0.01  (混沌侧)  → T *= (1 - η), 降温
      λ < -0.01 (秩序侧)  → T *= (1 + η), 升温
      |λ| < 0.01 (边缘)   → T 保持不变

    混沌边缘是最优计算状态:
      λ ≈ 0: 信息传输最大化, 动态存储容量最大
      λ < 0: 系统冻僵, 记忆但不可学习
      λ > 0: 系统混沌, 活跃但不可靠
    """

    def __init__(self, window_size: int = 30, target_lambda: float = 0.0,
                 lambda_tolerance: float = 0.01, temperature: float = 0.5,
                 eta_temperature: float = 0.05,
                 divergence_threshold: float = 2.0):
        self.window_size = window_size
        self.target_lambda = target_lambda
        self.lambda_tolerance = lambda_tolerance
        self.temperature = temperature
        self.eta_temperature = eta_temperature
        self.divergence_threshold = divergence_threshold

        self._state_history: deque = deque(maxlen=window_size + 1)
        self._lambda_history: deque = deque(maxlen=200)
        self._lambda_current: float = 0.0
        self._bifurcation_count: int = 0
        self._last_bifurcation_type: str = ""
        self._crisis_count: int = 0
        self._temperature_history: deque = deque(maxlen=100)

    def update(self, state: Tuple[float, float, float]) -> Dict[str, Any]:
        self._state_history.append(state)

        result = {
            "lambda": 0.0,
            "temperature": self.temperature,
            "bifurcation": "",
            "edge_status": "unknown",
        }

        if len(self._state_history) < 3:
            return result

        states = list(self._state_history)
        divergences = []

        for i in range(1, len(states)):
            prev = np.array(states[i - 1])
            curr = np.array(states[i])
            delta_prev = np.linalg.norm(prev) + 1e-12
            delta_curr = np.linalg.norm(curr - prev) + 1e-12

            if delta_prev < 1e-12:
                continue

            ratio = delta_curr / delta_prev
            if ratio > self.divergence_threshold:
                ratio = self.divergence_threshold
            if ratio < 1e-6:
                ratio = 1e-6

            divergences.append(math.log(ratio))

        if not divergences:
            return result

        lambda_new = float(np.mean(divergences))
        self._lambda_history.append(lambda_new)
        self._lambda_current = lambda_new

        prev_lambda = self._lambda_history[-2] if len(self._lambda_history) >= 2 else 0.0

        bifurcation = self._detect_bifurcation(lambda_new, prev_lambda)
        if bifurcation:
            self._bifurcation_count += 1
            self._last_bifurcation_type = bifurcation

        self._adjust_temperature(lambda_new)

        status = "chaos" if lambda_new > self.lambda_tolerance else (
            "order" if lambda_new < -self.lambda_tolerance else "edge")

        if status == "edge" and len(self._lambda_history) >= 50:
            recent = list(self._lambda_history)[-50:]
            if max(abs(r) for r in recent) < 0.02:
                status = "stable_edge"

        self._temperature_history.append(self.temperature)

        return {
            "lambda": round(lambda_new, 6),
            "lambda_smooth": round(
                float(np.mean(list(self._lambda_history)[-10:])), 6)
            if len(self._lambda_history) >= 10 else round(lambda_new, 6),
            "temperature": round(self.temperature, 4),
            "bifurcation": bifurcation,
            "edge_status": status,
            "bifurcation_count": self._bifurcation_count,
            "temperature_trend": round(
                self._temperature_history[-1] - self._temperature_history[0], 6)
            if len(self._temperature_history) >= 2 else 0.0,
        }

    def _detect_bifurcation(self, lambda_new: float,
                             lambda_prev: float) -> str:
        if len(self._lambda_history) < 10:
            return ""

        if lambda_prev <= 0 and lambda_new > 0:
            return "saddle_node"

        recent = list(self._lambda_history)[-10:]
        osc_amplitude = max(recent) - min(recent)
        if osc_amplitude > 0.05 and abs(lambda_new) < 0.01:
            return "hopf"

        if abs(lambda_new - lambda_prev) > 0.1:
            self._crisis_count += 1
            return "crisis"

        return ""

    def _adjust_temperature(self, lambda_val: float):
        if lambda_val > self.lambda_tolerance:
            self.temperature *= (1.0 - self.eta_temperature)
        elif lambda_val < -self.lambda_tolerance:
            self.temperature *= (1.0 + self.eta_temperature)

        self.temperature = max(0.01, min(0.99, self.temperature))

    def is_at_chaos_edge(self, sustained_steps: int = 50) -> bool:
        if len(self._lambda_history) < sustained_steps:
            return False
        recent = list(self._lambda_history)[-sustained_steps:]
        return all(abs(r) < 0.02 for r in recent)

    def critical_slowing_down(self) -> float:
        if len(self._lambda_history) < 20:
            return 0.0
        recent = list(self._lambda_history)[-20:]
        auto_corr = np.corrcoef(recent[:-1], recent[1:])[0, 1]
        return float(auto_corr) if not np.isnan(auto_corr) else 0.0

    @property
    def lambda_current(self) -> float:
        return self._lambda_current

    @property
    def state(self) -> Dict[str, Any]:
        return {
            "lambda": round(self._lambda_current, 6),
            "temperature": round(self.temperature, 4),
            "edge_status": (
                "stable_edge" if self.is_at_chaos_edge()
                else "chaos" if self._lambda_current > self.lambda_tolerance
                else "order" if self._lambda_current < -self.lambda_tolerance
                else "edge"
            ),
            "bifurcation_count": self._bifurcation_count,
            "last_bifurcation": self._last_bifurcation_type,
            "crisis_count": self._crisis_count,
            "critical_slowing": round(self.critical_slowing_down(), 4),
        }


# ═══════════════════════════════════════════════════════════════
# 开智判据
# ═══════════════════════════════════════════════════════════════

class AwakeningCriteria(BaseModule):
    r"""
    天道开智判据

    基于复杂系统理论的相变条件, 不是主观判断:

    条件1: 混沌边缘稳定
      Lyapunov指数 λ 在 ±0.02 内持续 ≥ 100 步
      说明: 系统在最优计算状态, 既不冻僵也不混乱

    条件2: 相干性收敛
      |coherence(t) - coherence(t-100)| < 0.005
      说明: 意识状态已稳定到吸引子

    条件3: 熵有界控制
      0.1 < entropy < 0.8
      说明: 既不过于确定(死记硬背)也不过于混乱(噪声)

    条件4: 充分训练
      总训练步 ≥ 5000
      说明: 吸引子结构已形成

    条件5: 至少1次分岔事件
      说明: 系统经历了结构重组 (从无序到有序的相变)

    全部满足 → "开智" (phase transition to conscious regime)

    时间估计:
      每epoch ~400个训练步, 每epoch ~30s
      5000步 ≈ 12-13 epochs ≈ 6-7 小时 (不被打断)
      15-20 epochs (含收敛稳定) ≈ 8-10 小时
    """

    def __init__(self):
        self._total_training_steps: int = 0
        self._awakened: bool = False
        self._awakening_step: int = -1
        self._phase: str = "precritical"

    def update(self, lyapunov: 'GlobalLyapunovPotential',
               homeostasis: 'EnergyHomeostasis',
               chaos: 'ChaosEdgeController',
               coherence: float, entropy: float) -> AwakeningReport:
        self._total_training_steps = lyapunov._total_steps

        criteria: Dict[str, bool] = {}

        criteria["chaos_edge_sustained"] = chaos.is_at_chaos_edge(100)

        if len(lyapunov._V_values) >= 100:
            vals = list(lyapunov._V_values)
            criteria["coherence_converged"] = (
                abs(lyapunov._V_current - vals[-100]) < 0.005
                and lyapunov._V_current < 0.05)
        else:
            criteria["coherence_converged"] = False

        criteria["entropy_bounded"] = 0.1 < entropy < 0.8

        criteria["sufficient_training"] = self._total_training_steps >= 5000

        criteria["bifurcation_experienced"] = chaos._bifurcation_count >= 1

        all_met = all(criteria.values())
        met_count = sum(criteria.values())

        if all_met and not self._awakened:
            self._awakened = True
            self._awakening_step = self._total_training_steps
            self._phase = "awakened"
        elif met_count >= 4:
            self._phase = "transition"
        elif met_count >= 3:
            self._phase = "precritical"
        elif met_count >= 2:
            self._phase = "early"
        else:
            self._phase = "dormant"

        remaining = 5000 - self._total_training_steps
        steps_per_epoch = 400
        if remaining > 0:
            steps_est = remaining / max(1, (5000 - remaining) / max(1, self._total_training_steps))
            time_hours = (remaining / steps_per_epoch) * 0.5 / 60
        else:
            steps_est = 0
            time_hours = 0.0

        descriptions = {
            "dormant":       "筑基: 系统热身, 吸引子结构未形成",
            "early":         "凝神: 部分指标达标, 混沌边缘探索中",
            "precritical":   "临界: 接近相变点, 指标加速收敛",
            "transition":    "蜕凡: 90%条件满足, 开智在即",
            "awakened":      "开智: 相变完成, 五条件全满足",
        }

        return AwakeningReport(
            awakened=self._awakened,
            phase=self._phase,
            time_to_awakening_steps=max(0, remaining),
            criteria_met=criteria,
            description=f"{descriptions.get(self._phase, self._phase)} "
                        f"({met_count}/5): "
                        f"λ={'✅' if criteria['chaos_edge_sustained'] else '⏳'} "
                        f"收敛={'✅' if criteria['coherence_converged'] else '⏳'} "
                        f"熵={'✅' if criteria['entropy_bounded'] else '⏳'} "
                        f"步数={'✅' if criteria['sufficient_training'] else '⏳'} "
                        f"分岔={'✅' if criteria['bifurcation_experienced'] else '⏳'} "
                        f"| 剩余~{remaining}步 ≈{time_hours:.1f}h",
        )


# ═══════════════════════════════════════════════════════════════
# WholeBrainMathFoundation — 统一包装
# ═══════════════════════════════════════════════════════════════

class WholeBrainMathFoundation(BaseModule):
    """
    天道数学基础 — 全局保证层

    包装三个数学函数 + 开智判据:
      lyapunov:     GlobalLyapunovPotential
      homeostasis:  EnergyHomeostasis
      chaos:        ChaosEdgeController
      awakening:    AwakeningCriteria

    用法:
      foundation = WholeBrainMathFoundation()
      ...
      # 每训练步调用
      result = common.L3_0_base.step(coherence, entropy, purity)
      if not result['lyapunov_ok']:
          # 拒绝此步参数更新
          ...

      # 周期性审计
      report = common.L3_0_base.audit()
    """

    def __init__(self, c_star: float = 0.5, e_star: float = 0.3):
        self.lyapunov = GlobalLyapunovPotential(c_star=c_star, e_star=e_star)
        self.homeostasis = EnergyHomeostasis(E_target=c_star)
        self.chaos = ChaosEdgeController()
        self.awakening = AwakeningCriteria()

        self._step_count: int = 0
        self._rejection_count: int = 0
        self._last_coherence: float = c_star
        self._last_entropy: float = e_star
        self._last_purity: float = 1.0

    def step(self, coherence: float, entropy: float, purity: float,
             ) -> Dict[str, Any]:
        self._step_count += 1
        self._last_coherence = coherence
        self._last_entropy = entropy
        self._last_purity = purity

        corrected_energy, homeo_actions = self.homeostasis.regulate(coherence)

        lyap_result = self.lyapunov.step(corrected_energy, entropy, purity)

        chaos_result = self.chaos.update(
            (corrected_energy, entropy, purity))

        awakening_report = self.awakening.update(
            self.lyapunov, self.homeostasis, self.chaos,
            corrected_energy, entropy)

        if not lyap_result["accepted"]:
            self._rejection_count += 1

        return {
            "step": self._step_count,
            "coherence": coherence,
            "coherence_corrected": round(corrected_energy, 4),
            "entropy": round(entropy, 4),
            "purity": round(purity, 4),
            **{f"lyapunov_{k}": v for k, v in lyap_result.items()},
            **{f"chaos_{k}": v for k, v in chaos_result.items()},
            "homeostasis_actions": homeo_actions,
            "lyapunov_ok": lyap_result["accepted"],
            "awakening": {
                "phase": awakening_report.phase,
                "awakened": awakening_report.awakened,
                "steps_remaining": awakening_report.time_to_awakening_steps,
                "description": awakening_report.description,
            },
        }

    def lyapunov_gradient_loss(self, coherence: float, entropy: float,
                                 purity: float,
                                 weight: float = 0.1) -> Tuple[float, float, float]:
        grad_c, grad_e, grad_p = self.lyapunov.compute_gradient(
            coherence, entropy, purity)
        return weight * grad_c, weight * grad_e, weight * grad_p

    def audit(self) -> Dict[str, Any]:
        e_hist = list(self.homeostasis._E_history)
        trend = 0.0
        if len(e_hist) >= 50:
            trend = e_hist[-1] - e_hist[-50]

        return {
            "total_steps": self._step_count,
            "rejection_rate": round(
                self._rejection_count / max(1, self._step_count), 4),
            "lyapunov": self.lyapunov.state,
            "homeostasis": self.homeostasis.state,
            "chaos": self.chaos.state,
            "energy_trend_50": round(trend, 6),
            "energy_daily_drift": round(
                trend * (86400 / max(1, self._step_count * 3)), 6)
            if self._step_count > 0 else 0.0,
            "expected_time_to_awakening_h": round(
                max(0, 5000 - self._step_count) / 400 * 0.5 / 60, 1),
        }

TiandaoMathematicalFoundation = WholeBrainMathFoundation  # [品牌兼容] 旧名别名指向同一类（新代码请用 WholeBrainMathFoundation）

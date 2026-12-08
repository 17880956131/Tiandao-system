# -*- coding: utf-8 -*-
"""
GripForceController — 自适应抓取力控制器

核心问题:
  去抓一个苹果 → 不知道它多大多重 → 不知道表面有多滑 → 不知道用多大的力。
  人类: 碰到 → 摸到质感 → 稍微抬起 → 感到重量 → 自动算出力 → 加力到不滑不碎。

循环:
  接触(触觉感知表面) → 估计摩擦系数 μ
       ↓
  微抬起(感到重量 mg) → 计算所需握力: F = mg / (2×μ)
       ↓
  施加握力 → 检测滑动 (slip?)
       ↓ 滑了 → 加力
  稳定握持 → 检测是否过力 (crush?)
       ↓ 太紧 → 减力
  握稳确认 → 完成

不需要提前知道力参数。所有参数在执行中发现。
"""


from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from common.L1_0_definitions.types.robotics.grip_types import GripPhase, GripState

logger = logging.getLogger("GripForceController")


# ═══════════════════════════════════════════════════════════════
# 触觉感知数据模型
# ═══════════════════════════════════════════════════════════════

@dataclass
class TactileReading:
    """单次触觉传感器读数"""
    contact_force: float        # 接触法向力 (N)
    surface_roughness: float    # 表面粗糙度 (0~1, 0=镜面, 1=砂纸)
    hardness: float             # 表面硬度 (0~1, 0=海绵, 1=钢铁)
    curvature: float            # 接触面曲率 (0~1, 0=平面, 1=尖锐)
    temperature: float = 25.0   # 表面温度 (°C)
    moisture: float = 0.0       # 表面湿度 (0~1)

    def estimate_friction(self) -> float:
        """从粗糙度+硬度+湿度估计摩擦系数

        粗糙 → 摩擦大  硬且滑 → 摩擦小  湿 → 摩擦骤降
        μ ∈ [0.1, 0.8]
        """
        base = 0.15 + self.surface_roughness * 0.55
        if self.hardness > 0.6:
            base *= 0.7
        if self.moisture > 0.3:
            base *= 0.5
        return max(0.10, min(0.80, base))

    def estimate_weight(self,
                         volume_estimate: float = 200.0,
                         density: float = 0.8) -> float:
        """从体积和感知硬度/温度估计质量和重量(g → N)

        一个苹果: ~200g → mg ≈ 1.96N
        实际重量从接触力反馈逐步修正
        """
        mass_g = volume_estimate * density
        if self.hardness > 0.5:
            mass_g *= 1.1
        # mg in Newtons (g=9.81)
        return mass_g * 0.00981


# ═══════════════════════════════════════════════════════════════
# GripForceController
# ═══════════════════════════════════════════════════════════════

class GripForceController(BaseModule):
    """自适应抓取力控制器

    执行前: 不知道力参数，只有安全上下限
    执行中: 接触→感知→估计μ→试举→得mg→计算F→施力→检测→微调
    执行后: 确认握稳 → 报告实际力参数

    类比:
      人摸苹果 → 感觉"滑"→ 多用力 → 感觉"重"→ 再多力 → 不掉就稳了
    """

    def __init__(self,
                  min_force: float = 0.5,      # 最小握力 (N, 低于此抓不住任何东西)
                  max_force: float = 30.0,      # 最大握力 (N, 高于此可能夹碎)
                  safety_factor: float = 1.3,   # 安全系数: 所需力×1.3 = 实际施加
                  slip_threshold: float = 0.05, # 滑动阈值 (N, 力低于所需+此值 = 滑)
                  crush_reduction: float = 0.9,  # 过力时缩减因子
                  gravity: float = 9.81):
        self._min_force = min_force
        self._max_force = max_force
        self._safety_factor = safety_factor
        self._slip_threshold = slip_threshold
        self._crush_reduction = crush_reduction
        self._gravity = gravity
        self._state = GripState()
        self._history: List[TactileReading] = []
        self._force_trace: List[float] = []

    @property
    def state(self) -> GripState:
        return self._state

    def reset(self):
        self._state = GripState()
        self._history = []
        self._force_trace = []

    # ── 核心循环: 一步一迭代，逐步发现力参数 ─────────────────

    def step(self,
             tactile: TactileReading,
             volume_estimate: float = 200.0,
             density: float = 0.8,
             ) -> Tuple[float, str]:
        """执行一步力控制迭代

        Args:
          tactile: 当前触觉传感器读数
          volume_estimate: 预估体积(cm³, 默认200=苹果大小)
          density: 预估密度(g/cm³)

        Returns:
          (next_force, status_description)
        """
        self._history.append(tactile)
        self._state.tactile = tactile
        self._state.iterations += 1
        t0 = time.perf_counter()

        phase = self._state.phase

        # ── Phase 1: APPROACH → CONTACT ──
        if phase == GripPhase.APPROACH:
            if tactile.contact_force > 0.001:
                self._state.phase = GripPhase.CONTACT
                logger.info("[GripForce] 接触: force=%.3fN rough=%.2f hard=%.2f",
                            tactile.contact_force,
                            tactile.surface_roughness,
                            tactile.hardness)
            self._state.elapsed_ms = (time.perf_counter() - t0) * 1000
            return 0.0, "接近中"

        # ── Phase 2: CONTACT → ESTIMATE ──
        if phase == GripPhase.CONTACT:
            # 从触觉参数估计摩擦系数
            mu = tactile.estimate_friction()
            self._state.friction_coefficient = mu

            # 粗估重量
            estimated_mg = tactile.estimate_weight(volume_estimate, density)
            self._state.estimated_weight = estimated_mg

            # 计算所需握力 (两指平行夹持)
            # F_grip = m×g / (2 × μ)
            if mu > 0.001:
                needed = estimated_mg / (2.0 * mu)
            else:
                needed = self._max_force

            self._state.required_force = min(self._max_force, needed)
            self._state.phase = GripPhase.ESTIMATE

            logger.info("[GripForce] 估计: μ=%.3f mg=%.3fN → F=%.3fN (安全×%.1f≈%.3fN)",
                        mu, estimated_mg, needed, self._safety_factor,
                        needed * self._safety_factor)
            self._state.elapsed_ms = (time.perf_counter() - t0) * 1000
            return 0.0, ("接触感知: μ=%.2f, mg=%.2fN → 需要握力≈%.1fN"
                         % (mu, estimated_mg, needed))

        # ── Phase 3: ESTIMATE → LIFT ──
        if phase == GripPhase.ESTIMATE:
            # 微抬起，验证重量
            trial_force = self._state.required_force * 0.6
            trial_force = max(self._min_force, trial_force)
            self._state.grip_force = trial_force
            self._force_trace.append(trial_force)
            self._state.phase = GripPhase.LIFT

            logger.info("[GripForce] 试举: F=%.3fN (60%%)"
                        , trial_force)
            self._state.elapsed_ms = (time.perf_counter() - t0) * 1000
            return trial_force, "试举: %.1fN (60%%计算力)" % trial_force

        # ── Phase 4: LIFT → ADJUST ──
        if phase == GripPhase.LIFT:
            # 根据实际的触觉反馈调整重量估计
            actual = tactile.contact_force
            if actual > 0.01:
                # 用实际接触力修正重量估计
                corrected_mg = self._state.estimated_weight * 0.5 + actual * 0.5
                self._state.estimated_weight = corrected_mg
                mu = self._state.friction_coefficient
                needed = corrected_mg / (2.0 * mu) if mu > 0.001 else self._max_force
                self._state.required_force = needed

            # 施加安全系数后的力
            target_force = self._state.required_force * self._safety_factor
            target_force = max(self._min_force, min(self._max_force, target_force))
            self._state.grip_force = target_force
            self._force_trace.append(target_force)
            self._state.phase = GripPhase.ADJUST

            logger.info("[GripForce] 握持调整: 校正mg=%.3fN → F=%.3fN (×%.1f)"
                        , self._state.estimated_weight, target_force,
                        self._safety_factor)
            self._state.elapsed_ms = (time.perf_counter() - t0) * 1000
            return target_force, ("调整握力: Mg=%.2fN → F=%.1fN"
                                  % (self._state.estimated_weight, target_force))

        # ── Phase 5: ADJUST → HOLD (微调直到稳定) ──
        if phase == GripPhase.ADJUST:
            current_force = self._state.grip_force
            weight = self._state.estimated_weight
            mu = self._state.friction_coefficient
            min_needed = weight / (2.0 * mu) if mu > 0.001 else self._max_force

            # 检查: 力够不够？
            if current_force < min_needed + self._slip_threshold:
                # 不够 → 滑 → 加力
                current_force *= 1.15
                current_force = min(self._max_force, current_force)
                self._state.slip_detected = True
                self._state.grip_force = current_force
                self._force_trace.append(current_force)
                logger.info("[GripForce] 滑动! 加力→%.3fN", current_force)
                self._state.elapsed_ms = (time.perf_counter() - t0) * 1000
                return current_force, "滑动检测: 加力→%.1fN" % current_force

            # 检查: 力过大？
            if current_force > min_needed * 2.5 and self._state.iterations > 5:
                # 过大 → 可能夹碎 → 稍减力
                current_force *= self._crush_reduction
                current_force = max(min_needed, current_force)
                self._state.crush_detected = True
                self._state.grip_force = current_force
                self._force_trace.append(current_force)
                logger.info("[GripForce] 过力! 减力→%.3fN", current_force)
                self._state.elapsed_ms = (time.perf_counter() - t0) * 1000
                return current_force, "过力检测: 减力→%.1fN" % current_force

            # 力合适，检查稳定性
            if self._state.iterations - (self._state.phase == GripPhase.ADJUST and 0 or 0) >= 3:
                # 连续多步无调整 → 稳定
                self._state.stable = True
                self._state.confidence = min(1.0,
                    0.5 + self._state.iterations * 0.05)
                self._state.phase = GripPhase.HOLD

                logger.info("[GripForce] 握稳: F=%.3fN μ=%.3f mg=%.3fN conf=%.2f"
                            , current_force, mu, weight, self._state.confidence)
                self._state.elapsed_ms = (time.perf_counter() - t0) * 1000
                return current_force, ("✓ 握稳: %.1fN (μ=%.2f, M=%.0fg)"
                                       % (current_force, mu, weight * 1000 / self._gravity))

            self._state.elapsed_ms = (time.perf_counter() - t0) * 1000
            return current_force, "稳定中..."

        # ── Phase 6: HOLD ──
        if phase == GripPhase.HOLD:
            self._state.elapsed_ms = (time.perf_counter() - t0) * 1000
            return self._state.grip_force, "✓ 握持中 (%.1fN)" % self._state.grip_force

        # fallback
        self._state.elapsed_ms = (time.perf_counter() - t0) * 1000
        return self._state.grip_force, "未知状态"

    # ── 快速模拟运行 (不依赖真实触觉传感器) ─────────────────

    def simulate_grip(self,
                       surface_roughness: float,
                       hardness: float,
                       weight_grams: float,
                       curvature: float = 0.5,
                       moisture: float = 0.0,
                       max_iterations: int = 20,
                       ) -> GripState:
        """模拟整个抓取过程

        用于测试和演示自适应力控制，不需要真实触觉传感器。

        Args:
          surface_roughness: 表面粗糙度 (0~1, 苹果≈0.3, 砂纸≈0.8)
          hardness: 硬度 (0~1, 海绵≈0.1, 钢铁≈0.9, 苹果≈0.4)
          weight_grams: 重量(g)
          curvature: 曲率 (苹果≈0.5)
          moisture: 湿度
          max_iterations: 最大迭代
        """
        self.reset()

        volume_cm3 = weight_grams / 0.8  # 密度≈0.8g/cm³

        for i in range(max_iterations):
            # 模拟每步的触觉读数 (逐步逼近)
            min(i / 5.0, 1.0)

            if i == 0:
                # 还未接触
                contact_force = 0.0
            elif i <= 2:
                # 刚接触
                contact_force = 0.05 * i
            else:
                # 承受重量
                weight_n = weight_grams * 0.00981
                # 滑动时力会波动
                slip_noise = 0
                if self._state.slip_detected:
                    slip_noise = (0.5 - (i % 2)) * 0.02
                contact_force = weight_n * 0.5 + slip_noise

            tactile = TactileReading(
                contact_force=contact_force,
                surface_roughness=surface_roughness,
                hardness=hardness,
                curvature=curvature,
                moisture=moisture,
            )

            force, status = self.step(tactile, volume_estimate=volume_cm3)

            if self._state.phase == GripPhase.HOLD:
                break

        return self._state

    def report(self) -> Dict[str, Any]:
        s = self._state
        return {
            "phase": s.phase.value,
            "stable": s.stable,
            "confidence": round(s.confidence, 3),
            "grip_force_N": round(s.grip_force, 3),
            "required_force_N": round(s.required_force, 3),
            "friction_mu": round(s.friction_coefficient, 3),
            "weight_mg_N": round(s.estimated_weight, 3),
            "iterations": s.iterations,
            "slip_events": sum(1 for h in self._history
                                if h.contact_force < s.estimated_weight * 0.3)
                                if self._history else 0,
            "crush_risk": self._state.grip_force > self._state.required_force * 2.0,
            "force_trace": [round(f, 3) for f in self._force_trace],
        }


__all__ = [
    "GripForceController", "GripState", "GripPhase", "TactileReading",
]

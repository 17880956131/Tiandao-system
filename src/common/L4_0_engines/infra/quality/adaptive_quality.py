# -*- coding: utf-8 -*-
"""
AdaptiveQualityPresets — 借鉴 another PRESETS + useAdaptiveBitrate 模式

another 模式 (TypeScript):
  PRESETS: { performance, balanced, quality }
    每档: max_size, max_fps, bit_rate
  useAdaptiveBitrate hook:
    监控帧间隔 → 计算 FPS → 对比阈值 → 升/降 tier → 重连参数
    ADAPTIVE_TIERS: [Tier0..Tier5] 逐档渐变

Tiandao 移植 (Python):
  QualityPreset: LOW / STANDARD / HIGH 三档
  每档控制:
    - YOLO 置信度阈值 (conf_threshold)
    - 力控精度 (force_precision_N)
    - 认知频率 (cognitive_interval_ms)
    - 推理分辨率 (inference_resolution)
    - 验证严格度 (verification_threshold)

  AdaptiveQualityController:
    监控 loop 延迟 → 超出阈值 → 自动降级
    恢复稳定 → 自动升级
    hysteresis 防抖 (连续 N 次达标才切换)

与 UnifiedPerceptionLoop 集成:
  preset = AdaptiveQualityPresets.for_tier("standard")
  loop.confidence_threshold = preset.yolo_conf
  loop.grip_precision = preset.force_precision_N
  ...

用法:
  from common.L5_0_core.backup.action_recorder import AdaptiveQualityPresets

  ctrl = AdaptiveQualityPresets()
  current = ctrl.current_tier
  recommended = ctrl.adjust(latency_ms=450)  # → 延迟过高, 建议降级
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import time
from collections import deque
from typing import Any, Dict, List, Tuple

from ._types import QualityTier, QualityPreset

logger = logging.getLogger("AdaptiveQuality")


# 对标 another PRESETS 的三档配置
PRESETS: Dict[QualityTier, QualityPreset] = {
    QualityTier.LOW: QualityPreset(
        tier=QualityTier.LOW,
        yolo_conf_threshold=0.15,
        force_precision_N=0.5,
        cognitive_interval_ms=200,
        inference_resolution=480,
        verification_threshold=0.40,
        max_corrections=1,
        sensor_poll_ms=200,
        description="低功耗: 快速响应, 降低精度, 适合实时监控",
    ),
    QualityTier.STANDARD: QualityPreset(
        tier=QualityTier.STANDARD,
        yolo_conf_threshold=0.25,
        force_precision_N=0.2,
        cognitive_interval_ms=100,
        inference_resolution=768,
        verification_threshold=0.60,
        max_corrections=3,
        sensor_poll_ms=100,
        description="均衡: 默认精度与响应平衡",
    ),
    QualityTier.HIGH: QualityPreset(
        tier=QualityTier.HIGH,
        yolo_conf_threshold=0.40,
        force_precision_N=0.05,
        cognitive_interval_ms=50,
        inference_resolution=1280,
        verification_threshold=0.75,
        max_corrections=5,
        sensor_poll_ms=50,
        description="高精度: 全精度推理, 适合离线分析",
    ),
}


# ═══════════════════════════════════════════════════════════════
# AdaptiveQualityController — 对齐 another useAdaptiveBitrate
# ═══════════════════════════════════════════════════════════════

class AdaptiveQualityController(BaseModule):
    """自适应质量控制器

    借鉴 another useAdaptiveBitrate hook:
      - 监控帧间隔 (here: loop 延迟)
      - 计算滚动平均值
      - 对比阈值表 → 升/降 tier
      - hysteresis 防抖 (连续 N 次达标才切换)

    Tiandao 适用场景:
      每轮 run_one_cycle() 后调用 adjust(latency_ms=result.elapsed_ms)
      → 自动调整 YOLO conf / 力控精度 / 验证阈值
    """

    # 延迟阈值 (ms) — 对齐 another ADAPTIVE_TIERS
    UPGRADE_THRESHOLD_MS = 300    # 低于此值→升级
    DOWNGRADE_THRESHOLD_MS = 800  # 高于此值→降级
    HYSTERESIS_WINDOW = 5         # 连续次数

    def __init__(self, initial_tier: QualityTier = QualityTier.STANDARD):
        self._tier = initial_tier
        self._latency_history: deque = deque(maxlen=20)
        self._upgrade_counter: int = 0
        self._downgrade_counter: int = 0
        self._switch_history: List[Tuple[float, QualityTier, str]] = []
        self._last_adjust_time: float = 0.0

    @property
    def current_tier(self) -> QualityTier:
        return self._tier

    @property
    def current_preset(self) -> QualityPreset:
        return PRESETS[self._tier]

    def adjust(self, latency_ms: float) -> QualityPreset:
        """处理单次延迟数据，返回当前应使用的预设

        Returns:
          当前 tier 对应的 QualityPreset
        """
        self._latency_history.append(latency_ms)
        now = time.time()

        if len(self._latency_history) < self.HYSTERESIS_WINDOW:
            return self.current_preset

        avg_latency = sum(self._latency_history) / len(self._latency_history)

        # ── 升级: 延迟一直很低 → 提升质量 ──
        if avg_latency < self.UPGRADE_THRESHOLD_MS:
            self._downgrade_counter = 0
            self._upgrade_counter += 1
            if (self._upgrade_counter >= self.HYSTERESIS_WINDOW and
                    self._tier != QualityTier.HIGH):
                self._upgrade_counter = 0
                old = self._tier
                if self._tier == QualityTier.LOW:
                    self._tier = QualityTier.STANDARD
                elif self._tier == QualityTier.STANDARD:
                    self._tier = QualityTier.HIGH
                self._switch_history.append((now, self._tier,
                     "upgrade: avg=%.0fms < %dms" % (avg_latency,
                         self.UPGRADE_THRESHOLD_MS)))
                logger.info("自适应升级: %s → %s (avg latency %.0fms)",
                             old.value, self._tier.value, avg_latency)

        # ── 降级: 延迟过高 → 降低质量 ──
        elif avg_latency > self.DOWNGRADE_THRESHOLD_MS:
            self._upgrade_counter = 0
            self._downgrade_counter += 1
            if (self._downgrade_counter >= self.HYSTERESIS_WINDOW and
                    self._tier != QualityTier.LOW):
                self._downgrade_counter = 0
                old = self._tier
                if self._tier == QualityTier.HIGH:
                    self._tier = QualityTier.STANDARD
                elif self._tier == QualityTier.STANDARD:
                    self._tier = QualityTier.LOW
                self._switch_history.append((now, self._tier,
                     "downgrade: avg=%.0fms > %dms" % (avg_latency,
                         self.DOWNGRADE_THRESHOLD_MS)))
                logger.warning("自适应降级: %s → %s (avg latency %.0fms)",
                               old.value, self._tier.value, avg_latency)
        else:
            self._upgrade_counter = 0
            self._downgrade_counter = 0

        self._last_adjust_time = now
        return self.current_preset

    def force_tier(self, tier: QualityTier):
        self._tier = tier
        self._upgrade_counter = 0
        self._downgrade_counter = 0
        self._latency_history.clear()

    def get_stats(self) -> Dict[str, Any]:
        return {
            "tier": self._tier.value,
            "preset": self.current_preset.description,
            "avg_latency_ms": round(sum(self._latency_history) /
                                     max(len(self._latency_history), 1), 1),
            "switch_count": len(self._switch_history),
            "switch_history": [
                {"time": t, "tier": tier.value, "reason": r}
                for t, tier, r in self._switch_history[-5:]
            ],
        }


# ═══════════════════════════════════════════════════════════════
# 快捷工具
# ═══════════════════════════════════════════════════════════════

def for_tier(tier_name: str) -> QualityPreset:
    """字符串→预设"""
    try:
        tier = QualityTier(tier_name)
    except ValueError as e:
        logger.warning("for_tier 执行失败: %s", e)
        tier = QualityTier.STANDARD
    return PRESETS[tier]


def apply_to_loop(preset: QualityPreset, loop: Any):
    """将预设应用到 UnifiedPerceptionLoop 实例"""
    if hasattr(loop, '_confidence_threshold'):
        loop._confidence_threshold = preset.verification_threshold
    if hasattr(loop, '_max_corrections'):
        loop._max_corrections = preset.max_corrections


__all__ = [
    "QualityTier", "QualityPreset", "PRESETS",
    "AdaptiveQualityController", "for_tier", "apply_to_loop",
]

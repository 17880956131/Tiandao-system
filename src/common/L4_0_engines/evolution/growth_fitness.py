# -*- coding: utf-8 -*-
"""SIOF fitness 混合函数（P3）— compute_fitness / region_fitness

fitness = α·utility + β·(-loss_norm) + γ·(-structure)，效用 + loss 混合判据（§七）。

复用：
  - UtilitySignal（环境效用信号，能者上庸者下判据）
  - LossSourceMonitor（脑区 loss 窗口均值）
  - growth_bounds.load_growth_policy（配置读取，复用不重造）
  - configs/systems/architecture/growth_policy.yaml 的 fitness 段（权重）

设计来源：docs/design/自我递增优化框架设计专项.md §七。
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from common.L4_0_engines.evolution.growth_bounds import load_growth_policy
import logging
_logger = logging.getLogger(__name__)


def normalize_loss(loss_value: Optional[float], scale: float = 1.0) -> Optional[float]:
    """把 loss 软归一化到 [0,1)：0=最好，越大越差。

    loss_norm = loss / (loss + scale)。scale 为参考量级（loss==scale → 0.5）。
    None 透传（信号缺失），负数钳到 0。
    """
    if loss_value is None:
        return None
    v = float(loss_value)
    if v < 0:
        v = 0.0
    s = max(float(scale), 1e-6)
    return v / (v + s)


def compute_fitness(
    utility: Optional[float],
    loss_norm: Optional[float],
    params_m: float,
    budget_params_m: float,
    fitness_config: Optional[Dict[str, Any]] = None,
) -> float:
    """fitness = α·utility + β·(-loss_norm) + γ·(-params_m/budget)。

    - utility ∈ [0,1]（越高越好）；loss_norm ∈ [0,1]（越低越好，取负）。
    - structure = params_m / budget（0~1，越膨胀惩罚越大，取负）。
    - 缺失信号（None）→ 回退中性 0.5（无信息不偏不倚）。
    """
    fc = fitness_config or {}
    alpha = float(fc.get("utility_weight", 0.6))
    beta = float(fc.get("loss_weight", 0.3))
    gamma = float(fc.get("structure_weight", 0.1))

    u = _clamp01(utility) if utility is not None else 0.5
    l = _clamp01(loss_norm) if loss_norm is not None else 0.5
    s = (min(max(float(params_m) / float(budget_params_m), 0.0), 1.0)
         if budget_params_m > 0 else 0.0)

    return alpha * u + beta * (-l) + gamma * (-s)


def region_fitness(
    region_id: str,
    params_m: float,
    budget_params_m: float,
    policy: Optional[Dict[str, Any]] = None,
    loss_source: Optional[str] = None,
    utility_source: Optional[str] = None,
) -> float:
    """从单例取该脑区信号，计算 fitness（L8：信号源不可用 → 回退中性）。

    loss_source/utility_source 缺省用 region_id；运行态接入（growth_runtime）
    可把脑区映射到训练引擎真实的 loss 源名（如 e2e_language/world_model）。
    """
    policy = policy if policy is not None else load_growth_policy()
    fitness_cfg = policy.get("fitness", {}) or {}
    loss_scale = float(fitness_cfg.get("loss_scale", 1.0))

    utility = _read_utility(utility_source or region_id)
    loss_norm = normalize_loss(_read_loss(loss_source or region_id), scale=loss_scale)

    return compute_fitness(utility, loss_norm, params_m, budget_params_m, fitness_cfg)


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _read_utility(region_id: str) -> Optional[float]:
    try:
        from common.L4_0_engines.cognitive.utility_signal import UtilitySignal
        return UtilitySignal.get_instance().source_mean(region_id)
    except Exception as e:  # noqa: BLE001 — L8 优雅降级
        _logger.debug("_read_utility 执行失败: %s", e)
        return None


def _read_loss(region_id: str) -> Optional[float]:
    try:
        from common.L4_0_engines.cognitive.loss_source_monitor import LossSourceMonitor
        rep = LossSourceMonitor.get_instance().report()
        src = (rep.get("sources") or {}).get(region_id, {})
        return src.get("window_mean")
    except Exception as e:  # noqa: BLE001 — L8 优雅降级
        _logger.debug("_read_loss 执行失败: %s", e)
        return None


__all__ = ["compute_fitness", "region_fitness", "normalize_loss"]

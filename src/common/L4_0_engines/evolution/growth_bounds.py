# -*- coding: utf-8 -*-
"""SIOF 动态边界推导（P2）— derive_bounds

将「当前规模 × 增长系数」与「硬件预算池」结合，动态推导单个结构基因位点的
[收缩下限, 增长上限]，替代逐脑区人工核定 min/max。

复用：
  - whole_brain_auto_scaling.RegionSpec.estimate_params / tunable_params（预算约束）
  - configs/systems/architecture/growth_policy.yaml 的 growth 段（growth_coef / shrink_ratio / min_floor）

设计来源：docs/design/自我递增优化框架设计专项.md §六。
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import yaml

from common.L1_0_definitions.types.evolution.growth_genome_types import Gene
import logging
_logger = logging.getLogger(__name__)

# 项目根（growth_bounds.py 位于 src/common/L4_0_engines/evolution/，向上 5 层到根）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
# P327: 通过配置路由加载，不再硬编码路径
_GROWTH_POLICY_PATH = os.path.join(_PROJECT_ROOT, "configs", "growth_policy.yaml")  # 降级用原路径
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _routed = _get_cfg("growth_policy", required=False)
    if _routed:
        _GROWTH_POLICY_PATH = _routed
except Exception as e:
    _logger.warning("growth_bounds 执行失败: %s", e)

# 预算超支容差（与 whole_brain_auto_scaling.optimize_region 的 10% 超预算一致）
_BUDGET_TOLERANCE = 1.1


def load_growth_policy() -> Dict[str, Any]:
    """读取 configs/systems/architecture/growth_policy.yaml（L8：失败降级为空 dict）。"""
    try:
        with open(_GROWTH_POLICY_PATH, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:  # noqa: BLE001 — 优雅降级，不阻塞调用方
        _logger.debug("load_growth_policy 执行失败: %s", e)
        return {}


def derive_bounds(
    gene: Gene,
    region_spec: Any,
    budget_params_m: float,
    growth_config: Optional[Dict[str, Any]] = None,
) -> Tuple[int, int]:
    """动态推导单个基因位点的 [收缩下限, 增长上限]。

    Args:
        gene: 结构基因位点（当前值 + step）。
        region_spec: 该脑区规格（提供 tunable_params 与 estimate_params 做预算约束；
            None 时跳过预算约束，仅按增长系数推导）。
        budget_params_m: 该脑区分配到的预算（M 参数，来自 WholeBrainBudgetPlanner）。
        growth_config: growth_policy.yaml 的 growth 段；None 则用默认值。

    Returns:
        (lo, hi)：收缩下限 / 增长上限。hi > gene.value 表示允许增长；
        hi == gene.value 表示预算不足、无法增长。
    """
    gc = growth_config or {}
    growth_coef = float(gc.get("growth_coef", 2.0))
    shrink_ratio = float(gc.get("shrink_ratio", 0.5))
    min_floor = int(gc.get("min_floor", 1))

    # 收缩下限 = 当前 × shrink_ratio（向下取整，不低于 min_floor）
    lo = max(int(gene.value * shrink_ratio), min_floor)

    # 增长上限 = 当前 × growth_coef（向上取整，至少允许一步增长）
    hi = max(int(gene.value * growth_coef), gene.value + gene.step)
    if hi <= lo:
        hi = lo + gene.step

    # 预算约束：把该位点抬到 hi 时，该脑区参数量不超过预算（超则按 step 回退）
    hi = _budget_capped_high(gene, region_spec, budget_params_m, hi)

    return lo, hi


def _budget_capped_high(
    gene: Gene,
    region_spec: Any,
    budget_params_m: float,
    hi: int,
) -> int:
    """按硬件预算回退增长上限：超预算则按 step 递减，直到满足或退回当前值。

    L8：region_spec 缺失 / estimate_params 抛异常 → 不阻塞，直接返回 hi。
    """
    if region_spec is None:
        return hi
    tunable = getattr(region_spec, "tunable_params", None) or {}
    estimate = getattr(region_spec, "estimate_params", None)
    if estimate is None or gene.key not in tunable:
        return hi

    # 该脑区所有位点的当前值（供估算整区参数量）
    current_config = {
        k: int(v.get("current", v.get("min", 1))) for k, v in tunable.items()
    }

    candidate = hi
    while candidate > gene.value:
        test_config = dict(current_config)
        test_config[gene.key] = candidate
        try:
            if estimate(test_config) <= budget_params_m * _BUDGET_TOLERANCE:
                return candidate
        except Exception as e:  # noqa: BLE001 — L8：估算失败不阻塞，返回当前候选
            _logger.warning("_budget_capped_high 执行失败: %s", e)
            return candidate
        candidate -= gene.step
    return gene.value  # 预算不足，无法增长 → 回退当前值


__all__ = ["derive_bounds", "load_growth_policy"]

# -*- coding: utf-8 -*-
r"""
CognitiveRegenerationController — 认知坍塌主动再生控制器

对齐《学习机制六问与长期运行风险专项记录》P0 病灶:
  - 🔴 P0 坍塌/萎缩无主动干预: detect_cognitive_regression 只度量不纠正
    → 本模块提供 revive(主动纠正)，振荡回归/萎缩时实际校正并登记策略
  - 🔴 P0 认知再生缺失 (growth_enabled=false): 剪掉的神经元不会长回
    → 本模块提供独立再生桥接路径，不依赖机制层 growth_enabled

设计要点:
  - 与 CognitiveWeightStack 解耦：只读取 stack.generations / gradient_norm /
    gradient_direction_cosine，不修改堆栈内部状态。
  - 再生 = 向"健康世代"回拉(blend)，而非物理新增神经元；在 growth_enabled
    关闭时仍能进行逆向补偿(growth_bridge)，从而补上"只损失、不再生"的缺口。
  - 每次 revive() 产生 RegenerationReport 并写入 recovery_log，供审计。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from common.L2_0_tools.modeling.weights.cognitive_stack import (
    CognitiveWeightStack,
    classify_direction_cosine,
)

logger = logging.getLogger("CognitiveRegenerationController")


class CollapseState(Enum):
    """认知健康状态分级"""
    HEALTHY = "healthy"
    OSCILLATING = "oscillating"
    COLLAPSED = "collapsed"
    INSUFFICIENT = "insufficient"


@dataclass
class RegenerationReport:
    """单次 revive() 的再生报告"""
    regen: bool
    strategy: str
    corrected_weights: Optional[Dict[str, Any]] = None
    reason: str = ""
    growth_bridged: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "regen": self.regen,
            "strategy": self.strategy,
            "corrected_weights": self.corrected_weights is not None,
            "reason": self.reason,
            "growth_bridged": self.growth_bridged,
        }


class CognitiveRegenerationController:
    """认知再生控制器：度量 → 判定 → 主动纠正。

    Args:
        collapse_ratio: 梯度范数萎缩判定阈值。最新梯度范数 / 上代梯度范数
                        低于该值时判为 COLLAPSED（认知停止演化并萎缩）。
        growth_enabled: 机制层生长开关。False 时本控制器仍可进行逆向
                        补偿再生（bridge），不依赖机制层 growth。
        regrowth_enabled: 本控制器的再生态开关。False 时仅度量不纠正。
        max_regenerations: 主动校正的最大次数上限（防止无限覆盖）。
    """

    def __init__(
        self,
        collapse_ratio: float = 0.1,
        growth_enabled: bool = True,
        regrowth_enabled: bool = True,
        max_regenerations: int = 100,
    ):
        self.collapse_ratio = float(collapse_ratio)
        self.growth_enabled = bool(growth_enabled)
        self.regrowth_enabled = bool(regrowth_enabled)
        self.max_regenerations = int(max_regenerations)
        self._regenerations = 0
        self._last_strategy = "none"
        self._recovery_log: List[RegenerationReport] = []

    # ── 度量 ──────────────────────────────────────────

    def assess(self, stack: CognitiveWeightStack) -> CollapseState:
        """认知健康状态分类。

        优先级：INSUFFICIENT → COLLAPSED → OSCILLATING → HEALTHY
         - INSUFFICIENT: 世代不足 3 代，无法可靠判定
         - COLLAPSED: 最新认知梯度范数相对上代骤降（认知萎缩/停止演化）
         - OSCILLATING: 两次认知梯度方向余弦 < -0.5（振荡回归）
         - HEALTHY: 线性进化或正交偏移，无需干预
        """
        if stack.size < 3:
            return CollapseState.INSUFFICIENT

        # 萎缩判定：最新梯度范数相对上代骤降
        prev_norm = stack.gradient_norm(gen_from=-3, gen_to=-2)
        latest_norm = stack.gradient_norm(gen_from=-2, gen_to=-1)
        if prev_norm > 0 and (latest_norm / prev_norm) < self.collapse_ratio:
            return CollapseState.COLLAPSED

        # 振荡回归判定
        cosine = stack.gradient_direction_cosine()
        if classify_direction_cosine(cosine) == "oscillation_regression":
            return CollapseState.OSCILLATING

        return CollapseState.HEALTHY

    def should_regenerate(self, stack: CognitiveWeightStack) -> bool:
        """是否应主动干预（振荡回归或萎缩时 True）"""
        return self.assess(stack) in (CollapseState.OSCILLATING, CollapseState.COLLAPSED)

    # ── 主动纠正 ──────────────────────────────────────

    def revive(
        self,
        stack: CognitiveWeightStack,
        healthy_ratio: float = 0.5,
    ) -> RegenerationReport:
        """主动再生：向健康世代回拉 blend 校正权重。

        Args:
            stack: 认知权重堆栈（只读）
            healthy_ratio: 健康世代权重占比 (0~1)。越大越向历史健康世代靠拢。

        Returns:
            RegenerationReport（写入 recovery_log 供审计）
        """
        state = self.assess(stack)

        if state in (CollapseState.INSUFFICIENT, CollapseState.HEALTHY):
            return self._record(
                regen=False,
                strategy="none",
                corrected=None,
                reason=state.value,
                growth_bridged=False,
            )

        if not self.regrowth_enabled:
            return self._record(
                regen=False,
                strategy="measure_only",
                corrected=None,
                reason="regrowth_disabled",
                growth_bridged=False,
            )

        if self._regenerations >= self.max_regenerations:
            return self._record(
                regen=False,
                strategy="none",
                corrected=None,
                reason="max_regenerations",
                growth_bridged=False,
            )

        corrected = self._blend_to_healthy(stack, healthy_ratio)
        self._regenerations += 1
        growth_bridged = not self.growth_enabled
        strategy = "regrowth_bridge" if growth_bridged else "revive_blend"
        self._last_strategy = strategy

        return self._record(
            regen=True,
            strategy=strategy,
            corrected=corrected,
            reason="corrected",
            growth_bridged=growth_bridged,
        )

    @staticmethod
    def _blend_to_healthy(
        stack: CognitiveWeightStack,
        healthy_ratio: float,
    ) -> Dict[str, Any]:
        """向健康世代（最新代的上一代）回拉：corrected = r·healthy + (1-r)·latest"""
        gens = stack.generations
        if len(gens) < 2:
            return {}

        latest = gens[-1].weights
        healthy = gens[-2].weights
        corrected: Dict[str, Any] = {}
        for name in latest:
            if name in healthy:
                w = healthy_ratio * healthy[name] + (1.0 - healthy_ratio) * latest[name]
                corrected[name] = w
            else:
                corrected[name] = latest[name]
        return corrected

    # ── 记录 / 统计 ────────────────────────────────────

    def _record(
        self,
        regen: bool,
        strategy: str,
        corrected: Optional[Dict[str, Any]],
        reason: str,
        growth_bridged: bool,
    ) -> RegenerationReport:
        report = RegenerationReport(
            regen=regen,
            strategy=strategy,
            corrected_weights=corrected,
            reason=reason,
            growth_bridged=growth_bridged,
        )
        self._recovery_log.append(report)
        if regen:
            logger.warning(
                "认知主动再生: strategy=%s, growth_bridged=%s, reason=%s",
                strategy, growth_bridged, reason)
        else:
            logger.info(
                "认知再生未触发: strategy=%s, reason=%s", strategy, reason)
        return report

    def get_recovery_log(self) -> List[RegenerationReport]:
        """获取全部 regenerate 审计日志"""
        return list(self._recovery_log)

    def get_stats(self) -> Dict[str, Any]:
        """运行统计"""
        return {
            "regenerations": self._regenerations,
            "last_strategy": self._last_strategy,
            "growth_enabled": self.growth_enabled,
            "regrowth_enabled": self.regrowth_enabled,
            "max_regenerations": self.max_regenerations,
            "recovery_log_count": len(self._recovery_log),
        }


class CognitiveRegenerationMixin:
    """认知再生 Mixin — 挂载到 WholeBrainTrainingEngine（P168 扩展模式）

    2026-10-08 由隔离区 src_dead 下沉恢复：原文件
    ``common/L2_0_tools/modeling/weights/cognitive_regeneration.py``
    （CognitiveRegenerationController，P0 病灶"只度量不纠正"修复端）。

    职责：补上训练引擎的"度量→纠正"闭环。度量端
    ``_apply_cognitive_gradient_gate``（cognitive_stack.detect_cognitive_regression）
    已存在；本 Mixin 提供纠正端 revive（振荡回归/萎缩时向健康世代回拉 blend），
    并在 growth_enabled=False 时走逆向补偿桥接（growth_bridge）。
    """

    # ── 初始化（P363 配置化：参数全部来自配置文件，不硬编码） ──

    def _init_cognitive_regeneration(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        """按配置段初始化再生控制器。

        Args:
            cfg: ``cognitive_gradient.regeneration`` 配置段；缺省用内置默认。
        """
        cfg = cfg or {}
        self._regeneration_controller = CognitiveRegenerationController(
            collapse_ratio=float(cfg.get("collapse_ratio", 0.1)),
            growth_enabled=bool(cfg.get("growth_enabled", True)),
            regrowth_enabled=bool(cfg.get("regrowth_enabled", True)),
            max_regenerations=int(cfg.get("max_regenerations", 100)),
        )
        _logger = logging.getLogger("CognitiveRegenerationMixin")
        _logger.info("[再生] 认知再生控制器已初始化: regrowth=%s, collapse_ratio=%.2f",
                     self._regeneration_controller.regrowth_enabled,
                     self._regeneration_controller.collapse_ratio)

    # ── 纠正入口 ──

    def _regenerate_cognitive_stack(self, stack: Any,
                                    healthy_ratio: float = 0.5) -> Dict[str, Any]:
        """认知振荡回归/萎缩时主动再生纠正（revive）。

        Args:
            stack: CognitiveWeightStack 实例（只读，不修改内部状态）
            healthy_ratio: 健康世代权重占比（0~1）

        Returns:
            RegenerationReport.to_dict()；控制器未初始化时先惰性初始化。
        """
        ctrl = getattr(self, "_regeneration_controller", None)
        if ctrl is None:
            self._init_cognitive_regeneration()
            ctrl = self._regeneration_controller
        if not ctrl.regrowth_enabled:
            return {"regen": False, "strategy": "measure_only",
                    "reason": "regrowth_disabled"}
        report = ctrl.revive(stack, healthy_ratio=healthy_ratio)
        return report.to_dict() if hasattr(report, "to_dict") else dict(report)

    # ── 统计 ──

    def get_regeneration_stats(self) -> Dict[str, Any]:
        """再生控制器运行统计（监控/审计用）。"""
        ctrl = getattr(self, "_regeneration_controller", None)
        if ctrl is None:
            return {"initialized": False}
        return {"initialized": True, **ctrl.get_stats()}

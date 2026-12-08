# -*- coding: utf-8 -*-
"""视频/数字人三槽路由 + 预算硬闸 — VideoBackendRouter。

在既有 ExternalBackend 框架内做编排，不新建独立业务模块、不实现任何生成算法：
  - ``local_avatar_render``：本地 AvatarShell（VRM/morph 渲染），离线、零成本，
    实时交互的默认槽；
  - ``vidu_video_generation``：Vidu 异步文生视频，分钟级、按任务计费；
  - ``vidu_realtime_avatar``：Vidu S2 实时 Avatar，按推流时长计费。

路由只依据「实时性 + 可用性 + 预算」三类可测事实决策。任何云端槽在发起前都
先过预算硬闸：估算成本超过剩余预算即拒绝（:class:`BudgetExceededError`），
允许时降级到本地零成本槽，绝不静默发起付费调用。

纯标准库实现，接口层不 import torch/numpy。
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from common.L3_0_base.base.external_backend.protocol import ExternalBackend
from common.L3_0_base.base.external_backend.registry import build_external_backend

LOCAL_SLOT = "local_avatar_render"
ASYNC_SLOT = "vidu_video_generation"
REALTIME_SLOT = "vidu_realtime_avatar"
_CLOUD_SLOTS = (ASYNC_SLOT, REALTIME_SLOT)


class BudgetExceededError(RuntimeError):
    """云端槽估算成本超过剩余预算且不允许降级时抛出（付费硬闸）。"""

    def __init__(self, slot: str, estimated: float, remaining: float):
        super().__init__(
            f"预算硬闸：{slot} 估算成本 {estimated:.4f} 超过剩余预算 {remaining:.4f}")
        self.slot = slot
        self.estimated = estimated
        self.remaining = remaining


class VideoBackendRouter(ExternalBackend):
    """按实时性/可用性/预算在本地、异步、实时三槽间选择。

    Args:
        slots: 槽位 id -> 已构建 ExternalBackend 实例（本地槽可省略，默认可用）。
        slot_configs: 槽位 id -> 工厂配置 dict，云端槽可延迟到首次使用时构建，
            与 ``slots`` 二选一，已在 ``slots`` 提供实例的优先。
        budget: 总预算（元，默认 0 = 未授权任何云端付费，仅本地槽可用）。
        spent: 已发生成本（元），由 :meth:`record_spend` 累加。
        cost_rates: 成本估算参数：
            ``realtime_per_minute``（元/分钟）、``async_per_task``（元/任务）。
        local_available: 本地渲染槽是否可用（默认 True）。
    """

    BACKEND_KIND = "video_backend_router"

    def __init__(
        self,
        slots: Optional[Dict[str, ExternalBackend]] = None,
        slot_configs: Optional[Dict[str, Dict[str, Any]]] = None,
        budget: float = 0.0,
        spent: float = 0.0,
        cost_rates: Optional[Dict[str, float]] = None,
        local_available: bool = True,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(name or self.BACKEND_KIND, config)
        self._slots: Dict[str, ExternalBackend] = dict(slots or {})
        self._slot_configs: Dict[str, Dict[str, Any]] = dict(slot_configs or {})
        self._budget = float(budget)
        self._spent = float(spent)
        rates = cost_rates or {}
        # S2 官方口径约 4.32 元/分钟；异步按任务单价，缺省保守取 0 需显式配置。
        self._cost_rates = {
            "realtime_per_minute": float(rates.get("realtime_per_minute", 4.32)),
            "async_per_task": float(rates.get("async_per_task", 0.0)),
        }
        self._local_available = bool(local_available)

    # ── ExternalBackend 契约 ─────────────────────────────────────────

    def is_available(self) -> bool:
        if self._local_available:
            return True
        return any(self._slot_available(kind) for kind in _CLOUD_SLOTS)

    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "domain": "video_backend_routing",
            "slots": {
                LOCAL_SLOT: self._local_available,
                ASYNC_SLOT: self._slot_available(ASYNC_SLOT),
                REALTIME_SLOT: self._slot_available(REALTIME_SLOT),
            },
            "budget_total": self._budget,
            "budget_spent": self._spent,
            "budget_remaining": self.remaining_budget,
            "cost_rates": dict(self._cost_rates),
            "default_realtime_slot": LOCAL_SLOT,
        }

    def degraded_reason(self) -> str:
        return "" if self.is_available() else "本地渲染与全部云端槽均不可用"

    def _initialize(self) -> None:
        return None

    def _shutdown(self) -> None:
        for backend in list(self._slots.values()):
            close = getattr(backend, "shutdown", None)
            if callable(close):
                close()

    # ── 槽位可用性与懒构建 ───────────────────────────────────────────

    @property
    def remaining_budget(self) -> float:
        return max(0.0, self._budget - self._spent)

    def _slot_available(self, kind: str) -> bool:
        backend = self._get_slot(kind, build=False)
        if backend is not None:
            checker = getattr(backend, "is_available", None)
            if callable(checker):
                try:
                    return bool(checker())
                except Exception:  # noqa: BLE001 — 探测异常视为不可用
                    return False
            return True
        # 未构建但存在工厂配置：视为潜在可用，真正构建在选槽时发生。
        return kind in self._slot_configs

    def _get_slot(self, kind: str, build: bool = True) -> Optional[ExternalBackend]:
        if kind in self._slots:
            return self._slots[kind]
        if build and kind in self._slot_configs:
            backend = build_external_backend(self._slot_configs[kind])
            if backend is not None:
                self._slots[kind] = backend
            return backend
        return None

    # ── 成本估算与硬闸 ───────────────────────────────────────────────

    def estimate_cost(self, kind: str, requirement: Dict[str, Any]) -> float:
        """按槽位与需求估算成本（元）；本地槽恒为 0。"""
        if kind == LOCAL_SLOT:
            return 0.0
        if kind == REALTIME_SLOT:
            minutes = float(requirement.get("duration_minutes", 1.0))
            return self._cost_rates["realtime_per_minute"] * max(0.0, minutes)
        if kind == ASYNC_SLOT:
            return self._cost_rates["async_per_task"]
        raise ValueError(f"未知槽位: {kind!r}")

    def _pass_budget_or_block(self, kind: str,
                              requirement: Dict[str, Any]) -> float:
        estimated = self.estimate_cost(kind, requirement)
        if estimated <= self.remaining_budget + 1e-9:
            return estimated
        if requirement.get("allow_local_fallback") and self._local_available:
            return -1.0  # 标记：调用方应改用本地槽
        raise BudgetExceededError(kind, estimated, self.remaining_budget)

    def record_spend(self, amount: float) -> None:
        """云端调用实际发生后登记成本（由消费方按真实账单回填）。"""
        if amount > 0:
            self._spent += float(amount)

    # ── 路由决策 ─────────────────────────────────────────────────────

    def route(self, requirement: Dict[str, Any]) -> str:
        """返回应使用的槽位 id。

        requirement 关键字段：
          - ``realtime`` / ``interactive``：是否需要低延迟实时交互；
          - ``cloud_avatar``：实时场景强制要求云端 Avatar（否则实时优先本地）；
          - ``duration_minutes``：实时推流时长，用于成本估算；
          - ``allow_local_fallback``：预算不足时是否允许降级本地槽。
        """
        wants_realtime = bool(requirement.get("realtime") or requirement.get("interactive"))

        if wants_realtime and not requirement.get("cloud_avatar"):
            if self._local_available:
                return LOCAL_SLOT

        target = REALTIME_SLOT if wants_realtime else ASYNC_SLOT

        if not self._slot_available(target):
            if self._local_available and requirement.get("allow_local_fallback", True):
                return LOCAL_SLOT
            raise RuntimeError(f"目标槽 {target} 不可用且无本地降级路径")

        gate = self._pass_budget_or_block(target, requirement)
        if gate == -1.0:
            return LOCAL_SLOT
        return target

    def select_backend(self, requirement: Dict[str, Any]):
        """路由并返回 (槽位 id, 后端实例)；本地槽返回 (LOCAL_SLOT, None)。"""
        kind = self.route(requirement)
        if kind == LOCAL_SLOT:
            return LOCAL_SLOT, None
        backend = self._get_slot(kind, build=True)
        if backend is None:
            raise RuntimeError(f"槽位 {kind} 构建失败")
        return kind, backend


__all__ = [
    "VideoBackendRouter",
    "BudgetExceededError",
    "LOCAL_SLOT",
    "ASYNC_SLOT",
    "REALTIME_SLOT",
]

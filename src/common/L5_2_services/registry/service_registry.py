# -*- coding: utf-8 -*-
"""
服务注册器 — runtime 层启动时注册所有服务到 foundation.service_locator

engines 层通过 foundation.service_locator 获取服务，避免反向依赖。

用法（runtime 层启动时调用）:
    from common.L5_2_services.registry.service_registry import register_all_services
    register_all_services()
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict

from common.L3_0_base.base.service.registry import BaseServiceRegistry

logger = logging.getLogger(__name__)


class RuntimeServiceRegistry(BaseServiceRegistry):
    """Runtime 层服务注册器"""

    def _get_providers(self) -> Dict[str, Callable[[], Any]]:
        return {
            "ActionPlanner": lambda: self._lazy_import_class(
                "common.L5_2_services.orchestrators.action.planner",
                "L5OrchestratorActionPlanner",
            ),
            "search_intent_router": lambda: self._lazy_import(
                "common.L5_2_services.search.intent.router",
                ["SearchIntentRouter", "SearchDomain", "DOMAIN_NAMES"],
            ),
            "self_evolving": lambda: self._lazy_import(
                "common.L5_2_services.orchestrators.self.evolving.orchestrator",
                ["SelfEvolvingOrchestrator", "main", "SEP"],
            ),
            "unified_training": lambda: self._lazy_import(
                "common.L5_2_services.orchestrators.unified.training.orchestrator",
                ["UnifiedTrainingOrchestrator", "create_unified_orchestrator", "_resolve_device"],
            ),
            "dual_line_verification": lambda: self._lazy_import(
                "common.L5_2_services.orchestrators.dual.line.verification.orchestrator",
                ["DualLineTrainingOrchestrator", "get_dual_line_verification_orchestrator"],
            ),
            "tiandao_detector": lambda: self._lazy_import(
                "common.L5_2_services.detectors.cognitive_detector",
                ["create_d2nano"],
            ),
            # [续派对接 P595-17] security 符号已分散到 L5_0_core/security/* + L1_0_definitions；
            # 薄垫片 security_provider_shim 纯 re-export 聚回9符号（不改安全本体），指向它。
            "security": lambda: self._lazy_import(
                "common.L5_2_services.registry.security_provider_shim",
                [
                    "ThreatLevel", "AttackType", "ThreatInfo",
                    "AISecurityDefenseCore", "AIThreatAlertSystem",
                    "AIBehaviorAnalyzer", "ModelIntegrityVerifier",
                    "initialize_ai_security_defense", "get_ai_security_defense",
                ],
            ),
            "decision_system": lambda: self._lazy_import(
                "common.L5_1_system.runtime.decision_system",
                ["create_decision_system"],
            ),
            "system_health": lambda: self._lazy_import(
                "common.L5_2_services.health.monitor",
                ["SystemHealthMonitor", "get_health_monitor"],
            ),
            # [P743] inbox 归并服务（P740 设计落地——唯一事实源 long_term.json——训练/状态消费）
            "inbox_merge": lambda: self._lazy_import(
                "common.L5_2_services.memory.inbox_merge_service",
                ["InboxMergeService", "get_inbox_merge_service"],
            ),
        }

    def _get_system_provider(self) -> Callable[[], Any]:
        return lambda: self._lazy_import_class(
            "common.L5_2_services.orchestrators.integration_orchestrator",
            "get_system",
        )


def register_all_services() -> None:
    registry = RuntimeServiceRegistry()
    registry.register_all(system_provider=registry._get_system_provider())


__all__ = [
    "register_all_services",
]

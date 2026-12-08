# -*- coding: utf-8 -*-
"""
DynamicBrainAssembler - 激活状态追踪Mixin

从 dynamic.py 中分离，遵循单文件不超过1000行的规则。

包含模块激活状态的记录、报告和打印功能。

[2026-09-03 创建] 代码长度治理专项
"""
from __future__ import annotations

import logging
from typing import Any, Dict

_logger = logging.getLogger(__name__)


class ActivationTrackingMixin:
    """激活状态追踪Mixin

    提供模块激活状态的记录、报告和打印功能。
    依赖主类的 self._activation_status 字典。
    """

    def _record_activation_failure(self, module: str, reason_code: str,
                                    reason_detail: str, **details):
        """记录模块激活失败（符合用户硬约束：失败模块记日志+失败原因，不崩溃）

        Args:
            module: 模块名（如 seed_loading/corpus_callosum/region_xxx）
            reason_code: 失败原因码（如 missing_seed_files/import_error/init_error）
            reason_detail: 失败原因详情（人类可读）
            **details: 额外元数据（如 missing_files/region_name/component_name）
        """
        import time as _time
        if module not in self._activation_status["failed"]:
            self._activation_status["failed"][module] = {
                "reason_code": reason_code,
                "reason_detail": reason_detail,
                "first_failure_time": _time.time(),
                "last_failure_time": _time.time(),
                "call_count": 0,
                "details": {},
            }
        failed_info = self._activation_status["failed"][module]
        failed_info["call_count"] += 1
        failed_info["last_failure_time"] = _time.time()
        failed_info["reason_code"] = reason_code
        failed_info["reason_detail"] = reason_detail
        if details:
            failed_info["details"].update(details)
        self._activation_status["call_stats"]["total"] += 1
        self._activation_status["call_stats"]["failure"] += 1

    def _record_activation_success(self, module: str, **details):
        """记录模块激活成功"""
        import time as _time
        if module not in self._activation_status["activated"]:
            self._activation_status["activated"][module] = {
                "first_success_time": _time.time(),
                "last_success_time": _time.time(),
                "call_count": 0,
                "details": {},
            }
        success_info = self._activation_status["activated"][module]
        success_info["call_count"] += 1
        success_info["last_success_time"] = _time.time()
        if details:
            success_info["details"].update(details)
        self._activation_status["call_stats"]["total"] += 1
        self._activation_status["call_stats"]["success"] += 1

    def get_activation_report(self) -> Dict[str, Any]:
        """生成模块激活状态报告（符合用户硬约束：详细分析模块激活状态）

        Returns:
            {
                "summary": {"total": N, "success": N, "failure": N, "success_rate": float},
                "activated_regions": [...],
                "failed_regions": [{"module": ..., "reason_code": ..., ...}],
                "call_stats": {...},
            }
        """
        stats = self._activation_status["call_stats"]
        total = stats["total"]
        success = stats["success"]
        failure = stats["failure"]
        success_rate = (success / total) if total > 0 else 0.0

        report = {
            "summary": {
                "total_calls": total,
                "success": success,
                "failure": failure,
                "success_rate": success_rate,
            },
            "activated_regions": list(self._activation_status["activated"].keys()),
            "failed_regions": [
                {
                    "module": mod,
                    "reason_code": info["reason_code"],
                    "reason_detail": info["reason_detail"],
                    "call_count": info["call_count"],
                    "last_failure_time": info["last_failure_time"],
                }
                for mod, info in self._activation_status["failed"].items()
            ],
            "call_stats": stats,
        }

        # 分布式计算编排器状态（补丁37 生产接线）
        try:
            from common.L4_0_engines.infra.distributed.compute.orchestrator import (
                DistributedComputeOrchestrator,
            )
            report["distributed_compute"] = (
                DistributedComputeOrchestrator.get_instance().get_activation_report())
        except Exception as e:
            _logger.debug("get_activation_report 执行失败: %s", e)
            report["distributed_compute"] = {"active": False,
                                             "reason": "orchestrator unavailable"}
        return report

    def print_activation_report(self):
        """打印激活状态报告到日志（冷启动完成后调用）"""
        report = self.get_activation_report()
        summary = report["summary"]
        _logger.info(
            "═══ 模块激活状态报告 ═══\n"
            "  调用统计: 总计 %d / 成功 %d / 失败 %d / 成功率 %.1f%%\n"
            "  激活区域 (%d): %s\n"
            "  失败区域 (%d): %s",
            summary["total_calls"], summary["success"], summary["failure"],
            summary["success_rate"] * 100,
            len(report["activated_regions"]),
            ", ".join(report["activated_regions"]) or "(无)",
            len(report["failed_regions"]),
            "; ".join(
                f"{r['module']}({r['reason_code']}: {r['reason_detail']})"
                for r in report["failed_regions"]
            ) or "(无)",
        )

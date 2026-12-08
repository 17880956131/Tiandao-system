# -*- coding: utf-8 -*-
"""HealthReportMixin — 训练引擎运行时健康报告

从 WholeBrainTrainingEngine 拆分（2026-09-18），纯只读聚合报告生成，
不修改任何训练状态。依赖 self._chain_stats / self._reflection_stats
等实例属性（主类持有）。

功能：聚合各 loss 源/子链的降级统计，输出运行时健康总览。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class HealthReportMixin:
    """运行时健康报告 Mixin

    用法：主类继承本 Mixin，即可获得 runtime_health_report() 方法。
    依赖主类持有 _chain_stats / _reflection_stats 等实例属性。
    """

    def runtime_health_report(self) -> Dict[str, Any]:
        """[2026-08-19 系统论诊断⑦] 训练链运行时降级健康总览

        只读聚合各 loss 源/子链的既有降级统计（不新增计数状态）：
          - whole_brain_chain  全脑链调度（calls/ok/fail/last_error）
          - reflection_aux    反思附加监督（steps/degraded）
          - phase_loss_dispatcher 五相位 loss 分发（calls/degraded）
          - vocab_growth      词表习得（calls/tokenize/degraded）

        输出各模块 {calls, degraded, degrade_ratio, detail} +
        total_calls/total_degraded/degraded_modules。
        用途：系统运行时健康可观测（缺口⑦），供监控/审计直接消费；
        L8：任一模块统计不可用 → 该模块跳过，不阻断总览。
        """
        from datetime import datetime
        modules: List[Dict[str, Any]] = []

        def _add(name: str, calls: Any, degraded: Any,
                 detail: Optional[Dict[str, Any]] = None) -> None:
            calls = int(calls or 0)
            degraded = int(degraded or 0)
            modules.append({
                "module": name,
                "calls": calls,
                "degraded": degraded,
                "degrade_ratio": round(degraded / calls, 4) if calls else 0.0,
                "detail": dict(detail or {}),
            })

        _add("whole_brain_chain",
             (getattr(self, "_chain_stats", None) or {}).get("calls"),
             (getattr(self, "_chain_stats", None) or {}).get("fail"),
             getattr(self, "_chain_stats", None))
        _add("reflection_aux",
             (getattr(self, "_reflection_stats", None) or {}).get("steps"),
             (getattr(self, "_reflection_stats", None) or {}).get("degraded"),
             getattr(self, "_reflection_stats", None))
        try:
            from common.L4_0_engines.training.whole_brain.unified_phase_patch import (
                PhaseLossDispatcher)
            _st = getattr(PhaseLossDispatcher.get_instance(), "_stats", {}) or {}
            _add("phase_loss_dispatcher", _st.get("calls"),
                 _st.get("degraded"), _st)
        except Exception as e:
            logger.debug("runtime_health_report 操作失败: %s", e)
        try:
            from common.L4_0_engines.training.whole_brain.vocab_growth_hook import (
                VocabGrowthHook)
            _st = getattr(VocabGrowthHook.get_instance(), "_stats", {}) or {}
            _add("vocab_growth", _st.get("calls"), _st.get("degraded"), _st)
        except Exception as e:
            logger.debug("runtime_health_report 操作失败: %s", e)
        # [系统论诊断⑧] 记忆→训练消费通道（calls/degraded + 沉淀统计）
        try:
            from common.L4_0_engines.cognitive.memory_to_corpus import (
                MemoryToCorpusHook)
            _st = MemoryToCorpusHook.get_instance().stats()
            _add("memory_to_corpus", _st.get("calls"),
                 _st.get("degraded"), _st)
        except Exception as e:
            logger.debug("runtime_health_report 操作失败: %s", e)
        # [自然选择目标函数涌现专项] 效用信号池（records/recent_mean/by_source）
        try:
            from common.L4_0_engines.cognitive.utility_signal import UtilitySignal
            _st = UtilitySignal.get_instance().stats()
            _add("utility_signal", _st.get("records"), 0, _st)
        except Exception as e:
            logger.debug("runtime_health_report 操作失败: %s", e)
        # [系统论诊断⑥] 自适应训练调节（evaluations/retrain_rounds/pass/fail/desc）
        try:
            from common.L4_0_engines.cognitive.adaptive_training import (
                AdaptiveTrainingRegulator)
            _st = AdaptiveTrainingRegulator.get_instance().get_activation_report()
            _add("adaptive_training", _st.get("stats", {}).get("evaluations"),
                 _st.get("stats", {}).get("degraded"), _st)
        except Exception as e:
            logger.debug("runtime_health_report 操作失败: %s", e)
        # [系统论诊断②] 系统级任务目标加权（mapping/weights/启用状态）
        try:
            from common.L4_0_engines.cognitive.task_goal_weighting import (
                TaskGoalWeighting)
            _st = TaskGoalWeighting.get_instance().get_activation_report()
            _st["weights"] = TaskGoalWeighting.get_instance().all_weights()
            _add("task_goal", _st.get("stats", {}).get("calls"),
                 _st.get("stats", {}).get("degraded"), _st)
        except Exception as e:
            logger.debug("runtime_health_report 操作失败: %s", e)
        # [系统论诊断⑩] 意识度量客观化探针（probes/objective/effect/degraded）
        try:
            from common.L4_0_engines.cognitive.consciousness_causal_probe import (
                ConsciousnessCausalProbe)
            _st = ConsciousnessCausalProbe.get_instance().get_activation_report()
            _add("consciousness_probe", _st.get("stats", {}).get("probes"),
                 _st.get("stats", {}).get("degraded"), _st)
        except Exception as e:
            logger.debug("runtime_health_report 操作失败: %s", e)
        # [系统论诊断③] loss 源数值健康监控（各源值/贡献占比/anomaly）
        try:
            from common.L4_0_engines.cognitive.loss_source_monitor import (
                LossSourceMonitor)
            _st = LossSourceMonitor.get_instance().get_activation_report()
            _sources = _st.get("sources", {})
            _add("loss_source_monitor",
                 sum((s or {}).get("calls", 0) for s in _sources.values()),
                 sum((s or {}).get("anomaly", 0) for s in _sources.values()),
                 _st)
        except Exception as e:
            logger.debug("runtime_health_report 操作失败: %s", e)
        # [P2 断联自检门禁] 模型端点注册表（各端点 status/缺失登记）
        try:
            from common.L4_0_engines.cognitive.model_access import (
                ModelEndpointRegistry)
            _st = ModelEndpointRegistry.get_instance().get_activation_report()
            _eps = _st.get("endpoint_status", {}) or {}
            _degraded = sum(1 for s in _eps.values()
                            if s.get("status") != "ok")
            _add("model_endpoints", len(_eps), _degraded, _st)
        except Exception as e:
            logger.debug("runtime_health_report 操作失败: %s", e)

        total_calls = sum(m["calls"] for m in modules)
        total_degraded = sum(m["degraded"] for m in modules)
        degraded_modules = [m["module"] for m in modules if m["degraded"] > 0]
        return {
            "ok": True,
            "ts": datetime.now().isoformat(timespec="seconds"),
            "modules": modules,
            "total_calls": total_calls,
            "total_degraded": total_degraded,
            "degraded_modules": degraded_modules,
            "note": "运行时降级健康总览（系统论诊断⑦）：只读聚合既有降级统计，不新增状态",
        }

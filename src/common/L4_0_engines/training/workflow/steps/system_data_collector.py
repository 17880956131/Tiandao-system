# -*- coding: utf-8 -*-
"""
天道系统 — 系统数据采集步骤
================================================
SystemDataCollectorStep: 系统数据采集步骤

P349 系统全链路数据采集与清洗训练专项
创建时间：2026-09-20
"""
from __future__ import annotations

import logging

from ..base import TrainingStep, register_step
from ..context import TrainingContext

_logger = logging.getLogger("TrainingWorkflow")


@register_step("workflow.steps.system_data_collector")
class SystemDataCollectorStep(TrainingStep):
    """系统数据采集步骤

    采集系统运行数据，包括：
    - 硬件数据（CPU/内存/磁盘/网络）
    - 应用数据（训练指标/概念数量）
    - 业务数据（损失/性能）
    """

    def _execute(self, context: TrainingContext) -> TrainingContext:
        """执行系统数据采集"""
        _logger.debug("[SystemDataCollectorStep] 采集系统数据")

        orch = context.orchestrator
        if orch is None:
            context.metadata['system_data_collected'] = False
            return context

        # 延迟导入，避免循环依赖
        from common.L4_0_engines.system.data.collector import SystemDataCollector
        from common.L4_0_engines.system.data.cleaner import DataCleaner

        # 初始化采集器（如果还没初始化）
        if not hasattr(orch, '_system_data_collector'):
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                cfg = load_yaml_config("system_data_collector")
                orch._system_data_collector = SystemDataCollector(cfg)
                orch._system_data_cleaner = DataCleaner(cfg.get('cleaning', {}))
                _logger.info("[SystemDataCollectorStep] 数据采集器已初始化")
            except Exception as e:
                _logger.warning("[SystemDataCollectorStep] 数据采集器初始化失败: %s", e)
                context.metadata['system_data_collected'] = False
                return context

        # 采集数据
        try:
            raw_data = orch._system_data_collector.collect(orch)
            if raw_data:
                # 清洗数据
                history = orch._system_data_collector.get_buffer()
                cleaned_data = orch._system_data_cleaner.clean(raw_data, history)

                # 保存到 context
                context.metadata['system_data'] = cleaned_data
                context.metadata['system_data_collected'] = True

                _logger.debug(
                    "[SystemDataCollectorStep] 采集成功: CPU=%.1f%%, Mem=%.1f%%",
                    cleaned_data.get('hardware', {}).get('cpu', {}).get('usage_percent', 0),
                    cleaned_data.get('hardware', {}).get('memory', {}).get('used_percent', 0),
                )
            else:
                context.metadata['system_data_collected'] = False
        except Exception as e:
            _logger.debug("[SystemDataCollectorStep] 数据采集失败: %s", e)
            context.metadata['system_data_collected'] = False

        return context

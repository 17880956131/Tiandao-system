# -*- coding: utf-8 -*-
"""
MetricsExporter — Prometheus 指标导出器 (零外部依赖)

从 UnifiedPerceptionLoop 各子系统已有的 get_stats/get_status 接口采集数据,
输出 Prometheus text 格式, 可直接用作 /metrics HTTP 端点。

覆盖 6 个指标组:
  loop       — 主循环状态 (tick, history, corrections)
  cognitive  — 认知矩阵 (energy, step, 波动历史)
  experience — 经验池 (total, passed, pass_rate, avg_score)
  kg         — KG学习器 (pending, confirmed, fetch_count)
  weights    — 权重学习器 (version, alpha, pending_samples, avg_score)
  bridge     — 模型桥接 (optical_flow, world_model, reflection, meta_learning)

格式: Prometheus text exposition format
  # HELP <metric_name> <description>
  # TYPE <metric_name> <type>
  <metric_name>{labels} <value>

用法:
  from common.L5_0_core.backup.metrics_exporter import MetricsExporter
  exp = MetricsExporter()
  exp.attach(loop)               # 绑定到 UnifiedPerceptionLoop
  print(exp.collect())           # 输出 Prometheus 文本
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import time
from typing import Any, Dict, List

logger = logging.getLogger("MetricsExporter")


# ═══════════════════════════════════════════════════════════════
# Prometheus 文本格式生成器
# ═══════════════════════════════════════════════════════════════

def _pformat(metric_name: str, value: float,
              metric_type: str = "gauge",
              help_text: str = "",
              labels: Dict[str, str] = None) -> List[str]:
    """生成单条 Prometheus 指标文本行"""
    lines = []
    if help_text:
        lines.append("# HELP %s %s" % (metric_name, help_text))
    lines.append("# TYPE %s %s" % (metric_name, metric_type))
    label_str = ""
    if labels:
        label_str = "{%s}" % ",".join(
            '%s="%s"' % (k, str(v)) for k, v in labels.items())
    lines.append("%s%s %s" % (metric_name, label_str, _safe_value(value)))
    return lines


def _safe_value(v: Any) -> str:
    """安全转换: None→NaN, bool→1/0, 字符串→尝试float"""
    if v is None:
        return "NaN"
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, str):
        try:
            return str(float(v))
        except ValueError as e:
            logger.warning("_safe_value 执行失败: %s", e)
            return "NaN"
    try:
        return str(float(v))
    except (ValueError, TypeError) as e:
        logger.warning("_safe_value 执行失败: %s", e)
        return "NaN"


# ═══════════════════════════════════════════════════════════════
# MetricsExporter
# ═══════════════════════════════════════════════════════════════

class MetricsExporter(BaseModule):
    """Prometheus 指标导出器 — 从已有 get_stats/get_status 采集"""

    def __init__(self):
        self._loop_ref: Any = None
        self._collect_timestamp: float = 0.0

    def attach(self, loop_ref: Any):
        """绑定到 UnifiedPerceptionLoop 实例"""
        self._loop_ref = loop_ref

    # ── 采集 ──────────────────────────────────────────────────

    def collect(self) -> str:
        """采集所有子系统指标 → Prometheus 文本

        Returns:
          完整 Prometheus text 格式字符串
        """
        self._collect_timestamp = time.time()
        sections: List[str] = []

        try:
            sections.extend(self._collect_loop())
        except Exception as e:
            logger.debug("采集 loop 指标失败: %s", str(e)[:60])

        try:
            sections.extend(self._collect_cognitive())
        except Exception as e:
            logger.debug("采集 cognitive 指标失败: %s", str(e)[:60])

        try:
            sections.extend(self._collect_experience())
        except Exception as e:
            logger.debug("采集 experience 指标失败: %s", str(e)[:60])

        try:
            sections.extend(self._collect_kg())
        except Exception as e:
            logger.debug("采集 kg_learner 指标失败: %s", str(e)[:60])

        try:
            sections.extend(self._collect_weights())
        except Exception as e:
            logger.debug("采集 weight_learner 指标失败: %s", str(e)[:60])

        try:
            sections.extend(self._collect_bridge())
        except Exception as e:
            logger.debug("采集 bridge 指标失败: %s", str(e)[:60])

        # 采集时间戳
        sections.extend(_pformat(
            "tiandao_metrics_collect_timestamp",
            self._collect_timestamp,
            help_text="最近一次指标采集时间 (unix seconds)"
        ))

        return "\n".join(sections) + "\n"

    # ── 各子系统采集 ──────────────────────────────────────────

    def _collect_loop(self) -> List[str]:
        loop = self._loop_ref
        if loop is None:
            return _pformat("tiandao_loop_tick", 0,
                             help_text="主循环计数器 (tick)")

        status = loop.get_status()
        result: List[str] = []

        result.extend(_pformat(
            "tiandao_loop_tick", status.get("tick", 0),
            help_text="主循环计数器 (tick)"))
        result.extend(_pformat(
            "tiandao_loop_running", status.get("running", False),
            help_text="主循环是否运行中 (1=运行)"))
        result.extend(_pformat(
            "tiandao_loop_history_length", status.get("history_length", 0),
            help_text="主循环历史记录长度"))
        result.extend(_pformat(
            "tiandao_loop_max_corrections", status.get("max_corrections", 3),
            help_text="每轮最大修正次数"))

        return result

    def _collect_cognitive(self) -> List[str]:
        loop = self._loop_ref
        result: List[str] = []

        try:
            cm = loop.cognitive
            state = cm.get_consciousness_state()
            result.extend(_pformat(
                "tiandao_cognitive_energy", state.get("energy", 0),
                help_text="认知矩阵当前能量 (norm)"))
            result.extend(_pformat(
                "tiandao_cognitive_step", state.get("current_step", 0),
                help_text="认知矩阵当前步数"))
            result.extend(_pformat(
                "tiandao_cognitive_fluctuation_history",
                len(getattr(cm, "fluctuation_history", [])),
                help_text="认知矩阵波动历史长度"))
        except Exception as e:
            logger.debug("_collect_cognitive 执行失败: %s", e)
            import traceback; import logging
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        # 从循环的 cognitive state 获取额外数据
        try:
            history = getattr(loop, "_history", [])
            if history:
                last = history[-1]
                cs = last.cognitive
                result.extend(_pformat(
                    "tiandao_cognitive_entropy", cs.entropy,
                    help_text="认知状态熵"))
                result.extend(_pformat(
                    "tiandao_cognitive_attention", cs.attention,
                    help_text="认知注意力"))
                result.extend(_pformat(
                    "tiandao_cognitive_confidence", cs.confidence,
                    help_text="认知置信度"))
        except Exception as e:
            logger.debug("_collect_cognitive 执行失败: %s", e)
            import traceback; import logging
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return result

    def _collect_experience(self) -> List[str]:
        loop = self._loop_ref
        if loop is None:
            return []

        result: List[str] = []
        try:
            stats = loop.experience.get_stats()
            result.extend(_pformat(
                "tiandao_experience_total", stats.get("total", 0),
                help_text="经验池总样本数"))
            result.extend(_pformat(
                "tiandao_experience_pass_rate", stats.get("pass_rate", 0),
                help_text="经验池通过率"))
            result.extend(_pformat(
                "tiandao_experience_avg_score", stats.get("avg_score", 0),
                help_text="经验池平均验证分数"))
        except Exception as e:
            logger.debug("_collect_experience 执行失败: %s", e)
            import traceback; import logging
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return result

    def _collect_kg(self) -> List[str]:
        loop = self._loop_ref
        if loop is None:
            return []

        result: List[str] = []
        try:
            stats = loop.kg_learner.get_stats()
            result.extend(_pformat(
                "tiandao_kg_pending_count", stats.get("pending_count", 0),
                help_text="KG待确认事实数"))
            result.extend(_pformat(
                "tiandao_kg_confirmed_count", stats.get("confirmed_count", 0),
                help_text="KG已确认事实数"))
            result.extend(_pformat(
                "tiandao_kg_fetch_count", stats.get("fetch_count", 0),
                help_text="KG联网补全次数"))
        except Exception as e:
            logger.debug("_collect_kg 执行失败: %s", e)
            import traceback; import logging
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return result

    def _collect_weights(self) -> List[str]:
        loop = self._loop_ref
        if loop is None:
            return []

        result: List[str] = []
        try:
            stats = loop.weight_learner.get_stats()
            result.extend(_pformat(
                "tiandao_weights_version", stats.get("version", 0),
                help_text="权重学习器版本号"))
            result.extend(_pformat(
                "tiandao_weights_alpha", stats.get("alpha", 0.99),
                help_text="EMA 系数 α"))
            result.extend(_pformat(
                "tiandao_weights_pending_samples",
                stats.get("pending_samples", 0),
                help_text="待处理低置信度样本数"))
            result.extend(_pformat(
                "tiandao_weights_avg_recent_score",
                stats.get("avg_recent_score", 0),
                help_text="最近50个样本平均分"))
            result.extend(_pformat(
                "tiandao_weights_snapshots_count",
                stats.get("snapshots_count", 0),
                help_text="权重快照数量"))
        except Exception as e:
            logger.debug("_collect_weights 执行失败: %s", e)
            import traceback; import logging
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return result

    def _collect_bridge(self) -> List[str]:
        loop = self._loop_ref
        if loop is None:
            return []

        result: List[str] = []
        try:
            status = loop.bridge.get_status()
            for adapter_name in ("optical_flow", "world_model",
                                  "reflection", "meta_learning"):
                ok = status.get(adapter_name, False)
                result.extend(_pformat(
                    "tiandao_bridge_%s_loaded" % adapter_name, ok,
                    labels={"adapter": adapter_name},
                    help_text="桥接适配器是否加载 (%s)" % adapter_name))
        except Exception as e:
            logger.debug("_collect_bridge 执行失败: %s", e)
            import traceback; import logging
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return result


__all__ = ["MetricsExporter"]

# -*- coding: utf-8 -*-
"""认知偏差 / 自我催眠监测探针（BaseMonitor 变体）

监测维度（对应行测逻辑谬误 + 认知自我强化）：
  1. 逻辑偏差：以偏概全 / 绝对化-非黑即白 / 归因单一 / 主观臆断
  2. 自我催眠（认知自我强化）：自我重复 + 自我肯定封闭 + 认知固化信号

定位：认知监测体系中的一个监测探针，产出『提醒事件』
（module + issue + severity），由元认知监控循环消费，按 severity 分级
触发调节/告警；与 CognitiveWeightStack.detect_cognitive_regression（梯度级
认知退化监测）互补——梯度级监测认知状态 + 文本级监测逻辑偏差与自我催眠。

设计约束（P145 铁律）：
  - 继承 BaseMonitor（基类统一），不建独立模块、无独立训练器、无独立验证脚本
  - 规则配置化：支持从 config_router 加载 YAML，内置默认规则兜底
  - 状态化跨时序检测：维护近期产物指纹窗口，检测自我重复（自我催眠强信号）
"""
from __future__ import annotations

import re
from collections import deque
from typing import Any, Deque, Dict, List, Optional

from common.L3_0_base.base.monitor.monitor import BaseMonitor

# 默认逻辑偏差规则（正式落地应从 YAML 配置加载，可覆盖）
_DEFAULT_BIAS_RULES: Dict[str, List[str]] = {
    "以偏概全": ["所有", "全部", "凡是", "统统", "一贯", "全都",
               "都(是|会|能|这样)", "一定(是|会)"],
    "绝对化/非黑即白": ["完全", "绝对", "必然", "毫无", "从来不",
                    "根本", "只能", "不可能", "不是.{0,4}就是",
                    "除了.{0,4}就是"],
    "归因单一": ["只因为", "全靠", "都是.{0,8}造成的", "唯一原因",
              "不过是因为", "只因"],
    "主观臆断": ["显然", "毫无疑问", "明摆着", "不用想", "肯定(是|会)"],
}

# 默认自我催眠规则（自我肯定封闭表述——拒绝更新、全盘自我强化）
_DEFAULT_SELF_HYPNOSIS_RULES: List[str] = [
    "完全正确", "永远(是|对|正确)", "不需要改变", "无需改变", "不可能错",
    "不认同就是", "反对(我|者)的都是", "不用再想", "就是(这样|如此)",
    "就这样(定|定下来)", "真理", "永远如此", "重复(下去|不变)",
]


class CognitiveBiasMonitor(BaseMonitor):
    """认知偏差 / 自我催眠监测探针。

    monitor(text[, gradient_norm]) 产出提醒事件，跨时序检测自我重复。

    单例接入（对齐 DegradationMonitor 的 BaseSingleton 监测模式）：
        使用方直接 `CognitiveBiasMonitor.get_instance().monitor(text)`，
        可被任意真实运行的监测节点（如 CognitiveLoopBackend /
        memory_recall / 质量闸门探针链）即插即用调用，随认知循环消费提醒。
    """

    _instance: Optional["CognitiveBiasMonitor"] = None

    @classmethod
    def get_instance(
        cls, config: Optional[Dict[str, Any]] = None
    ) -> "CognitiveBiasMonitor":
        """获取单例实例（懒加载；config 仅在首次创建时生效）。"""
        if cls._instance is None:
            cls._instance = cls(config=config)
        return cls._instance

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        history_window: int = 20,
        repetition_threshold: float = 0.5,
    ) -> None:
        super().__init__(monitor_type="cognitive_bias", name="cognitive_bias",
                         config=config)
        cfg: Dict[str, Any] = config or {}
        self._bias_rules: Dict[str, List[str]] = cfg.get(
            "bias_rules", _DEFAULT_BIAS_RULES)
        self._hyp_rules: List[str] = cfg.get(
            "self_hypnosis_rules", _DEFAULT_SELF_HYPNOSIS_RULES)
        self._window: int = int(cfg.get("history_window", history_window))
        self._rep_thr: float = float(cfg.get(
            "repetition_threshold", repetition_threshold))
        # 近期产物归一化指纹（用于自我重复检测）
        self._history: Deque[str] = deque(maxlen=self._window)
        self._metrics: Dict[str, Any] = {}

    def _norm(self, text: str) -> str:
        return re.sub(r"[\s\W_]+", "", text)

    def _detect_bias(self, text: str) -> List[str]:
        hits: List[str] = []
        for label, pats in self._bias_rules.items():
            for pat in pats:
                if re.search(pat, text):
                    hits.append(label)
                    break
        return hits

    def _detect_self_affirmation(self, text: str) -> List[str]:
        return [pat for pat in self._hyp_rules if re.search(pat, text)]

    def _detect_self_repetition(self, text: str) -> Dict[str, Any]:
        """跨时序自我重复：归一化指纹是否已在近期窗口重复出现。"""
        norm = self._norm(text)
        if not norm:
            return {"repeated": False, "repeat_count": 0,
                    "repeat_ratio": 0.0}
        repeat_count = sum(1 for h in self._history if h == norm)
        ratio = repeat_count / max(self._window, 1)
        # 触发：连续 3 条内重复，或窗口重复率超阈值
        repeated = (repeat_count >= 1 and ratio >= self._rep_thr) \
            or (repeat_count >= 3)
        return {"repeated": bool(repeated), "repeat_count": repeat_count,
                "repeat_ratio": round(ratio, 2)}

    def monitor(
        self,
        text: Optional[str] = None,
        gradient_norm: Optional[float] = None,
    ) -> Dict[str, Any]:
        """监测入口：检测逻辑偏差 + 自我催眠，产出提醒事件。

        gradient_norm 可选：认知梯度范数（CognitiveWeightStack.gradient_norm），
        趋近 0 视为认知固化信号（与 detect_cognitive_regression 互补）。
        """
        text = text or ""
        bias_hits = self._detect_bias(text)
        affirmation = self._detect_self_affirmation(text)
        repetition = self._detect_self_repetition(text)
        # 认知固化信号：梯度范数趋 0
        entrench = (gradient_norm is not None
                    and float(gradient_norm) < 0.01)

        severity = 0.0
        reminders: List[str] = []
        if bias_hits:
            # 单类逻辑偏差即达 0.4 触发提醒（此前 0.25/类 < 0.4 阈值导致
            # 单一以偏概全等漏报）；多类累加
            severity = max(severity,
                           min(0.4 + (len(bias_hits) - 1) * 0.2, 1.0))
            reminders.append(f"逻辑偏差:{'/'.join(bias_hits)}")
        if affirmation:
            severity = max(severity, 0.5)
            reminders.append(f"自我肯定封闭:{len(affirmation)}处")
        if repetition["repeated"]:
            severity = max(severity, 0.7)
            reminders.append(
                f"自我重复:连续{repetition['repeat_count']}次/占比"
                f"{repetition['repeat_ratio']}")
        if entrench:
            severity = max(severity, 0.6)
            reminders.append("认知固化:梯度范数趋零")

        detected = severity >= 0.4
        result = {
            "module": "cognitive_bias",
            "issue": "；".join(reminders) if reminders else "无偏差",
            "severity": round(severity, 2),
            "detected": detected,
            "bias_hits": bias_hits,
            "self_affirmation": affirmation,
            "self_repetition": repetition,
            "cognitive_entrenchment": bool(entrench),
        }
        # 更新历史窗口（仅当提供文本）
        if text:
            self._history.append(self._norm(text))
        self._metrics = result
        return result


__all__ = ["CognitiveBiasMonitor"]

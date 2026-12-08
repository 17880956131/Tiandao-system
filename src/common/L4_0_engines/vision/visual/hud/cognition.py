# -*- coding: utf-8 -*-
"""
认知矩阵可视化器 — 意识状态实时热力图 + 注意力分布
======================================================

对标 Claude HUD 对"认知意识矩阵"的可视化增强:

  可视化维度:
    1. 能量/熵/相干性/纯度 — 四个核心认知指标的仪表盘
    2. 频率波动谱 — 活跃概念的热力图
    3. 注意力分布 — 各实体的关注程度柱状图
    4. 历史趋势 — 最近N步的认知状态演化折线

  输入: CognitiveConsciousnessMatrix.get_consciousness_state()
  输出: VisualizerOutput (bar + matrix + gauge)

用法:
  viz = CognitionMatrixVisualizer()
  viz.update(consciousness_matrix.get_consciousness_state())
  output = viz.render()  # → VisualizerOutput
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional

import numpy as np

# [2026-07-31 阶段6] 架构-品牌分离: 从架构层协议导入
from common.L4_0_engines.vision.visual.visualizer_base import (
    VisualizerPlugin, VisualizerConfig, VisualizerOutput,
    PluginCategory,
)

_THRESHOLDS = {
    "energy_high": 0.85,
    "energy_low": 0.15,
    "entropy_high": 0.70,
    "coherence_low": 0.30,
    "purity_low": 0.50,
    "frequency_spike": 5.0,
}


class CognitionMatrixVisualizer(VisualizerPlugin):
    """认知意识矩阵实时可视化器

    将 CognitiveConsciousnessMatrix 的内部状态
    转化为可以呈现在虚拟屏上的可视化数据结构。

    对标 Claude HUD 的 context bar — 认知状态替代 token 使用率。
    """

    plugin_type = PluginCategory.MATRIX
    plugin_id = "cognition_matrix"
    plugin_name = "认知意识矩阵"

    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        self._energy_history: deque = deque(maxlen=100)
        self._entropy_history: deque = deque(maxlen=100)
        self._coherence_history: deque = deque(maxlen=100)
        self._purity_history: deque = deque(maxlen=100)
        self._dominant_freq_history: deque = deque(maxlen=100)
        self._active_entities: List[str] = []
        self._entity_attention: Dict[str, float] = {}
        self._warnings: List[Dict] = []

    def update(self, state: Dict[str, Any]) -> None:
        """接收认知矩阵状态快照

        期望 state 结构 (来自 CognitiveConsciousnessMatrix.get_consciousness_state()):
          {
            "energy": float,             # 意识能量 0-1
            "entropy": float,            # 希尔伯特熵
            "coherence": float,          # 希尔伯特相干性
            "purity": float,             # 希尔伯特纯度
            "frequency_spectrum": ndarray,  # 频率波动谱
            "dominant_frequency": float, # 主频
            "current_step": int,         # 步数
            "active_entities": Optional[List[str]],  # 活跃实体
            "entity_weights": Optional[Dict[str, float]],  # 实体权重(=注意力)
          }
        """
        self._update_count += 1
        self._last_state = state

        energy = float(state.get("energy", 0.5))
        entropy = float(state.get("entropy", 0.5))
        coherence = float(state.get("coherence", 0.5))
        purity = float(state.get("purity", 0.5))
        dom_freq = float(state.get("dominant_frequency", 0.0))

        self._energy_history.append(energy)
        self._entropy_history.append(entropy)
        self._coherence_history.append(coherence)
        self._purity_history.append(purity)
        self._dominant_freq_history.append(dom_freq)

        entities = state.get("active_entities", [])
        if entities:
            self._active_entities = list(entities)

        weights = state.get("entity_weights", {})
        if weights:
            self._entity_attention = dict(weights)

        self._assess_warnings(energy, entropy, coherence, purity, dom_freq)

    def render(self) -> VisualizerOutput:
        """生成认知矩阵可视化

        Returns:
            - gauge: 四项核心指标
            - bar: 注意力分布 Top-K
            - matrix: 频率波动谱热力图
            - text_lines: 告警文本
        """
        output = VisualizerOutput(
            plugin_id=self.plugin_id,
            plugin_type=self.plugin_type.value,
            title="认知意识矩阵",
        )

        # 1. 仪表盘: 四项核心指标
        energy = self._last_value(self._energy_history, 0.5)
        entropy = self._last_value(self._entropy_history, 0.5)
        coherence = self._last_value(self._coherence_history, 0.5)
        purity = self._last_value(self._purity_history, 0.5)

        output.data_type = "gauge"
        output.values = [energy, coherence, purity, entropy]
        output.labels = ["能量E", "相干C", "纯度P", "熵En"]

        # 阈值告警
        output.threshold_warnings = []
        if energy > _THRESHOLDS["energy_high"]:
            output.threshold_warnings.append({
                "metric": "energy", "value": round(energy, 3),
                "threshold": _THRESHOLDS["energy_high"],
                "direction": "above", "severity": "warning",
                "message": f"能量过高 ({energy:.2f})",
            })
        if energy < _THRESHOLDS["energy_low"]:
            output.threshold_warnings.append({
                "metric": "energy", "value": round(energy, 3),
                "threshold": _THRESHOLDS["energy_low"],
                "direction": "below", "severity": "critical",
                "message": f"能量过低 ({energy:.2f})",
            })
        if entropy > _THRESHOLDS["entropy_high"]:
            output.threshold_warnings.append({
                "metric": "entropy", "value": round(entropy, 3),
                "threshold": _THRESHOLDS["entropy_high"],
                "direction": "above", "severity": "warning",
                "message": f"熵过高 ({entropy:.2f})",
            })
        if coherence < _THRESHOLDS["coherence_low"]:
            output.threshold_warnings.append({
                "metric": "coherence", "value": round(coherence, 3),
                "threshold": _THRESHOLDS["coherence_low"],
                "direction": "below", "severity": "warning",
                "message": f"相干性过低 ({coherence:.2f})",
            })

        # 2. 注意力分布 (Top-8 实体)
        if self._entity_attention:
            sorted_entities = sorted(
                self._entity_attention.items(),
                key=lambda x: x[1], reverse=True,
            )[:8]
            output.metadata["attention_bar_values"] = [v for _, v in sorted_entities]
            output.metadata["attention_bar_labels"] = [k for k, _ in sorted_entities]

        # 3. 趋势数据
        output.metadata["energy_history"] = list(self._energy_history)
        output.metadata["entropy_history"] = list(self._entropy_history)
        output.metadata["coherence_history"] = list(self._coherence_history)
        output.metadata["purity_history"] = list(self._purity_history)

        # 4. 文本行
        active_entities = self._active_entities[:5]
        output.text_lines = [
            f"能量: {energy:.3f}  熵: {entropy:.3f}  相干: {coherence:.3f}  纯度: {purity:.3f}",
            f"活跃实体: {', '.join(active_entities) if active_entities else 'none'}",
            f"步数: {self._last_state.get('current_step', 0) if self._last_state else 0}",
        ]

        return output

    def render_hud_bar(self) -> str:
        """渲染为 HUD 单行进度条 — 对标 Claude HUD Context bar"""
        if not self._energy_history:
            return ""
        energy = self._last_value(self._energy_history, 0.5)
        coherence = self._last_value(self._coherence_history, 0.5)
        entropy = self._last_value(self._entropy_history, 0.5)

        e_bar = self._bar(energy, 6)
        c_bar = self._bar(coherence, 6)
        en_bar = self._bar(entropy, 6)
        return f"能{e_bar}{energy:.2f} 相{c_bar}{coherence:.2f} 熵{en_bar}{entropy:.2f}"

    def get_cognition_summary(self) -> Dict[str, Any]:
        """认知状态摘要 — 供 SystemDashboard 直接使用"""
        energy = self._last_value(self._energy_history, 0.5)
        entropy = self._last_value(self._entropy_history, 0.5)
        coherence = self._last_value(self._coherence_history, 0.5)
        purity = self._last_value(self._purity_history, 0.5)

        return {
            "energy": energy, "entropy": entropy,
            "coherence": coherence, "purity": purity,
            "active_entity_count": len(self._active_entities),
            "top_entities": list(self._entity_attention.keys())[:5],
            "has_warnings": len(self._warnings) > 0,
            "warning_count": len(self._warnings),
        }

    def reset(self):
        super().reset()
        self._energy_history.clear()
        self._entropy_history.clear()
        self._coherence_history.clear()
        self._purity_history.clear()
        self._dominant_freq_history.clear()
        self._active_entities = []
        self._entity_attention = {}
        self._warnings = []

    def _last_value(self, dq: deque, default: float) -> float:
        return float(dq[-1]) if dq else default

    def _bar(self, val: float, width: int = 6) -> str:
        filled = int(max(0.0, min(1.0, val)) * width)
        return "█" * filled + "░" * (width - filled) + " "

    def _assess_warnings(self, energy, entropy, coherence, purity, dom_freq):
        self._warnings = []
        if energy > _THRESHOLDS["energy_high"]:
            self._warnings.append({"metric": "energy", "severity": "warning"})
        if energy < _THRESHOLDS["energy_low"]:
            self._warnings.append({"metric": "energy", "severity": "critical"})
        if entropy > _THRESHOLDS["entropy_high"]:
            self._warnings.append({"metric": "entropy", "severity": "warning"})
        if coherence < _THRESHOLDS["coherence_low"]:
            self._warnings.append({"metric": "coherence", "severity": "warning"})
        if purity < _THRESHOLDS["purity_low"]:
            self._warnings.append({"metric": "purity", "severity": "warning"})
        if dom_freq > _THRESHOLDS["frequency_spike"]:
            self._warnings.append({"metric": "frequency", "severity": "warning"})


__all__ = ["CognitionMatrixVisualizer"]

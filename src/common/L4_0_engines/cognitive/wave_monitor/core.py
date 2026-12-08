"""
预设波值 vs 实际波值: 差异分析与可视化模块 - 核心监控逻辑

包含 CognitiveWaveDiffAnalyzer 和 CognitiveWaveMonitor
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.constants.path_constants import DATA_DIR
from common.L1_0_definitions.types.wave_monitor import (
    CognitiveWaveState,
    WaveDiffResult,
)
from common.L4_0_engines.cognitive.wave_monitor.visualizer import (
    WaveDiffVisualizer,
)

logger = logging.getLogger(__name__)


class CognitiveWaveDiffAnalyzer(BaseModule):
    """
    预设波值 vs 实际波值差异量化分析引擎。

    指标:
      - 欧氏距离: ‖actual - preset‖₂  (0=完美匹配, >1=显著偏离)
      - 余弦相似度: actual·preset / ‖actual‖·‖preset‖  (1=方向一致)
      - 能量偏移: energy_actual - energy_preset
      - 熵偏移: entropy_actual - entropy_preset
      - 注意力偏移: attention_actual - attention_preset
      - 频率重心偏移: ‖freq_actual - freq_preset‖₂
      - 综合偏离度: 各指标的加权几何均值

    阈值分级:
      deviation < 0.15: 正常 (NORMAL)
      0.15 ≤ deviation < 0.35: 轻度偏离 (MILD)
      0.35 ≤ deviation < 0.60: 中度告警 (MODERATE)
      deviation ≥ 0.60: 严重异常 (SEVERE)
    """

    THRESHOLDS = {
        "normal": 0.15,
        "mild": 0.35,
        "moderate": 0.60,
        "severe": float("inf"),
    }

    def __init__(self, alert_callback: Optional[Callable] = None):
        self._alert_cb = alert_callback
        self._history: List[WaveDiffResult] = []
        self._anomaly_count = 0
        self._total_count = 0

    def analyze(self, preset: CognitiveWaveState,
                 actual: CognitiveWaveState) -> WaveDiffResult:
        self._total_count += 1

        pv = preset.to_vector()
        av = actual.to_vector()

        euclidean = float(np.linalg.norm(av - pv))
        cosine = float(np.dot(pv, av) / (
            np.linalg.norm(pv) * np.linalg.norm(av) + 1e-8))

        energy_drift = actual.energy - preset.energy
        entropy_drift = actual.entropy - preset.entropy
        attention_drift = actual.attention - preset.attention

        freq_shift = float(np.sqrt(
            (actual.dominant_freq_x - preset.dominant_freq_x)**2 +
            (actual.dominant_freq_y - preset.dominant_freq_y)**2))
        amp_drift = actual.fluctuation_amplitude - preset.fluctuation_amplitude

        overall = (
            euclidean / 3.0 * 0.25 +
            (1 - max(cosine, 0)) * 0.25 +
            abs(energy_drift) * 0.15 +
            abs(entropy_drift) * 0.10 +
            abs(attention_drift) * 0.10 +
            freq_shift / 2.0 * 0.10 +
            abs(amp_drift) * 0.05
        )
        overall = min(1.0, max(0.0, overall))

        status = self._classify(overall)
        anomaly_flags = self._check_anomalies(
            energy_drift, entropy_drift, attention_drift, freq_shift, overall)

        if anomaly_flags:
            self._anomaly_count += 1

        if status in ("moderate", "severe") and self._alert_cb:
            try:
                self._alert_cb(anomaly_flags, overall, preset.object_label)
            except Exception as e:
                logger.warning("analyze 执行失败: %s", e)

        result = WaveDiffResult(
            preset=preset, actual=actual,
            euclidean_distance=euclidean, cosine_similarity=cosine,
            energy_drift=energy_drift, entropy_drift=entropy_drift,
            attention_drift=attention_drift, frequency_shift=freq_shift,
            amplitude_drift=amp_drift, overall_deviation=overall,
            status=status, anomaly_flags=anomaly_flags)

        result.diagnose()
        self._history.append(result)
        if len(self._history) > 500:
            self._history = self._history[-200:]

        return result

    def _classify(self, deviation: float) -> str:
        for status, threshold in self.THRESHOLDS.items():
            if deviation < threshold:
                return status
        return "severe"

    def _check_anomalies(self, e: float, en: float, a: float,
                          fs: float, overall: float) -> List[str]:
        flags = []
        if abs(e) > 0.4: flags.append(f"能量漂移过大({e:+.2f})")
        if abs(en) > 0.4: flags.append(f"熵漂移过大({en:+.2f})")
        if a < -0.3: flags.append(f"注意力崩塌({a:+.2f})")
        if fs > 0.5: flags.append(f"频率异常偏移({fs:.3f})")
        if overall > 0.5: flags.append(f"综合偏离度超标({overall:.3f})")
        return flags

    def get_stats(self) -> Dict[str, Any]:
        if not self._history:
            return {"total": 0, "anomalies": 0, "anomaly_rate": 0.0}
        total = self._total_count
        anomalies = self._anomaly_count
        recent = self._history[-20:]
        return {
            "total_comparisons": total,
            "anomalies_detected": anomalies,
            "anomaly_rate": round(anomalies / max(total, 1), 3),
            "avg_deviation": round(np.mean(
                [r.overall_deviation for r in recent]), 4),
            "avg_cosine_sim": round(np.mean(
                [r.cosine_similarity for r in recent]), 4),
            "status_distribution": {
                s: sum(1 for r in recent if r.status == s)
                for s in ["normal", "mild", "moderate", "severe"]},
            "top_causes": self._top_causes(10),
        }

    def _top_causes(self, n: int) -> List[Tuple[str, int]]:
        from collections import Counter
        causes = Counter(r.diagnosed_cause for r in self._history[-50:])
        return causes.most_common(n)


class CognitiveWaveMonitor(BaseModule):
    """
    波值监控集成器 — 统一差异分析+可视化+告警。

    用法:
      monitor = CognitiveWaveMonitor()
      monitor.set_preset("apple", CognitiveWaveState.preset_for_object("apple"))
      # 每帧调用:
      diff = monitor.step(CognitiveWaveState.from_cognitive_output(cog_state, label="apple"))
      # 定期导出:
      monitor.export_report("apple")
    """

    def __init__(self, chart_dir: str = None,
                  alert_cb: Optional[Callable] = None):
        self._analyzer = CognitiveWaveDiffAnalyzer(alert_callback=alert_cb)
        self._visualizer = None
        self._chart_dir = chart_dir or str(DATA_ROOT / "charts")
        self._active_preset: Optional[CognitiveWaveState] = None
        self._active_label = ""
        self._step_count = 0

    @property
    def _viz(self):
        if self._visualizer is None:
            self._visualizer = WaveDiffVisualizer()
        return self._visualizer

    def set_preset(self, label: str, preset: CognitiveWaveState) -> None:
        self._active_preset = preset
        self._active_label = label
        self._viz.set_preset(label, preset)

    def step(self, actual: CognitiveWaveState) -> WaveDiffResult:
        self._step_count += 1

        if self._active_preset is None:
            self._active_preset = CognitiveWaveState.preset_for_object(
                actual.object_label or "unknown")
            self._active_label = actual.object_label or "unknown"
            self._viz.set_preset(self._active_label, self._active_preset)

        diff = self._analyzer.analyze(self._active_preset, actual)
        self._viz.record(actual)

        if diff.status in ("moderate", "severe"):
            logger.warning(
                "wave_diff: %s deviation=%.3f cause=%s flags=%s",
                self._active_label, diff.overall_deviation,
                diff.diagnosed_cause, diff.anomaly_flags)

        return diff

    def export_report(self) -> Dict[str, Any]:
        viz = self._viz
        if self._active_preset is None or not viz._history:
            return {"status": "no_data"}

        preset = self._active_preset
        actual = viz._history[-1]
        diff = self._analyzer._history[-1] if self._analyzer._history else None

        report = {
            "label": self._active_label,
            "step": self._step_count,
            "stats": self._analyzer.get_stats(),
        }

        if diff:
            report["diff"] = diff.to_dict()

            html_path = os.path.join(self._chart_dir, "wave_diff_report.html")
            viz.render_diff_report_html(
                preset, actual, diff, save_path=html_path)
            report["report_html"] = html_path

            dashboard_paths = viz.render_dashboard(
                preset, actual, diff, output_dir=self._chart_dir,
                prefix=f"wave_{self._active_label}_{self._step_count}")
            report["charts"] = {
                k: os.path.basename(v) for k, v in dashboard_paths.items() if v}

        return report


__all__ = [
    "CognitiveWaveDiffAnalyzer",
    "CognitiveWaveMonitor",
]

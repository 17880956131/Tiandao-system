"""
预设波值 vs 实际波值: 差异分析与可视化模块 - 类型定义

预设波值 = 系统"期望"的理想认知状态 (来自知识图谱/经验模板/遗传算法)
实际波值 = 系统当前真实产生的认知状态 (由感知输入+内部动力学演化)
差异 = actual - preset

差异根源诊断:
  1. 感知输入偏离 — 看到青苹果不是红苹果 (knowledge mismatch)
  2. 内部状态异常 — 疲劳导致反应迟钝 (energy anomaly)
  3. 知识图谱缺失 — 从未见过该物体 (concept gap)
  4. 进化未收敛   — 遗传算法还在探索 (optimization noise)
"""
from __future__ import annotations
import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class CognitiveWaveState:
    """认知波值状态快照 — 多维度描述系统当前/预设的认知状态"""

    energy: float = 0.5
    entropy: float = 0.3
    attention: float = 0.5
    dominant_freq_x: float = 0.5
    dominant_freq_y: float = 0.5
    fluctuation_amplitude: float = 0.5
    fluctuation_frequency: float = 0.5
    phase_shift: float = 0.0
    coherence: float = 0.5
    frequency_spectrum: Optional[np.ndarray] = None

    timestamp: float = field(default_factory=time.time)
    source: str = "actual"
    object_label: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_vector(self) -> np.ndarray:
        spectrum = self.frequency_spectrum
        if spectrum is None:
            spectrum = np.zeros(8, dtype=np.float32)
        elif hasattr(spectrum, 'flatten'):
            spectrum = np.asarray(spectrum, dtype=np.float32).flatten()[:8]
        else:
            spectrum = np.array(list(spectrum)[:8], dtype=np.float32)

        return np.array([
            self.energy, self.entropy, self.attention,
            self.dominant_freq_x, self.dominant_freq_y,
            self.fluctuation_amplitude, self.fluctuation_frequency,
            self.phase_shift, self.coherence,
            *spectrum,
        ], dtype=np.float32)

    def to_radar_vector(self) -> np.ndarray:
        return np.array([
            self.energy,
            self.entropy,
            self.attention,
            self.dominant_freq_x,
            self.dominant_freq_y,
            self.fluctuation_amplitude * self.coherence,
        ], dtype=np.float32)

    @classmethod
    def from_cognitive_output(cls, state: Dict[str, Any],
                                source: str = "actual",
                                label: str = "") -> "CognitiveWaveState":
        energy = float(state.get("energy", 0.5))
        entropy = float(state.get("entropy", 0.3))
        attention = float(state.get("attention", 0.5))

        dom_freq = state.get("dominant_frequency", (0.5, 0.5))
        if isinstance(dom_freq, (list, tuple)):
            dfx, dfy = float(dom_freq[0]), float(dom_freq[1])
        else:
            dfx, dfy = float(dom_freq), 0.5

        amp = float(state.get("fluctuation_amplitude", 0.5))
        freq = float(state.get("fluctuation_frequency", 0.5))
        phase = float(state.get("phase_shift", 0.0))
        coherence = float(state.get("coherence", 0.5))

        spectrum = state.get("frequency_spectrum", None)

        return cls(
            energy=energy, entropy=entropy, attention=attention,
            dominant_freq_x=dfx, dominant_freq_y=dfy,
            fluctuation_amplitude=amp, fluctuation_frequency=freq,
            phase_shift=phase, coherence=coherence,
            frequency_spectrum=(
                np.asarray(spectrum, dtype=np.float32).flatten()
                if spectrum is not None else None),
            source=source, object_label=label,
            metadata={"original_source": source},
        )

    @classmethod
    def preset_for_object(cls, object_name: str) -> "CognitiveWaveState":
        h = int(hashlib.md5(object_name.encode()).hexdigest(), 16)
        rng = np.random.RandomState(h % (2**31))

        return cls(
            energy=0.65 + rng.random() * 0.15,
            entropy=0.15 + rng.random() * 0.15,
            attention=0.75 + rng.random() * 0.15,
            dominant_freq_x=0.5 + rng.random() * 0.3,
            dominant_freq_y=0.4 + rng.random() * 0.2,
            fluctuation_amplitude=0.35 + rng.random() * 0.2,
            fluctuation_frequency=0.3 + rng.random() * 0.3,
            source="preset", object_label=object_name,
        )


@dataclass
class WaveDiffResult:
    preset: CognitiveWaveState
    actual: CognitiveWaveState
    euclidean_distance: float
    cosine_similarity: float
    energy_drift: float
    entropy_drift: float
    attention_drift: float
    frequency_shift: float
    amplitude_drift: float
    overall_deviation: float
    status: str
    anomaly_flags: List[str] = field(default_factory=list)
    diagnosed_cause: str = ""
    suggestion: str = ""
    timestamp: float = field(default_factory=time.time)

    CAUSE_WEIGHTS = {
        "perception_mismatch":    {"energy_drift": 0.1, "frequency_shift": 0.6, "amplitude_drift": 0.3},
        "internal_anomaly":       {"energy_drift": 0.5, "entropy_drift": 0.3, "attention_drift": 0.2},
        "knowledge_gap":          {"frequency_shift": 0.5, "entropy_drift": 0.3, "amplitude_drift": 0.2},
        "evolution_noise":        {"energy_drift": 0.3, "frequency_shift": 0.3, "amplitude_drift": 0.4},
    }

    def diagnose(self) -> None:
        scores = {}
        for cause, weights in self.CAUSE_WEIGHTS.items():
            score = (
                weights.get("energy_drift", 0) * abs(self.energy_drift) +
                weights.get("entropy_drift", 0) * abs(self.entropy_drift) +
                weights.get("attention_drift", 0) * abs(self.attention_drift) +
                weights.get("frequency_shift", 0) * abs(self.frequency_shift) +
                weights.get("amplitude_drift", 0) * abs(self.amplitude_drift)
            )
            scores[cause] = score

        best = max(scores, key=scores.get)
        self.diagnosed_cause = best

        suggestions = {
            "perception_mismatch": "实际感知与知识图谱预期不一致, 检查传感器输入或更新知识库",
            "internal_anomaly": "系统内部状态异常(能量/注意力偏离), 建议检查认知矩阵健康度",
            "knowledge_gap": "知识图谱缺少该物体的完整描述, 建议补充概念属性",
            "evolution_noise": "遗传算法尚未收敛到稳定模式, 继续观察或增加训练代数",
        }
        self.suggestion = suggestions.get(best, "")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "diff_euclidean": round(self.euclidean_distance, 4),
            "diff_cosine": round(self.cosine_similarity, 4),
            "energy_drift": round(self.energy_drift, 4),
            "entropy_drift": round(self.entropy_drift, 4),
            "frequency_shift": round(self.frequency_shift, 4),
            "overall_deviation": round(self.overall_deviation, 4),
            "status": self.status,
            "cause": self.diagnosed_cause,
            "suggestion": self.suggestion,
            "anomaly_flags": self.anomaly_flags,
        }


__all__ = [
    "CognitiveWaveState",
    "WaveDiffResult",
]

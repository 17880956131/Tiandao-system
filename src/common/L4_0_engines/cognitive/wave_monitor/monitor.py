"""
预设波值 vs 实际波值: 差异分析与可视化模块

此文件为 re-export 壳，真实实现在子模块：
- types/ → definitions/types/wave_monitor.py — 类型定义
- core.py — 核心监控逻辑 (CognitiveWaveDiffAnalyzer, CognitiveWaveMonitor)
- analyzer.py — 安全接线与工厂 (wire_wave_monitor_to_safety, create_wired_monitor)
- visualizer.py — 可视化 (WaveDiffVisualizer)
"""
from common.L1_0_definitions.types.wave_monitor import (
    CognitiveWaveState,
    WaveDiffResult,
)
from common.L4_0_engines.cognitive.wave_monitor.core import (
    CognitiveWaveDiffAnalyzer,
    CognitiveWaveMonitor,
)
from common.L4_0_engines.cognitive.wave_monitor.analyzer import (
    WaveDiffVisualizer,
    wire_wave_monitor_to_safety,
    create_wired_monitor,
)

__all__ = [
    "CognitiveWaveState",
    "WaveDiffResult",
    "CognitiveWaveDiffAnalyzer",
    "CognitiveWaveMonitor",
    "WaveDiffVisualizer",
    "wire_wave_monitor_to_safety",
    "create_wired_monitor",
]

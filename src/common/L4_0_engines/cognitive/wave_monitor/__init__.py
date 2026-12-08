"""认知波值监控模块

预设波值 vs 实际波值的差异分析与可视化。

公开符号通过 __getattr__ 懒加载，按需导入，减少启动时间。
"""
from common.L4_0_engines.cognitive.wave_monitor.monitor import (
    CognitiveWaveState,
    WaveDiffResult,
    CognitiveWaveDiffAnalyzer,
    CognitiveWaveMonitor,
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

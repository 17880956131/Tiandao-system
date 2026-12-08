"""管道引擎模块

将扁平的 29 个 .py 文件按功能沉积为子目录结构：
- neuroflow/    NeuroFlow 神经视觉子系统
- spatial/      空间认知地图子系统
- perception/   实时物理环境感知
- infra/        通用管道执行基础设施
- meta/         元系统 / 自进化 / 自省
- execution/    执行器
- tasks/        任务引擎
- streaming/    流处理
- _common/      包内共享工具

公开符号通过 __getattr__ 懒加载。
"""

from . import *

# 子包注册表 — 声明哪些子包提供哪些符号（懒加载）
_SUBMODULES = {
    "neuroflow": [
        "NeuroTianwang", "NeuroVisualState",
        "NeuroAlign", "NeuroVisualAlignment",
        "NeuroVerify", "NeuroVerificationReport",
        "NeuroGuard", "FlowTrajectoryPoint", "GuardResult",
        "NeuroOrchestrator",
        "NeuroVisualPipeline",
        "UnifiedPerceptionLoopEngineMixin",
    ],
    "spatial": [
        "SpatialCognitiveMap", "SpatialMapState",
        "SpatialPerceptionBridge", "PerceptionResult",
        "SpatialReasoningBridge", "ReasoningResult",
        "SpatialGenerationBridge", "GenerationResult",
        "SpatialOrchestrator",
    ],
    "perception": [
        "RealtimePerceptionPipeline", "PerceptionMode", "PerceptionStats",
    ],
    "infra": [
        "PipelinePreprocessor", "GPUInferenceEngine", "SemanticVerifier",
        "PipelineScheduler", "PipelineValidator", "PipelineStepResult",
        "PipelineAdapters", "ScreenCaptureAdapter",
        "PipelineVersion", "GlobalManifest", "WeightManifest",
        "PreprocVocabCoordinator",
    ],
    "meta": [
        "AutoEvolutionPipeline", "TiandaoSelfIndexer",
    ],
    "execution": [
        "ManusTiangongExecutor", "TaskPlan", "ExecutionTrace",
    ],
    "infra": [
        "PipelineAdapter",
    ],
}

def __getattr__(name):
    """顶层没找到 → 自动去子包里找 → 找到就缓存"""
    import importlib
    for submod, exports in _SUBMODULES.items():
        if name in exports:
            mod = importlib.import_module(f"common.L4_0_engines.pipelines.{submod}")
            obj = getattr(mod, name)
            globals()[name] = obj
            return obj
    raise AttributeError(f"pipelines has no attribute '{name}'")

__all__ = [
    name for names in _SUBMODULES.values() for name in names
]

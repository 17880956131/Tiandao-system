# -*- coding: utf-8 -*-
"""天道系统 L1 定义层 — 纯数据类型、常量、枚举、配置加载器

所有模块从这里 import 类型定义，而不是在各自的模块中重复定义。

用法:
    from common.L1_0_definitions import EvolutionGene, PhysicalKey, ThreatLevel
    from common.L5_2_services.unified.backup.orchestrator.types import EvolutionGene
    from systems.tianshu.config import ConfigManager
"""

from common.L1_0_definitions.version import VERSION, get_version_info

from common.L1_0_definitions.config.tianshu_stubs import (
    ConfigManager,
    ForgettingConfig,
    get_forgetting_config,
    GPTConfig,
    TianshuConfig,
)

from common.L1_0_definitions.types import (
    EvolutionGene,
    EvolutionCapsule,
    EvolutionEvent,
    MutationCategory,
    StrategyMode,
    EvolutionPhase,
    ExecutionResult,
    CodeTask,
    StoredSolution,
    LearningEpisode,
    PhysicalKey,
    ThreatLevel,
    AttackType,
    ThreatInfo,
    NeuralTypes,
    TrainingTypes,
    # B 轨新增（2026-07-06）
    ProcessingMode, CognitiveModelState, WavePattern, SpatioTemporalState,
    IntegrationPhase, ModelType, IntegrationTask, IntegrationResult, ExecutionOutcome,
    PerformanceMetrics, OptimizationResult, OptimizationConfig, BottleneckReport,
    VerificationLineType, VerificationScenario, VerificationResult, ConsistencyCheck,
    ThreatSeverity, Offender,
    SensorFrame,
    ModalityType, MultimodalConceptNode,
    # B 轨 第二批（2026-07-06 续）
    CognitiveProcessingPhase, ProcessingResult,
    ColorSpace, CornerColorBlock,
    AdaptationStrategy, AdaptationMechanism,
    DecisionResult,
    StateSignature,
    MemeScope, Meme,
    PlannerMode, TimePoint, TimeInterval, PlannedTask, PlanningResult,
    StcTaskType,
    BranchRole, BranchModule, TrunkStepResult, TrunkEpochResult,
    CognitiveWaveState,
    # B 轨 第三批（修复版本 2026-07-06）
    STCComponent,
    ModelFramework, ModelIdentity, ExtractResult,
    ScreenPixel, DrawCommand,
)

from common.L1_0_definitions.constants.path_constants import (
    PROJECT_ROOT,
    CONFIG_DIR,
    DATA_DIR,
    LOGS_DIR,
    resolve,
)

__all__ = [
    "VERSION",
    "get_version_info",
    "ConfigManager",
    "ForgettingConfig",
    "get_forgetting_config",
    "GPTConfig",
    "EvolutionGene",
    "EvolutionCapsule",
    "EvolutionEvent",
    "MutationCategory",
    "StrategyMode",
    "EvolutionPhase",
    "ExecutionResult",
    "CodeTask",
    "StoredSolution",
    "LearningEpisode",
    "PhysicalKey",
    "ThreatLevel",
    "AttackType",
    "ThreatInfo",
    "NeuralTypes",
    "TrainingTypes",
    "PROJECT_ROOT",
    "CONFIG_DIR",
    "DATA_DIR",
    "LOGS_DIR",
    "resolve",
    # B 轨新增（2026-07-06）
    "ProcessingMode", "CognitiveModelState", "WavePattern", "SpatioTemporalState",
    "IntegrationPhase", "ModelType", "IntegrationTask", "IntegrationResult", "ExecutionOutcome",
    "PerformanceMetrics", "OptimizationResult", "OptimizationConfig", "BottleneckReport",
    "VerificationLineType", "VerificationScenario", "VerificationResult", "ConsistencyCheck",
    "ThreatSeverity", "Offender",
    "SensorFrame",
    "ModalityType", "MultimodalConceptNode",
    # B 轨 第二批（2026-07-06 续）
    "CognitiveProcessingPhase", "ProcessingResult",
    "ColorSpace", "CornerColorBlock",
    "AdaptationStrategy", "AdaptationMechanism",
    "DecisionResult",
    "StateSignature",
    "MemeScope", "Meme",
    "PlannerMode", "TimePoint", "TimeInterval", "PlannedTask", "PlanningResult",
    "StcTaskType",
    "BranchRole", "BranchModule", "TrunkStepResult", "TrunkEpochResult",
    "CognitiveWaveState",
    # B 轨 第三批（修复版本 2026-07-06）
    "STCComponent",
    "ModelFramework", "ModelIdentity", "ExtractResult", "IntegrationResult",
    "ScreenPixel", "DrawCommand",
]
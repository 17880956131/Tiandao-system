# -*- coding: utf-8 -*-
"""L1 定义层 — 类型定义（纯数据：枚举、dataclass、常量）

所有类型定义集中管理，避免重复定义。
本文件是类型统一入口桥接层，聚合各模块类型导出。
"""

from common.L1_0_definitions.types.evolution_types import (
    EvolutionGene,
    EvolutionCapsule,
    EvolutionEvent,
    MutationCategory,
    StrategyMode,
    EvolutionPhase,
)

from common.L1_0_definitions.types.programming_types import (
    ExecutionResult,
    CodeTask,
    StoredSolution,
    LearningEpisode,
)

from common.L1_0_definitions.types.security_types import PhysicalKey, ThreatSeverity, Offender

from common.L1_0_definitions.types.threat_types import (
    ThreatLevel,
    AttackType,
    ThreatInfo,
)

from common.L1_0_definitions.types.neural_types import (
    FreshnessCategory,
    ProtectionLevel,
    GrowingNeuron,
    NetworkState,
)

from common.L1_0_definitions.types.training_types import (
    DifficultyLevel,
    DistilledSkill,
    CurriculumEntry,
)

# === B 轨：未导出类型纳入共享枢纽（2026-07-06）===

from common.L1_0_definitions.types.cognitive_types import (
    ProcessingMode,
    CognitiveModelState,
    WavePattern,
    SpatioTemporalState,
)

from common.L1_0_definitions.types.integration_types import (
    IntegrationPhase,
    ModelType,
    IntegrationTask,
    IntegrationResult,
    ExecutionOutcome,
)

from common.L1_0_definitions.types.event_types import (
    PerformanceMetrics,
    OptimizationResult,
    OptimizationConfig,
    BottleneckReport,
)

from common.L1_0_definitions.types.verification_types import (
    VerificationLineType,
    VerificationScenario,
    VerificationResult,
    ConsistencyCheck,
)

from common.L1_0_definitions.types.multimodal_types import (
    ModalityType,
    MultimodalConceptNode,
)

# === B 轨 第二批：剩余纯类型纳入共享枢纽（2026-07-06 续）===

from common.L1_0_definitions.types.cognitive.arch.types import (
    CognitiveProcessingPhase,
    ProcessingResult,
)

from common.L1_0_definitions.types.block_types import (
    ColorSpace,
    CornerColorBlock,
)

from common.L1_0_definitions.types.cognitive.adaptation.types import (
    AdaptationStrategy,
    AdaptationMechanism,
)

from common.L1_0_definitions.types.decision_types import DecisionResult

from common.L1_0_definitions.types.markov_types import StateSignature

from common.L1_0_definitions.types.meme_types import (
    MemeScope,
    Meme,
)

from common.L1_0_definitions.types.planner_types import (
    PlannerMode,
    TimePoint,
    TimeInterval,
    PlannedTask,
    PlanningResult,
)

from common.L1_0_definitions.types.task_types import StcTaskType

from common.L1_0_definitions.types.trunk_types import (
    BranchRole,
    BranchModule,
    TrunkStepResult,
    TrunkEpochResult,
)

from common.L1_0_definitions.types.wave_monitor import CognitiveWaveState

from common.L1_0_definitions.types.sensor_types import SensorFrame

# === B 轨 第三批：修复跨界依赖后纳入（2026-07-06）===

from common.L1_0_definitions.types.stc_component import STCComponent

from common.L1_0_definitions.types.extraction_types import (
    ModelFramework,
    ModelIdentity,
    ExtractResult,
    IntegrationResult,
)

from common.L1_0_definitions.types.virtual_screen import (
    ScreenPixel,
    DrawCommand,
)

class NeuralTypes:
    """神经类型容器 — 提供统一访问入口"""
    FreshnessCategory = FreshnessCategory
    ProtectionLevel = ProtectionLevel
    GrowingNeuron = GrowingNeuron
    NetworkState = NetworkState

class TrainingTypes:
    """训练类型容器 — 提供统一访问入口"""
    DifficultyLevel = DifficultyLevel
    DistilledSkill = DistilledSkill
    CurriculumEntry = CurriculumEntry

__all__ = [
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
    "FreshnessCategory",
    "ProtectionLevel",
    "GrowingNeuron",
    "NetworkState",
    "DifficultyLevel",
    "DistilledSkill",
    "CurriculumEntry",
    "NeuralTypes",
    "TrainingTypes",
    # B 轨新增（2026-07-06）
    "ProcessingMode", "CognitiveModelState", "WavePattern", "SpatioTemporalState",
    "IntegrationPhase", "ModelType", "IntegrationTask", "IntegrationResult", "ExecutionOutcome",
    "PerformanceMetrics", "OptimizationResult", "OptimizationConfig", "BottleneckReport",
    "VerificationLineType", "VerificationScenario", "VerificationResult", "ConsistencyCheck",
    "ThreatSeverity", "Offender",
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
    "SensorFrame",
    # B 轨 第三批（修复版本 2026-07-06）
    "STCComponent",
    "ModelFramework", "ModelIdentity", "ExtractResult", "IntegrationResult",
    "ScreenPixel", "DrawCommand",
]
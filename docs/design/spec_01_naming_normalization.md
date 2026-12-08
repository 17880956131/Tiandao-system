# 专项一：L1 层命名规范化方案

> **创建日期**: 2026-07-12
> **范围**: L1_0_definitions 层 44 个内部重复类
> **目标**: 为重名但不同义的类型添加域前缀，消除命名歧义
> **风险等级**: 中（影响导入路径，需同步修改引用方）

---

## 一、现状分析

### 1.1 总体统计

| 指标 | 数值 |
|------|------|
| L1 层内部重复类 | 44 个 |
| 结构相同/相近（可能冗余） | 18 个（41%） |
| 结构不同（不同域概念） | 26 个（59%） |

### 1.2 重复分类

#### A 类：结构完全相同，疑似冗余（18 个）

同一类名、同结构（字段/方法一致），出现在不同文件中。可能是真正的重复定义，可考虑合并。

| 类名 | 定义数 | 类型 | 涉及域 | 建议 |
|------|--------|------|--------|------|
| ChunkAttempt | 2 | dataclass | adaptive/data + adaptive/loader | 合并到 adaptive 通用类型 |
| ProcessingResult | 2 | dataclass | cognitive/arch_types + cognitive/arch/types | 同目录不同文件，合并到一处 |
| CognitiveProcessingPhase | 2 | Enum | cognitive/arch_types + cognitive/arch/types | 同上 |
| ModalityVector | 2 | dataclass | language/aligner + language/chinese/aligner | 合并 |
| ModuleDef | 2 | dataclass | opencli/adapter + opencli/runtime | 同目录，合并 |
| TopologyStats | 2 | dataclass | liquid/topology + liquid/_topology | 同目录，合并 |
| ModalityType | 3 | Enum | multimodal_types + cross_modal + fusion_types | 统一到 multimodal 根目录 |
| ProcessingMode | 3 | Enum | cognitive + cognitive/arch + vision/video | 保留各域独立命名 |
| DiffSeverity | 3 | Enum/类 | validator/runtime + self_validation + validator/types | 统一到 validator 根目录 |
| ResourceScore | 2 | dataclass | adaptive/data + adaptive/loader | 同目录，合并 |

#### B 类：结构不同，不同域同名概念（26 个）

同一类名，但字段/方法/基类不同，代表不同域的不同概念。需要添加域前缀消除歧义。

| 类名 | 定义数 | 涉及域 | 语义差异 | 建议新命名 |
|------|--------|--------|---------|-----------|
| LoopPhase | 2 | 感知认知循环 vs 统一感知循环 | 阶段数量和名称不同 | `PerceptionCognitionLoopPhase` / `UnifiedPerceptionLoopPhase` |
| PerceptionData | 2 | 统一感知循环 vs 决策循环 | 字段完全不同（多模态详细 vs 通用模态） | `UnifiedPerceptionData` / `DecisionPerceptionData` |
| VerificationReport | 2 | 通用验证 vs 统一感知循环 | 字段结构完全不同 | `GenericVerificationReport` / `PerceptionVerificationReport` |
| ValidationResult | 2 | Shannon验证器 vs 自验证器 | 字段不同（valid/reason vs passed/diffs） | `ShannonValidationResult` / `SelfValidationResult` |
| FusionResult | 2 | 认知模型融合 vs 多模态融合 | 融合对象不同 | `ModelFusionResult` / `MultimodalFusionResult` |
| FusionStrategy | 2 | 认知模型融合 vs 多模态融合 | 策略枚举不同 | `ModelFusionStrategy` / `MultimodalFusionStrategy` |
| ExecutionResult | 2 | 编程执行 vs 决策循环 | 字段完全不同 | `ProgramExecutionResult` / `DecisionExecutionResult` |
| LearningEpisode | 2 | 编程学习 vs 概念标签 | 字段完全不同 | `ProgramLearningEpisode` / `ConceptLabelEpisode` |
| WorldModelState | 3 | world/types(Enum) + closed_loop(dataclass) + lecun(dataclass) | Enum vs 两种不同 dataclass | `WorldStateType`(Enum) / `ClosedLoopWorldState` / `LecunWorldState` |
| LoopState | 2 | 循环组件 vs 决策循环 | 枚举值不同 | `CognitiveLoopState` / `DecisionLoopState` |
| MultimodalInput | 2 | 循环组件 vs multimodal/transformer | 字段完全不同 | `LoopMultimodalInput` / `TransformerMultimodalInput` |
| MultimodalOutput | 2 | 循环组件 vs multimodal/transformer | 字段完全不同 | `LoopMultimodalOutput` / `TransformerMultimodalOutput` |
| HardwareProfile | 2 | 维度建模 vs 自演化 | 详细程度不同 | `DimensionHardwareProfile` / `EvolvingHardwareProfile` |
| EpochResult | 2 | config/trainer vs training/core_types | 字段结构不同（直接loss vs metrics对象） | `TrainerEpochResult` / `TrainingEpochResult` |
| EvolutionPhase | 2 | evolution通用 vs recursive_governor | 枚举值不同 | `EvolutionPhase`(保留主) / `GovernorEvolutionPhase` |
| IntegrationResult | 2 | extraction vs integration | 字段完全不同 | `ExtractionIntegrationResult` / `ModelIntegrationResult` |
| ModelType | 2 | integration vs world_model/ensemble | 枚举值不同 | `IntegrationModelType` / `EnsembleModelType` |
| PhysicalKey | 2 | security/security_types vs safety/physical_key | 字段不同 | `SecurityPhysicalKey` / `SafetyPhysicalKey` |
| ComponentHealth | 2 | infra/monitoring vs safety/health_recovery | 字段不同（含恢复尝试次数） | `InfraComponentHealth` / `SafetyComponentHealth` |
| RefineConfig | 2 | infra/refine_pipeline vs training/refinery | 字段不同 | `InfraRefineConfig` / `TrainingRefineConfig` |
| PrecisionLevel | 2 | computing/precision vs kg/executor | 可能同义或不同义 | 待确认 |
| ReasoningResult | 2 | cognitive/vla vs pipelines/spatial_reasoning | 字段完全不同 | `VlaReasoningResult` / `SpatialReasoningResult` |
| AdaptationStrategy | 2 | cognitive/adaptation vs meta/cognition | 可能同义 | 待确认 |
| MessageType | 2 | system/communication vs world_model/closed_loop | 可能不同义 | `SystemMessageType` / `ClosedLoopMessageType` |
| RelationType | 2 | kg/self/builder(Enum) vs simulation/engine(dataclass) | 类型完全不同 | `KgRelationType`(Enum) / `SimulationRelationType`(dataclass) |
| EntityType | 2 | safety/security_entity(Enum) vs simulation/engine(dataclass) | 类型完全不同 | `SecurityEntityType`(Enum) / `SimulationEntityType`(dataclass) |
| ColorSpace | 2 | vision/color(类) vs world/model/color(Enum) | 类型不同 | `VisionColorSpace` / `WorldColorSpace` |
| ColorBlockMotion | 2 | vision/color vs world/model/color | 字段不同（视觉检测 vs 世界模型追踪） | `VisionColorBlockMotion` / `WorldColorBlockMotion` |
| CornerColorBlock | 2 | vision/color vs world/model/color | 字段不同 | `VisionCornerColorBlock` / `WorldCornerColorBlock` |
| DiffReport | 2 | validator/runtime vs validator/types | 字段不同 | `RuntimeDiffReport` / `ValidatorDiffReport` |
| ModuleTrack | 2 | validator/runtime vs validator/types | 字段不同 | `RuntimeModuleTrack` / `ValidatorModuleTrack` |
| WorldModelConfig | 2 | closed_loop vs lecun | 字段不同 | `ClosedLoopWorldModelConfig` / `LecunWorldModelConfig` |
| WorldModelPrediction | 2 | closed_loop vs lecun | 字段不同（next_state vs predicted_state） | `ClosedLoopWorldPrediction` / `LecunWorldPrediction` |
| ParamType | 2 | physics/inference vs self_optimizing/hal_core | 可能不同义 | `PhysicsParamType` / `HalParamType` |

---

## 二、命名规范化方案

### 2.1 命名原则

1. **域前缀优先**: 类名前加所属域前缀，如 `PerceptionData` → `UnifiedPerceptionData`
2. **保留常用名作别名**: 对高频使用的类型，保留原名为兼容别名
3. **渐进式迁移**: 先添加新命名 + 别名，再逐步修改引用方，最后删除旧名
4. **同域内不强制**: 同一域下的同名类（如 adaptive 目录下的两个文件）直接合并即可

### 2.2 实施优先级

#### P0（高价值、低风险）— 同目录重复，直接合并

| 类名 | 操作 | 目标文件 |
|------|------|---------|
| ProcessingResult | 合并 cognitive/arch 目录下两处 | `types/cognitive/arch/types.py` |
| CognitiveProcessingPhase | 同上 | 同上 |
| ChunkAttempt | 合并 adaptive 目录下两处 | `types/adaptive/data_types.py` |
| ResourceScore | 同上 | 同上 |
| ModalityVector | 合并 language/chinese 目录下两处 | `types/language/chinese/multimodal/aligner.py` |
| ModuleDef | 合并 opencli 目录下两处 | `types/opencli/runtime/types.py` |
| TopologyStats | 合并 liquid 目录下两处 | `types/research/liquid/topology_types.py` |

**预计工作量**: 7 组，每组约 10 分钟，总计约 70 分钟

#### P1（中价值、中风险）— 不同域同名，添加域前缀 + 别名

| 类名 | 涉及域 | 预计引用数 |
|------|--------|-----------|
| LoopPhase | 感知认知循环 + 统一感知循环 | 待统计 |
| PerceptionData | 统一感知循环 + 决策循环 | 待统计 |
| VerificationReport | 通用验证 + 感知循环 | 待统计 |
| ValidationResult | Shannon + 自验证 | 待统计 |
| FusionResult / FusionStrategy | 认知模型融合 + 多模态融合 | 待统计 |
| ExecutionResult | 编程 + 决策 | 待统计 |
| WorldModelState / Config / Prediction | closed_loop + lecun | 待统计 |

**实施步骤**:
1. 统计每个类的引用方数量
2. 在权威定义文件中添加新命名类
3. 旧类名 = 新类名（别名）
4. 逐步修改引用方使用新命名
5. 稳定后删除旧名别名

**预计工作量**: 15+ 组，需评估引用影响后分批实施

#### P2（低价值、高风险）— 跨大域的通用名

如 `ModelType`、`MessageType`、`ParamType` 等通用名称，在完全不同的域中有不同含义。这类重名虽然造成歧义，但修改成本高（涉及大量引用方），建议按需处理。

---

## 三、实施策略

### 3.1 三步走方案

```
第一步：同域合并（P0）→ 消除明显冗余
    ↓
第二步：高歧义重命名（P1）→ 解决核心语义混淆
    ↓
第三步：通用名规范化（P2）→ 按需渐进优化
```

### 3.2 兼容性保证

- **向后兼容**: 旧类名保留为别名，旧代码不受影响
- **渐进迁移**: 新代码使用新命名，旧代码逐步迁移
- **静态检查**: 通过 lint 规则标记旧名使用，引导迁移

### 3.3 风险控制

1. **每批 3-5 个类**: 不一次性改太多，便于回滚
2. **修改前统计引用**: 了解影响范围
3. **CI 验证**: 每批修改后运行完整 CI 检查
4. **保留别名过渡期**: 至少保留 2 个版本周期

---

## 四、预期收益

| 收益项 | 说明 |
|--------|------|
| 消除命名歧义 | 开发者不再困惑 "这个 LoopPhase 是哪个循环的？" |
| 减少认知负担 | 通过类名即可判断所属域 |
| 降低误用风险 | 避免因重名将 A 域的类型误用到 B 域 |
| 提升代码可读性 | 代码自文档化，类名即说明 |
| 减少重复定义 | P0 同域合并可消除 7 组冗余 |

---

## 五、后续行动项

1. ✅ **完成现状分析** — 44 个 L1 重复类分类完成
2. ⏳ **统计引用影响** — 对 P1 类统计引用方数量和位置
3. ⏳ **P0 同域合并** — 先处理同目录下的重复定义
4. ⏳ **制定 P1 命名方案** — 为高歧义类确定最终命名
5. ⏳ **分批实施** — 按优先级逐步推进

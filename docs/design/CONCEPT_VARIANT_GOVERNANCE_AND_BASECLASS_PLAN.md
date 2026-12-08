# 概念变体治理与基类提取合并方案

> **版本**: v1.0  
> **日期**: 2026-07-02  
> **状态**: 🔴 执行中  
> **关联文档**:  
> - [SYSTEM_TREE_ARCHITECTURE.md](SYSTEM_TREE_ARCHITECTURE.md) — 第五章「概念归属矩阵」、第八章「下沉清单」、第九章「架构健康指标」  
> - [MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md](MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md) — 第四部分「目标架构」、第八部分「算法优化路径」  
> - [AGENT_RULES.md](../.trae/rules/AGENT_RULES.md) — 规则 C「基类统一」、规则 F「功能查重」、规则 J「概念合并」
> - [CONFIG_LINKAGE_CLOSURE_PLAN.md](CONFIG_LINKAGE_CLOSURE_PLAN.md) — 配置联动闭环专项方案（阶段 5「变体策略化」与本方案联动）  

---

## 零、文档目的

本文档是全项目概念/功能变体扫描的**分析结果**和**基类提取合并的执行方案**。

它回答三个问题：
1. **现状如何** — 项目中有多少概念变体、功能变体、基类缺位？
2. **该怎么治** — 哪些先删、哪些先合并、哪些先提炼基类？
3. **和架构文档怎么联动** — 每一步操作如何回写到系统树和主模型文档？

> **阅读顺序**：先读本文档的「诊断」和「方案」，再查阅关联文档的对应章节确认定位。

---

## 一、扫描概况

| 指标 | 数值 | 来源 |
|------|:----:|------|
| 扫描文件总数 | 2000+ | `src/systems/tiandao/` + C4 系统目录 |
| 概念变体总数 | 200+ | 同名异实 + 异名同实合计 |
| 同名异实类 | 30+ | 多文件定义同名类 |
| 异名同实族 | 15+ | 不同名称但功能本质相同 |
| foundation 基类总数 | 39 | `src/common/L3_0_base/` |
| 零外用基类 | 13 | 基类已定义但无子类继承 |
| 基类缺位领域 | 14 | 应有基类但 foundation 中不存在 |
| 重复函数签名 | 309 | `check_duplicate_signatures.py` |
| 纯副本文件 | 30+ | core/ 与 L4_0_engines/ 之间的镜像复制 |
| 当前基类继承率 | 91% | 2316 INHERITED / 2540 总类 |
| L4 孤儿类 | 77 | `check_orphan_classes.py --layer 4` |

**扫描工具**：`check_orphan_classes.py` / `check_duplicate_signatures.py` / `check_function_mapping.py` + 全量 AST 扫描。

---

## 二、诊断：变体膨胀五大根源

### 根源1：core/ 与 L4_0_engines/ 的镜像复制

**这是最大的单一重复来源。** 历史重构过程中，`core/` 目录文件被复制到 `engines/` 和 `runtime/`，但原文件未删除。

```
src/systems/tiandao/
  ├── core/                    ← 原始位置（大量文件应迁移或删除）
  │   ├── multimodal_decoder.py
  │   ├── immutable_safety_base.py
  │   ├── memory_refinery.py
  │   ├── memory_preloader.py
  │   ├── memory_hall_layer.py
  │   ├── memory_cleaner.py
  │   ├── memory_optimizer_core.py
  │   ├── chinese_semantic_encoder.py
  │   ├── chinese_glyph_encoder.py
  │   ├── chinese_audio_encoder.py
  │   ├── adaptive_frequency_attention.py
  │   ├── stc_think_critique.py
  │   └── ... (30+ 文件)
  ├── L4_0_engines/                 ← 复制目标（部分文件是副本）
  │   ├── language/multimodal/multimodal_decoder.py  ← 100% 副本
  │   ├── cognitive/cognitive_core/base.py            ← 部分副本
  │   ├── memory/memory_refinery.py                   ← 100% 副本
  │   └── ...
  ├── L5_0_core/                  ← 二次复制
  │   ├── core_modules/stc_think_critique.py          ← 100% 副本
  │   └── ...
  └── L3_0_foundation/
      └── cognitive_memory/    ← 历史遗留副本目录（6 文件全重复）
```

### 根源2：基类已定义但子类不继承

foundation 中有 **13 个零外用基类**，子类全部直接继承 `BaseModule` 或 `nn.Module`：

| 零外用基类 | 文件 | 应继承的子类 |
|-----------|------|-------------|
| `BaseNeuralNetwork` / `BaseNeuralLayer` | `base_neural_layer.py` | 所有神经网络层 |
| `BaseNeuron` + 3衍生 | `base_neuron.py` | LIF/Liquid/Quantum 神经元 |
| `BaseSpikingNeuralNetwork` | `base_snn.py` | SNN 模型（仅提供 lif_step 工具，非骨架） |
| `BaseTrainer` | `base_trainer.py` | 训练器（全用 UnifiedTrainingLoop） |
| `BaseAgent` | `base_agent.py` | Agent 实现 |
| `BaseVisionEncoder` | `vision_encoder.py` | 视觉编码器（40+ 编码器不继承） |
| `BaseConfigLoader` | `base_config_loader.py` | 配置加载器 |
| `BaseToolIntegrator` | `base_tool_integrator.py` | 工具集成器 |
| `ModuleComposer` | `base_composer.py` | 模块组合器 |
| `ConsciousnessProver` | `base_consciousness_proof.py` | 意识证明器 |
| `BindMixin` | `base_bind.py` | 延迟绑定 |

### 根源3：应有基类但 foundation 中不存在

14 个领域存在概念变体膨胀但**完全没有对应基类**：

| 领域 | 变体数 | 期望基类 | 严重度 | 关联文档 |
|------|:------:|---------|:------:|---------|
| 编码器 | 40+ | `BaseEncoder` | 🔴 | SYSTEM_TREE §5.1 概念归属矩阵 |
| 注意力 | 30+ | `BaseAttention` | 🔴 | SYSTEM_TREE §5.1 |
| 认知模块 | 60+ | `BaseCognitiveModule` | 🔴 | MAIN_MODEL §4 主模型架构 |
| 优化器 | 10+ | `BaseOptimizer` | 🔴 | MAIN_MODEL §8 算法优化 |
| 调度器 | 10+ | `BaseScheduler` | 🔴 | SYSTEM_TREE §6 配置树 |
| 解码器 | 10+ | `BaseDecoder` | 🟡 | MAIN_MODEL §4 |
| 执行器 | 5+ | `BaseExecutor` | 🟡 | SYSTEM_TREE §2 系统树 |
| 监控器 | 6+ | `BaseMonitor` | 🟡 | SYSTEM_TREE §9 健康指标 |
| 知识图谱 | 7+ | `BaseKnowledgeGraph` | 🟡 | SYSTEM_TREE §5.1 |
| 脉冲神经元 | 7+ | `BaseSpikingNeuron` | 🟡 | MAIN_MODEL §8.1 SNN |
| 突触可塑性 | 5+ | `BasePlasticityRule` | 🟡 | MAIN_MODEL §8.1 SNN |
| 脉冲网络模型 | 5+ | `BaseSpikingModel` | 🟡 | MAIN_MODEL §8.1 SNN |
| 学习规则 | — | `BaseLearningRule` | 🟢 | MAIN_MODEL §8 算法 |
| 检索器 | — | `BaseRetriever` | 🟢 | SYSTEM_TREE §2 天书 |

### 根源4：World Model 基类双定义

`BaseWorldModel` 和 `IWorldModel` 在 foundation 和 engines 中各有一份定义，继承关系不同：

| 类名 | foundation 版本 | engines 版本 | 差异 |
|------|----------------|-------------|------|
| `BaseWorldModel` | `base_world_model.py` 继承 `nn.Module` | `world_model/core/base_model.py` 继承 `IWorldModel, ABC` | 继承链不同 |
| `IWorldModel` | `base_model_interface.py` 继承 `IModel` | `world_model/core/interface.py` 继承 `ABC, BaseModule` | 继承链不同 |
| `WorldModelConfig` | `base_world_model.py` | `world_model/core/types.py` | 字段可能不同 |
| `WorldModelPrediction` | `base_world_model.py` | `world_model/core/types.py` | 字段可能不同 |

**影响**：30+ World Model 变体不知道该继承哪个基类，部分继承 foundation 版、部分继承 engines 版，导致接口不统一。

### 根源5：函数签名不统一

309 个同名同参函数散布在多文件中，主要是命名不统一：

| 签名 | 文件数 | 问题 |
|------|:------:|------|
| `get_stats(self)` | 71 | 与 get_statistics/summary 功能相同 |
| `get_status(self)` | 63 | 合理但应统一到 BaseModule |
| `get_statistics(self)` | 61 | 与 get_stats 重复 |
| `summary(self)` | 25 | 与 get_stats 重复 |
| `reset(self)` | 117 | 合理但应在 BaseModule 统一 |
| `stop(self)` / `start(self)` | 39/33 | 应在 BaseLifecycleManager 统一 |
| `get_instance(cls)` | 21 | 单例工厂重复 |
| `save(self, path)` / `load(self, path)` | 18/26 | 应在 BaseModule 统一 |

---

## 三、同名异实：类名冲突全清单

### 3.1 高严重度（基类级冲突）

| 类名 | 冲突位置 | 继承差异 | 建议 |
|------|---------|---------|------|
| `BaseWorldModel` | `foundation/base_world_model.py` vs `engines/.../base_model.py` | nn.Module vs IModel+ABC | 保留 foundation，删除 engines |
| `IWorldModel` | `foundation/base_model_interface.py` vs `engines/.../interface.py` | IModel vs ABC+BaseModule | 保留 foundation，删除 engines |
| `WorldModelConfig` | `foundation/base_world_model.py` vs `engines/.../types.py` | — | 保留 foundation |
| `WorldModelPrediction` | 同上 | — | 保留 foundation |
| `BaseCognitiveCore` | `foundation/cognitive_core.py` vs `engines/.../base.py` | 少了 ICognitiveModel | 保留 foundation |
| `CognitiveState` / `CognitiveStateField` | 同上 | — | 保留 foundation |
| `ImmutableSafetyBase` | `foundation/immutable_safety_base.py` vs `core/immutable_safety_base.py` | — | 删除 core 版 |
| `SafetyBaseConfig` | 同上 | — | 删除 core 版 |

### 3.2 中严重度（实现类冲突）

| 类名 | 位置数 | 建议 |
|------|:------:|------|
| `KnowledgeDistiller` | 4 | 保留 toolkit，其余继承或删除 |
| `TrainingMetrics` | 4 | 保留 foundation |
| `TrainingConfig` / `TrainingState` / `TrainingResult` | 各2-3 | 保留 foundation |
| `SecuritySandbox` | 3 | 合并到 L4_0_engines/safety/ |
| `SystemManager` | 2 | 保留 runtime，core 改为重导出 |
| `ModelRegistry` | 3 | 保留 foundation，其余改为重导出 |
| `WorldModelFactory` | 2 | 保留 L4_0_engines/world，删除 L4_0_engines/modeling 副本 |
| `ComputeBackend` | 2 | Enum vs BaseModule 命名冲突，core 版改名 |
| `MemoryOptimizer` / `MemoryCleaner` | 各2 | 保留 core，删 L3_0_foundation/cognitive_memory |
| `MemoryPreloader` / `MemoryRefinery` / `MemoryHallLayer` | 各2 | 保留 core，删 L3_0_foundation/cognitive_memory |
| `YOLOVisionChain` | 2（L4 `vision/yolo/vision/chain.py` 661行 · L5 `vision/yolo/chain_pipeline.py` 274行） | ✅ 已归并至 L4：L5 chain_pipeline/chain_detector/types 三文件转 re-export 桥接壳；见 [PATH_BRIDGING_ROOT_CAUSE_AND_MIGRATION_PLAYBOOK.md §4](PATH_BRIDGING_ROOT_CAUSE_AND_MIGRATION_PLAYBOOK.md) |
| `VisualToCognitiveBridge` | 2（L4 `cognitive/integrations/variants/visual.py` 468行 · L5 `vision/cognitive/bridge_pipeline.py` 80行薄封装） | ✅ 已归并至 L4：L5 bridge_pipeline 转 re-export 桥接壳；见 PATH_BRIDGING §4 |

---

## 四、异名同实：功能重复全清单

### 4.1 编码器族（40+ 类）

> **关联**：SYSTEM_TREE §5.1 概念归属矩阵 | MAIN_MODEL §4 目标架构

| 概念方向 | 变体名 | 位置 | 当前继承 |
|---------|-------|------|---------|
| 视觉编码 | `VisionEncoder` ×3 / `VisualEncoder` / `BaseVisionEncoder` | L4_0_engines/vision, L4_0_engines/modeling, foundation | BaseModule / nn.Module / BasePerception |
| 脉冲编码 | `PulseEncoder` / `SpikeEncoder`(已合并) / `SNNEncoder` / `SNNInputEncoder` / `FrequencyToCurrentEncoder` / `VisualSpikeEncoder` ×2 | L4_1_models/snn | 各异 |
| JEPA编码 | `JEPAEncoder` / `LightweightJEPAEncoder` / `MultiModalJEPAEncoder` / `PerceptionJEPAEncoder` / `PerceptionJEPAEncoderPredictor` | L4_1_models/world_model | nn.Module |
| 中文编码 | `SemanticConceptEncoder` ×2 / `GlyphSemanticEncoder` ×2 / `AudioSemanticEncoder` ×2 | core, L4_0_engines/language | 各异 |
| 多模态编码 | `UnifiedModalEncoder` / `MultiModalEncoder` | foundation, engines | 各异 |
| 其他 | `ConceptFeatureEncoder` / `ColorBlockEncoder` / `TemporalFrameEncoder` / `GLUMBConvStateEncoder` / `KnowledgeGraphEncoder` / `AudioTransformerEncoder` / `TemporalEncoder` / `TextEncoder` | 多处 | 各异 |

**目标基类**：`BaseEncoder`（`foundation/base_encoder.py`）

### 4.2 注意力族（30+ 类）

> **关联**：SYSTEM_TREE §5.1 | MAIN_MODEL §8 算法优化

`AdaptiveFrequencyAttention` ×2 / `AttentionSystem` / `UnifiedAttention` / `BidirectionalAttention` / `OptimizedFourHeadAttention` / `EnhancedFourHeadAttention` ×2 / `EnhancedCrossModalAttention` / `AttentionMemory` / `AttentionTract` / `AttentionResidual` / `BaseCognitiveAttention` / `FourHeadAttention` ×2 / `AttentionPruner` ×2 / `SparseAttentionMask` / `HybridAttentionMix` / `AttentionWeighter` ×2 / `QuantPipeline` / `BaseSparseAttention`(已有基类但外用仅3)

**目标基类**：`BaseAttention`（`foundation/base_attention.py`），可继承现有 `BaseSparseAttention`

### 4.3 优化器族（10+ 类）

> **关联**：MAIN_MODEL §8 算法优化路径

`OptimizerManager` / `ConvergenceOptimizer` / `CognitiveMatrixOptimizer` / `StorageIOOptimizer` / `RogueOptimizer` / `LaptopOptimizer` / `PerformanceOptimizer` / `ParamGroupOptimizer` / `AttentionOptimizer`

**目标基类**：`BaseOptimizer`（`foundation/base_optimizer.py`）

### 4.4 调度器族（10+ 类）

> **关联**：SYSTEM_TREE §6 配置树

`TianbingScheduler` / `CurriculumScheduler` ×2 / `SchedulerBuilder` / `AdaptiveScheduler` ×3 / `WeightSyncScheduler` ×2 / `TrainingScheduler` / `ComputeBudgetScheduler` / `ElongatedObjectSceneScheduler` ×2 / `CosineWarmupScheduler` / `DemandScheduler` ×2 / `KnowledgeDecayScheduler` ×2 / `TaskScheduler` ×3

**目标基类**：`BaseScheduler`（`foundation/base_scheduler.py`）

### 4.5 SNN 算法族

> **关联**：MAIN_MODEL §8.1 SNN 内核 | SYSTEM_TREE §5.1 脉冲神经网络行

| 算法族 | 变体数 | 变体名 | 当前继承 | 目标基类 |
|-------|:------:|-------|---------|---------|
| LIF 神经元 | 7 | `LIFNeuron` ×2 / `LIFNeuronArray` / `AdaptiveLIFNeuron` / `LIFLayer` / `NumPyLIFNeuron` / `NumPyLIFLayer` | nn.Module / BaseModule | `BaseLIFNeuron` |
| Liquid 神经元 | 6 | `LiquidNeuronODE` / `LiquidTimeConstantNeuron` / `LiquidNeuronPopulation` / `HorizontalLiquidNeurons` / `LiquidNeuronSystem` / `VerticalLiquidNeurons` | BaseModule | `BaseLiquidNeuron` |
| STDP 学习规则 | 5 | `STDPLearningRule` / `STDPLayer` / `STDPNetwork` / `STDP` / `STDPLearning` | nn.Module / BaseModule / BaseLearningSystem | `BasePlasticityRule` |
| JEPA 编码器 | 5 | `JEPAEncoder` / `LightweightJEPAEncoder` / `MultiModalJEPAEncoder` / `PerceptionJEPAEncoder` / `PerceptionJEPAEncoderPredictor` | nn.Module | `BaseJEPAEncoder` |
| MetaCognition | 7 | `MetaCognitionFramework` / `MetaCognitionIntrospector` / `MetaCognitionLayer` / `MetaCognitionState` / `MetaCognitionSnapshot` / `MetaCognitiveTract` / `MetaCognitionConfig` | 各异 | `BaseMetaCognition` |

---

## 五、foundation 基类覆盖现状

### 5.1 被继承最多的基类 Top 10

| 排名 | 类名 | 外用文件数 | 使用情况 |
|:----:|------|:---------:|---------|
| 1 | `BaseModule` | ~435 | 🔥 几乎所有非 nn.Module 子类 |
| 2 | `BaseWorldModel` | 15 | world_model 全家族 |
| 3 | `BaseTool` | 11 | 工具系统 |
| 4 | `BaseBusinessSystem` | 11 | 11 个 C4 系统 |
| 5 | `BaseSecurityModule` | 11 | 安全/防御系统 |
| 6 | `UnifiedTrainingLoop` | 9 | 训练系统 |
| 7 | `IModel` 接口族 | 7~15 | 模型接口 |
| 8 | `ISpikingNeuralNetwork` | 7 | SNN 接口 |
| 9 | `IKnowledgeGraph` | 6 | 知识图谱接口 |
| 10 | `BaseReasoner` | 4 | 推理器 |

### 5.2 零外用基类（13个 — 形同虚设）

| 基类 | 文件 | 问题原因 |
|------|------|---------|
| `BaseNeuralNetwork` / `BaseNeuralLayer` | `base_neural_layer.py` | 子类全用 nn.Module |
| `BaseNeuron` + 3衍生 | `base_neuron.py` | LIF 等神经元不继承它 |
| `BaseSpikingNeuralNetwork` | `base_snn.py` | 仅提供 lif_step 工具方法，非模型骨架 |
| `BaseTrainer` | `base_trainer.py` | 训练器全用 UnifiedTrainingLoop |
| `BaseAgent` | `base_agent.py` | Agent 实现未继承 |
| `BaseVisionEncoder` | `vision_encoder.py` | 40+ 编码器不继承它 |
| `BaseConfigLoader` | `base_config_loader.py` | 配置加载器各自实现 |
| `BaseToolIntegrator` | `base_tool_integrator.py` | 工具集成器未继承 |
| `ModuleComposer` | `base_composer.py` | 组合器未使用 |
| `ConsciousnessProver` | `base_consciousness_proof.py` | 未使用 |
| `BindMixin` | `base_bind.py` | 未使用 |
| `StepContext` / `StepResult` | `base_context.py` | 仅类型注解 |
| `AutoregressiveGeneratorMixin` | 各自 base_*.py | 仅 self_evolving_model 使用 |

---

## 六、基类提取合并执行方案

### 6.1 执行顺序总览

```
Step 0: P0 删除纯副本（30+ 文件）          ← 止血，消除最大量重复
  ↓
Step 1: P1 统一 World Model 基类           ← 消除基类双定义（根源4）
  ↓
Step 2: P2 提炼5大基类                    ← 消除变体膨胀根因（根源3）
  ├─ BaseEncoder      (40+ 编码器)
  ├─ BaseAttention     (30+ 注意力)
  ├─ BaseCognitiveModule (60+ 认知模块)
  ├─ BaseOptimizer     (10+ 优化器)
  └─ BaseScheduler     (10+ 调度器)
  ↓
Step 3: P3 SNN 算法基类提炼                ← 消除算法层碎片（根源3 SNN部分）
  ├─ BaseLIFNeuron      (7 LIF 变体)
  ├─ BaseLiquidNeuron   (6 Liquid 变体)
  ├─ BasePlasticityRule (5 STDP 变体)
  ├─ BaseJEPAEncoder    (5 JEPA 变体)
  └─ BaseMetaCognition  (7 MetaCognition)
  ↓
Step 4: P4 激活零外用基类                  ← 让已有基类真正生效（根源2）
  ↓
Step 5: P5 函数签名统一                    ← 消除接口不一致（根源5）
  ↓
Step 6: P6 配置注册补全                    ← 规则E 配置驱动
```

### 6.2 Step 0：P0 删除纯副本

> **关联**：SYSTEM_TREE §8 下沉清单 | AGENT_RULES 规则F 功能查重

| 操作 | 文件 | 正本位置 | 验证方式 |
|------|------|---------|---------|
| 删除 | `engines/language/multimodal/multimodal_decoder.py` | `core/multimodal_decoder.py` | py_compile + verify_integration |
| 删除 | `core/multimodal_decoder_decoders.py` | `core/multimodal_decoder.py` | 同上 |
| 删除 | `foundation/cognitive_memory/` 整目录(6文件) | `core/memory_*.py` | 同上 |
| 删除 | `core/immutable_safety_base.py` | `foundation/immutable_safety_base.py` | 同上 |
| 删除 | `L4_1_models/neural/neuron_manager.py` | `foundation/base_neuron.py` | 同上 |
| 改为重导出 | `engines/cognitive/cognitive_core/base.py` 重复部分 | `foundation/cognitive_core.py` | 同上 |
| 删除 | `runtime/stc_think_critique.py` | `core/stc_think_critique.py` | 同上 |
| 删除 | `core/chinese_semantic_encoder.py` | `engines/language/chinese/chinese_semantic_encoder.py` | 同上 |
| 删除 | `core/chinese_glyph_encoder.py` | `engines/language/chinese/chinese_glyph_encoder.py` | 同上 |
| 删除 | `core/chinese_audio_encoder.py` | `engines/language/chinese/chinese_audio_encoder.py` | 同上 |

**预估影响**：删除 30+ 文件，减少重复类 60+，减少重复函数签名 100+。

### 6.3 Step 1：P1 统一 World Model 基类

> **关联**：SYSTEM_TREE §5.1 世界模型行 | MAIN_MODEL §4.2 主模型内部结构

**操作**：
1. 保留 `foundation/base_world_model.py` 的 `BaseWorldModel`、`WorldModelConfig`、`WorldModelPrediction`、`WorldModelObservation` 作为权威
2. 删除 `L4_1_models/world_model/core/base_model.py` 中的 `BaseWorldModel`
3. 删除 `L4_1_models/world_model/core/interface.py` 中的 `IWorldModel`
4. 删除 `L4_1_models/world_model/core/types.py` 中的 `WorldModelConfig` / `WorldModelPrediction` / `WorldModelObservation`
5. 在 engines 的 `__init__.py` 中改为从 foundation 重导出
6. 30+ WorldModel 变体统一继承 `foundation.BaseWorldModel`

**World Model 变体清单（30+）**：
`SimplifiedWorldModel` ×2 / `FastWorldModel` ×2 / `PDEWorldModel` ×2 / `UnifiedWorldModel` ×2 / `MultiModalWorldModel` ×2 / `LecunWorldModel` / `JEPAWorldModel` / `ClosedLoopWorldModel` / `HierarchicalJEPAWorldModel` / `VisionWorldModel` / `AlignedWorldModel` / `OSSWorldModel` / `NvidiaWorldModelCore` / `MockWorldModel` / `StubWorldModel` / `CausalWorldModel` / `PEFieldWorldModel` / `RepresentationWorldModelCore` / `WorldModelSimulator` / `WorldModelAdapter` / `WorldModelAccelerator` / `WorldModelCalibrationBridge` / `WorldModelIntegrator` / `WorldModelPreTrainer` / `WorldModelBuilder` / `WorldModelSequenceInjector`

### 6.4 Step 2：P2 提炼5大基类

> **关联**：SYSTEM_TREE §5.1 概念归属矩阵 | AGENT_RULES 规则J 基类共享

每个基类的提炼流程遵循规则J的五步法：
```
Step 1: 识别同概念族
Step 2: 提取共同逻辑到基类
Step 3: 各实现继承基类，只保留差异化方法
Step 4: 用配置/别名/衍射区分不同方向
Step 5: 标记旧版本为废弃
```

#### 6.4.1 BaseEncoder

| 属性 | 值 |
|------|------|
| 位置 | `foundation/base_encoder.py` |
| 变体数 | 40+ |
| 共同接口 | `encode(data) -> features`, `get_encoding_dim()`, `get_input_modality()` |
| 方向区分 | 配置: `encoder_type: visual/audio/text/spike/semantic/multimodal` |
| 现有可继承 | `BaseVisionEncoder`（仅视觉，需泛化） |
| 回写文档 | SYSTEM_TREE §5.1 新增"编码器"行 ✅ |

#### 6.4.2 BaseAttention

| 属性 | 值 |
|------|------|
| 位置 | `foundation/base_attention.py` |
| 变体数 | 30+ |
| 共同接口 | `attend(query, key, value) -> context`, `get_attention_weights()`, `get_num_heads()` |
| 方向区分 | 配置: `attention_type: sparse/four_head/cross_modal/frequency/adaptive` |
| 现有可继承 | `BaseSparseAttention`（工具型，需升级为注意力层基类） |
| 回写文档 | SYSTEM_TREE §5.1 更新"注意力机制"行 ✅ |

#### 6.4.3 BaseCognitiveModule

| 属性 | 值 |
|------|------|
| 位置 | `foundation/base_cognitive_module.py` |
| 变体数 | 60+ 文件 |
| 共同接口 | `process(input_state) -> output_state`, `get_cognitive_type()`, `get_state()` |
| 方向区分 | 配置: `cognitive_type: reasoning/memory/attention/bridge/inertia/vulnerability/...` |
| 现有可继承 | `BaseCognitiveCore`（核心抽象，需扩展为模块级） |
| 回写文档 | SYSTEM_TREE §5.1 新增"认知模块"行 ✅ |

#### 6.4.4 BaseOptimizer

| 属性 | 值 |
|------|------|
| 位置 | `foundation/base_optimizer.py` |
| 变体数 | 10+ |
| 共同接口 | `optimize(model, data) -> optimized_model`, `get_optimization_type()`, `get_metrics()` |
| 方向区分 | 配置: `optimizer_type: laptop/convergence/cognitive_matrix/storage_io/attention` |
| 回写文档 | MAIN_MODEL §8 新增"优化器统一"小节 |

#### 6.4.5 BaseScheduler

| 属性 | 值 |
|------|------|
| 位置 | `foundation/base_scheduler.py` |
| 变体数 | 10+ |
| 共同接口 | `schedule(tasks) -> schedule_plan`, `get_scheduler_type()`, `next_task()` |
| 方向区分 | 配置: `scheduler_type: tianbing/curriculum/adaptive/weight_sync/training/compute_budget` |
| 回写文档 | SYSTEM_TREE §6 配置树新增调度器配置段 |

### 6.5 Step 3：P3 SNN 算法基类提炼

> **关联**：MAIN_MODEL §8.1 SNN 内核 | SYSTEM_TREE §5.1 脉冲神经网络行

| 新基类 | 位置 | 提炼自 | 变体数 | 共同接口 |
|--------|------|-------|:------:|---------|
| `BaseLIFNeuron` | `foundation/models_snn/base_lif_neuron.py` | 7个LIF变体 | 7 | `forward(x) -> spikes`, `reset()`, `get_membrane_potential()` |
| `BaseLiquidNeuron` | `foundation/models_neural/base_liquid_neuron.py` | 6个Liquid变体 | 6 | `forward(x) -> h`, `get_time_constant()`, `get_ode_solver()` |
| `BasePlasticityRule` | `foundation/models_snn/base_plasticity_rule.py` | 5个STDP变体 | 5 | `update(pre, post, weights) -> new_weights`, `get_rule_type()` |
| `BaseJEPAEncoder` | `foundation/models_cognitive/base_jepa_encoder.py` | 5个JEPA变体 | 5 | `encode(x) -> z`, `predict(z_next) -> z_pred`, `get_latent_dim()` |
| `BaseMetaCognition` | `foundation/models_cognitive/base_meta_cognition.py` | 7个MetaCognition | 7 | `introspect() -> report`, `get_confidence()`, `monitor(state)` |

**回写**：SYSTEM_TREE §5.1 更新对应行 ✅ | MAIN_MODEL §8.1 新增基类清单

### 6.6 Step 4：P4 激活零外用基类

> **关联**：AGENT_RULES 规则C 基类统一

13 个零外用基类需要让子类真正继承：

| 基类 | 激活方式 | 目标子类 |
|------|---------|---------|
| `BaseNeuralNetwork` / `BaseNeuralLayer` | 让 nn.Module 子类改为继承它 | MLP/Transformer/CNN 层 |
| `BaseNeuron` | 让 LIF/Liquid/Quantum 继承它 | 需先完成 P3 基类提炼 |
| `BaseSpikingNeuralNetwork` | 升级为模型骨架（不只是工具方法） | SNN 模型变体 |
| `BaseTrainer` | 与 UnifiedTrainingLoop 协同或合并 | 训练器 |
| `BaseAgent` | 让 Agent 实现继承 | tianbing/tiangong 的执行代理 |
| `BaseVisionEncoder` | 泛化为 BaseEncoder 的子类 | 视觉编码器 |
| `BaseConfigLoader` | 让配置加载器继承 | toolkit 中的 loader |
| `BaseToolIntegrator` | 让工具集成器继承 | agent_core 中的集成器 |
| `ModuleComposer` | 评估是否需要保留 | — |
| `ConsciousnessProver` | 评估是否需要保留 | — |
| `BindMixin` | 评估是否需要保留 | — |

### 6.7 Step 5：P5 函数签名统一

> **关联**：AGENT_RULES 规则F 功能查重

| 当前签名 | 文件数 | 统一为 | 定义位置 |
|---------|:------:|-------|---------|
| `get_stats` / `get_statistics` / `summary` | 71+61+25 | `get_metrics()` | `BaseModule` |
| `reset` / `clear` / `cleanup` | 117+? | `reset()` | `BaseModule` |
| `start` / `stop` / `close` | 33+39+? | `start()` / `stop()` | `BaseLifecycleManager` |
| `get_instance` | 21 | `get_instance()` | `BaseSingleton` |
| `save(self, path)` / `load(self, path)` | 18+26 | `save(path)` / `load(path)` | `BaseModule` |
| `process(self, input_data)` | 16 | `process(input_data)` | `BaseDataProcessor` |

### 6.8 Step 6：P6 配置注册补全

> **关联**：SYSTEM_TREE §6 配置树 | AGENT_RULES 规则E 配置驱动

1. 在 `configs/layers/layer4_foundation/` 为每个新基类补 `foundation_base_*.yaml`
2. 在 `configs/model/module_registry/_index.yaml` 注册算法层核心类
3. 确认 `configs/common/infra/shell_resolution.yaml` 中的旧路径映射是否需要更新

---

## 七、与架构文档的联动关系

### 7.1 与 SYSTEM_TREE_ARCHITECTURE.md 的联动

| 本文档章节 | SYSTEM_TREE 对应章节 | 联动操作 |
|-----------|---------------------|---------|
| §2 根源4 World Model 双定义 | §5.1 世界模型行 | 删除 engines 版后更新状态 ✅ |
| §4.1 编码器族 | §5.1 概念归属矩阵 | 新增"编码器"行，标记基类位置 |
| §4.2 注意力族 | §5.1 注意力机制行 | 更新为 ✅ 已规范化 |
| §4.3 优化器族 | §5.1（新增行） | 新增"优化器"行 |
| §4.4 调度器族 | §6 配置树 | 新增调度器配置段 |
| §5.2 零外用基类 | §8 下沉清单 | 更新下沉状态 |
| §6 执行方案 | §9 架构健康指标 | 更新指标数值 |

### 7.2 与 MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md 的联动

| 本文档章节 | MAIN_MODEL 对应章节 | 联动操作 |
|-----------|---------------------|---------|
| §2 根源3 基类缺位 | §4 目标架构 | 新增"基类统一"小节 |
| §4.5 SNN 算法族 | §8.1 SNN 内核 | 新增基类清单和继承关系 |
| §6.4 P2 五大基类 | §8 算法优化路径 | 新增"基类提取"里程碑 |
| §6.5 P3 SNN基类 | §8.1 ALG-1~ALG-3 | 更新算法优化状态 |

### 7.3 文档更新检查清单

每完成一个 Step 后需要更新的文档：

| Step | SYSTEM_TREE 更新点 | MAIN_MODEL 更新点 |
|------|-------------------|-------------------|
| Step 0 | §9 健康指标（文件数↓） | — |
| Step 1 | §5.1 世界模型行 → ✅ | §4.2 主模型内部结构 |
| Step 2 | §5.1 新增5行 → ✅ | §8 新增基类小节 |
| Step 3 | §5.1 SNN行 → ✅ | §8.1 ALG-1 更新 |
| Step 4 | §8 下沉清单更新 | — |
| Step 5 | §9 健康指标（签名重复↓） | — |
| Step 6 | §6 配置树更新 | — |

---

## 八、预期成果指标

| 指标 | 当前值 | 目标值 | 对应Step |
|------|:------:|:------:|:--------:|
| 纯副本文件数 | 30+ | 0 | Step 0 |
| 同名异实类 | 30+ | <5 | Step 0+1 |
| 零外用基类 | 13 | <3 | Step 4 |
| 基类缺位领域 | 14 | <3 | Step 2+3 |
| 重复函数签名 | 309 | <100 | Step 5 |
| 概念变体爆炸数 | ~40 | <15 | Step 2+3 |
| 基类继承率 | 91% | ≥95% | 全部 |
| L4 孤儿类 | 77 | <30 | Step 2+4 |

> **关联**：SYSTEM_TREE §9 架构健康指标 — 每完成一个 Step 后更新此表并回写到 SYSTEM_TREE。

---

## 九、风险与红线

> **关联**：MAIN_MODEL §7 风险与红线 | AGENT_RULES 规则H 依赖优先

### 9.1 风险

| 风险 | 缓解措施 |
|------|---------|
| 删除副本后引用断裂 | 删除前用 Grep 全量搜索引用，改为重导出后再删 |
| 基类提炼后子类不兼容 | 五步法逐步推进，每步验证 |
| World Model 统一后接口变化 | 先在 engines 保留重导出包装，逐步迁移 |
| 函数签名统一破坏调用方 | 在 BaseModule 中同时保留旧签名为 deprecated alias |

### 9.2 红线

1. 每个 Step 完成后，`python scripts/verify_integration.py` 必须 ALL PASSED
2. 每个 Step 完成后，`python scripts/check_orphan_classes.py --strict` 不能比上一步更差
3. 不得跳过 Step 0 直接做 Step 2（先删副本才能准确统计变体数）
4. 基类提炼必须遵循规则J五步法，不得直接复制粘贴

---

## 十、版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0 | 2026-07-02 | 初始版本 — 全项目扫描结果 + 6步执行方案 + 双文档联动 |

---

**记住**：本文档是**执行方案**，不是规则文档。规则在 [AGENT_RULES.md](../.trae/rules/AGENT_RULES.md)，定位在 [SYSTEM_TREE_ARCHITECTURE.md](SYSTEM_TREE_ARCHITECTURE.md)，主模型在 [MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md](MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md)。本文档告诉你**做什么、怎么做、做完后更新哪里**。

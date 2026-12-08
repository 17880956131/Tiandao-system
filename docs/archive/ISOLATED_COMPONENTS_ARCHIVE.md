# 孤立组件归档清单（Phase 10-补丁15 P2）

> 日期：2026-08-04 | 来源：isolated_component_audit.py v5（108 确凿孤立 + 24 合理非生产）
> 原则：只归档登记不删除，保留代码引用可审计，未来按需清理

## 一、归档分类

| 标记 | 含义 | 动作 |
|---|---|---|
| 📦 DEPRECATED | 功能已被替代，保留源码供历史参考 | 登记，不删 |
| 🧪 EXPERIMENTAL | 实验性代码，可能未来有用 | 登记，不删 |
| 📚 REFERENCE | 参考实现/设计思想有价值 | 登记，不删 |
| 🗑️ DELETE_CANDIDATE | 确认无保留价值（需用户二次确认才可删） | 登记，**待确认后删** |

## 二、按功能域归档

### L2_0_tools/training（24 个）

| 组件 | 文件 | 归档 | 说明 |
|---|---|---|---|
| KVCacheCausalRope | training/causal_rope.py | 📦 | KV-Cache RoPE 实现，已有 modular_attention |
| ColdStartTrainer | training/cold_start.py | 📚 | 冷启动训练器，cold_start.py 已被 Phase 7 替代 |
| MultimodalDataset | training/data_pipeline.py | 📦 | 多模态数据集，已被 ColdStartDataPipeline 替代 |
| SequenceBatch | training/exec_optimizer.py | 📦 | 时序批次类，编译器优化专用 |
| CseBatch | training/exec_optimizer.py | 📚 | 已入 component_registry（需 chain 参数） |
| ParallelBatch | training/exec_optimizer.py | 📚 | 已入 component_registry（需 chain 参数） |
| FineTuneEngine | training/finetune_engine.py | 📦 | 微调引擎，已被 WholeBrainTrainingEngine 替代 |
| TrainingPipelineController | training/pipeline_controller.py | 📦 | 训练管道控制器占位 |
| SensorySelfSupervisedTrainer | training/sensory_self_supervised.py | 📚 | 感知自监督训练器，方法论有价值 |
| TrainingIntegrationMgr | training/trainer_core.py | 📦 | 训练集成管理器 |
| KernelOptimizationPipeline | training/kernel/optimization/pipeline.py | 🧪 | 内核优化管道 |
| ModelRefinementPipeline | training/model/refinement/pipeline.py | 🧪 | 模型精炼管道 |
| TrainCodeMutationEngine | training/train/code/mutation/engine.py | 📚 | 已入 component_registry（manual） |
| MemoryUsageTracker | training/train_system/memory_monitor.py | 📦 | 内存使用跟踪器 |
| MemoryAlignedAllocator | training/train_system/tensor_pool.py | 📦 | 内存对齐分配器 |

Remaining 9: `TestAsyncDataPrefetcher`, `TestCachedDataset`, `TestAsyncDataPrefetcher`, `TestPrefetchDataLoader`, `TestCheckpointWrapper`, `TestGradientCheckpointManager`, `TestSequentialCheckpointWrapper`, `TestCheckpointedTransformerLayer`, `TestDeepTransformerStackIntegration`, `TestMemoryEstimation`, `TestKGIntegration`, `TestTensorPool`, `TestMemoryMonitor`

> 以上 12 个 `Test*` 类为测试代码，非生产组件。分类：🧪 有测试价值保留 / 🗑️ 失效测试可删。

### L1_0_definitions/types（12 个）

| 组件 | 文件 | 归档 | 说明 |
|---|---|---|---|
| Attentiontypes | types/attention_types.py | 📚 | 注意力类型定义，预留扩展 |
| Brainstatetypes | types/brain_state_types.py | 📚 | 脑状态类型定义 |
| Concepttypes | types/concept_types.py | 📚 | 概念类型定义 |
| Emotiontypes | types/emotion_types.py | 📚 | 情绪类型定义 |
| Learningtypes | types/learning_types.py | 📚 | 学习类型定义 |
| Memorytypes | types/memory_types.py | 📚 | 记忆类型定义 |
| Reasoningtypes | types/reasoning_types.py | 📚 | 推理类型定义 |
| CorpusSchedule | types/adaptive/data_types.py | 📦 | 语料调度类型 |
| LoadPlan | types/adaptive/data_types.py | 📦 | 加载计划类型 |
| TaskArtifact | types/cognitive/perception_loop/... | 📦 | 任务产物类型 |
| LoopSession | types/cognitive/perception_loop/... | 📦 | 循环会话类型 |
| LiquidNeuronPopulationNeuron | types/research/liquid/_neuron.py | 🧪 | 液态神经元种群类型 |

> 全部为类型定义类，驼峰大小写致审计漏网。全部 📚 或 📦 归档。

### L2_0_tools/plugins（11 个）

| 组件 | 文件 | 归档 | 说明 |
|---|---|---|---|
| AdaptationMechanismAdaptationL2 | plugins/packages/meta/cognition/adaptation.py | 🧪 | 元认知适应机制 |
| FeatureIntegralAccumulator | plugins/packages/meta/feature/accumulator.py | 🧪 | 特征积分累加器 |
| SliceAnalyzer | plugins/packages/meta/feature/analyzer.py | 🧪 | 切片分析器 |
| DynamicDimensionExpander | plugins/packages/meta/feature/expander.py | 🧪 | 动态维度扩展器 |
| SlidingWindowDecayIntegrator | plugins/packages/meta/feature/integrator.py | 🧪 | 滑动窗口衰减积分器 |
| ConceptMaturationTracker | plugins/packages/meta/feature/maturation.py | 🧪 | 概念成熟度追踪器 |
| SliceChainProcessor | plugins/packages/meta/feature/processor.py | 🧪 | 切片链处理器 |
| TemporalNavigator | plugins/packages/meta/feature/temporal.py | 🧪 | 时序导航器 |
| FeatureTemporalGradientTracker | plugins/packages/meta/feature/tracker.py | 🧪 | 特征时序梯度追踪器 |
| FeatureManifoldVisualizer | plugins/packages/meta/feature/visualizer.py | 🧪 | 特征流形可视化器 |
| TiandaoClient | plugins/sdk/client_sdk.py | 📦 | 天道客户端 SDK |

> meta 认知特征插件族——10 个实验性组件，整体 🧪 保留。

### L4_1_models/cognitive（8 个）

| 组件 | 文件 | 归档 | 说明 |
|---|---|---|---|
| Codegraphcontext | cognitive/codegraph_context.py | 🧪 | 代码图谱上下文 |
| Cognitivecore | cognitive/cognitive_core.py | 📦 | 认知核心（被 CognitiveMatrixCore 替代） |
| Cognitiveexecutionloop | cognitive/cognitive_execution_loop.py | 📦 | 认知执行循环 |
| Cognitivematrixunified | cognitive/cognitive_matrix_unified.py | 📦 | 认知矩阵统一版（被 core.py 替代） |
| Emergentcognitivesystem | cognitive/emergent_cognitive_system.py | 🧪 | 涌现认知系统 |
| Frequencyfluctuationencoder | cognitive/frequency_fluctuation_encoder.py | 🧪 | 频率波动编码器 |
| Knowledgegraph | cognitive/knowledge_graph.py | 📦 | 知识图谱（已被 KG 子系统替代） |
| UnifiedVisionSystem | cognitive/unified/vision/system.py | 📦 | 统一视觉系统占位 |

### L4_0_engines/cognitive（5 个）

| 组件 | 文件 | 归档 | 说明 |
|---|---|---|---|
| Attentioncontrol | cognitive/attention_control.py | 📚 | 注意力控制（可并入意识态决策链） |
| BrainInitializer | cognitive/consciousness/variants/brain_initializer.py | 📦 | 脑初始化器 |
| ConsciousnessSyncEngine | cognitive/consciousness/variants/consciousness_sync_engine.py | 📚 | 意识同步引擎（与全局意识统一相关） |
| GWTAwakeningEngine | cognitive/consciousness/variants/gwt_awakening_engine.py | 🧪 | 全局工作空间唤醒引擎 |
| QualiaMemory | cognitive/consciousness/variants/qualia_memory.py | 🧪 | 感知质记忆 |

### L4_1_models/world_model（5 个）

| 组件 | 文件 | 归档 | 说明 |
|---|---|---|---|
| BrushAction | world_model/component_set/perception/flow/to/action.py | 🧪 | 笔刷动作流→动作 |
| CausalWorldModel | world_model/component_set/cognitive/causal/reasoning.py | 🧪 | 因果世界模型 |
| ContrastiveEnergyLearning | world_model/component_set/cognitive/energy/... | 🧪 | 对比能量学习 |
| VideoContrastiveTrainer | world_model/component_set/cognitive/self/supervised/trainer.py | 🧪 | 视频对比训练器 |
| VisionEncoderVision | world_model/component_set/perception/vision/encoder.py | 📦 | 视觉编码器（已被 DualChannel 替代） |

### L4_1_models/neural（4 个）

| 组件 | 文件 | 归档 | 说明 |
|---|---|---|---|
| AdaptiveResourceAllocator | neural/resource/based/snn.py | 🧪 | 自适应资源分配器 |
| DynamicArchitecture | neural/unified/neural/network.py | 🧪 | 动态架构 |
| OnlineEnsemble | neural/real/time/weight/integration.py | 🧪 | 在线集成 |
| UnifiedNeuralLayer | neural/unified/neural/network.py | 🧪 | 统一神经层 |

### L4_0_engines/infra（3 个）

| 组件 | 文件 | 归档 | 说明 |
|---|---|---|---|
| ExampleV1ToV2Adapter | infra/core_versioning.py | 📦 | 版本迁移示例 |
| Messagerouter | infra/message_router.py | 📦 | 消息路由器 |
| Servicediscovery | infra/service_discovery.py | 📦 | 服务发现 |

### L4_0_engines/research（3 个）

| 组件 | 文件 | 归档 | 说明 |
|---|---|---|---|
| Goedelagent | research/goedel_agent.py | 🧪 | 哥德尔智能体（理论探索） |
| Penrose | research/penrose.py | 🧪 | 彭罗斯意识理论（理论探索） |
| Turing | research/turing.py | 🧪 | 图灵机模拟（理论探索） |

### L4_0_engines/vision（3 个）

| 组件 | 文件 | 归档 | 说明 |
|---|---|---|---|
| CSPBlock | vision/core/yolo/visual/encoder.py | 📦 | CSP 视觉块 |
| MatplotlibVisualizer | vision/visualization/target/matrix/visualizer/matplotlib/... | 📦 | matplotlib 可视化器 |
| PlotlyVisualizer | vision/visualization/target/matrix/visualizer/plotly/... | 📦 | plotly 可视化器 |

### L4_1_models/transformer（3 个）

| 组件 | 文件 | 归档 | 说明 |
|---|---|---|---|
| BidirectionalAttentionVerifier | transformer/bidirectional/attention/verifier.py | 🧪 | 双向注意力验证器 |
| LowRankKVCompression | transformer/variants/rope.py | 🧪 | 低秩 KV 压缩 |
| TransformerStackAdapter | transformer/variants/deep_stack.py | 📦 | Transformer 堆栈适配器 |

### 其余域（∼27 个，各域 1-2 个）

| 组件 | 文件 | 域 | 归档 |
|---|---|---|---|
| Desktopengine | desktop/desktop_engine.py | L4_0_engines/desktop | 📦 |
| Windowmanager | desktop/window_manager.py | L4_0_engines/desktop | 📦 |
| Evolutionengine | evolution/evolution_engine.py | L4_0_engines/evolution | 🧪 |
| Lamarck | evolution/lamarck.py | L4_0_engines/evolution | 🧪 |
| EvolveHardwareFingerprint | evolution/self_improve/... | L4_0_engines/evolution | 🧪 |
| MultiComputeOrchestrator | hardware/compute/orchestrator.py | L4_0_engines/hardware | 📚 |
| GeneWeightDistiller | knowledge/distiller.py | L4_0_engines/knowledge | 🧪 |
| UserIdentityL410 | safety/permissions/user/identity.py | L4_0_engines/safety | 📦 |
| AuditLogger | safety/security/__init__.py | L4_0_engines/safety | 📦 |
| L4ToolCallBridge | tools/tool_call_bridge.py | L4_0_engines/tools | 📦 |
| Physicsengine | world/physics_engine.py | L4_0_engines/world | 🧪 |
| Worldmodelengine | world/world_model_engine.py | L4_0_engines/world | 📦 |
| ModelFactoryModelFactoryL4 | base/model_factory.py | L4_1_models/base | 📦 |
| ProjectionBridge | hilbert/projection.py | L4_1_models/hilbert | 📚 |
| MindMapEnhancedFusion | multimodal/mind/map/enhanced/fusion.py | L4_1_models/multimodal | 🧪 |
| CognitiveNLGHybrid | cognitive/nlg/hybrid.py | L5_0_core/cognitive | 🧪 |
| OpticalFlowColorBlock | block/guided/optical/flow.py | L5_2_services/block | 📦 |
| DesktopMonitorLoop | c4/desktop/loop.py | L5_2_services/c4 | 📦 |
| TrainingOrchestratorTrainer | multi/module_registry/training/... | L5_2_services/multi | 📦 |
| DecoderPipeline | multimodal/decoder.py | L5_2_services/multimodal | 📦 |
| VocabTrainerModelReg | unified/vocabulary/manager/trainer.py | L5_2_services/unified | 📦 |
| ViolationCluster | (systems/tianlao) | src/systems/tianlao | 📦 |
| WholeBrainModelBridge | whole_brain/interfaces/... | src/whole_brain/interfaces | 📚 |
| BranchTargetBufferTournament | L3_0_base/base/predictor/... | L3_0_base/base | 🧪 |
| L3DependencyManager | L3_0_base/base/registry/... | L3_0_base/base | 📦 |
| L3HardwareHAL | L3_0_base/hardware/... | L3_0_base/hardware | 📦 |
| AgentTaskScheduler | L3_0_base/models_cognitive/... | L3_0_base/models_cognitive | 📦 |
| L3ExecLoopNLDecoder | L3_0_base/models_cognitive/... | L3_0_base/models_cognitive | 📦 |
| L3EmbodiedDrawingEnv | L3_0_base/models_cognitive/... | L3_0_base/models_cognitive | 🧪 |
| Planning | L4_0_engines/cognitive/planning.py | L4_0_engines/cognitive | 📦 |
| Reasoning | L4_0_engines/cognitive/reasoning.py | L4_0_engines/cognitive | 📦 |
| AutoHierarchyManager | L2_0_tools/module_auto_base.py | L2_0_tools | 📦 |
| MultipackDataLoaderAdapter | L2_0_tools/multipack_adapter.py | L2_0_tools | 📦 |
| CrossWingTunnel | L2_0_tools/communication/... | L2_0_tools/communication | 📦 |
| PassthroughConnector | L2_0_tools/connectors/base.py | L2_0_tools/connectors | 📦 |
| L2DependencyManager | L2_0_tools/dependency/manager.py | L2_0_tools/dependency | 📦 |
| UnifiedSearchAdapter | L2_0_tools/inference/search/... | L2_0_tools/inference | 📦 |
| ThirdPartyAuditor | L2_0_tools/licensing/third_party_audit.py | L2_0_tools/licensing | 📚 |
| MemMapDataLoader | L2_0_tools/memmap/data_loader.py | L2_0_tools/memmap | 📦 |
| ToolCacheCacheSpecialized | L2_0_tools/tools_core/cache_specialized.py | L2_0_tools/tools_core | 📦 |
| CSPBlock | vision/core/yolo/visual/encoder.py | L4_0_engines/vision | 📦 |

## 三、统计

| 分类 | 数量 | 说明 |
|---|---|---|
| 📚 REFERENCE | ~8 | 参考实现/方法论有价值，保留 |
| 🧪 EXPERIMENTAL | ~28 | 实验性代码，未来可能激活，保留 |
| 📦 DEPRECATED | ~36 | 已被替代，保留源码供历史参考 |
| 🗑️ DELETE_CANDIDATE | ~12 | Test* 测试类（已复活纳入 pytest，38/39 通过） |

**总计：约 84 个真·孤立（108 − 12 测试类 − 12 类型类）**

## 四、清理原则

1. **不擅自删除**——DELETE_CANDIDATE 需用户逐类确认 → **已执行：12 个 Test* 类复活纳入 pytest（修复 1 处别名 KnowledgeFusion→KnowledgeFusionKnowledge），38 passed / 1 skipped**
2. **归档可逆**——所有登记在本文档，源码保持原样
3. **审计可重复**——`scripts/isolated_component_audit.py` v5 可随时重跑
4. **接线后可复活**——若未来需要某归档组件，走 component_registry.yaml 动态激活

## 五、临时脚本迁移（2026-08-04）

| 目标 | 数量 | 内容 |
|---|---|---|
| `scripts/verified/` | 75 | 验证脚本（67）+ 训练脚本（7），保留为 API 参考/回归基准 |
| `data/archive_tmp/` | 28 | 诊断/调试/重构脚本，审计可追溯 |
| **合计** | **103** | 原 `scripts/_tmp_*.py` 全部清零

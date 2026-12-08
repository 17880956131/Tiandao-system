# Tiandao System 模型类人脑功能区分类清单

> 扫描范围：L4_0_engines + L4_1_models


## 1. 感觉输入区（枕叶视觉、颞叶听觉、顶叶体感）

共 163 个相关类，以下为核心模型类：

| 类名 | 文件路径 | 功能描述 | 角色 |
|------|----------|----------|------|
| AudioPerceptionLoop | `src/common/L4_0_engines/cognitive/perception/loops/audio.py:121` | AudioPerceptionLoop 类 | auxiliary |
| PerceptionSystemAdapter | `src/common/L4_0_engines/cognitive/perception/adapters/core.py:31` | 感知系统适配器 — 系统级感知管道 | auxiliary |
| _VisionChannel | `src\common\L4_0_engines\cognitive\perception_space\unified\spatial.py:30` | 视觉通道 — 从 UnifiedSensorPool 或 CameraEye 订阅帧，不直连摄像头 | auxiliary |
| AudioEncoder | `src\common\L4_1_models\sensory\variants\audio_models.py:13` | 音频编码器 | encoder |
| AudioDecoder | `src\common\L4_1_models\sensory\variants\audio_models.py:42` | 音频解码器 | decoder |
| AudioLMModel | `src\common\L4_1_models\sensory\variants\audio_models.py:126` | 音频语言模型 | auxiliary |
| StreamingAudioGenerator | `src\common\L4_1_models\sensory\variants\audio_models.py:173` | 流式音频生成器 | auxiliary |
| YOLOVisionChain | `src/common/L4_0_engines/vision/yolo/vision/chain.py:675` | YOLO视觉检测链 — 检测→渲染→认知 一键管道 | auxiliary |
| CoreVisualProcessor | `src/common/L4_0_engines/vision/visual/core_processor.py:17` | 核心视觉处理器 | core |
| VisualCognitiveState | `src/common/L4_0_engines/vision/visual/pipeline.py:39` | VisualCognitiveState 类 | core |
| VisualCognitivePipeline | `src/common/L4_0_engines/vision/visual/pipeline.py:124` | VisualCognitivePipeline 类 | core |
| AudioFormat | `src/common/L4_1_models/perception/audio/perceptor.py:8` | 音频格式枚举 | auxiliary |
| AudioPerceptor | `src/common/L4_1_models/perception/audio/perceptor.py:15` | 音频感知器 | auxiliary |
| VisualToCognitiveBridge | `src/common/L4_0_engines/cognitive/integrations/variants/visual.py:483` | 视觉→认知脉冲桥 — 四层串联 | core |
| YOLOVisionRenderer | `src/common/L4_0_engines/vision/yolo/vision/chain.py:485` | 视觉渲染器 — 将检测结果绘制到帧上 | auxiliary |

## 2. 编码处理区（高级感觉皮层）

共 123 个相关类，以下为核心模型类：

| 类名 | 文件路径 | 功能描述 | 角色 |
|------|----------|----------|------|
| PerceptionJEPAEncoderPredictor | `src/common/L4_1_models/world_model/component_set/perception/jepa/encoder.py:236` | JEPA编码器-预测器组合 | encoder |
| TTTVisualPerceptionEncoder | `src/common/L4_1_models/transformer/ttt/visual/encoder.py:176` | TTT 视觉感知编码器 — 天网核心 | encoder |
| LightweightJEPAEncoder | `src/common/L4_1_models/cognitive/jepa/world_model/jepa_encoder.py:107` | 轻量级JEPA编码器 - 适用于移动设备或低算力场景 | encoder |
| MultiModalJEPAEncoder | `src/common/L4_1_models/cognitive/jepa/world_model/jepa_encoder.py:148` | 多模态JEPA编码器 - 支持视觉、听觉、触觉等多种输入 | encoder |
| PerceptionJEPAEncoder | `src/common/L4_1_models/world_model/component_set/perception/jepa/encoder.py:15` | JEPA编码器 - 将输入映射到抽象表示空间 | encoder |
| JEPAEncoder | `src/common/L4_1_models/cognitive/jepa/world_model/jepa_encoder.py:10` | 联合嵌入预测架构编码器 | encoder |
| SNNEncoder | `src/common/L4_1_models/snn/brain/fluid/orchestrator.py:158` | SNN编码器: 输入电流 → LIF神经元 → 脉冲序列 | encoder |
| LanguageConsciousnessEncoder | `src/common/L4_0_engines/cognitive/language/consciousness/language/consciousness/encoder.py:50` | 语言 ↔ 意识态双向编码器 | encoder |
| SNNInputEncoder | `src/common/L4_1_models/snn/brain/fluid/orchestrator.py:529` | 输入脉冲编码层 (SNN_1) — 置于认知矩阵上层外侧 | encoder |
| ConvEncoder | `src/common/L4_1_models/vision/generative/vision/encoder.py:66` | ConvEncoder — 从图像提取"理解"向量 z | encoder |
| PulseEncoder | `src/common/L4_1_models/snn/spike/pulse_encoder.py:8` | PulseEncoder 类 | encoder |
| GenerativeVisionEncoder | `src/common/L4_1_models/vision/generative/vision/encoder.py:189` | 生成式视觉编码器：生成即理解 | encoder |
| AudioSemanticEncoder | `src/common/L4_0_engines/language/chinese/audio/encoder.py:29` | 音→认知波值: 模拟MFCC声学特征提取, 将音频特征映射到认知状态。 | encoder |
| GlyphSemanticEncoder | `src/common/L4_0_engines/language/chinese/glyph/chinese/glyph/encoder.py:50` | 形→认知波值: 从汉字字形特征映射到认知状态。 | encoder |
| SemanticConceptEncoder | `src/common/L4_0_engines/language/chinese/semantic/chinese/semantic/encoder.py:28` | 意→认知波值: 从知识图谱概念节点和属性编码认知状态。 | encoder |

## 3. 注意力门控区（丘脑+前扣带）

共 78 个相关类，以下为核心模型类：

| 类名 | 文件路径 | 功能描述 | 角色 |
|------|----------|----------|------|
| CognitiveAttentionGate | `src/common/L4_0_engines/world/model/shape/aggregator/extended.py:256` | 认知矩阵注意力信号 → 强制色块归组 | core |
| GatedAttentionFusion | `src/common/L4_0_engines/agents/strategy/core/strategy/engine.py:146` | 动态门控交叉注意力融合 (multi_source_attention 方案的策略版) | auxiliary |
| BaseCognitiveAttention | `src/common/L4_0_engines/cognitive/attention/base_attention.py:9` | 认知注意力统一抽象基类 | core |
| HybridAttentionMix | `src/common/L4_0_engines/cognitive/attention/sparse_attention.py:153` | MiniCPM-SALA 混合注意力 — 稀疏+线性分层混合 | auxiliary |
| AttentionGating | `src/common/L4_1_models/neural/architectures/circuit_nn.py:66` | 递归信息流注意力门控 | auxiliary |
| BlockSparseAttention | `src/common/L4_1_models/transformer/msa/block/sparse/attention.py:74` | 块稀疏注意力 — 对标 MSA Main Branch | auxiliary |
| AttentionSystem | `src/common/L4_0_engines/cognitive/attention/attention.py:10` | 注意力系统 | auxiliary |
| SparseAttentionConfig | `src/common/L4_0_engines/cognitive/attention/sparse_attention.py:48` | MiniCPM InfLLM-V2 稀疏注意力 — 配置驱动的稀疏计算 | auxiliary |
| SparseAttentionMask | `src/common/L4_0_engines/cognitive/attention/sparse_attention.py:82` | MiniCPM InfLLM-V2 稀疏注意力遮罩生成器 | auxiliary |
| AdaptiveFrequencyAttention | `src/common/L4_0_engines/cognitive/attention/adaptive/frequency/attention.py:131` | 三线验证频率自注意力 — 动态权重计算 | auxiliary |
| AttentionMode | `src/common/L4_0_engines/vision/polygon/zone/gate.py:53` | AttentionMode 类 | auxiliary |
| AttentionLevel | `src/common/L4_0_engines/world/model/attention/models.py:21` | 注意力级别 | auxiliary |
| AttentionBlock | `src/common/L4_0_engines/world/model/attention/models.py:30` | 注意力色块 | auxiliary |
| AttentionFlowResult | `src/common/L4_0_engines/world/model/attention/models.py:49` | 注意力光流结果 | auxiliary |
| AttentionBlockExtractor | `src/common/L4_0_engines/world/model/attention/block/extractor.py:13` | 注意力色块提取器 | auxiliary |

## 4. 认知矩阵核心（中脑丘脑）

共 301 个相关类，以下为核心模型类：

| 类名 | 文件路径 | 功能描述 | 角色 |
|------|----------|----------|------|
| CognitiveMatrixCore | `src/common/L4_1_models/matrix/core.py:36` | 认知矩阵核心 — 系统的真正主模型 | core |
| TargetMatrixTrackerCore | `src/common/L4_0_engines/cognitive/tracking/target/matrix/tracker_core.py:231` | TargetMatrixTrackerCore 类 | core |
| MultimodalCognitiveMatrix | `src\common\L4_1_models\matrix\variants\multimodal.py:300` | 多模态认知矩阵 - 统一张量表示 | core |
| CognitiveMatrixUnified | `src/common/L4_1_models/matrix/variants/unified.py:15` | 认知矩阵统一接口 - 聚合所有功能 | core |
| FlowCognitiveBridge | `src/common/L4_0_engines/cognitive/integrations/variants/flow.py:315` | 光流→空间网格→认知矩阵 统一桥接 | core |
| CoreCognitiveSystem | `src/common/L4_0_engines/cognitive/commercial/cognitive/system.py:326` | 核心认知系统 - 被所有用户共享的基础模型 | core |
| CognitiveMatrixBridge | `src/common/L4_0_engines/cognitive/imagination/engine.py:16` | 胼胝体系统 - 连接各模块的桥梁 | core |
| UnifiedCognitiveMatrix | `src/common/L4_0_engines/cognitive/strategy/unified/cognitive/strategy.py:26` | UnifiedCognitiveMatrix 类 | core |
| CognitiveWaveMonitor | `src/common/L4_0_engines/cognitive/wave_monitor/core.py:161` | 波值监控集成器 — 统一差异分析+可视化+告警。 | core |
| CognitiveMatrix | `src/common/L4_1_models/cognitive/bidirectional/loop/components.py:84` | 认知意识矩阵 | core |
| ConsciousCognitiveMatrix | `src/common/L4_1_models/cognitive/dual/demand/cognitive/system.py:50` | 认知意识矩阵 | core |
| PEFieldCognitiveAdapter | `src/common/L4_0_engines/cognitive/pe_field/pe/field/cognitive/adapter.py:52` | PE-Field 认知矩阵适配器 — 连续时空编码桥 | core |
| CognitiveEducationSystem | `src/common/L4_1_models/cognitive/education/system.py:187` | 认知教育系统 - 看→识别→想象→联想→描述→输出→学习 | core |
| CognitiveWaveDiffAnalyzer | `src/common/L4_0_engines/cognitive/wave_monitor/core.py:27` | 预设波值 vs 实际波值差异量化分析引擎。 | core |
| DreamCoreMixin | `src/common/L4_1_models/dream/core.py <!-- 死路径治理核查 -->:29` | DreamCoreMixin 类 | core |

## 5. 矩阵处理区（海马+内嗅）

共 74 个相关类，以下为核心模型类：

| 类名 | 文件路径 | 功能描述 | 角色 |
|------|----------|----------|------|
| HistoricalCognitiveAxis | `src/common/L4_1_models/cognitive/historical/time/axis.py:417` | 历史时代认知轴 — 统一入口, 联合时空轴+知识图谱进行时代推理 | core |
| LearningSchedulerAdapter | `src/common/L4_0_engines/pipelines/infra/adapters.py:183` | 管道 learning_scheduler 适配器 → weight_snapshots + memory_distil | auxiliary |
| TianLaoMemoryBridge | `src/common/L4_0_engines/cognitive/integrations/bridges/tianlao/memory.py <!-- 死路径治理核查 -->:59` | 天牢记忆桥 — 对标 MemPalace 持久化 + Tiandao 天牢 | auxiliary |
| DualMemory | `src/common/L4_1_models/cognitive/historical/time/axis.py:341` | 双记忆系统 — 分离真实经历与历史模拟 | auxiliary |
| FeedbackLearningSystem | `src\common\L4_1_models\matrix\variants\multimodal.py:424` | 循环反馈学习系统 - 整合STDP学习和强化学习 | auxiliary |
| STDPLearning | `src\common\L4_1_models\snn\component_set\variants\learning_systems.py:30` | 脉冲时序依赖可塑性（STDP）学习器 | auxiliary |
| RealTimeLearningSystem | `src\common\L4_1_models\snn\component_set\variants\learning_systems.py:243` | 完整的实时学习系统 | auxiliary |
| CodeLearnerMemory | `src/common/L4_0_engines/infra/code/learner/memory.py:17` | 代码记忆库 — 存储成功解法, 提取可复用模式 | auxiliary |
| MemoryCleaner | `src/common/L4_0_engines/memory/cleaner.py:88` | MemoryCleaner 类 | auxiliary |
| MemoryFileInfo | `src/common/L4_0_engines/memory/optimizer.py:53` | 单个记忆文件信息 | auxiliary |
| MemoryOptimizer | `src/common/L4_0_engines/memory/optimizer.py:178` | 记忆蒸馏优化管理器 | auxiliary |
| EpisodicMemory | `src/common/L4_1_models/cognitive/episodic_memory.py:71` | 情景记忆模块 | auxiliary |
| EpisodicMemoryManager | `src/common/L4_1_models/cognitive/episodic_memory.py:215` | 情景记忆管理器 | auxiliary |
| LearningManager | `src/common/L4_1_models/cognitive/arch/learning.py:18` | 学习管理器 | auxiliary |
| DeepLearningEngine | `src/common/L4_1_models/cognitive/deep/learning/engine.py:244` | 深度学习引擎 — 认知矩阵的感知协处理器 | auxiliary |

## 6. 世界模型/想象区（默认模式网络）

共 111 个相关类，以下为核心模型类：

| 类名 | 文件路径 | 功能描述 | 角色 |
|------|----------|----------|------|
| WorldModelCalibrationBridge | `src/common/L4_0_engines/world/model/calibration/bridge.py:42` | 世界模型校准桥 — EMMA 物理参数校准世界模型 | auxiliary |
| HierarchicalJEPAWorldModel | `src/common/L4_1_models/cognitive/jepa/world_model/hierarchical/world/model.py:18` | 分层JEPA世界模型 - 整合杨立昆架构与现有组件 | auxiliary |
| CausalWorldModel | `src/common/L4_1_models/world_model/component_set/cognitive/causal/reasoning.py:367` | 因果增强的世界模型 | auxiliary |
| WorldModelPreTrainer | `src/common/L4_1_models/world_model/component_set/cognitive/self/supervised/trainer.py:329` | 世界模型预训练器 - 综合训练接口 | auxiliary |
| WorldModelIntegrator | `src/common/L4_1_models/world_model/component_set/integration/ensemble/integrator.py:453` | 世界模型集成器 - 整合所有功能 | auxiliary |
| WorldModelFactory | `src/common/L4_1_models/world_model/core/factory.py:22` | 世界模型工厂类 | auxiliary |
| WorldModelBuilder | `src/common/L4_1_models/world_model/core/factory.py:94` | 世界模型构建器 | auxiliary |
| SimplifiedWorldModel | `src/common/L4_1_models/world_model/models/simplified_model.py:18` | 简化版世界模型 - PyTorch实现 | auxiliary |
| FastWorldModel | `src/common/L4_1_models/world_model/models/simplified_model.py:196` | 快速世界模型 - 推理优化版本 | auxiliary |
| VisionWorldModel | `src/common/L4_1_models/world_model/models/specialized.py:15` | 视觉世界模型 - 结合视觉处理和世界模型预测 | auxiliary |
| AlignedWorldModel | `src/common/L4_1_models/world_model/models/specialized.py:100` | 对齐世界模型 - 多模型一致性对齐 | auxiliary |
| PDEWorldModel | `src/common/L4_1_models/world_model/models/specialized.py:175` | PDE世界模型 - 连续物理场模拟 | auxiliary |
| UnifiedWorldModel | `src\common\L4_1_models\unified_model.py:15` | 统一世界模型 - 四层融合架构 | auxiliary |
| WorldModel | `src/common/L4_1_models/world_model/models/base.py <!-- 死路径治理核查 -->:15` | 基础世界模型 - 使用NumPy状态转换网络 | auxiliary |
| WorldModelMessage | `src/common/L4_1_models/world_model/models/closed/loop/world/model.py:34` | 标准化消息结构 | auxiliary |

## 7. 多模态融合区（颞顶联合）

共 86 个相关类，以下为核心模型类：

| 类名 | 文件路径 | 功能描述 | 角色 |
|------|----------|----------|------|
| MultimodalFusionGate | `src/common/L4_0_engines/language/multimodal/fusion/gate.py:47` | 可学习多模态注意力门控融合 | auxiliary |
| SubspaceIntegratedModel | `src/common/L4_1_models/neural/model/subspace/integration.py:24` | 子空间集成模型包装器 | auxiliary |
| MultiModelSubspaceFusion | `src/common/L4_1_models/neural/model/subspace/integration.py:80` | 多模型子空间融合器 | auxiliary |
| MultimodalFusion | `src/common/L4_1_models/multimodal/__init__.py:58` | 多模态融合器 | auxiliary |
| UnifiedMultimodalSystem | `src/common/L4_1_models/multimodal/__init__.py:208` | 统一多模态融合系统 | auxiliary |
| GraphFusionLayer | `src/common/L4_1_models/multimodal/concept/graph/fusion/graph/fusion.py:14` | 图神经网络融合层 | auxiliary |
| MindMapEnhancedFusion | `src/common/L4_1_models/multimodal/mind/map/enhanced/fusion.py:23` | 增强融合思维导图 | auxiliary |
| ModelEnsembleWithSubspace | `src/common/L4_1_models/neural/model/subspace/integration.py:185` | 基于通用子空间的模型集成 | auxiliary |
| FusionWeightConfig | `src/common/L4_1_models/core/fusion_weight.py:37` | FusionWeight 配置 - 通过配置文件驱动 | auxiliary |
| FusionWeight | `src/common/L4_1_models/core/fusion_weight.py:98` | 动态多模态融合权重计算器。 | auxiliary |
| AdaptiveFusionModulator | `src/common/L4_0_engines/research/sana/world/opt/world.py:319` | Sana adaLN-Single 自适应融合权重 — 替换固定权重 | auxiliary |
| PPVCtrlTiandaoBridge | `src/common/L4_1_models/multimodal/bridges/ppvctrl_bridge.py:639` | PP-VCtrl 到天道系统的集成桥接 | auxiliary |
| SemanticBridgeFusion | `src/common/L4_0_engines/knowledge/semantic/unified/semantic/bridge.py:415` | 将频率、概念、回路三个模态的向量融合为单一的条件向量。 | auxiliary |
| ChineseSemanticFusion | `src/common/L4_0_engines/language/chinese/semantic/fusion.py:69` | 中文多模态语义融合 — 顶层编排: 音+形+意+象→融合波值+概念收敛验证。 | auxiliary |
| MultiModalWorldModel | `src/common/L4_0_engines/language/multimodal/transformer.py:305` | 接收 [视觉256D + 音频256D + 语言256D] → 融合 → 预测下一帧 | auxiliary |

## 8. 执行控制区（前额叶）

共 41 个相关类，以下为核心模型类：

| 类名 | 文件路径 | 功能描述 | 角色 |
|------|----------|----------|------|
| CognitiveMoERouter | `src/common/L4_0_engines/infra/architecture/grafts.py:114` | 认知混合专家路由器 — 将155个认知模块视为MoE专家, 按激活强度路由 | core |
| GodelMetaPolicy | `src/common/L4_0_engines/research/godel/meta/policy.py:74` | Gödel 可学习元策略 — PPO 驱动的最优参数调整决策 | auxiliary |
| ReasoningEngine | `src/common/L4_0_engines/cognitive/reasoning/__init__.py:13` | 认知推理引擎 | auxiliary |
| SystemRouter | `src/common/L4_0_engines/knowledge/system_router.py:31` | 将所有 TiandaoSystem 能力暴露为统一 JSON 协议 | auxiliary |
| GrowthPolicyConfig | `src/common/L4_0_engines/research/manas/growth/policy.py:37` | GrowthPolicyConfig 类 | auxiliary |
| ManasGrowthPolicy | `src/common/L4_0_engines/research/manas/growth/policy.py:49` | ManasGrowthPolicy 类 | auxiliary |
| ModelRouterTaskType | `src/common/L4_1_models/base/routing/model_router.py:21` | 任务类型枚举 | auxiliary |
| ModelRouter | `src/common/L4_1_models/base/routing/model_router.py:34` | 模型分工路由器 | auxiliary |
| ModelPredictiveControl | `src/common/L4_1_models/world_model/component_set/cognitive/hierarchical/planner.py:135` | 模型预测控制（MPC）- 基于能量优化的规划 | auxiliary |
| DecisionEngine | `src/common/L4_0_engines/agents/auto/agent.py:140` | 决策引擎 — 可见操作，真实效果 | auxiliary |
| GödelDecisionEngine | `src/common/L4_0_engines/research/godel/agent/orchestrator.py:21` | 决策函数 f: 基于当前状态 (π, I, r, g) 决定下一步动作 | auxiliary |
| CausalReasoningModel | `src/common/L4_1_models/transformer/complete/training/system.py:85` | CausalReasoningModel 类 | auxiliary |
| ApprovalEngine | `src/common/L4_0_engines/agents/thor/engine.py:303` | ml-intern ApprovalPolicy — 审批策略引擎 | auxiliary |
| SystemResilience | `src/common/L4_0_engines/infra/resilience/system_resilience.py:235` | 系统韧性——串联完整性验证→降级评估→自动恢复的一站式入口 | auxiliary |
| CognitiveMoERouter | `src/common/L4_0_engines/infra/architecture/grafts.py:114` | 认知混合专家路由器 — 将155个认知模块视为MoE专家, 按激活强度路由 | core |

## 9. 语言区（布洛卡+韦尼克）

共 114 个相关类，以下为核心模型类：

| 类名 | 文件路径 | 功能描述 | 角色 |
|------|----------|----------|------|
| HermesTransformerBlock | `src/common/L4_1_models/transformer/variants/hermes.py:86` | Hermes Transformer块 | auxiliary |
| HermesTransformer | `src/common/L4_1_models/transformer/variants/hermes.py:105` | 完整的Hermes Transformer模型 | auxiliary |
| TransformerNLGResult | `src/common/L4_0_engines/cognitive/nlg/cognitive/transformer/nlg.py:136` | TransformerNLGResult 类 | auxiliary |
| AudioTransformerEncoder | `src/common/L4_0_engines/language/multimodal/transformer.py:58` | 原始音频 → FFT频谱 → 位置编码 → 4-head Transformer → 256D 音频嵌入 | encoder |
| VisualCNNTransformer | `src/common/L4_0_engines/language/multimodal/transformer.py:171` | CNN Backbone(ResNet-light) → Positional → 4-head Transformer | auxiliary |
| HermesEncoder | `src/common/L4_1_models/transformer/variants/hermes.py:128` | Hermes编码器 | encoder |
| HermesDecoder | `src/common/L4_1_models/transformer/variants/hermes.py:148` | Hermes解码器 | decoder |
| LanguageUnderstandingHub | `src/common/L4_1_models/transformer/variants/language_hub.py:50` | Transformer 语言理解中枢 | auxiliary |
| LanguageCognitionBridge | `src/common/L4_0_engines/cognitive/nlg/engine.py:554` | 语言→认知矩阵 统一桥接器。 | auxiliary |
| CognitiveConditionedDecoder | `src/common/L4_0_engines/cognitive/nlg/cognitive/transformer/nlg.py:156` | 认知条件解码器。 | decoder |
| LanguageProjector | `src/common/L4_0_engines/language/multimodal/transformer.py:283` | 将语言模型的末层隐藏态投影到 256D | auxiliary |
| AutoGLMPatternsEngine | `src/common/L4_0_engines/research/autoglm/engine.py:663` | Open-AutoGLM 核心模式整合 | auxiliary |
| AttnResTransformerLayer | `src/common/L4_1_models/attention/variants/transformer.py:21` | 集成AttnRes的Transformer层 | auxiliary |
| AttnResTransformer | `src/common/L4_1_models/attention/variants/transformer.py:56` | 集成AttnRes的Transformer模型 | auxiliary |
| CognitiveLanguageGenerator | `src/common/L4_1_models/cognitive/language/generator.py:48` | 认知语言生成器 — 从内部认知状态到自然语言的完整编排 | core |

## 10. 运动输出区（运动皮层）

共 52 个相关类，以下为核心模型类：

| 类名 | 文件路径 | 功能描述 | 角色 |
|------|----------|----------|------|
| VLASystem | `src/common/L4_1_models/cognitive/vla/system.py:14` | VLA系统主类 - Vision-Language-Action动态实时视觉推理系统 | auxiliary |
| HybridVLASystem | `src/common/L4_0_engines/hardware/snn/action/generator.py:243` | 混合VLA系统 - 云端视觉理解 + SNN动作生成 | auxiliary |
| EnhancedVLACircuitFusion | `src/common/L4_1_models/cognitive/vla/circuit_fusion.py:15` | 增强版VLA与回路神经网络融合模型 (STUB) | auxiliary |
| HybridVLASystem | `src\common\L4_1_models\snn\component_set\variants\npu_vla.py:95` | 混合VLA系统 - 云端视觉理解 + NPU/CPU SNN动作生成 | auxiliary |
| ExecutionEngine | `src/common/L4_0_engines/stc/engine/execution_engine.py:38` | 执行引擎 | auxiliary |
| VLAProcessorMixin | `src/common/L4_1_models/cognitive/vla/core.py:147` | VLAProcessorMixin 类 | auxiliary |
| UnifiedVLAModel | `src/common/L4_1_models/cognitive/vla/core.py:227` | UnifiedVLAModel 类 | auxiliary |
| LearningEnabledHybridVLA | `src\common\L4_1_models\snn\component_set\variants\integrated_systems.py:210` | 集成实时学习的混合VLA系统 | auxiliary |
| NetworkOutputAdapter | `src/common/L4_0_engines/infra/output/unified/output/pipeline.py:264` | 网络请求适配器 | auxiliary |
| VMFileSystem | `src/common/L4_0_engines/desktop/manus/cloud/vm/agent.py:54` | VMFileSystem 类 | auxiliary |
| ModelDetector | `src/common/L4_0_engines/infra/extraction/detector.py:12` | ModelDetector 类 | auxiliary |
| ManoPatternsEngine | `src/common/L4_0_engines/desktop/mano/engine.py:631` | Mano-P 核心模式整合 — Think-Act-Verify + 双向验证 + 闭环反馈 | auxiliary |
| ManusExecutionAuditor | `src/common/L4_0_engines/cognitive/auditor/manus/execution/auditor.py:90` | ManusExecutionAuditor 类 | auxiliary |
| ActionExecutor | `src/common/L4_1_models/neural/special/motor_cortex.py:236` | 运动执行器: 执行 MotorCortex 输出的命令并返回结果。 | auxiliary |
| ActionExecutorAdapter | `src/common/L4_0_engines/pipelines/infra/adapters.py:61` | 管道 action_executor 适配器 → system_orchestrator + unified_outpu | auxiliary |

## 11. 神经元基础（皮层微柱）

共 41 个相关类，以下为核心模型类：

| 类名 | 文件路径 | 功能描述 | 角色 |
|------|----------|----------|------|
| LIFNeuronArray | `src\common\L4_1_models\snn\component_set\variants\lif_neurons.py:5` | LIFNeuronArray 类 | auxiliary |
| AdaptiveLIFNeuron | `src\common\L4_1_models\snn\component_set\variants\lif_neurons.py:57` | AdaptiveLIFNeuron 类 | auxiliary |
| LIFNeuron | `src\common\L4_1_models\snn\component_set\variants\lif_neurons.py:126` | LIFNeuron 类 | auxiliary |
| NeuronLifecycleManager | `src\common\L4_1_models\snn\component_set\variants\neuron_lifecycle.py:102` | 神经元生命周期管理器（继承自通用生命周期管理器） | auxiliary |
| SpikingNeuralNetwork | `src/common/L4_1_models/snn/spiking/neural/network.py:12` | 脉冲神经网络类 | auxiliary |
| LIFNeuron | `src/common/L4_1_models/neural/resource/based/snn.py:13` | LIF脉冲神经元 | auxiliary |
| STDPLearningRule | `src/common/L4_1_models/neural/learning/stdp.py:13` | STDP学习规则 | auxiliary |
| STDPNetwork | `src/common/L4_1_models/neural/learning/stdp.py:161` | STDP网络 | auxiliary |
| LiquidNeuronODE | `src/common/L4_1_models/neural/liquid/neuron/ode.py:120` | 液态时间常数神经网络 — 对标 EMMA LTC | auxiliary |
| NeuronState | `src\common\L4_1_models\snn\component_set\variants\neuron_lifecycle.py:13` | 神经元状态枚举（向后兼容） | auxiliary |
| NumPyLIFNeuron | `src\common\L4_1_models\snn\component_set\variants\numpy_snn.py:6` | 纯NumPy实现的LIF神经元 - 专为CPU高速运行优化 | auxiliary |
| SimpleQuantumNeuron | `src/common/L4_1_models/neural/quantum/neuron/simple.py:13` | 简化量子神经元 | auxiliary |
| QuantumNeuron | `src/common/L4_1_models/neural/special/quantum_neuron.py:13` | 量子神经元 | auxiliary |
| QuantumNeuralNetwork | `src/common/L4_1_models/neural/special/quantum_neuron.py:99` | 量子神经网络 | auxiliary |
| QuantumInspiredNeuron | `src/common/L4_1_models/neural/special/quantum_neuron.py:169` | 量子启发神经元 | auxiliary |

## 12. 液态计算（皮层微回路）

共 8 个相关类，以下为核心模型类：

| 类名 | 文件路径 | 功能描述 | 角色 |
|------|----------|----------|------|
| LiquidCoordinationEngine | `src\common\L4_1_models\liquid\variants\coordination.py:13` | 液态协调引擎 | auxiliary |
| HorizontalLiquidNeurons | `src\common\L4_1_models\liquid\variants\horizontal.py:11` | 水平液态神经元 | auxiliary |
| VerticalLiquidNeurons | `src\common\L4_1_models\liquid\variants\vertical.py:26` | 垂直液态神经元 | auxiliary |
| LiquidNeuralBridge | `src/common/L4_0_engines/research/liquid/bridge.py:64` | 液态神经桥接器 | auxiliary |
| LiquidCoordinationEngine | `src\common\L4_1_models\liquid\variants\coordination.py:13` | 液态协调引擎 | auxiliary |
| HorizontalLiquidNeurons | `src\common\L4_1_models\liquid\variants\horizontal.py:11` | 水平液态神经元 | auxiliary |
| VerticalLiquidNeurons | `src\common\L4_1_models\liquid\variants\vertical.py:26` | 垂直液态神经元 | auxiliary |
| EnhancedLiquidMixin | `src/common/L4_1_models/neural/unified/matrix/storage/liquid/optimizer.py:11` | 增强液态神经元综合 | auxiliary |
| ReservoirBuffer | `src/common/L4_1_models/reinforcement_learning/buffer.py:342` | 蓄水池采样缓冲区 — 数据流采样 | auxiliary |
| LTCCouplingUnit | `src/common/L4_0_engines/research/liquid/coupling.py:67` | 单个液态耦合单元 — 控制一对模块间的连接强度 | auxiliary |
| DynamicTopology | `src/common/L4_0_engines/research/liquid/topology.py:71` | STDP驱动的动态连接拓扑 | auxiliary |

## 13. 强化学习（基底神经节）

共 12 个相关类，以下为核心模型类：

| 类名 | 文件路径 | 功能描述 | 角色 |
|------|----------|----------|------|
| UnifiedRLSystem | `src/common/L4_1_models/reinforcement_learning/unified_rl.py:66` | 统一强化学习系统 | auxiliary |
| IntrinsicRewardSystem | `src/common/L4_1_models/reinforcement_learning/motivation/intrinsic_reward.py:232` | 内在动机奖励系统 — 多种内在奖励的加权组合 | auxiliary |
| UnifiedRLConfig | `src/common/L4_1_models/reinforcement_learning/unified_rl.py:41` | 统一强化学习配置 | auxiliary |
| PolicyGradientAgent | `src/common/L4_1_models/reinforcement_learning/algorithms/agents.py:129` | PolicyGradientAgent 类 | auxiliary |
| DopamineRewardSystem | `src/common/L4_1_models/neural/brain_core.py:490` | 腹侧被盖区 (VTA) + 多巴胺通路: 奖励预测误差驱动学习。 | auxiliary |
| ActorCriticNetwork | `src/common/L4_1_models/reinforcement_learning/algorithms/policy_optimization.py:55` | Actor-Critic 共享骨干网络 (numpy 实现) | auxiliary |
| InverseDynamicsModel | `src/common/L4_1_models/reinforcement_learning/motivation/intrinsic_reward.py:43` | 逆动力学模型 — 预测给定状态对之间的动作 | auxiliary |
| ForwardDynamicsModel | `src/common/L4_1_models/reinforcement_learning/motivation/intrinsic_reward.py:128` | 前向动力学模型 — 预测给定状态和动作的下一状态特征 | auxiliary |
| UnifiedRLSystem | `src/common/L4_1_models/reinforcement_learning/unified_rl.py:66` | 统一强化学习系统 | auxiliary |
| IntrinsicRewardSystem | `src/common/L4_1_models/reinforcement_learning/motivation/intrinsic_reward.py:232` | 内在动机奖励系统 — 多种内在奖励的加权组合 | auxiliary |
| UnifiedRLConfig | `src/common/L4_1_models/reinforcement_learning/unified_rl.py:41` | 统一强化学习配置 | auxiliary |
| PolicyGradientAgent | `src/common/L4_1_models/reinforcement_learning/algorithms/agents.py:129` | PolicyGradientAgent 类 | auxiliary |
| PPOAgent | `src/common/L4_1_models/reinforcement_learning/algorithms/policy_optimization.py:147` | PPO-Clip 算法 (Proximal Policy Optimization) | auxiliary |
| DopamineRewardSystem | `src/common/L4_1_models/neural/brain_core.py:490` | 腹侧被盖区 (VTA) + 多巴胺通路: 奖励预测误差驱动学习。 | auxiliary |
| SubgoalDiscovery | `src/common/L4_1_models/reinforcement_learning/hierarchical_rl.py:50` | 子目标发现 — 基于状态聚类和访问频率 | auxiliary |

## 14. 知识/记忆（海马+新皮层）

共 48 个相关类，以下为核心模型类：

| 类名 | 文件路径 | 功能描述 | 角色 |
|------|----------|----------|------|
| ConceptKnowledgeEncoder | `src/common/L4_0_engines/knowledge/semantic/unified/semantic/bridge.py:164` | 将知识图谱中当前激活的概念编码为 d_model 维语义向量。 | encoder |
| GraphMemoryPlanner | `src/common/L4_0_engines/knowledge/graph/executor.py:63` | ggml_gallocr 等价物 — 基于引用计数的图内存管理器 | auxiliary |
| GraphEngine | `src/common/L4_1_models/cognitive/engine/graph.py:72` | 统一图引擎 — 整合 KnowledgeGraph + CausalGraph + ConceptEmbedding | auxiliary |
| MemoryBlock | `src/common/L4_0_engines/knowledge/graph/executor.py:44` | 内存块 — ggml 张量的等价表示 | auxiliary |
| SourceAwareMemoryStore | `src/common/L4_0_engines/knowledge/source/aware/memory/store.py:20` | SourceAwareMemoryStore 类 | auxiliary |
| ConceptLanguageBridge | `src/common/L4_0_engines/cognitive/integrations/bridges/concept/wave.py:244` | 波值→自然语言桥接 — 波值作为条件调制，不做"解析" | auxiliary |
| LlamaPatternsEngine | `src/common/L4_0_engines/knowledge/graph/executor.py:639` | llama.cpp 核心模式整合 — 图执行 + 采样 + 精度 | auxiliary |
| KnowledgeFusion | `src/common/L4_0_engines/knowledge/kg/self/builder/knowledge.py:200` | 知识融合 — 置信度累积、冲突检测、时间衰减 | auxiliary |
| ConceptHardeningEngine | `src/common/L4_1_models/cognitive/concept/hardening.py:404` | ConceptHardeningEngine 类 | auxiliary |
| KnowledgeTransferEngine | `src/common/L4_1_models/neural/subspace/universal.py:149` | 知识迁移引擎 - 实现跨模型知识迁移 | auxiliary |
| ConceptKnowledgeEncoder | `src/common/L4_0_engines/knowledge/semantic/unified/semantic/bridge.py:164` | 将知识图谱中当前激活的概念编码为 d_model 维语义向量。 | encoder |
| GraphMemoryPlanner | `src/common/L4_0_engines/knowledge/graph/executor.py:63` | ggml_gallocr 等价物 — 基于引用计数的图内存管理器 | auxiliary |
| GraphEngine | `src/common/L4_1_models/cognitive/engine/graph.py:72` | 统一图引擎 — 整合 KnowledgeGraph + CausalGraph + ConceptEmbedding | auxiliary |
| ConceptGraphIntegration | `src/common/L4_1_models/multimodal/concept/graph/integration.py:12` | 概念图集成层:连接MindMap和Transformer的桥梁 | auxiliary |
| GraphSearcher | `src/common/L4_1_models/cognitive/codegraph/context.py:112` | CodeGraph 风格混合搜索引擎 | auxiliary |

## 15. 元认知/意识（前额叶+丘脑）

共 63 个相关类，以下为核心模型类：

| 类名 | 文件路径 | 功能描述 | 角色 |
|------|----------|----------|------|
| RecursiveSelfModel | `src/common/L4_0_engines/cognitive/metacognition/introspector.py:98` | 二阶自我模型: 不仅记录自评结果，还记录"为什么这样评价自己"的证据链。 | auxiliary |
| RecursiveConsciousnessCore | `src/common/L4_1_models/cognitive/cognition.py:16` | 回光立镜递归认知核心 - 实现五层存在架构和四神模型 | core |
| AvatarOverlay | `src/common/L4_0_engines/vision/visual/hud/avatar_overlay.py:35` | 虚拟屏虚拟形象叠加层 | auxiliary |
| ReflectionEngine | `src/common/L4_1_models/transformer/reflection/closed/loop.py:59` | 反思引擎 | auxiliary |
| ImprovedReflectionEngine | `src/common/L4_1_models/transformer/final/optimized/attention.py:149` | ImprovedReflectionEngine 类 | auxiliary |
| MockReflectionEngine | `src/common/L4_1_models/transformer/cognitive/system/with/transformer.py:277` | 模拟反思引擎 | auxiliary |
| ImprovedReflectionEngine | `src/common/L4_1_models/transformer/final/optimized/attention.py:293` | ImprovedReflectionEngine 类 | auxiliary |
| SelfOrganizingSystem | `src/common/L4_0_engines/evolution/self_evolving/self/evolving/pipeline.py:293` | 不固定的系统管道 — 按硬件 + Born 分布动态决定哪些管道运行。 | auxiliary |
| SelfMigrationEngine | `src/common/L4_0_engines/evolution/self_improve/self/optimizing/hal.py:550` | 自迁移引擎 — 环境变化检测→重探测→元学习预测→GA验证→热应用 | auxiliary |
| MetaCognitionIntrospector | `src/common/L4_0_engines/cognitive/metacognition/introspector.py:222` | 系统看自己的唯一入口。 | auxiliary |
| RecursiveSelfModel | `src/common/L4_0_engines/cognitive/metacognition/introspector.py:98` | 二阶自我模型: 不仅记录自评结果，还记录"为什么这样评价自己"的证据链。 | auxiliary |
| RecursiveConsciousnessCore | `src/common/L4_1_models/cognitive/cognition.py:16` | 回光立镜递归认知核心 - 实现五层存在架构和四神模型 | core |
| RecursiveSelfImprover | `src/common/L4_1_models/cognitive/recursive/self/improver.py:111` | 递归自我改进器 — loop_verify 层核心模块 | auxiliary |
| BaseConsciousness | `src/common/L4_0_engines/cognitive/consciousness/base.py:9` | 意识流统一抽象基类 | auxiliary |
| ConsciousnessClock | `src/common/L4_0_engines/cognitive/consciousness/variants/continuity.py:85` | 全局唯一单调递增滴答计数器。 | auxiliary |

## 未分类模型

共 258 个未分类类，以下为代表性类：

| 类名 | 文件路径 | 功能描述 | 角色 |
|------|----------|----------|------|
| ScreenRegion | `src/common/L4_0_engines/agents/auto/agent.py:42` | 屏幕区域 — 用于分块分析 | auxiliary |
| ScreenAnalysis | `src/common/L4_0_engines/agents/auto/agent.py:63` | 屏幕分析结果 — 模型对当前画面的理解 | auxiliary |
| AutoAgent | `src/common/L4_0_engines/agents/auto/agent.py:228` | 自主代理 — 无人工干预，模型自行探索桌面并学习 | auxiliary |
| OllamaReasoner | `src/common/L4_0_engines/agents/reasoners/ollama_reasoner.py:22` | Ollama 本地 HTTP 服务推理器(外部模型) | auxiliary |
| StubReasoner | `src/common/L4_0_engines/agents/reasoners/stub_reasoner.py:17` | 确定性桩推理器 | auxiliary |
| ToolCallSignature | `src/common/L4_0_engines/agents/thor/engine.py:156` | ml-intern ToolCallSignature — 工具调用指纹 | auxiliary |
| DoomLoopDetector | `src/common/L4_0_engines/agents/thor/engine.py:168` | ml-intern doom_loop 检测器 — 归一化哈希 + 重复模式识别 | auxiliary |
| DualUploader | `src/common/L4_0_engines/agents/thor/engine.py:581` | ml-intern SessionUploader — 轨迹双重持久化 | auxiliary |
| EventBroadcasterBase | `src/common/L4_0_engines/agents/thor/engine.py:685` | ml-intern EventBroadcaster — SSE流式事件广播 | auxiliary |
| AgentThor | `src/common/L4_0_engines/agents/thor/engine.py:757` | ml-intern 核心模式整合 — 路由+检测+审批+压缩+广播+上传 | auxiliary |
| TiandaoHUD | `src/common/L4_0_engines/desktop/tiandao_hud.py <!-- 死路径治理核查 -->:40` | 终端实时启动仪表盘 | auxiliary |
| VirtualDesktopBackend | `src/common/L4_0_engines/desktop/virtual_desktop.py:44` | VirtualDesktopBackend 类 | auxiliary |
| VirtualBrowser | `src/common/L4_0_engines/desktop/virtual_desktop.py:680` | 在虚拟桌面内运行 Chromium 浏览器，使用 playwright 控制。 | auxiliary |
| ThinkActVerifyLoop | `src/common/L4_0_engines/desktop/mano/engine.py:71` | Mano-P Think-Act-Verify 循环 — 认知决策的三步闭环 | auxiliary |
| EdgeQuantAdapter | `src/common/L4_0_engines/desktop/mano/engine.py:508` | Mano-P Cider 边端量化适配器 — W8A8/W4A8激活量化 | auxiliary |
| BaseService | `src/common/L4_0_engines/desktop/services/base_service.py:71` | 统一服务适配器基类 | auxiliary |
| ResultCache | `src/common/L4_0_engines/desktop/services/cache.py:41` | 请求结果缓存 | auxiliary |
| ConnectionPool | `src/common/L4_0_engines/desktop/services/cache.py:177` | 连接池管理 | auxiliary |
| AsyncResourceManager | `src/common/L4_0_engines/desktop/services/cache.py:297` | 异步资源管理器 | auxiliary |
| ServiceManager | `src/common/L4_0_engines/desktop/services/manager.py:18` | 服务管理器类 | auxiliary |

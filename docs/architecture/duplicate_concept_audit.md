# 重复概念归一化审计台账

> 由 `scripts/duplicate_concept_audit.py` 只读扫描生成，请勿手改。
> 角色：base=基础/抽象/混入；wrapper=桥接/工厂/网关；external_backend=外部后端；
> test_stub=测试桩；variant=具体变体。引用数=该类在 src/tests/configs 中被引用的文件数。

归一化原则：每个概念指定唯一权威 base（active），其余 base 标记 deprecated 并逐步并入；
**纳入审计的类总数：683**

变体差异走配置（composed components），不再新建类；test_stub 迁入 tests；外部后端统一走适配接口。

## WorldModel（60 个类）

| 类名 | 角色 | 引用文件数 | 路径 | 处置建议 |
|---|---|---|---|---|
| AbstractWorldModel | base | 6 | src\common\L3_0_base\base\world\model.py | **deprecated** 协议标记 ABC（#69，子类化告警；不再派生） |
| BaseWorldModel | base | 30 | src\common\L3_0_base\base\world\model.py | **权威 active**（#69 唯一具体基类，已补 IWorldModel 协议面 simulate/get_prediction_horizon） |
| HierarchicalJEPAWorldModelTrainableMixin | base | 2 | src\common\L4_1_models\cognitive\jepa\world_model\hierarchical\world\jepa_world_model_trainable_mixin.py | **deprecated** 兼容适配 Mixin（#69，子类化告警；JEPA 专用 train_step 暂留） |
| IWorldModel | base | 18 | src\common\L3_0_base\base\model\interface.py | **deprecated** 纯协议标记 ABC（#69，保留供 isinstance 路由；子类化告警，不立平行具体基类） |
| RepresentationWorldModelCore | base | 5 | src\common\L4_1_models\world_model\models\repr\world\model.py | **deprecated** 兼容遗留核心（#69，NumPy 多头；后端/API 与权威不兼容，暂不可别名） |
| WorldModelBase | base | 9 | src\common\L4_1_models\world_model\core\base_model.py | **deprecated** 兼容遗留实现（#69，独立 GRU；API 与权威不兼容，实例化告警） |
| WorldModelMixin | base | 6 | src\common\L4_1_models\cognitive\unified\world\model_pkg\world_core.py | **deprecated** 兼容遗留 Mixin（#69，init_world/子类化告警） |
| KanWorldModelBackend | external_backend | 6 | src\common\L4_0_engines\cognitive\world_model_kan.py | 统一适配接口 |
| NvidiaWorldModelCore | external_backend | 9 | src\common\L4_0_engines\plugins\nvidia\world\model.py | 统一适配接口 |
| NvidiaWorldModelPlugin | external_backend | 5 | src\common\L4_0_engines\plugins\nvidia\world\model.py | 统一适配接口 |
| OSSWorldModel | external_backend | 2 | src\common\L2_0_tools\communication\networking\oss_connector.py | 统一适配接口 |
| PixelWorldModelBackend | external_backend | 4 | src\common\L4_0_engines\cognitive\world_model_pixel_backend.py | 统一适配接口 |
| SanaWorldModelOptimizer | external_backend | 7 | src\common\L4_0_engines\research\sana\world\opt\optimizer.py | 统一适配接口 |
| MockWorldModel | test_stub | 4 | src\common\L4_1_models\transformer\cognitive\system\with\transformer.py | 迁入 tests |
| StubWorldModelModelRegistry | test_stub | 1 | src\common\L4_1_models\base\registry\model_registry.py | 迁入 tests |
| StubWorldModelWorld | test_stub | 6 | src\common\L4_0_engines\vision\factory.py | 迁入 tests |
| AlignedWorldModel | variant | 4 | src\common\L4_1_models\world_model\models\specialized.py | 变体配置化 |
| CausalWorldModel | variant | 3 | src\common\L4_1_models\components\cognitive\causal\reasoning.py | 变体配置化 |
| ClosedLoopWorldModel | variant | 9 | src\common\L4_1_models\world_model\models\closed\loop\world\model.py | 变体配置化 |
| HierarchicalJEPAWorldModel | variant | 16 | src\common\L4_1_models\cognitive\jepa\world_model\hierarchical\world\model.py | 变体配置化 |
| LightweightWorldModel | variant | 7 | src\common\L3_0_base\models_cognitive\world_model\simplified.py | 变体配置化 |
| MultiHypothesisWorldModel | variant | 12 | src\common\L4_1_models\world_model\multi_hypothesis.py | 变体配置化 |
| MultiModalWorldModel | variant | 6 | src\common\L4_0_engines\language\multimodal\transformer.py | 变体配置化 |
| PDEWorldModelPDE | variant | 4 | src\common\L4_1_models\cognitive\engine\pde.py | 变体配置化 |
| PEFieldWorldModel | variant | 6 | src\common\L4_1_models\world_model\pe\field\world\model.py | 变体配置化 |
| PhysicsPDEWorldModel | variant | 3 | src\common\L4_1_models\world_model\models\specialized.py | 变体配置化 |
| PixelWorldModelComponent | variant | 9 | src\common\L4_0_engines\training\whole_brain\pixel_world_model.py | 变体配置化 |
| SimplifiedWorldModel | variant | 22 | src\common\L3_0_base\models_cognitive\world_model\simplified.py | 变体配置化 |
| UnifiedWorldModel | variant | 31 | src\common\L4_1_models\world_model\models\unified.py | 变体配置化 |
| UnifiedWorldModelEnhanced | variant | 10 | src\common\L3_0_base\models_cognitive\world_model\unified.py | 变体配置化 |
| VisionWorldModel | variant | 8 | src\common\L4_1_models\vision\generative\vision_trainable_mixin.py | 变体配置化 |
| VisionWorldModel | variant | 9 | src\common\L4_1_models\world_model\models\specialized.py | 变体配置化 |
| WorldModelAccelerator | variant | 5 | src\common\L2_0_tools\training\optimization\engine.py | 变体配置化 |
| WorldModelConfig | variant | 18 | src\common\L3_0_base\base\world\model.py | 变体配置化 |
| WorldModelInterface | variant | 4 | src\common\L3_0_base\models_cognitive\functional\interface.py | 变体配置化 |
| WorldModelKalmanFilter | variant | 6 | src\common\L4_0_engines\cognitive\world_model_kalman.py | 变体配置化 |
| WorldModelMessage | variant | 5 | src\common\L1_0_definitions\types\world_model\closed_loop_message_types.py | 变体配置化 |
| WorldModelObservation | variant | 12 | src\common\L3_0_base\base\world\model.py | 变体配置化 |
| WorldModelOutput | variant | 5 | src\common\L1_0_definitions\types\multimodal\transformer_types.py | 变体配置化 |
| WorldModelPreTrainer | variant | 4 | src\common\L4_1_models\components\cognitive\self\supervised\trainer.py | 变体配置化 |
| WorldModelPrediction | variant | 16 | src\common\L3_0_base\base\world\model.py | 变体配置化 |
| WorldModelRegionSpec | variant | 2 | src\common\L4_0_engines\hardware\whole_brain_auto_scaling.py | 变体配置化 |
| WorldModelSequenceInjector | variant | 5 | src\common\L4_1_models\cognitive\video\stream\processor.py | 变体配置化 |
| WorldModelSimulator | variant | 8 | src\common\L1_0_definitions\types\world_model\lecun_types.py | 变体配置化 |
| WorldModelState | variant | 23 | src\common\L3_0_base\base\world\model.py | 变体配置化 |
| WorldModelState | variant | 23 | src\common\L1_0_definitions\types\world\model\types.py | 变体配置化 |
| WorldModelTrainHook | variant | 7 | src\common\L4_0_engines\cognitive\world_model_train.py | 变体配置化 |
| WorldModelTrainingResult | variant | 5 | src\common\L3_0_base\base\world\model.py | 变体配置化 |
| WorldModelTypes | variant | 2 | src\common\L1_0_definitions\types\world_model\closed_loop_types.py | 变体配置化 |
| WorldModelVariant | variant | 4 | src\common\L1_0_definitions\types\world\model\variant.py | 变体配置化 |
| WorldModelWithVision | variant | 1 | src\common\L4_1_models\vision\generative\vision_generation_mixin.py | 变体配置化 |
| _RuleWorldModel | variant | 5 | src\common\L4_0_engines\cognitive\world_model_gateway.py | 变体配置化 |
| WorldModelBuilder | wrapper | 5 | src\common\L4_1_models\world_model\core\factory.py | 评估套娃、可配置化 |
| WorldModelCalibrationBridge | wrapper | 8 | src\common\L4_0_engines\vision\calibration\bridge.py | 评估套娃、可配置化 |
| WorldModelDictWrapper | wrapper | 4 | src\common\L4_0_engines\pipelines\infra\adapters.py | 评估套娃、可配置化 |
| WorldModelFactoryWorldModel | wrapper | 5 | src\common\L4_1_models\world_model\core\factory.py | 评估套娃、可配置化 |
| WorldModelGateway | wrapper | 19 | src\common\L4_0_engines\cognitive\world_model_gateway.py | 评估套娃、可配置化 |
| WorldModelIntegrator | wrapper | 6 | src\common\L4_1_models\components\integration\ensemble\integrator.py | 评估套娃、可配置化 |
| WorldModelRuntimeBridge | wrapper | 8 | src\common\L4_0_engines\cognitive\world_model_runtime.py | 评估套娃、可配置化 |
| _WorldModelBridge | wrapper | 3 | src\common\L4_0_engines\pipelines\infra\scheduler.py | 评估套娃、可配置化 |

### #69 WorldModel base 归一化落地记录（2026-12-01）

- **权威（active）**：`BaseWorldModel`（`L3_0_base/base/world/model.py`），唯一可继承的具体世界模型基类；本次为其补齐 `IWorldModel` 协议面方法 `simulate` / `get_prediction_horizon`（`predict` / `get_status` 既有），未新增任何网络参数，`state_dict` 键名/形状不变。
- **deprecated 兼容层（6 个，文件全部保留，导入路径向后兼容）**：
  1. `IWorldModel`（`base/model/interface.py`）：纯协议 ABC，非竞争实现。因外部后端 `NvidiaWorldModelPlugin`、工厂/编排器 `isinstance` 路由依赖该协议，不能改为指向 `BaseWorldModel` 的别名；保留为 deprecated 协议标记，子类化发 `DeprecationWarning`。其继承自通用 `IModel` 的 `forward/process/shutdown` 服务风格面不在 #69 范围。
  2. `AbstractWorldModel`（`base/world/model.py`）：纯协议 ABC，子类化告警；其 `learn/get_state/set_state` 有状态服务语义权威基类未实现，需在具体变体组合，不另立平行抽象基类。
  3. `WorldModelBase`（`world_model/core/base_model.py`）：独立可训练 GRU 实现，构造签名与 `forward` 返回元组均与权威不同，无法简单别名；保留为 deprecated 兼容遗留实现，实例化告警。
  4. `WorldModelMixin`（`cognitive/unified/world/model_pkg/world_core.py`）：NumPy 噪声+EMA 伪预测 Mixin，`init_world`/子类化告警。已知遗留：其引用的 `WorldModelState.INITIALIZING/RUNNING/STOPPED` 枚举成员在类型迁移后已不存在，活实例化有 `AttributeError` 风险，待后续 legacy 类型清理任务处理（不在 #69 范围）。
  5. `RepresentationWorldModelCore`（`world_model/models/repr/world/model.py`）：NumPy 多头表征预测核心，后端（手写权重 vs torch `nn.Module`）、API（`ReprPrediction` / npz 持久化）与权威不兼容，暂不可别名；实例化告警。其多头表征预测侧面后续应下沉为权威基类装配的 Encoder/Fusion 组件（另立任务，本任务未新建类）。
  6. `HierarchicalJEPAWorldModelTrainableMixin`（`cognitive/jepa/.../jepa_world_model_trainable_mixin.py`）：JEPA 变体的可训练协议适配 Mixin，因 JEPA 专用 `train_step` 损失与权威不同而暂留；子类化告警。
- **批次**：批次 1（窄引用叶子）= JEPA TrainableMixin、AbstractWorldModel、WorldModelMixin；批次 2 = RepresentationWorldModelCore、WorldModelBase；批次 3 = IWorldModel 协议标记 + BaseWorldModel 协议面补齐。每批后跑对应 characterization 测试。
- **验证**：新增 `tests/test_world_model_normalization.py` 13 项全绿；civic 闭环 27 passed；`test_smoke.py` + `test_system_classes_smoke.py` 741 passed；`test_imports`/`test_world_model`/`test_models_unified`/`test_multi_hypothesis` 合计 20 passed、10 skipped；speaker/audio 窄链 16 passed。审计快照 diff：WARNING 74、ERROR 32 均无新增（仅 6 条 INFO 行号随插入平移）。
- **边界**：未触碰 #70（Mock/Stub 迁移）、#71（外部后端收口）；变体差异未新建类。

## Consciousness（62 个类）

| 类名 | 角色 | 引用文件数 | 路径 | 处置建议 |
|---|---|---|---|---|
| BaseConsciousness | base | 6 | src\common\L3_0_base\cognitive\consciousness\base_consciousness.py | 候选权威/并入 deprecated |
| ConsciousnessFeedbackMixin | base | 2 | src\common\L4_1_models\matrix\consciousness_feedback_mixin.py | 候选权威/并入 deprecated |
| ConsciousnessGeometryMixin | base | 1 | src\common\L4_1_models\hilbert\consciousness_geometry_mixin.py | 候选权威/并入 deprecated |
| ConsciousnessModulatedMixin | base | 6 | src\common\L3_0_base\base\consciousness\modulated.py | 候选权威/并入 deprecated |
| ConsciousnessSyncMetricsMixin | base | 2 | src\common\L4_0_engines\cognitive\consciousness\variants\consciousness_sync_metrics.py | 候选权威/并入 deprecated |
| MatrixE2EConsciousnessMixin | base | 1 | src\common\L4_1_models\matrix\matrix_e2e_consciousness_mixin.py | 候选权威/并入 deprecated |
| RecursiveConsciousnessCore | base | 14 | src\common\L4_1_models\cognitive\cognition.py | 候选权威/并入 deprecated |
| TemporalConsciousnessMixin | base | 4 | src\common\L4_0_engines\cognitive\perception\video\understanding\temporal.py | 候选权威/并入 deprecated |
| MockConsciousnessMatrix | test_stub | 8 | src\common\L4_1_models\transformer\cognitive\system\with\transformer.py | 迁入 tests |
| _DummyConsciousnessMetrics | test_stub | 3 | src\common\L4_0_engines\cognitive\consciousness\variants\daemon.py | 迁入 tests |
| AudioConsciousnessTrainer | variant | 3 | src\common\L4_0_engines\cognitive\consciousness\audio\consciousness\trainer.py | 变体配置化 |
| CognitiveConsciousnessMatrix | variant | 34 | src\common\L3_0_base\models_cognitive\cognitive\execution_loop.py | 变体配置化 |
| ConsciousnessAwareAttention | variant | 2 | src\common\L4_1_models\transformer\variants\consciousness_gate.py | 变体配置化 |
| ConsciousnessCausalProbe | variant | 6 | src\common\L4_0_engines\cognitive\consciousness_causal_probe.py | 变体配置化 |
| ConsciousnessClock | variant | 11 | src\common\L4_0_engines\cognitive\consciousness\variants\continuity.py | 变体配置化 |
| ConsciousnessContinuityOrchestrator | variant | 13 | src\common\L4_0_engines\cognitive\consciousness\variants\continuity.py | 变体配置化 |
| ConsciousnessConvergenceMonitor | variant | 7 | src\common\L4_0_engines\cognitive\consciousness\variants\convergence.py | 变体配置化 |
| ConsciousnessCriterion | variant | 3 | src\common\L3_0_base\base\consciousness\proof.py | 变体配置化 |
| ConsciousnessDaemon | variant | 13 | src\common\L4_0_engines\cognitive\consciousness\variants\daemon.py | 变体配置化 |
| ConsciousnessEnsemble | variant | 7 | src\common\L4_0_engines\cognitive\consciousness\variants\ensemble.py | 变体配置化 |
| ConsciousnessEvolutionSmoother | variant | 6 | src\common\L4_0_engines\cognitive\consciousness_evolution.py | 变体配置化 |
| ConsciousnessField | variant | 7 | src\common\L3_0_base\base\consciousness\field.py | 变体配置化 |
| ConsciousnessFieldState | variant | 3 | src\common\L3_0_base\base\consciousness\field.py | 变体配置化 |
| ConsciousnessGateL424 | variant | 4 | src\common\L4_1_models\transformer\variants\consciousness_gate.py | 变体配置化 |
| ConsciousnessGateL452 | variant | 5 | src\common\L4_1_models\cognitive\consciousness_gateway\gate.py | 变体配置化 |
| ConsciousnessGateOrchestrator | variant | 9 | src\common\L5_2_services\orchestrators\consciousness_gate\orchestrator.py | 变体配置化 |
| ConsciousnessGatingLoss | variant | 4 | src\common\L4_0_engines\training\strategies\loss_components\consciousness_gating.py | 变体配置化 |
| ConsciousnessLayer | variant | 2 | src\whole_brain\consciousness\__init__.py | 变体配置化 |
| ConsciousnessMeme | variant | 7 | src\common\L5_2_services\consciousness\meme_bridge.py | 变体配置化 |
| ConsciousnessMemeOrchestrator | variant | 6 | src\common\L5_2_services\consciousness\meme_bridge.py | 变体配置化 |
| ConsciousnessMemePool | variant | 4 | src\common\L5_2_services\consciousness\meme_bridge.py | 变体配置化 |
| ConsciousnessMetrics | variant | 10 | src\whole_brain\consciousness\metrics.py | 变体配置化 |
| ConsciousnessModule | variant | 2 | src\common\L4_1_models\quantum\cognitive\model.py | 变体配置化 |
| ConsciousnessProofReport | variant | 2 | src\common\L3_0_base\base\consciousness\proof.py | 变体配置化 |
| ConsciousnessProver | variant | 7 | src\common\L3_0_base\base\consciousness\proof.py | 变体配置化 |
| ConsciousnessRegionSpec | variant | 1 | src\common\L4_0_engines\hardware\whole_brain_auto_scaling.py | 变体配置化 |
| ConsciousnessRegistry | variant | 42 | src\common\L4_1_models\hilbert\registry.py | 变体配置化 |
| ConsciousnessSnapshot | variant | 5 | src\common\L1_0_definitions\types\modeling\transformer\consciousness_snapshot_types.py | 变体配置化 |
| ConsciousnessState | variant | 6 | src\common\L1_0_definitions\types\modeling\transformer\consciousness_gate_types.py | 变体配置化 |
| ConsciousnessStatus | variant | 7 | src\common\L4_0_engines\cognitive\consciousness\variants\_types.py | 变体配置化 |
| ConsciousnessSyncEngine | variant | 8 | src\common\L4_0_engines\cognitive\consciousness\variants\consciousness_sync_engine.py | 变体配置化 |
| ConsciousnessTrigger | variant | 4 | src\common\L4_1_models\cognitive\recursive\self\improver.py | 变体配置化 |
| ConsciousnessUploadPipeline | variant | 6 | src\common\L4_0_engines\cognitive\consciousness_upload.py | 变体配置化 |
| EEGConsciousnessModulator | variant | 4 | src\common\L3_0_base\base\consciousness\proof.py | 变体配置化 |
| EmergentConsciousnessMatrix | variant | 13 | src\common\L3_0_base\models_cognitive\emergent\system.py | 变体配置化 |
| FieldConsciousnessAttention | variant | 1 | src\common\L4_1_models\transformer\variants\consciousness_gate.py | 变体配置化 |
| HilbertConsciousnessSpace | variant | 63 | src\common\L4_1_models\hilbert\consciousness_space.py | 变体配置化 |
| InjectionResultConsciousnessInjector | variant | 1 | src\common\L2_0_tools\training\teaching\consciousness_injector.py | 变体配置化 |
| IntegratedConsciousnessSystem | variant | 7 | src\common\L4_1_models\cognitive\frequency\memory\system.py | 变体配置化 |
| L4EvolutionConsciousnessLoop | variant | 3 | src\common\L4_0_engines\evolution\continuous\consciousness.py | 变体配置化 |
| L5C4ConsciousnessLoop | variant | 6 | src\common\L5_2_services\c4\consciousness\loop.py | 变体配置化 |
| LanguageConsciousnessDialogue | variant | 5 | src\common\L4_0_engines\cognitive\language\consciousness\language\consciousness\dialogue.py | 变体配置化 |
| LanguageConsciousnessDialogue | variant | 5 | src\common\L4_0_engines\cognitive\language\consciousness\language\consciousness\myth.py | 变体配置化 |
| LanguageConsciousnessEncoder | variant | 8 | src\common\L4_0_engines\cognitive\language\consciousness\language\consciousness\encoder.py | 变体配置化 |
| MinimalConsciousness | variant | 5 | src\common\L4_1_models\cognitive\minimal\cognitive\system.py | 变体配置化 |
| TeacherConsciousnessInjector | variant | 6 | src\common\L2_0_tools\training\teaching\consciousness_injector.py | 变体配置化 |
| UnifiedConsciousnessInjection | variant | 3 | src\common\L4_0_engines\language\multimodal\transformer.py | 变体配置化 |
| ConsciousnessDecisionGateway | wrapper | 14 | src\common\L4_0_engines\cognitive\consciousness_decision.py | 评估套娃、可配置化 |
| ConsciousnessGateway | wrapper | 5 | src\common\L4_1_models\cognitive\consciousness_gateway\gateway.py | 评估套娃、可配置化 |
| CreativityConsciousnessBridge | wrapper | 6 | src\common\L4_0_engines\cognitive\integrations\bridges\creativity\consciousness.py | 评估套娃、可配置化 |
| EmergentConsciousnessAdapter | wrapper | 8 | src\common\L4_0_engines\cognitive\consciousness\variants\trainer.py | 评估套娃、可配置化 |
| TrainableConsciousnessBridge | wrapper | 17 | src\common\L4_0_engines\cognitive\integrations\bridges\trainable\consciousness.py | 评估套娃、可配置化 |

## Encoder（104 个类）

| 类名 | 角色 | 引用文件数 | 路径 | 处置建议 |
|---|---|---|---|---|
| AudioEncoderTrainableMixin | base | 3 | src\common\L4_1_models\sensory\variants\audio_encoder_trainable_mixin.py | 候选权威/并入 deprecated |
| BaseEncoderL329 | base | 5 | src\common\L3_0_base\base\encoder\encoder.py | 候选权威/并入 deprecated |
| BaseEncoderLearning | base | 5 | src\common\L4_1_models\cognitive\deep\learning\engine.py | 候选权威/并入 deprecated |
| BaseEncoderModel | base | 3 | src\common\L4_1_models\base\model\__init__.py | 候选权威/并入 deprecated |
| BaseJEPAEncoder | base | 9 | src\common\L3_0_base\models_cognitive\jepa\base_encoder.py | 候选权威/并入 deprecated |
| BaseVisionEncoder | base | 5 | src\common\L3_0_base\base\encoder\vision\encoder\base.py | 候选权威/并入 deprecated |
| CNNEncoderMixin | base | 2 | src\common\L3_0_base\vision_core\video\understanding\encoder.py | 候选权威/并入 deprecated |
| EncoderAlignmentTrainableMixin | base | 2 | src\common\L4_1_models\sensory\encoder_alignment_trainable_mixin.py | 候选权威/并入 deprecated |
| VideoEncoderTrainableMixin | base | 2 | src\common\L4_1_models\vision\video_encoder_trainable_mixin.py | 候选权威/并入 deprecated |
| AudioEncoder | variant | 59 | src\common\L4_1_models\sensory\variants\audio_encoder_trainable_mixin.py | 变体配置化 |
| AudioEncoder | variant | 59 | src\common\L3_0_base\hardware\mobile\embodied_encoders.py | 变体配置化 |
| AudioEncoder | variant | 59 | src\common\L4_1_models\sensory\variants\audio_models.py | 变体配置化 |
| AudioSemanticEncoder | variant | 11 | src\common\L4_0_engines\language\chinese\audio\encoder.py | 变体配置化 |
| AudioTransformerEncoder | variant | 7 | src\common\L4_0_engines\language\multimodal\transformer.py | 变体配置化 |
| AuditoryEncoder | variant | 10 | src\common\L4_1_models\audio\auditory_encoder.py | 变体配置化 |
| CNNVideoEncoder | variant | 2 | src\common\L4_1_models\cognitive\video\stream\processor.py | 变体配置化 |
| CVideoEncoder | variant | 3 | src\common\L4_1_models\vision\video_encoder.py | 变体配置化 |
| CognitiveFrequencyEncoder | variant | 3 | src\common\L4_1_models\cognitive\triple\line\verification.py | 变体配置化 |
| ColorBlockEncoder | variant | 6 | src\common\L4_0_engines\vision\color_block\codec.py | 变体配置化 |
| ConceptFeatureEncoder | variant | 4 | src\common\L4_1_models\multimodal\concept\graph\fusion\concept\encoder.py | 变体配置化 |
| ConceptKnowledgeEncoder | variant | 4 | src\common\L4_0_engines\knowledge\semantic\unified\semantic\bridge.py | 变体配置化 |
| ConceptWaveEncoder | variant | 6 | src\common\L4_0_engines\cognitive\integrations\bridges\concept\wave.py | 变体配置化 |
| ConvEncoder | variant | 7 | src\common\L4_1_models\vision\generative\vision\encoder.py | 变体配置化 |
| DepthPositionEncoder | variant | 4 | src\common\L4_0_engines\research\mythos\engine.py | 变体配置化 |
| DetectionSemanticEncoder | variant | 7 | src\common\L3_0_base\vision_core\continuous\detection\detection_semantic.py | 变体配置化 |
| DeviceStateEncoder | variant | 3 | src\common\L3_0_base\hardware\mobile\embodied_encoders.py | 变体配置化 |
| DualChannelVisionEncoder | variant | 4 | src\common\L4_0_engines\cognitive\dual_channel_vision.py | 变体配置化 |
| EncoderAlignmentLayer | variant | 7 | src\common\L4_1_models\sensory\encoder_alignment.py | 变体配置化 |
| EncoderOutput | variant | 3 | src\common\L1_0_definitions\types\multimodal\transformer_types.py | 变体配置化 |
| FlowGridEncoder | variant | 8 | src\common\L4_0_engines\cognitive\integrations\variants\flow.py | 变体配置化 |
| FrequencyFluctuationEncoder | variant | 6 | src\common\L4_0_engines\knowledge\semantic\unified\semantic\bridge.py | 变体配置化 |
| FrequencyMemoryEncoder | variant | 4 | src\common\L4_1_models\cognitive\frequency\memory\system.py | 变体配置化 |
| FrequencyProbabilityEncoder | variant | 3 | src\common\L4_1_models\integrations\frequency_probability_encoder.py | 变体配置化 |
| FrequencyToCurrentEncoder | variant | 7 | src\common\L4_1_models\snn\brain\fluid\orchestrator.py | 变体配置化 |
| GLUMBConvStateEncoder | variant | 11 | src\common\L4_1_models\diffusion\sana_optimizer\spatial_encoder.py | 变体配置化 |
| GenerativeVisionEncoder | variant | 15 | src\common\L4_1_models\vision\generative\vision\encoder.py | 变体配置化 |
| GlyphSemanticEncoder | variant | 8 | src\common\L4_0_engines\language\chinese\glyph\encoder.py | 变体配置化 |
| HardwareAwareEncoder | variant | 7 | src\common\L4_0_engines\hardware\encode\aware.py | 变体配置化 |
| HardwareEncoder | variant | 1 | src\common\L4_0_engines\hardware\encode\__init__.py | 变体配置化 |
| HermesEncoder | variant | 6 | src\common\L4_1_models\transformer\variants\hermes.py | 变体配置化 |
| JEPAEncoder | variant | 36 | src\common\L4_1_models\cognitive\jepa\world_model\jepa_encoder.py | 变体配置化 |
| KnowledgeGraphEncoder | variant | 7 | src\common\L4_1_models\cognitive\triple\line\verification.py | 变体配置化 |
| LanguageConsciousnessEncoder | variant | 8 | src\common\L4_0_engines\cognitive\language\consciousness\language\consciousness\encoder.py | 变体配置化 |
| LanguageEncoderLanguage | variant | 7 | src\common\L4_1_models\cognitive\language\encoder.py | 变体配置化 |
| LanguageEncoderVLA | variant | 1 | src\common\L4_1_models\cognitive\vla\core.py | 变体配置化 |
| LayaFrozenEncoder | variant | 2 | src\common\L4_0_engines\training\learning_tree\laya_bridge.py | 变体配置化 |
| LightweightJEPAEncoder | variant | 4 | src\common\L4_1_models\cognitive\jepa\world_model\jepa_encoder.py | 变体配置化 |
| MotionEncoder | variant | 3 | src\common\L3_0_base\hardware\mobile\embodied_encoders.py | 变体配置化 |
| MultiModalJEPAEncoder | variant | 3 | src\common\L4_1_models\cognitive\jepa\world_model\jepa_encoder.py | 变体配置化 |
| MultiStreamDelayEncoder | variant | 7 | src\common\L4_0_engines\research\moss\encoder.py | 变体配置化 |
| MultiViewFusionEncoder | variant | 3 | src\common\L4_1_models\sensory\vision_encoder.py | 变体配置化 |
| MyVisionEncoder | variant | 0 | src\common\L3_0_base\base\encoder\vision\encoder\base.py | 变体配置化 |
| NeuralCircuitEncoder | variant | 5 | src\common\L4_1_models\cognitive\triple\line\verification.py | 变体配置化 |
| NumpyEncoder | variant | 1 | src\common\L3_0_base\models_cognitive\learning\auto_system.py | 变体配置化 |
| NumpyFlowEncoder | variant | 1 | src\common\L3_0_base\models_cognitive\learning\auto_system.py | 变体配置化 |
| OmniModalEncoder | variant | 6 | src\common\L3_0_base\omni\modal\encoder.py | 变体配置化 |
| OpticalFlowEncoder | variant | 7 | src\common\L4_1_models\cognitive\video\stream\processor.py | 变体配置化 |
| OscillatorFieldEncoder | variant | 8 | src\common\L4_0_engines\vision\oscillator_field\oscillator_field_encoder.py | 变体配置化 |
| PEField3DEncoder | variant | 7 | src\common\L4_1_models\transformer\pe\field\3d.py | 变体配置化 |
| PerceptionJEPAEncoder | variant | 7 | src\common\L4_1_models\components\perception\jepa\encoder.py | 变体配置化 |
| PerceptionJEPAEncoderPredictor | variant | 3 | src\common\L4_1_models\components\perception\jepa\encoder.py | 变体配置化 |
| PictographicNeuralEncoder | variant | 8 | src\common\L4_0_engines\hardware\sensors\sensor\pool\orchestrator.py | 变体配置化 |
| PinyinSceneEncoder | variant | 4 | src\common\L4_0_engines\language\pinyin.py | 变体配置化 |
| ProsodyEncoderBackbone | variant | 1 | src\common\L4_1_models\sensory\prosody_reconstruction.py | 变体配置化 |
| PulseEncoder | variant | 16 | src\common\L4_1_models\snn\spike\pulse_encoder.py | 变体配置化 |
| QwenVLVisualEncoder | variant | 4 | src\common\L4_1_models\vision\qwen_vl_encoder.py | 变体配置化 |
| ReadingEncoder | variant | 3 | src\common\L4_0_engines\language\four_head_model.py | 变体配置化 |
| RealTimeVisionEncoder | variant | 17 | src\common\L4_1_models\matrix\variants\multimodal_components.py | 变体配置化 |
| SNNEncoder | variant | 13 | src\common\L4_1_models\snn\brain\fluid\snn_modules.py | 变体配置化 |
| SNNInputEncoder | variant | 6 | src\common\L4_1_models\snn\brain\fluid\orchestrator_dual_pulse.py | 变体配置化 |
| SceneAwareTargetEncoder | variant | 4 | src\common\L4_1_models\cognitive\scene\aware\target\encoder.py | 变体配置化 |
| SemanticCircuitEncoder | variant | 3 | src\common\L4_0_engines\knowledge\semantic\unified\semantic\bridge.py | 变体配置化 |
| SemanticConceptEncoder | variant | 8 | src\common\L4_0_engines\language\chinese\semantic\chinese\semantic\encoder.py | 变体配置化 |
| SemanticSpikeEncoder | variant | 12 | src\common\L4_1_models\snn\encoding\semantic_spike_encoder.py | 变体配置化 |
| SimpleConceptEncoder | variant | 1 | src\common\L4_0_engines\cognitive\neuron_node.py | 变体配置化 |
| StateToLanguageEncoderL410 | variant | 3 | src\common\L4_1_models\cognitive\retrieval\state\to\language\state_to_language_encoder.py | 变体配置化 |
| StateToLanguageEncoderLanguage | variant | 2 | src\common\L4_1_models\cognitive\state\to\language\encoder.py | 变体配置化 |
| StreamingEncoder | variant | 4 | src\common\L3_0_base\base\encoder\streaming_encoder.py | 变体配置化 |
| TTTVisualPerceptionEncoder | variant | 7 | src\common\L4_1_models\transformer\ttt\visual\encoder.py | 变体配置化 |
| TTTVisualPerceptionEncoderTorch | variant | 1 | src\common\L4_1_models\transformer\ttt\visual\encoder_torch.py | 变体配置化 |
| TextHashEncoder | variant | 3 | src\common\L4_1_models\cognitive\deep\learning\engine.py | 变体配置化 |
| TinyEncoder | variant | 11 | src\common\L4_0_engines\cognitive\npu_accel.py | 变体配置化 |
| TinyEncoder | variant | 11 | src\common\L4_0_engines\cognitive\encoding\tiny_encoder.py | 变体配置化 |
| TouchEncoder | variant | 24 | src\common\L4_1_models\perception\touch\encoder.py | 变体配置化 |
| UnifiedModalEncoder | variant | 6 | src\common\L3_0_base\unified\modal\encoder.py | 变体配置化 |
| UnifiedMultimodalEncoder | variant | 12 | src\common\L4_1_models\integrations\unified_multimodal_encoder.py | 变体配置化 |
| UnifiedNeuralFeatureEncoder | variant | 6 | src\common\L4_1_models\cognitive\consciousness_gateway\neural_verification_line.py | 变体配置化 |
| VCtrlConditionEncoder | variant | 6 | src\common\L4_1_models\multimodal\bridges\ppvctrl_bridge.py | 变体配置化 |
| VisionEncoder | variant | 108 | src\common\L3_0_base\base\perception\perception.py | 变体配置化 |
| VisionEncoderConfig | variant | 1 | src\common\L3_0_base\base\encoder\vision\encoder\base.py | 变体配置化 |
| VisionEncoderL425 | variant | 37 | src\common\L4_1_models\sensory\vision_encoder.py | 变体配置化 |
| VisionEncoderVision | variant | 3 | src\common\L4_1_models\components\perception\vision\encoder.py | 变体配置化 |
| VisionEncoderVisual | variant | 7 | src\common\L4_0_engines\vision\visual\encoder.py | 变体配置化 |
| VisionFeatureEncoder | variant | 5 | src\common\L4_0_engines\vision\pipeline\feature.py | 变体配置化 |
| VisionMLPEncoder | variant | 2 | src\common\L4_1_models\cognitive\deep\learning\engine.py | 变体配置化 |
| VisualEncoder | variant | 17 | src\common\L5_2_services\neuro\visual\fusion.py | 变体配置化 |
| VisualEncoder | variant | 17 | src\common\L3_0_base\base\encoder\encoder.py | 变体配置化 |
| VisualEncoder | variant | 17 | src\common\L3_0_base\hardware\mobile\embodied_encoders.py | 变体配置化 |
| VisualSpatialEncoder | variant | 3 | src\common\L4_1_models\sensory\visual_spatial_encoder.py | 变体配置化 |
| VisualSpikeEncoderCognitive | variant | 3 | src\common\L4_0_engines\vision\pipeline\cognitive.py | 变体配置化 |
| VisualSpikeEncoderVisual | variant | 3 | src\common\L4_0_engines\cognitive\integrations\variants\visual.py | 变体配置化 |
| YoloLightEncoder | variant | 3 | src\common\L4_0_engines\vision\algorithms\yolo\visual\encoder.py | 变体配置化 |
| YoloNanoEncoder | variant | 2 | src\common\L4_0_engines\vision\algorithms\yolo\visual\encoder.py | 变体配置化 |
| _PerceptionVectorEncoder | variant | 1 | src\common\L5_2_services\perception\autonomous_perception_loop.py | 变体配置化 |

## Attention（95 个类）

| 类名 | 角色 | 引用文件数 | 路径 | 处置建议 |
|---|---|---|---|---|
| AttentionBiasMixin | base | 4 | src\common\L4_1_models\cognitive\meta_cognition\variants\attention_bias.py | 候选权威/并入 deprecated |
| AttentionModulationMixin | base | 4 | src\common\L4_1_models\cognitive\meta_cognition\variants\attention_modulation.py | 候选权威/并入 deprecated |
| BaseAttention | base | 7 | src\common\L3_0_base\base\attention\attention.py | 候选权威/并入 deprecated |
| BaseCognitiveAttention | base | 5 | src\common\L3_0_base\cognitive\attention\base_attention.py | 候选权威/并入 deprecated |
| BaseSparseAttention | base | 11 | src\common\L3_0_base\base\sparse\attention.py | 候选权威/并入 deprecated |
| SpatialAttentionFusionMixin | base | 4 | src\common\L4_1_models\matrix\spatial_attention_fusion_mixin.py | 候选权威/并入 deprecated |
| AdaptiveFrequencyAttention | variant | 5 | src\common\L4_0_engines\cognitive\attention\adaptive\frequency\attention.py | 变体配置化 |
| AttentionBias | variant | 10 | src\common\L1_0_definitions\types\modeling\transformer\reflection_types.py | 变体配置化 |
| AttentionBlock | variant | 10 | src\common\L1_0_definitions\types\vision\attention\attention_flow.py | 变体配置化 |
| AttentionBlockExtractor | variant | 6 | src\common\L4_0_engines\vision\attention\block\extractor.py | 变体配置化 |
| AttentionDecayParams | variant | 1 | src\common\L1_0_definitions\config\forgetting_config.py | 变体配置化 |
| AttentionDirection | variant | 3 | src\common\L4_0_engines\pipelines\neuroflow\align.py | 变体配置化 |
| AttentionDistillLoss | variant | 4 | src\common\L4_0_engines\training\strategies\loss_components\attention_distill.py | 变体配置化 |
| AttentionEnsembleOutput | variant | 3 | src\common\L4_1_models\transformer\variants\ensemble.py | 变体配置化 |
| AttentionFlowResult | variant | 4 | src\common\L1_0_definitions\types\vision\attention\attention_flow.py | 变体配置化 |
| AttentionFocus | variant | 1 | src\common\L4_0_engines\pipelines\neuroflow\unified_perception_loop_types.py | 变体配置化 |
| AttentionGating | variant | 2 | src\common\L4_1_models\neural\architectures\circuit_nn.py | 变体配置化 |
| AttentionLevel | variant | 8 | src\common\L1_0_definitions\types\vision\attention\attention_flow.py | 变体配置化 |
| AttentionMemory | variant | 5 | src\common\L4_1_models\components\cognitive\attention\memory.py | 变体配置化 |
| AttentionMode | variant | 5 | src\common\L1_0_definitions\types\vision\zone_types.py | 变体配置化 |
| AttentionNetwork | variant | 6 | src\common\L4_1_models\reasoning_attention_trainable.py | 变体配置化 |
| AttentionOptimizer | variant | 5 | src\common\L4_0_engines\infra\runtime\accelerator.py | 变体配置化 |
| AttentionOutput | variant | 2 | src\common\L1_0_definitions\types\modeling\transformer\four_head_attention_types.py | 变体配置化 |
| AttentionPruner | variant | 3 | src\common\L4_0_engines\desktop\mano\engine.py | 变体配置化 |
| AttentionRegistry | variant | 4 | src\common\L4_1_models\transformer\variants\sana.py | 变体配置化 |
| AttentionResidual | variant | 8 | src\common\L4_1_models\attention\utils\residual.py | 变体配置化 |
| AttentionResidualModel | variant | 5 | src\common\L4_1_models\attention\utils\residuals_cpu.py | 变体配置化 |
| AttentionSystem | variant | 4 | src\common\L4_0_engines\cognitive\attention\attention.py | 变体配置化 |
| AttentionTract | variant | 2 | src\common\L4_0_engines\modeling\corpus_callosum\tract.py | 变体配置化 |
| AttentionVariant | variant | 9 | src\common\L1_0_definitions\types\modeling\transformer\attention_variant.py | 变体配置化 |
| AttentionWeighter | variant | 3 | src\common\L4_0_engines\vision\algorithms\block\guided\optical\flow.py | 变体配置化 |
| AuditoryAttentionGate | variant | 10 | src\common\L4_1_models\sensory\auditory_attention_gate.py | 变体配置化 |
| BidirectionalAttention | variant | 9 | src\common\L4_1_models\cognitive\bidirectional\attention\framework.py | 变体配置化 |
| BidirectionalAttentionLayer | variant | 3 | src\common\L4_1_models\cognitive\bidirectional\attention\framework.py | 变体配置化 |
| BidirectionalAttentionVerifier | variant | 3 | src\common\L4_1_models\transformer\bidirectional\attention\verifier.py | 变体配置化 |
| BlockSparseAttention | variant | 5 | src\common\L4_1_models\transformer\msa\block\sparse\attention.py | 变体配置化 |
| CausalSelfAttention | variant | 5 | src\common\L4_1_models\neural\architectures\gpt.py | 变体配置化 |
| CognitiveAttentionGate | variant | 4 | src\common\L4_0_engines\vision\shape_aggregation\extended.py | 变体配置化 |
| CognitiveAttentionIntegration | variant | 4 | src\common\L4_1_models\transformer\variants\consciousness_gate.py | 变体配置化 |
| CognitiveAttentionMemory | variant | 0 | src\common\L4_1_models\components\cognitive\attention\memory.py | 变体配置化 |
| CognitiveCrossAttention | variant | 6 | src\common\L4_0_engines\cognitive\perception\loops\cognition.py | 变体配置化 |
| ConsciousnessAwareAttention | variant | 2 | src\common\L4_1_models\transformer\variants\consciousness_gate.py | 变体配置化 |
| CrossAttention | variant | 16 | src\common\L4_1_models\transformer\variants\hermes.py | 变体配置化 |
| DiffractionAttention | variant | 1 | src\common\L4_1_models\cognitive\multistage_diffraction.py | 变体配置化 |
| EnhancedCognitiveAttention | variant | 2 | src\common\L4_1_models\transformer\variants\rope.py | 变体配置化 |
| EnhancedCognitiveAttentionLightweight | variant | 1 | src\common\L4_1_models\transformer\variants\rope.py | 变体配置化 |
| EnhancedCrossModalAttention | variant | 4 | src\common\L4_1_models\attention\variants\crossmodal.py | 变体配置化 |
| EnhancedFourHeadAttention | variant | 10 | src\common\L4_1_models\transformer\four\head\compat.py | 变体配置化 |
| EventAttentionResult | variant | 1 | src\common\L4_1_models\cognitive\event\attention\_types.py | 变体配置化 |
| EventSystemWithAttention | variant | 3 | src\common\L4_1_models\cognitive\event\attention\integration.py | 变体配置化 |
| FieldConsciousnessAttention | variant | 1 | src\common\L4_1_models\transformer\variants\consciousness_gate.py | 变体配置化 |
| FinalOptimizedFourHeadAttention | variant | 7 | src\common\L4_1_models\transformer\final\optimized\attention.py | 变体配置化 |
| FlowStateAttention | variant | 13 | src\common\L4_1_models\diffusion\sana_optimizer\attention.py | 变体配置化 |
| FourHeadAttention | variant | 53 | src\common\L4_1_models\transformer\four\head\compat.py | 变体配置化 |
| FourHeadAttentionModel | variant | 2 | src\common\L4_1_models\transformer\real\task\validation.py | 变体配置化 |
| FourHeadAttentionStandard | variant | 6 | src\common\L4_0_engines\modeling\self\assembling\model.py | 变体配置化 |
| FourHeadAttentionValidator | variant | 3 | src\common\L3_0_base\models_transformer\validation_framework.py | 变体配置化 |
| FrameAttentionGate | variant | 5 | src\common\L4_0_engines\cognitive\frame_attention_gate.py | 变体配置化 |
| GatedAttentionFusion | variant | 2 | src\common\L4_0_engines\agents\strategy\core_engine.py | 变体配置化 |
| GroupedQueryAttention | variant | 13 | src\common\L4_1_models\transformer\variants\hermes.py | 变体配置化 |
| HierarchicalAttention | variant | 1 | src\common\L4_1_models\cognitive\cross\layer\integrator.py | 变体配置化 |
| HybridAttentionMix | variant | 2 | src\common\L4_0_engines\cognitive\attention\sparse_attention.py | 变体配置化 |
| HybridSparseAttention | variant | 1 | src\common\L4_1_models\transformer\variants\sparse_attention.py | 变体配置化 |
| InstructionAwareAttention | variant | 4 | src\common\L4_1_models\transformer\variants\hermes.py | 变体配置化 |
| LinearAttentionLite | variant | 5 | src\common\L1_0_definitions\types\sana\engine_types.py | 变体配置化 |
| LinearAttentionWithRope | variant | 2 | src\common\L4_1_models\transformer\variants\sana.py | 变体配置化 |
| LiteLAAttention | variant | 3 | src\whole_brain\dit\variants\sana_dit.py | 变体配置化 |
| MLAAttention | variant | 0 | src\common\L4_0_engines\language\mla_attention.py | 变体配置化 |
| ModularAttention | variant | 20 | src\common\L4_1_models\transformer\variants\modular_attention.py | 变体配置化 |
| MultiHeadAttention | variant | 9 | src\common\L3_0_base\base\attention\attention.py | 变体配置化 |
| MultiHeadAttentionEnsemble | variant | 6 | src\common\L4_1_models\transformer\variants\ensemble.py | 变体配置化 |
| MultiHeadCrossAttention | variant | 3 | src\common\L4_1_models\transformer\variants\sana_blocks.py | 变体配置化 |
| OptimizedAttention | variant | 1 | src\common\L2_0_tools\micro_utils.py | 变体配置化 |
| OptimizedFourHeadAttention | variant | 16 | src\common\L4_1_models\attention\variants\fourhead.py | 变体配置化 |
| OscillatorAttentionLayer | variant | 4 | src\common\L4_0_engines\world\model\oscillator\attention\layer.py | 变体配置化 |
| QKNormCrossAttention | variant | 3 | src\whole_brain\dit\variants\sana_dit.py | 变体配置化 |
| ReflectiveAttentionController | variant | 3 | src\common\L4_1_models\transformer\reflection\closed\loop.py | 变体配置化 |
| SimpleAttentionClosed | variant | 3 | src\common\L4_1_models\transformer\reflection\closed\loop.py | 变体配置化 |
| SimpleAttentionIntegration | variant | 3 | src\common\L4_1_models\cognitive\event\attention\integration.py | 变体配置化 |
| SlidingWindowFourHeadAttention | variant | 9 | src\common\L4_1_models\transformer\variants\sparse_attention.py | 变体配置化 |
| SocialAttention | variant | 6 | src\common\L4_1_models\transformer\variants\social.py | 变体配置化 |
| SparseAttentionConfig | variant | 3 | src\common\L1_0_definitions\types\cognitive\sparse_attention_types.py | 变体配置化 |
| SparseAttentionIndexer | variant | 5 | src\common\L4_1_models\transformer\msa\sparse\attention\indexer.py | 变体配置化 |
| SparseAttentionMask | variant | 5 | src\common\L4_0_engines\cognitive\attention\sparse_attention.py | 变体配置化 |
| SparseAttentionPatterns | variant | 3 | src\common\L4_1_models\transformer\variants\sparse_attention.py | 变体配置化 |
| SparseVarLenAttention | variant | 9 | src\common\L4_0_engines\research\trellis2\engine_core.py | 变体配置化 |
| SpatialGradientAttention | variant | 9 | src\common\L4_0_engines\cognitive\attention\spatial_gradient_attention.py | 变体配置化 |
| SpatiotemporalAttentionBias | variant | 4 | src\common\L4_1_models\cognitive\processing\hallucination_suppressor.py | 变体配置化 |
| StackedModularAttention | variant | 3 | src\common\L4_1_models\transformer\variants\modular_attention.py | 变体配置化 |
| StandardKVAttention | variant | 0 | src\common\L4_0_engines\language\mla_attention.py | 变体配置化 |
| TTTAttention | variant | 10 | src\common\L4_1_models\transformer\variants\ttt.py | 变体配置化 |
| TorchOscillatorAttention | variant | 1 | src\common\L4_0_engines\world\model\oscillator\attention\layer.py | 变体配置化 |
| _FallbackLinearAttention | variant | 1 | src\common\L4_1_models\diffusion\sana_optimizer\attention.py | 变体配置化 |
| EventAttentionIntegrator | wrapper | 4 | src\common\L4_1_models\cognitive\event\attention\integration.py | 评估套娃、可配置化 |
| OpticalFlowAttentionIntegrator | wrapper | 7 | src\common\L4_0_engines\vision\attention\flow\integrator.py | 评估套娃、可配置化 |

## Memory（77 个类）

| 类名 | 角色 | 引用文件数 | 路径 | 处置建议 |
|---|---|---|---|---|
| BaseMemorySystem | base | 12 | src\common\L3_0_base\base\entity\memory_system.py | 候选权威/并入 deprecated |
| BrainRegionAndVisualMemoryMixin | base | 1 | src\whole_brain\assembler\brain_region_visual_memory_mixin.py | 候选权威/并入 deprecated |
| HostMemoryGateP866Mixin | base | 1 | src\common\L5_1_system\host_memory_gate_p866_mixin.py | 候选权威/并入 deprecated |
| IMemoryModel | base | 9 | src\common\L3_0_base\base\model\interface.py | 候选权威/并入 deprecated |
| MemoryBase | base | 8 | src\common\L5_0_core\memory\base.py | 候选权威/并入 deprecated |
| TieredMemoryAgentCore | base | 3 | src\common\L3_0_base\models_cognitive\agent_core.py | 候选权威/并入 deprecated |
| AttentionMemory | variant | 5 | src\common\L4_1_models\components\cognitive\attention\memory.py | 变体配置化 |
| CodeLearnerMemory | variant | 7 | src\common\L4_0_engines\infra\code\learner\memory.py | 变体配置化 |
| CognitiveAttentionMemory | variant | 0 | src\common\L4_1_models\components\cognitive\attention\memory.py | 变体配置化 |
| CognitiveMemory | variant | 4 | src\common\L4_0_engines\cognitive\memory\__init__.py | 变体配置化 |
| ConversationMemory | variant | 3 | src\common\L3_0_base\models_cognitive\intent\fuzzy_parser.py | 变体配置化 |
| DualHilbertMemory | variant | 8 | src\common\L4_0_engines\cognitive\enhancements\cognitive_enhancements.py | 变体配置化 |
| DualMemory | variant | 5 | src\common\L4_1_models\cognitive\historical\time\axis.py | 变体配置化 |
| EmotionMemory | variant | 3 | src\common\L3_0_base\base\emotion\evaluator.py | 变体配置化 |
| EpisodicMemory | variant | 10 | src\common\L3_0_base\models_cognitive\spatial\spatiotemporal_axis.py | 变体配置化 |
| FourLayerMemory | variant | 13 | src\common\L4_0_engines\evolution\self_improve\self\improvement\engine.py | 变体配置化 |
| FourLayerMemoryConfig | variant | 6 | src\common\L1_0_definitions\types\memory\hall_types.py | 变体配置化 |
| FrequencyMemoryEncoder | variant | 4 | src\common\L4_1_models\cognitive\frequency\memory\system.py | 变体配置化 |
| FrequencyMemoryManager | variant | 5 | src\common\L4_1_models\cognitive\frequency\memory\system.py | 变体配置化 |
| FrequencyMemoryUnit | variant | 4 | src\common\L4_1_models\cognitive\frequency\memory\system.py | 变体配置化 |
| GPUMemoryManager | variant | 2 | src\common\L2_0_tools\memory\gpu_memory.py | 变体配置化 |
| GPUMemoryPool | variant | 8 | src\common\L4_0_engines\hardware\compute\dynamic\compute\engine_core.py | 变体配置化 |
| GraphMemoryPlanner | variant | 7 | src\common\L4_0_engines\knowledge\graph\executor.py | 变体配置化 |
| L3RecursiveCognitionMemory | variant | 1 | src\common\L3_0_base\models_cognitive\recursive_cognition\memory.py | 变体配置化 |
| L4RecursiveCognitionMemory | variant | 6 | src\common\L4_1_models\cognitive\recursive_cognition_memory.py | 变体配置化 |
| MemoryAlignedAllocator | variant | 2 | src\common\L2_0_tools\training\train_system\tensor_pool.py | 变体配置化 |
| MemoryBlock | variant | 5 | src\common\L1_0_definitions\types\knowledge_graph\executor_types.py | 变体配置化 |
| MemoryBudgetGate | variant | 2 | src\common\L4_0_engines\training\unified_bridge\memory_budget.py | 变体配置化 |
| MemoryCandidate | variant | 2 | src\common\L4_1_models\dream\variants\_types.py | 变体配置化 |
| MemoryCleaner | variant | 9 | src\common\L4_0_engines\memory\cleaner.py | 变体配置化 |
| MemoryCompressor | variant | 3 | src\common\L4_0_engines\cognitive\memory_compression.py | 变体配置化 |
| MemoryEntry | variant | 3 | src\common\L3_0_base\base\agent\agent.py | 变体配置化 |
| MemoryEstimate | variant | 2 | src\common\L2_0_tools\memory_estimate.py | 变体配置化 |
| MemoryFileInfo | variant | 7 | src\common\L1_0_definitions\types\memory\optimizer_types.py | 变体配置化 |
| MemoryHallLayer | variant | 6 | src\common\L5_0_core\memory\hall\layer.py | 变体配置化 |
| MemoryInfo | variant | 8 | src\common\L3_0_base\os_abstraction\base.py | 变体配置化 |
| MemoryIntegrationResult | variant | 2 | src\common\L1_0_definitions\types\memory\working_memory_types.py | 变体配置化 |
| MemoryItemMemorySystem | variant | 1 | src\common\L3_0_base\base\entity\memory_system.py | 变体配置化 |
| MemoryItemStates | variant | 3 | src\common\L4_1_models\cognitive\recursive\cognition\states.py | 变体配置化 |
| MemoryLinkCoordinator | variant | 5 | src\common\L4_0_engines\infra\memory_link\memory_link_coordinator.py | 变体配置化 |
| MemoryModule | variant | 0 | src\common\L3_0_base\base\cognitive\module.py | 变体配置化 |
| MemoryMonitor | variant | 4 | src\common\L2_0_tools\training\train_system\memory_monitor.py | 变体配置化 |
| MemoryOptimizer | variant | 11 | src\common\L4_0_engines\memory\optimizer.py | 变体配置化 |
| MemoryPlasticityLoss | variant | 4 | src\common\L4_0_engines\training\strategies\loss_components\memory_plasticity.py | 变体配置化 |
| MemoryPreloadReport | variant | 2 | src\common\L5_0_core\memory\ops\_types.py | 变体配置化 |
| MemoryPreloader | variant | 9 | src\common\L5_0_core\memory\ops\preloader.py | 变体配置化 |
| MemoryQuery | variant | 1 | src\common\L4_0_engines\pipelines\neuroflow\unified_perception_loop_types.py | 变体配置化 |
| MemoryRecall | variant | 14 | src\common\L4_0_engines\cognitive\memory_recall.py | 变体配置化 |
| MemoryRecord | variant | 3 | src\common\L4_0_engines\memory\_types.py | 变体配置化 |
| MemoryRefinery | variant | 7 | src\common\L4_0_engines\memory\refinery.py | 变体配置化 |
| MemoryReport | variant | 3 | src\common\L1_0_definitions\types\cognitive\memory_preloader_types.py | 变体配置化 |
| MemoryRouter | variant | 2 | src\common\L4_0_engines\cognitive\memory_compression.py | 变体配置化 |
| MemorySample | variant | 1 | src\common\L2_0_tools\training\train_system\memory_monitor.py | 变体配置化 |
| MemorySequenceDistillLoss | variant | 4 | src\common\L4_0_engines\training\strategies\loss_components\memory_sequence_distill.py | 变体配置化 |
| MemorySlot | variant | 9 | src\common\L1_0_definitions\types\cognitive\enhancement_types.py | 变体配置化 |
| MemorySnapshot | variant | 2 | src\common\L2_0_tools\memory\gpu_memory.py | 变体配置化 |
| MemorySystemInterface | variant | 3 | src\common\L3_0_base\models_cognitive\functional\interface.py | 变体配置化 |
| MemoryTier | variant | 9 | src\common\L1_0_definitions\types\hardware\aware_types.py | 变体配置化 |
| MemoryToCorpusHook | variant | 7 | src\common\L4_0_engines\cognitive\memory_to_corpus.py | 变体配置化 |
| MemoryTract | variant | 2 | src\common\L4_0_engines\modeling\corpus_callosum\tract.py | 变体配置化 |
| MemoryType | variant | 3 | src\common\L3_0_base\base\entity\memory_system.py | 变体配置化 |
| MemoryUsageTracker | variant | 2 | src\common\L2_0_tools\training\train_system\memory_monitor.py | 变体配置化 |
| MinimalMemory | variant | 4 | src\common\L4_1_models\cognitive\minimal\cognitive\system.py | 变体配置化 |
| MyMemorySystem | variant | 0 | src\common\L3_0_base\base\entity\memory_system.py | 变体配置化 |
| QualiaMemory | variant | 6 | src\common\L4_0_engines\cognitive\consciousness\variants\qualia_memory.py | 变体配置化 |
| QuantumMemorySystem | variant | 4 | src\common\L4_1_models\quantum\cognitive\model.py | 变体配置化 |
| RecurrentMemory | variant | 6 | src\common\L4_1_models\components\cognitive_recurrent.py | 变体配置化 |
| SelfReflectiveMemory | variant | 5 | src\common\L4_0_engines\cognitive\consciousness\variants\awakening_engine.py | 变体配置化 |
| SourceAwareMemoryStore | variant | 4 | src\common\L4_0_engines\knowledge\source\aware\memory\store.py | 变体配置化 |
| TestMemoryEstimation | variant | 1 | src\common\L2_0_tools\training\train_system\tests\test_gradient_checkpoint.py | 变体配置化 |
| TestMemoryMonitor | variant | 1 | src\common\L2_0_tools\training\train_system\tests\test_memory_optimization.py | 变体配置化 |
| TieredMemoryAgent | variant | 4 | src\common\L3_0_base\base\agent\agent.py | 变体配置化 |
| TieredMemoryParams | variant | 2 | src\common\L1_0_definitions\config\forgetting_config.py | 变体配置化 |
| TurboQuantMemoryOptimizer | variant | 5 | src\common\L4_1_models\cognitive\optimization\turboquant_optimizer.py | 变体配置化 |
| WorkingMemoryBuffer | variant | 11 | src\common\L4_0_engines\cognitive\enhancements\cognitive_enhancements.py | 变体配置化 |
| WorkingMemorySlot | variant | 6 | src\common\L1_0_definitions\types\memory\working_memory_types.py | 变体配置化 |
| IsolationMemoryBridge | wrapper | 3 | src\common\L4_0_engines\cognitive\integrations\bridges\isolation_layer\memory.py | 评估套娃、可配置化 |

## Pipeline（81 个类）

| 类名 | 角色 | 引用文件数 | 路径 | 处置建议 |
|---|---|---|---|---|
| MultiPassPipelinePipelineCore | base | 7 | src\common\L3_0_base\render\pipeline_core.py | 候选权威/并入 deprecated |
| MultiPassPipelinePipelineCoreL4 | base | 3 | src\common\L4_0_engines\infra\training\render\pipeline_core.py | 候选权威/并入 deprecated |
| PerceptionPipelineMixin | base | 4 | src\common\L4_0_engines\cognitive\perception\adapters\pipeline.py | 候选权威/并入 deprecated |
| RenderPipelineCore | base | 1 | src\common\L2_0_tools\training\render\pipeline_core.py | 候选权威/并入 deprecated |
| ALG3DistillationPipeline | variant | 5 | src\common\L4_0_engines\cognitive\distillation\alg3\distillation\pipeline.py | 变体配置化 |
| APIKnowledgePipeline | variant | 7 | src\common\L5_2_services\api\integration\api_registry.py | 变体配置化 |
| AudioCognitivePipeline | variant | 3 | src\common\L4_0_engines\audio\acoustic\pipeline.py | 变体配置化 |
| AutoEvolutionPipeline | variant | 9 | src\common\L4_0_engines\pipelines\meta\evolution.py | 变体配置化 |
| BidirectionalDistillationPipeline | variant | 5 | src\common\L4_1_models\neural\learning\distillation.py | 变体配置化 |
| BrainstormPipeline | variant | 9 | src\common\L4_0_engines\cognitive\imagination\pipeline.py | 变体配置化 |
| ColdStartDataPipeline | variant | 4 | src\common\L2_0_tools\training\cold_start.py | 变体配置化 |
| ConsciousnessUploadPipeline | variant | 6 | src\common\L4_0_engines\cognitive\consciousness_upload.py | 变体配置化 |
| DataPipeline | variant | 19 | src\common\L2_0_tools\training\trainer\data_pipeline.py | 变体配置化 |
| DecisionPipeline | variant | 7 | src\common\L3_0_base\models_cognitive\decision\layer.py | 变体配置化 |
| DecoderPipeline | variant | 2 | src\common\L5_2_services\multimodal\decoder.py | 变体配置化 |
| DreamConsolidationPipeline | variant | 7 | src\common\L4_1_models\dream\variants\consolidation_pipeline.py | 变体配置化 |
| DynamicPipelineExecutor | variant | 4 | src\common\L4_0_engines\agents\strategy\core_engine.py | 变体配置化 |
| EmergencyResponsePipeline | variant | 6 | src\common\L4_0_engines\safety\security\emergency_response.py | 变体配置化 |
| EndToEndTrainingPipeline | variant | 9 | src\common\L4_0_engines\infra\training\end_to_end\pipeline.py | 变体配置化 |
| EndToEndTrainingPipelineConfigLoader | variant | 5 | src\common\L4_0_engines\infra\training\end_to_end\pipeline.py | 变体配置化 |
| FullMultimodalPipeline | variant | 3 | src\common\L4_0_engines\language\multimodal\transformer.py | 变体配置化 |
| InferencePipeline | variant | 4 | src\common\L2_0_tools\inference\pipeline.py | 变体配置化 |
| IsingCorrectionPipeline | variant | 1 | src\common\L2_0_tools\training\optimization\convergence_optimizer.py | 变体配置化 |
| IterativeCompressionPipeline | variant | 3 | src\common\L2_0_tools\training\iterative_compression.py | 变体配置化 |
| KernelOptimizationPipeline | variant | 2 | src\common\L2_0_tools\training\kernel\optimization\pipeline.py | 变体配置化 |
| KnowledgeExtractionPipeline | variant | 4 | src\common\L4_0_engines\cognitive\knowledge_extraction.py | 变体配置化 |
| L3RenderPipelineSnapshot | variant | 7 | src\common\L3_0_base\render\pipeline_core.py | 变体配置化 |
| MediaCorpusPipeline | variant | 4 | src\common\L4_0_engines\desktop\services\media\pipeline.py | 变体配置化 |
| ModelRefinementPipeline | variant | 2 | src\common\L2_0_tools\training\model\refinement\pipeline.py | 变体配置化 |
| MooreEvalPipeline | variant | 5 | src\common\L2_0_tools\training\evaluation\moore\eval\pipeline.py | 变体配置化 |
| MultiAgentSimPipeline | variant | 3 | src\common\L4_0_engines\world\simulation\engine_core.py | 变体配置化 |
| MultiDevicePipeline | variant | 6 | src\common\L4_0_engines\hardware\compute\adaptive\compute\pipeline.py | 变体配置化 |
| MultiResCascadePipeline | variant | 6 | src\common\L4_0_engines\research\trellis2\tree\tree.py | 变体配置化 |
| NeuroVisualPipeline | variant | 7 | src\common\L4_0_engines\pipelines\neuroflow\visual_pipeline.py | 变体配置化 |
| OmniModalPipeline | variant | 6 | src\common\L3_0_base\omni\pipeline.py | 变体配置化 |
| OmniPipelineResult | variant | 2 | src\common\L3_0_base\omni\pipeline.py | 变体配置化 |
| PermissionPipelineClawTool | variant | 4 | src\common\L5_2_services\claw_tool\core.py | 变体配置化 |
| PermissionPipelineTool | variant | 6 | src\common\L4_0_engines\research\claw\tool\system.py | 变体配置化 |
| PipelineBinding | variant | 2 | src\common\L4_0_engines\hardware\device\_types.py | 变体配置化 |
| PipelineConfig | variant | 11 | src\common\L4_0_engines\agents\strategy\core_engine.py | 变体配置化 |
| PipelineCycleReport | variant | 1 | src\common\L4_0_engines\pipelines\infra\_types.py | 变体配置化 |
| PipelineModule | variant | 1 | src\common\L4_0_engines\infra\training\end_to_end\_types.py | 变体配置化 |
| PipelineNode | variant | 3 | src\common\L1_0_definitions\types\self\evolving\types.py | 变体配置化 |
| PipelineParallelizer | variant | 4 | src\common\L4_0_engines\infra\runtime\accelerator.py | 变体配置化 |
| PipelinePreprocessor | variant | 6 | src\common\L4_0_engines\pipelines\infra\preprocessor.py | 变体配置化 |
| PipelineResult | variant | 7 | src\common\L1_0_definitions\types\cognitive\imagination_pipeline_types.py | 变体配置化 |
| PipelineScheduler | variant | 8 | src\common\L4_0_engines\pipelines\infra\scheduler.py | 变体配置化 |
| PipelineSlot | variant | 4 | src\common\L1_0_definitions\types\cognitive\pipeline_slot_types.py | 变体配置化 |
| PipelineStage | variant | 6 | src\common\L1_0_definitions\types\simulation\engine_types.py | 变体配置化 |
| PipelineStateText | variant | 3 | src\common\L4_1_models\cognitive\state\to\language\encoder.py | 变体配置化 |
| PipelineStep | variant | 12 | src\common\L1_0_definitions\types\strategy\pipeline_types.py | 变体配置化 |
| PipelineStepResult | variant | 7 | src\common\L4_0_engines\pipelines\infra\validator.py | 变体配置化 |
| PipelineTier | variant | 4 | src\common\L4_0_engines\hardware\compute\adaptive\compute\_types.py | 变体配置化 |
| PipelineValidator | variant | 7 | src\common\L4_0_engines\pipelines\infra\validator.py | 变体配置化 |
| PipelineVersionMatch | variant | 2 | src\common\L2_0_tools\pipeline_version\_fallback.py | 变体配置化 |
| PreprocessingPipeline | variant | 10 | src\common\L4_0_engines\hardware\sensors\preprocessing\pipeline.py | 变体配置化 |
| QuantPipeline | variant | 2 | src\common\L4_0_engines\cognitive\attention\sparse_attention.py | 变体配置化 |
| RealtimePerceptionPipeline | variant | 5 | src\common\L4_0_engines\pipelines\perception\realtime.py | 变体配置化 |
| RefinePipeline | variant | 9 | src\common\L4_0_engines\infra\refine\pipeline.py | 变体配置化 |
| RenderPipeline | variant | 9 | src\common\L2_0_tools\training\render_pipeline.py | 变体配置化 |
| RenderPipelineCache | variant | 0 | src\common\L2_0_tools\training\render\pipeline\cache.py | 变体配置化 |
| SamplerPipeline | variant | 6 | src\common\L4_0_engines\knowledge\graph\executor.py | 变体配置化 |
| SanitizeAndPromotePipeline | variant | 2 | src\common\L2_0_tools\sanitizer\pipeline.py | 变体配置化 |
| SignalPipeline | variant | 5 | src\common\L4_1_models\cognitive\temporal\signal_pipeline.py | 变体配置化 |
| TianPipeline | variant | 1 | src\common\L4_0_engines\pipelines\neuroflow\perception_neuro_legacy.py | 变体配置化 |
| TiandaoTrunkPipeline | variant | 11 | src\common\L2_0_tools\training\trunk_pipeline.py | 变体配置化 |
| TrainingPipelineBatchState | variant | 1 | src\common\L2_0_tools\training\pipeline_controller.py | 变体配置化 |
| TrainingPipelineController | variant | 5 | src\common\L2_0_tools\training\pipeline_controller.py | 变体配置化 |
| UnifiedDataPipeline | variant | 8 | src\common\L4_0_engines\desktop\services\data\fetcher.py | 变体配置化 |
| UnifiedOutputPipeline | variant | 6 | src\common\L4_0_engines\infra\output\unified\output\pipeline.py | 变体配置化 |
| UnifiedPipelineConfigLoader | variant | 4 | src\common\L5_2_services\unified\pipeline\loader.py | 变体配置化 |
| UnifiedPipelineEngine | variant | 15 | src\common\L4_0_engines\pipelines\unified_pipeline_engine.py | 变体配置化 |
| VideoControlPipeline | variant | 5 | src\common\L4_1_models\multimodal\bridges\ppvctrl_bridge.py | 变体配置化 |
| VideoPipeline | variant | 5 | src\common\L4_0_engines\vision\video\pipeline.py | 变体配置化 |
| VisionRecognitionPipeline | variant | 3 | src\common\L4_0_engines\research\tesseract\engine.py | 变体配置化 |
| VisualCognitivePipeline | variant | 12 | src\common\L4_0_engines\vision\visual\pipeline.py | 变体配置化 |
| WavePipelineOutput | variant | 4 | src\common\L1_0_definitions\types\cognitive\concept_wave_bridge_types.py | 变体配置化 |
| WeightStackPipeline | variant | 8 | src\common\L4_0_engines\evolution\self_evolving\self\evolving\pipeline.py | 变体配置化 |
| PipelineAdapter | wrapper | 5 | src\common\L4_0_engines\pipelines\infra\adapters.py | 评估套娃、可配置化 |
| PipelineFrequencyAdapter | wrapper | 6 | src\common\L4_0_engines\cognitive\pipeline\frequency\adapter.py | 评估套娃、可配置化 |
| SignalPipelineFactory | wrapper | 5 | src\common\L4_1_models\cognitive\temporal\signal_pipeline.py | 评估套娃、可配置化 |

## Orchestrator（75 个类）

| 类名 | 角色 | 引用文件数 | 路径 | 处置建议 |
|---|---|---|---|---|
| BaseSkillOrchestrator | base | 6 | src\common\L3_0_base\base\feature\base_orchestrator.py | 候选权威/并入 deprecated |
| SelfEvolvingOrchestratorAcquisitionMixin | base | 2 | src\common\L2_0_tools\training\self\evolving\orchestrator\trainer_acquisition_mixin.py | 候选权威/并入 deprecated |
| SelfEvolvingOrchestratorBootstrapCoreMixin | base | 1 | src\common\L5_2_services\orchestrators\self\evolving\orchestrator\bootstrap_core.py | 候选权威/并入 deprecated |
| SelfEvolvingOrchestratorBootstrapMixin | base | 5 | src\common\L5_2_services\orchestrators\self\evolving\orchestrator\bootstrap.py | 候选权威/并入 deprecated |
| SelfEvolvingOrchestratorCheckpointMixin | base | 3 | src\common\L5_2_services\self\evolving\orchestrator\checkpoint.py | 候选权威/并入 deprecated |
| SelfEvolvingOrchestratorDeepTransformerMixin | base | 3 | src\common\L2_0_tools\training\self\evolving\orchestrator\trainer_dt_mixin.py | 候选权威/并入 deprecated |
| SelfEvolvingOrchestratorDeepTransformerMixin | base | 3 | src\common\L2_0_tools\training\self\evolving\orchestrator\trainer_deep_transformer_mixin.py | 候选权威/并入 deprecated |
| SelfEvolvingOrchestratorEngineMixin | base | 2 | src\common\L2_0_tools\training\self\evolving\orchestrator\trainer_engine_mixin.py | 候选权威/并入 deprecated |
| SelfEvolvingOrchestratorLossMixin | base | 2 | src\common\L2_0_tools\training\self\evolving\orchestrator\trainer_loss_mixin.py | 候选权威/并入 deprecated |
| SelfEvolvingOrchestratorResponseMixin | base | 4 | src\common\L5_2_services\orchestrators\self\evolving\orchestrator\response.py | 候选权威/并入 deprecated |
| SelfEvolvingOrchestratorStepMixin | base | 2 | src\common\L2_0_tools\training\self\evolving\orchestrator\trainer_step.py | 候选权威/并入 deprecated |
| SelfEvolvingOrchestratorTextMixin | base | 2 | src\common\L2_0_tools\training\self\evolving\orchestrator\trainer_text_mixin.py | 候选权威/并入 deprecated |
| SelfEvolvingOrchestratorTrainerMixin | base | 8 | src\common\L2_0_tools\training\self\evolving\orchestrator\trainer.py | 候选权威/并入 deprecated |
| ServeTrainCoordinatorOrchestratorMixin | base | 1 | src\systems\whole_brain_system\L5_1_system\serve_train_coordinator_orchestrator_mixin.py | 候选权威/并入 deprecated |
| SystemOrchestratorCognitiveAsyncMixin | base | 1 | src\common\L5_2_services\orchestrators\system_orchestrator_cognitive_async_mixin.py | 候选权威/并入 deprecated |
| SystemOrchestratorParallelInitMixin | base | 2 | src\common\L5_2_services\orchestrators\system_orchestrator_parallel_init_mixin.py | 候选权威/并入 deprecated |
| SystemOrchestratorPhasesMixin | base | 2 | src\common\L5_2_services\orchestrators\system_orchestrator_phases.py | 候选权威/并入 deprecated |
| TrainingOrchestratorCore | base | 6 | src\common\L5_2_services\multi\module_registry\training\orchestrator\core.py | 候选权威/并入 deprecated |
| AISafetyConstraintOrchestrator | variant | 5 | src\common\L4_0_engines\evolution\ai\safety\constraint\orchestrator.py | 变体配置化 |
| AIVirusDefenseOrchestrator | variant | 20 | src\common\L4_0_engines\safety\security\ai\virus\defense.py | 变体配置化 |
| AdaptiveTrainingOrchestrator | variant | 1 | src\common\L4_0_engines\hardware\adaptive_training_orchestrator.py | 变体配置化 |
| AgentOrchestrator | variant | 21 | src\common\L4_0_engines\research\claw\tool\system.py | 变体配置化 |
| AntiFilterBubbleOrchestrator | variant | 2 | src\common\L4_1_models\cognitive\anti\filter\bubble.py | 变体配置化 |
| AutoLearningOrchestrator | variant | 5 | src\common\L3_0_base\models_cognitive\learning\auto_system.py | 变体配置化 |
| BrainFluidOrchestrator | variant | 26 | src\common\L4_1_models\snn\brain\fluid\orchestrator.py | 变体配置化 |
| ClosedLoopOrchestrator | variant | 9 | src\common\L4_0_engines\cognitive\orchestrators\closed\loop\orchestrator.py | 变体配置化 |
| ClosedLoopOrchestrator | variant | 9 | src\common\L3_0_base\closed\loop\orchestrator.py | 变体配置化 |
| CognitiveResourceOrchestrator | variant | 3 | src\common\L5_0_core\cognitive\resources.py | 变体配置化 |
| ConsciousnessContinuityOrchestrator | variant | 13 | src\common\L4_0_engines\cognitive\consciousness\variants\continuity.py | 变体配置化 |
| ConsciousnessGateOrchestrator | variant | 9 | src\common\L5_2_services\orchestrators\consciousness_gate\orchestrator.py | 变体配置化 |
| ConsciousnessMemeOrchestrator | variant | 6 | src\common\L5_2_services\consciousness\meme_bridge.py | 变体配置化 |
| DAGOrchestrator | variant | 6 | src\common\L4_0_engines\research\shannon\orchestrator.py | 变体配置化 |
| DeploymentOrchestrator | variant | 5 | src\common\L4_0_engines\infra\deployment\tier.py | 变体配置化 |
| DistributedComputeOrchestrator | variant | 11 | src\common\L4_0_engines\infra\distributed\compute\orchestrator.py | 变体配置化 |
| DualLineTrainingOrchestrator | variant | 7 | src\common\L5_2_services\orchestrators\dual\line\verification\orchestrator.py | 变体配置化 |
| EdgeOrchestrator | variant | 3 | src\common\L4_0_engines\vision\edge\bootstrap.py | 变体配置化 |
| ExecutionVMOrchestrator | variant | 2 | src\common\L5_2_services\execution_agency\vm\orchestrator.py | 变体配置化 |
| ExperienceLearningOrchestrator | variant | 5 | src\common\L4_1_models\cognitive\learner\experience.py | 变体配置化 |
| FireSourceOrchestrator | variant | 6 | src\common\L4_0_engines\cognitive\perception\fire_source.py | 变体配置化 |
| GlobalComputeOrchestrator | variant | 8 | src\common\L4_0_engines\infra\distributed\global_compute.py | 变体配置化 |
| HybridInferenceOrchestrator | variant | 4 | src\common\L2_0_tools\weights\export_bridge.py | 变体配置化 |
| IntegrationOrchestrator | variant | 24 | src\common\L5_2_services\orchestrators\integration_orchestrator.py | 变体配置化 |
| L5OrchestratorActionPlanner | variant | 5 | src\common\L5_2_services\orchestrators\action\planner.py | 变体配置化 |
| MobileSystemOrchestrator | variant | 2 | src\common\L3_0_base\hardware\mobile\mobile_system.py | 变体配置化 |
| MultiComputeOrchestrator | variant | 5 | src\common\L4_0_engines\hardware\compute\orchestrator.py | 变体配置化 |
| MultiModuleTrainingOrchestrator | variant | 7 | src\common\L4_0_engines\infra\training\multi_module\orchestrator.py | 变体配置化 |
| NeuroOrchestrator | variant | 7 | src\common\L4_0_engines\pipelines\neuroflow\orchestrator.py | 变体配置化 |
| OrchestratorConfig | variant | 4 | src\common\L5_2_services\orchestrators\unified\training\_types.py | 变体配置化 |
| OrchestratorReport | variant | 7 | src\common\L1_0_definitions\types\orchestrator_types.py | 变体配置化 |
| PopulationEvolutionOrchestrator | variant | 4 | src\common\L4_0_engines\evolution\growth_population.py | 变体配置化 |
| RSIOrchestrator | variant | 8 | src\common\L4_0_engines\cognitive\orchestrators\rsi_orchestrator.py | 变体配置化 |
| RealTimeAdaptiveOrchestrator | variant | 8 | src\common\L5_2_services\adaptive\compute\pipeline\adaptive.py | 变体配置化 |
| RecoveryOrchestrator | variant | 5 | src\common\L4_0_engines\safety\guard\recovery.py | 变体配置化 |
| ResearchIntegrationOrchestrator | variant | 6 | src\common\L4_1_models\cognitive\research\integration\orchestrator.py | 变体配置化 |
| RuntimeCallOrchestrator | variant | 9 | src\common\L2_0_tools\connectors\runtime_orchestrator.py | 变体配置化 |
| RuntimeMergeOrchestrator | variant | 4 | src\common\L5_2_services\runtime\merge\orchestrator.py | 变体配置化 |
| SelfEvolvingOrchestrator | variant | 49 | src\common\L5_2_services\orchestrators\self\evolving\orchestrator\__init__.py | 变体配置化 |
| SelfIncrementalOrchestrator | variant | 6 | src\common\L4_0_engines\evolution\growth_orchestrator.py | 变体配置化 |
| SensorAcquisitionOrchestrator | variant | 6 | src\common\L4_0_engines\hardware\sensors\acquisition\orchestrator.py | 变体配置化 |
| SkillOrchestrator | variant | 10 | src\common\L5_2_services\feature_assembler\orchestrator.py | 变体配置化 |
| SpatialOrchestrator | variant | 5 | src\common\L4_0_engines\pipelines\spatial\orchestrator.py | 变体配置化 |
| SubAgentOrchestrator | variant | 8 | src\common\L4_0_engines\agents\runtime\executor.py | 变体配置化 |
| SuperDeployOrchestrator | variant | 6 | src\common\L4_0_engines\hardware\compute\supercomputer_adapter.py | 变体配置化 |
| SystemOrchestrator | variant | 31 | src\common\L5_2_services\orchestrators\system_orchestrator.py | 变体配置化 |
| TerminalOrchestrator | variant | 6 | src\common\L5_1_system\terminal\orchestrator\terminal_orchestrator.py | 变体配置化 |
| TrainingOrchestratorTrainer | variant | 3 | src\common\L5_2_services\multi\module_registry\training\orchestrator\trainer.py | 变体配置化 |
| UnifiedBackupOrchestrator | variant | 6 | src\common\L4_0_engines\infra\unified\backup_storage\orchestrator.py | 变体配置化 |
| UnifiedLearnOrchestrator | variant | 9 | src\common\L2_0_tools\training\learn\orchestrator\core.py | 变体配置化 |
| UnifiedTrainingOrchestrator | variant | 17 | src\common\L5_2_services\orchestrators\unified\training\orchestrator.py | 变体配置化 |
| UnifiedTrainingOrchestrator | variant | 17 | src\common\L5_2_services\orchestrators\unified\training\_feature_mixins.py | 变体配置化 |
| WholeBrainGrowthOrchestrator | variant | 4 | src\common\L4_0_engines\evolution\growth_orchestrator.py | 变体配置化 |
| WholeBrainPopulationOrchestrator | variant | 4 | src\common\L4_0_engines\evolution\growth_population.py | 变体配置化 |
| WholeBrainSTCOrchestrator | variant | 2 | src\common\L5_2_services\whole_brain_system\stc\orchestrator.py | 变体配置化 |
| WorldviewConstructionOrchestrator | variant | 7 | src\common\L4_0_engines\knowledge\worldview_constructor.py | 变体配置化 |
| FederatedOrchestratorBridge | wrapper | 5 | src\common\L5_2_services\orchestrators\federated\orchestrator\bridge.py | 评估套娃、可配置化 |

## Trainer（38 个类）

| 类名 | 角色 | 引用文件数 | 路径 | 处置建议 |
|---|---|---|---|---|
| BaseTrainer | base | 8 | src\common\L3_0_base\base\trainer\trainer.py | 候选权威/并入 deprecated |
| SelfEvolvingOrchestratorTrainerMixin | base | 8 | src\common\L2_0_tools\training\self\evolving\orchestrator\trainer.py | 候选权威/并入 deprecated |
| SensoryTrainerMixin | base | 4 | src\common\L3_0_base\base\sensory\trainer.py | 候选权威/并入 deprecated |
| TrainerCheckpointMixin | base | 1 | src\common\L2_0_tools\training\self\evolving\orchestrator\trainer_checkpoint_mixin.py | 候选权威/并入 deprecated |
| TrainerForwardMixin | base | 1 | src\common\L2_0_tools\training\trainer_forward_mixin.py | 候选权威/并入 deprecated |
| TrainerWebMixin | base | 1 | src\common\L2_0_tools\training\self\evolving\orchestrator\trainer_web_mixin.py | 候选权威/并入 deprecated |
| AudioConsciousnessTrainer | variant | 3 | src\common\L4_0_engines\cognitive\consciousness\audio\consciousness\trainer.py | 变体配置化 |
| AvatarEvolutionTrainer | variant | 7 | src\common\L4_1_models\cognitive\avatar\evolution\trainer.py | 变体配置化 |
| BidirectionalAlignmentTrainer | variant | 5 | src\common\L4_0_engines\cognitive\language\consciousness\language\consciousness\encoder.py | 变体配置化 |
| ColdStartTrainer | variant | 4 | src\common\L2_0_tools\training\cold_start.py | 变体配置化 |
| CompleteTrainer | variant | 8 | src\common\L4_1_models\transformer\complete\training\system.py | 变体配置化 |
| EmergenceTriadTrainer | variant | 9 | src\common\L5_2_services\emergence\trainer.py | 变体配置化 |
| ImaginationDrawingTrainer | variant | 10 | src\common\L4_1_models\cognitive\painting\imagination_trainer.py | 变体配置化 |
| JEPATrainer | variant | 6 | src\common\L4_1_models\components\cognitive\self\supervised\trainer.py | 变体配置化 |
| LearnTrainer | variant | 6 | src\common\L2_0_tools\training\learn_trainer.py | 变体配置化 |
| MainLMTrainer | variant | 1 | src\common\L4_1_models\transformer\main\lm\trainer.py | 变体配置化 |
| MicroBenchTrainer | variant | 2 | src\common\L2_0_tools\micro_utils.py | 变体配置化 |
| MixedPrecisionTrainer | variant | 4 | src\common\L2_0_tools\training\mixed\precision\trainer.py | 变体配置化 |
| ModelTrainer | variant | 4 | src\common\L2_0_tools\plugins\packages\trainer.py | 变体配置化 |
| MultiModalContrastiveTrainer | variant | 4 | src\common\L4_0_engines\knowledge\semantic\unified\semantic\bridge.py | 变体配置化 |
| MyTrainer | variant | 1 | src\common\L3_0_base\base\trainer\trainer.py | 变体配置化 |
| MyTrainer | variant | 1 | src\common\L3_0_base\mixins\trainer\strategy_loop_iteration.py | 变体配置化 |
| PhysicalDataTrainer | variant | 20 | src\common\L4_0_engines\infra\training\physical\data_trainer.py | 变体配置化 |
| SNNTrainer | variant | 5 | src\common\L4_1_models\snn\learning\trainer.py | 变体配置化 |
| SelfSupervisedTrainer | variant | 6 | src\common\L3_0_base\models_cognitive\lightweight\cognitive_system.py | 变体配置化 |
| TrainerRegistry | variant | 6 | src\common\L5_2_services\orchestrators\unified\training\orchestrator.py | 变体配置化 |
| TrainerReport | variant | 3 | src\common\L1_0_definitions\types\physical\data_storage\trainer\types.py | 变体配置化 |
| TrainingEngine | variant | 208 | src\common\L2_0_tools\training\train_system\training_engine.py | 变体配置化 |
| TrainingEngine | variant | 207 | src\common\L3_0_base\mixins\trainer\strategy_quantization_loop.py | 变体配置化 |
| TrainingOrchestratorTrainer | variant | 3 | src\common\L5_2_services\multi\module_registry\training\orchestrator\trainer.py | 变体配置化 |
| UnifiedSingularTrainer | variant | 11 | src\common\L2_0_tools\training\trainer_core.py | 变体配置化 |
| VICRegTrainer | variant | 2 | src\common\L4_1_models\components\cognitive\self\supervised\trainer.py | 变体配置化 |
| VideoContrastiveTrainer | variant | 2 | src\common\L4_1_models\components\cognitive\self\supervised\trainer.py | 变体配置化 |
| VocabTrainerModelReg | variant | 4 | src\common\L5_2_services\unified\vocabulary\manager\trainer.py | 变体配置化 |
| WholeBrainTrainer | variant | 8 | src\whole_brain\training\__init__.py | 变体配置化 |
| WholeBrainTrainingEngine | variant | 204 | src\common\L4_0_engines\training\whole_brain\training_engine.py | 变体配置化 |
| WorldModelPreTrainer | variant | 4 | src\common\L4_1_models\components\cognitive\self\supervised\trainer.py | 变体配置化 |
| LegacyTrainerWrapper | wrapper | 3 | src\common\L3_0_base\base\trainer\legacy_trainer_wrapper.py | 评估套娃、可配置化 |

## Emotion（16 个类）

| 类名 | 角色 | 引用文件数 | 路径 | 处置建议 |
|---|---|---|---|---|
| BaseEmotionEvaluator | base | 5 | src\common\L3_0_base\base\emotion\evaluator.py | 候选权威/并入 deprecated |
| AmygdalaEmotionModule | variant | 18 | src\common\L4_1_models\emotion\amygdala.py | 变体配置化 |
| ConceptTreeEmotionMapper | variant | 2 | src\common\L4_1_models\cognitive\concept_tree_emotion_mapper.py | 变体配置化 |
| Emotion | variant | 55 | src\common\L1_0_definitions\types\modeling\tts_emotion_types.py | 变体配置化 |
| EmotionComparisonResult | variant | 2 | src\common\L1_0_definitions\types\cognitive\emotion_types.py | 变体配置化 |
| EmotionConcept | variant | 4 | src\common\L1_0_definitions\types\cognitive\emotion_types.py | 变体配置化 |
| EmotionMemory | variant | 3 | src\common\L3_0_base\base\emotion\evaluator.py | 变体配置化 |
| EmotionModulator | variant | 16 | src\common\L4_1_models\tts\emotion_modulator.py | 变体配置化 |
| EmotionProfile | variant | 6 | src\common\L4_1_models\tts\emotion_modulator.py | 变体配置化 |
| EmotionReconstructionHead | variant | 2 | src\common\L4_1_models\emotion\emotion_reconstruction.py | 变体配置化 |
| EmotionReconstructionTrainable | variant | 1 | src\common\L4_1_models\emotion\emotion_reconstruction_trainable.py | 变体配置化 |
| EmotionSignalBackbone | variant | 1 | src\common\L4_1_models\emotion\emotion_reconstruction.py | 变体配置化 |
| EmotionSurvivalEngine | variant | 9 | src\common\L4_0_engines\cognitive\emotion_survival_engine.py | 变体配置化 |
| EmotionVector | variant | 4 | src\common\L3_0_base\base\emotion\evaluator.py | 变体配置化 |
| SpeechEmotionTrainable | variant | 1 | src\common\L4_1_models\sensory\speech_emotion_trainable.py | 变体配置化 |
| EmotionSensorAdapter | wrapper | 1 | src\common\L3_0_base\base\sensory\sensor_adapter.py | 评估套娃、可配置化 |

## Dream（21 个类）

| 类名 | 角色 | 引用文件数 | 路径 | 处置建议 |
|---|---|---|---|---|
| DreamConsolidationPipeline | variant | 7 | src\common\L4_1_models\dream\variants\consolidation_pipeline.py | 变体配置化 |
| DreamCreativityBooster | variant | 5 | src\common\L4_1_models\dream\variants\creativity_booster.py | 变体配置化 |
| DreamDecayParams | variant | 1 | src\common\L1_0_definitions\config\forgetting_config.py | 变体配置化 |
| DreamDiaryEntry | variant | 2 | src\common\L4_1_models\dream\variants\diary_generator.py | 变体配置化 |
| DreamDiaryGenerator | variant | 5 | src\common\L4_1_models\dream\variants\diary_generator.py | 变体配置化 |
| DreamFrame | variant | 5 | src\common\L4_1_models\dream\variants\generator.py | 变体配置化 |
| DreamGenerator | variant | 9 | src\common\L4_1_models\dream\variants\generator.py | 变体配置化 |
| DreamNoiseEvent | variant | 4 | src\common\L4_1_models\dream\variants\creativity_booster.py | 变体配置化 |
| DreamPhase | variant | 3 | src\common\L4_1_models\dream\variants\_types.py | 变体配置化 |
| DreamRealityAnchoringSystem | variant | 5 | src\common\L4_1_models\dream\variants\reality_anchoring.py | 变体配置化 |
| DreamReconstructionHead | variant | 2 | src\common\L4_0_engines\cognitive\dream\time\dream_reconstruction.py | 变体配置化 |
| DreamReconstructionTrainable | variant | 1 | src\common\L4_0_engines\cognitive\dream\time\dream_reconstruction_trainable.py | 变体配置化 |
| DreamScheduleEntry | variant | 2 | src\common\L4_0_engines\vision\algorithms\isolation_layer\dream\bridge.py | 变体配置化 |
| DreamScheduler | variant | 8 | src\common\L4_0_engines\training\whole_brain\dream_scheduler.py | 变体配置化 |
| DreamSignalBackbone | variant | 1 | src\common\L4_0_engines\cognitive\dream\time\dream_reconstruction.py | 变体配置化 |
| DreamState | variant | 4 | src\common\L1_0_definitions\types\cognitive\dream_types.py | 变体配置化 |
| DreamTimeModel | variant | 13 | src\common\L4_0_engines\cognitive\dream\time\model.py | 变体配置化 |
| DreamTopology | variant | 5 | src\common\L4_1_models\dream\variants\generator.py | 变体配置化 |
| DreamVisualLog | variant | 2 | src\common\L4_0_engines\vision\algorithms\isolation_layer\dream\bridge.py | 变体配置化 |
| DreamWeightRefiner | variant | 5 | src\common\L4_0_engines\plugins\weight\dream_refiner.py | 变体配置化 |
| IsolationDreamBridge | wrapper | 2 | src\common\L4_0_engines\vision\algorithms\isolation_layer\dream\bridge.py | 评估套娃、可配置化 |

## Decoder（33 个类）

| 类名 | 角色 | 引用文件数 | 路径 | 处置建议 |
|---|---|---|---|---|
| BaseDecoder | base | 6 | src\common\L3_0_base\base\decoder\decoder.py | 候选权威/并入 deprecated |
| DecoderContractMixin | base | 7 | src\common\L3_0_base\base\decoder\decoder.py | 候选权威/并入 deprecated |
| MatrixConceptDecoderMixin | base | 2 | src\common\L4_1_models\matrix\matrix_concept_decoder_mixin.py | 候选权威/并入 deprecated |
| ArchitectureDecoder | variant | 7 | src\common\L4_0_engines\infra\architecture\decoder.py | 变体配置化 |
| AudioDecoder | variant | 8 | src\common\L4_1_models\sensory\variants\audio_models.py | 变体配置化 |
| CTCDecoder | variant | 4 | src\common\L4_0_engines\research\tesseract\engine.py | 变体配置化 |
| CognitiveConditionedDecoder | variant | 8 | src\common\L4_0_engines\cognitive\nlg\cognitive\transformer\nlg.py | 变体配置化 |
| CognitiveNLDecoder | variant | 5 | src\common\L4_1_models\cognitive\natural\language\decoder.py | 变体配置化 |
| ColorBlockDecoder | variant | 5 | src\common\L4_0_engines\vision\color_block\codec.py | 变体配置化 |
| ConceptStreamDecoder | variant | 10 | src\common\L4_1_models\matrix\concept_decoder.py | 变体配置化 |
| ConceptStreamDecoderTransformer | variant | 6 | src\common\L4_1_models\matrix\concept_decoder_tf.py | 变体配置化 |
| ConvDecoder | variant | 3 | src\common\L4_1_models\vision\generative\vision\encoder.py | 变体配置化 |
| DecoderPipeline | variant | 2 | src\common\L5_2_services\multimodal\decoder.py | 变体配置化 |
| FreqProbConceptStreamDecoder | variant | 4 | src\common\L4_1_models\integrations\freq_prob_concept_decoder.py | 变体配置化 |
| FrequencyFluctuationDecoder | variant | 6 | src\common\L4_1_models\cognitive\wave\frequency_fluctuation.py | 变体配置化 |
| HermesDecoder | variant | 5 | src\common\L4_1_models\transformer\variants\hermes.py | 变体配置化 |
| ImageDecoder | variant | 14 | src\common\L4_1_models\multimodal\image_decoder.py | 变体配置化 |
| L3ExecLoopNLDecoder | variant | 3 | src\common\L3_0_base\models_cognitive\cognitive\execution_loop.py | 变体配置化 |
| LanguageToActionDecoder | variant | 6 | src\common\L4_1_models\cognitive\language\to\action\decoder.py | 变体配置化 |
| LearnableDecoder | variant | 2 | src\common\L4_1_models\integrations\perception_spatial_learn.py | 变体配置化 |
| MTPDecoder | variant | 1 | src\whole_brain\inference\variants\mtp_decoder.py | 变体配置化 |
| MultiModalDecoder | variant | 4 | src\common\L5_2_services\multimodal\decoder.py | 变体配置化 |
| OptionalPixelDecoder | variant | 7 | src\common\L4_1_models\components\perception\visual\decoder.py | 变体配置化 |
| PerformanceConstrainedDecoder | variant | 7 | src\common\L5_2_services\performance\constrained\decoder.py | 变体配置化 |
| SNNDecoder | variant | 12 | src\common\L4_1_models\snn\brain\fluid\snn_modules.py | 变体配置化 |
| SNNOutputDecoder | variant | 7 | src\common\L4_1_models\snn\brain\fluid\orchestrator_dual_pulse.py | 变体配置化 |
| TextDecoder | variant | 6 | src\common\L5_2_services\multimodal\decoder.py | 变体配置化 |
| TextDecoder | variant | 5 | src\common\L3_0_base\base\decoder\decoder.py | 变体配置化 |
| VideoDecoder | variant | 9 | src\common\L5_2_services\multimodal\decoder.py | 变体配置化 |
| VisualDecoder | variant | 3 | src\common\L5_2_services\multimodal\decoder.py | 变体配置化 |
| BridgeConditionalDecoder | wrapper | 3 | src\common\L4_0_engines\knowledge\semantic\unified\semantic\bridge.py | 评估套娃、可配置化 |
| ConceptDecoderStepWrapper | wrapper | 2 | src\common\L4_1_models\matrix\concept_decoder.py | 评估套娃、可配置化 |
| DecoderFactory | wrapper | 4 | src\common\L5_2_services\multimodal\decoder_factory.py | 评估套娃、可配置化 |

## Predictor（21 个类）

| 类名 | 角色 | 引用文件数 | 路径 | 处置建议 |
|---|---|---|---|---|
| BaseBranchPredictor | base | 10 | src\common\L3_0_base\base\predictor\base.py | 候选权威/并入 deprecated |
| CerebellumPredictorTrainableMixin | base | 2 | src\common\L4_1_models\neural\cerebellum_predictor_trainable_mixin.py | 候选权威/并入 deprecated |
| BranchTargetBufferBranchPredictor | variant | 1 | src\common\L3_0_base\models_cognitive\cognitive\branch_predictor.py | 变体配置化 |
| CapacityPredictor | variant | 6 | src\systems\isolation_layer\analyzer.py | 变体配置化 |
| CognitiveBranchPredictor | variant | 9 | src\common\L3_0_base\models_cognitive\cognitive\branch_predictor.py | 变体配置化 |
| DiffusionPredictor | variant | 8 | src\common\L4_1_models\components\cognitive_diffusion.py | 变体配置化 |
| EmergencePredictor | variant | 6 | src\common\L4_1_models\cognitive\emergence\emergence_predictor.py | 变体配置化 |
| FlowMatchingPredictor | variant | 17 | src\common\L4_1_models\diffusion\sana_optimizer\flow_matching.py | 变体配置化 |
| GSharePredictor | variant | 2 | src\common\L3_0_base\base\predictor\variants\gshare.py | 变体配置化 |
| HierarchicalJEPAPredictor | variant | 7 | src\common\L4_1_models\cognitive\jepa\world_model\jepa_predictor.py | 变体配置化 |
| JEPADynamicsPredictor | variant | 7 | src\common\L4_1_models\cognitive\jepa\world_model\jepa_predictor.py | 变体配置化 |
| MarkovChainPredictor | variant | 3 | src\common\L4_1_models\cognitive\markov\cpu\integration.py | 变体配置化 |
| MarkovStatePredictor | variant | 2 | src\common\L3_0_base\base\predictor\variants\markov.py | 变体配置化 |
| MetaEvolutionPredictor | variant | 3 | src\common\L4_0_engines\evolution\lse\evolution\enhancer.py | 变体配置化 |
| OpticalFlowPredictor | variant | 12 | src\common\L4_0_engines\vision\optical_flow\predictor.py | 变体配置化 |
| PerceptionJEPAEncoderPredictor | variant | 3 | src\common\L4_1_models\components\perception\jepa\encoder.py | 变体配置化 |
| PerceptionJEPAPredictor | variant | 4 | src\common\L4_1_models\components\perception\jepa\encoder.py | 变体配置化 |
| PrototypePredictor | variant | 1 | src\common\L3_0_base\loop\predict_act_verify.py | 变体配置化 |
| SimpleFlowPredictor | variant | 8 | src\common\L4_0_engines\vision\oscillator_field\simple_flow_predictor.py | 变体配置化 |
| SimpleOpticalFlowPredictor | variant | 3 | src\common\L4_0_engines\cognitive\tracking\target\matrix\tracker_core.py | 变体配置化 |
| TournamentPredictor | variant | 2 | src\common\L3_0_base\base\predictor\variants\tournament.py | 变体配置化 |

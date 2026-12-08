> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 剩余 95 个断链模块分析表（待决策）

> 生成: 2026-07-06 | 来源: configs/_generated/broken95.json
> 用途: 供人工决策——每个断链模块该【重定向到候选】还是【确认废弃清理】

## 判断类型说明

- **唯一候选**: 所需符号只在一个现存模块定义，大概率可直接重定向（低风险）
- **多候选歧义**: 符号在多处定义，需你判断指向哪个
- **真废弃**: 所需符号全项目无定义，模块已彻底删除，应清理引用它的死 import
- **import***: 用了 `import *` 无法定位具体符号，需看源文件用途

## 唯一候选(可重定向?) （17个）

| 断链模块 | 所需符号 | 候选新位置 | 引用源(数) |
|---|---|---|---|
| `common.L4_0_engines.data.adaptive_entity_slots` | AdaptiveEntitySlots | common.L4_0_engines.cognitive.context.cognitive.state.bus | 1处: common\L4_0_engines\cognitive\context\cognitive\state\bus.py |
| `common.L4_0_engines.data.thin_modules.demand.demand_engine` | DEMAND_ENGINE | common.L5_0_core.camera.eye.processor | 1处: common\L4_0_engines\vision\sources\camera_eye.py |
| `common.L4_0_engines.toolkit.core_modules.code_introspector_ast` | CodeIntrospector, EdgeKind, IncrementalIndexer, NodeKind | common.L4_0_engines.cognitive.introspection.introspect_integration | 1处: common\L4_0_engines\cognitive\introspection\introspect_integration.py |
| `common.L4_0_engines.toolkit.core_modules.code_simplification_ladder` | CodeSimplificationLadder | common.L2_0_tools.engines_toolkit.simplifier | 1处: common\L4_0_engines\desktop\tiangong\ponytail\filter.py |
| `common.L4_1_models.cognitive.emergent_cognitive_system` | EmergentCognitiveSystem, EmergentConsciousnessMatrix | common.L3_0_base.models_cognitive.emergent.system | 2处: common\L4_1_models\cognitive\integrated\demo.py |
| `common.L5_0_core.audio_perception_loop_types` | _HAS_SD, _SIL_TYPES, _compute_acoustic_features, _generate_synthetic_audio | common.L5_0_core.audio.perception.loop.processor | 1处: common\L5_0_core\audio\perception\loop\processor.py |
| `common.L5_0_core.camera_eye_types` | BRIGHTNESS_BRIGHT, BRIGHTNESS_DARK, COHERENCE_HIGH_THRESH, COHERENCE_LOW_THRESH | common.L5_0_core.camera.eye.processor | 1处: common\L5_0_core\camera\eye\processor.py |
| `common.L5_0_core.demand_engine` | DEMAND_ENGINE | common.L5_0_core.camera.eye.processor | 1处: common\L5_0_core\camera\eye\processor.py |
| `systems.tiandao.L4_0_engines.api.core_modules.stream_server_routes` | cognitive_execute, diag_inference, get_sessions, get_status | common.L5_2_services.api.servers.stream | 1处: common\L5_2_services\api\servers\stream.py |
| `systems.tiandao.L4_0_engines.api.core_modules.stream_server_routes_api` | _empty_jpeg_response, _recognize_speech, audio_acoustic, audio_perception | common.L5_2_services.api.servers.stream | 1处: common\L5_2_services\api\servers\stream.py |
| `systems.tiandao.L4_0_engines.data.thin_modules.demand.demand_engine` | DEMAND_ENGINE | common.L5_0_core.camera.eye.processor | 1处: common\L2_0_tools\training\learn\orchestrator\core.py |
| `systems.tiandao.L4_0_engines.toolkit.core_modules.code_simplification_ladder` | CodeSimplificationLadder | common.L2_0_tools.engines_toolkit.simplifier | 1处: systems\tiangong\ponytail_filter.py |
| `systems.tiandao.L4_0_engines.toolkit.core_modules.mathematical_foundation` | TiandaoMathematicalFoundation | common.L2_0_tools.engines_toolkit.math | 1处: common\L2_0_tools\training\pipeline_controller.py |
| `systems.tiandao.L4_1_models.cognitive.web_learning_engine` | WebLearningEngine | common.L3_0_base.models_cognitive.web_learning.engine | 1处: common\L2_0_tools\training\learn\orchestrator\core.py |
| `systems.tiandao.L5_0_core.adaptive_data_loader_dataclasses` | ChunkAttempt, GlobalResourceMonitor, ResourceScore | common.L5_2_services.adaptive.data_storage.loader.chunk.mixin | 1处: common\L5_2_services\adaptive\data_storage\loader\chunk\mixin.py |
| `systems.tiandao.L5_0_core.live_camera_demo_types` | ATTENTION_MODES, FlowPair, Frame, PerfDict | common.L5_2_services.live.camera.demo.renderer | 1处: common\L5_2_services\live\camera\demo\renderer.py |
| `systems.tiandao.L5_0_core.multi_module_training_orchestrator_core` | TrainingOrchestratorCore | common.L5_2_services.multi.module_registry.training.orchestrator.trainer | 1处: common\L5_2_services\multi\module_registry\training\orchestrator\trainer.py |

## 真废弃(符号无定义) （18个）

| 断链模块 | 所需符号 | 候选新位置 | 引用源(数) |
|---|---|---|---|
| `common.L2_0_tools.training.meditation_optimizer_types` | ExperimentResultDict, PROJECT_ROOT, SleepStage | — | 2处: common\L4_0_engines\cognitive\meditation\optimizer.py |
| `common.L4_0_engines.cognitive.memory.memory.memory_distiller` | MemoryDistiller, get_memory_distiller | — | 1处: common\L4_0_engines\memory\optimizer.py |
| `common.L4_0_engines.infra.control.control_arbiter` | CONTROL_ARBITER | — | 3处: common\L4_0_engines\infra\desktop\loop.py |
| `common.L4_0_engines.infra.desktop.desktop_loop` | DESKTOP_LOOP | — | 2处: common\L4_0_engines\knowledge\stream\server\routes\misc.py |
| `common.L4_0_engines.safety.protocol` | HibernationLevel, HibernationManager | — | 1处: common\L4_0_engines\cognitive\wave_monitor\analyzer.py |
| `common.L4_0_engines.vision.core_modules.chinese_multimodal_encoder` | ChineseMultimodalEncoder | — | 1处: common\L4_0_engines\language\pinyin.py |
| `common.L4_1_models.action_executor` | get_action_executor | — | 1处: common\L4_1_models\decision\execution\loop.py |
| `common.L4_1_models.neural.hieroglyphic_neural_network` | HieroglyphicNeuralNetwork | — | 1处: common\L4_1_models\cognitive\concept\wave\alignment.py |
| `common.L4_1_models.neural.symbolic_neural_network` | create_chinese_symbolic_cnn_integration | — | 1处: common\L4_1_models\cognitive\chinese\enhanced\integration.py |
| `common.L5_0_core.memory_distiller` | MemoryDistiller, get_memory_distiller | — | 1处: common\L5_0_core\memory\optimizer\core.py |
| `systems.tiandao.L4_0_engines.api.core_modules.stream_server` | app, push_perception_frame | — | 1处: common\L5_2_services\orchestrators\system_orchestrator.py |
| `systems.tiandao.L4_0_engines.api.core_modules.stream_server_core` | STATE, _LogHandler, _chunk_text, _get_client_web_dir | — | 2处: common\L5_2_services\api\servers\stream.py |
| `systems.tiandao.L4_0_engines.hardware.compute.compute_backend` | BackendConfig, BackendType, ComputeBackend | — | 1处: common\L2_0_tools\communication\messaging\unified\service\bus.py |
| `systems.tiandao.L4_0_engines.infra.desktop.desktop_loop` | DESKTOP_LOOP | — | 1处: common\L5_2_services\api\stream\server\dashboard.py |
| `systems.tiandao.L4_0_engines.vision.core_modules.chinese_multimodal_encoder` | ChineseMultimodalEncoder | — | 1处: common\L2_0_tools\plugins\plugin\input\method.py |
| `systems.tiandao.L4_1_models.cognitive.intent.parser_fuzzy` | FuzzyIntentEngine, FuzzyIntentResult, INTENT_PROTOTYPES, TYPO_MAP | — | 1处: common\L2_0_tools\plugins\plugin\nl\intent.py |
| `systems.tiandao.L4_1_models.cognitive.kg_slice_manager` | KGSnapshotManager | — | 1处: common\L4_0_engines\infra\unified\backup_storage\orchestrator.py |
| `systems.tiandao.L5_0_core.decision_system` | DecisionSystem | — | 1处: common\L4_1_models\decision\execution\loop.py |

## import*无法定位符号 （4个）

| 断链模块 | 所需符号 | 候选新位置 | 引用源(数) |
|---|---|---|---|
| `common.L2_0_tools.training.extraction_other_extractors` |  +* | — | 1处: common\L4_0_engines\infra\extraction\extraction.py |
| `common.L4_0_engines.infra.extraction.extraction_detector` |  +* | — | 1处: common\L4_0_engines\infra\extraction\extraction.py |
| `common.L4_0_engines.infra.extraction.extraction_factory` |  +* | — | 1处: common\L4_0_engines\infra\extraction\extraction.py |
| `common.L4_0_engines.infra.extraction.extraction_manager` |  +* | — | 1处: common\L4_0_engines\infra\extraction\extraction.py |

## 多候选歧义(2) （21个）

| 断链模块 | 所需符号 | 候选新位置 | 引用源(数) |
|---|---|---|---|
| `common.L1_0_definitions.config.module.config_loader` | get_loaded_files, load_config | common.L1_0_definitions.config.module_registry.config_loader<br>common.L5_2_services.module_registry.config_loader | 1处: common\L4_0_engines\infra\health\boot_health.py |
| `common.L1_0_definitions.types.python_syntax_graph_types` | CONCEPT_TO_NODES, CompositionPath, SyntaxEdge, SyntaxNode | common.L2_0_tools.engines_toolkit.syntax_graph.base<br>common.L2_0_tools.engines_toolkit.syntax_graph.builder | 3处: common\L2_0_tools\engines_toolkit\syntax_graph\analyzer.py |
| `common.L2_0_tools.training.meditation_optimizer_core` | DMNMonitor, MetaAwarenessObserver, PredictiveCodingLayer | common.L2_0_tools.training.meditation.optimizer.core<br>common.L2_0_tools.training.meditation.optimizer.scheduler | 1处: common\L4_0_engines\cognitive\meditation\optimizer.py |
| `common.L2_0_tools.training.optimization.optimization_engine` | CognitiveMatrixOptimizer | common.L2_0_tools.training.optimization.engine<br>common.L4_0_engines.evolution.integration | 3处: common\L4_0_engines\cognitive\os\layer.py |
| `common.L4_0_engines.cognitive.memory.memory.cleaner` | MemoryCleaner, clean_memories_on_startup | common.L4_0_engines.memory.cleaner<br>common.L5_0_core.memory.ops.cleaner | 1处: common\L4_0_engines\memory\optimizer.py |
| `common.L4_0_engines.infra.extraction.extraction_hf` | HFExtractor +* | common.L4_0_engines.infra.extraction.factory<br>common.L4_0_engines.infra.extraction.hf | 2处: common\L4_0_engines\infra\extraction\extraction.py |
| `common.L4_0_engines.toolkit.thin_modules.diffusion.local_diffusion_engine` | FlowGuidedDenoiser, LocalDiffusionEngine | common.L2_0_tools.engines_toolkit.diffusion.local.diffusion.engine<br>common.L4_0_engines.research.local.diffusion.benchmark | 4处: common\L4_0_engines\hardware\compute\adaptive\compute\pipeline.py |
| `common.L4_0_engines.vision.core_modules.block_guided_optical_flow` | BlockGuidedOpticalFlow | common.L4_0_engines.vision.algorithms.block.guided.optical.flow<br>common.L5_2_services.block.guided.optical.flow | 1处: common\L4_0_engines\vision\live\camera\demo.py |
| `common.L4_0_engines.vision.core_modules.continuous_video_understanding` | ContinuousVideoUnderstanding, VideoUnderstandingConfig | common.L3_0_base.vision_core.continuous.video.understanding<br>common.L5_2_services.continuous.video.understanding | 2处: common\L4_0_engines\cognitive\perception\adapters\core.py |
| `common.L4_0_engines.world.simulation.simulation_engine` | EntityType, EventLogger, FallbackStrategy, MultiAgentSimPipeline | common.L4_0_engines.world.simulation.engine_core<br>common.L4_0_engines.world.simulation.integration | 1处: common\L4_0_engines\world\simulation\integration.py |
| `common.L5_0_core.yolo_weight_manager` | get_yolo_manager | common.L4_0_engines.vision.shared.vision<br>common.L4_0_engines.vision.yolo.weight.manager | 1处: common\L5_0_core\vision\yolo\chain_pipeline.py |
| `systems.tiandao.L4_0_engines.cognitive.curiosity.curiosity_engine` | CuriosityEngine | common.L1_0_definitions.types.cognitive.curiosity.engine<br>common.L4_0_engines.cognitive.curiosity.engine | 1处: common\L5_2_services\orchestrators\self\evolving\orchestrator\bootstrap.py |
| `systems.tiandao.L4_0_engines.cognitive.imagination.imagination_engine` | BrainstormEngine, get_brainstorm_engine | common.L4_0_engines.cognitive.imagination.engine<br>common.L4_1_models.cognitive.engine.brainstorm | 1处: common\L4_1_models\cognitive\engine\brainstorm.py |
| `systems.tiandao.L4_0_engines.hardware.device.device_manager` | DeviceManager, ManagedDevice, PipelineBinding | common.L4_0_engines.hardware.device.manager<br>common.L5_2_services.manager.device | 1处: common\L5_2_services\manager\device.py |
| `systems.tiandao.L4_0_engines.hardware.performance_constrained_decoder` | KernelConstraintReport, PerformanceConstrainedDecoder | common.L5_2_services.decoders.performance.constrained.decoder<br>common.L5_2_services.performance.constrained.decoder | 1处: common\L2_0_tools\training\kernel\optimization\pipeline.py |
| `systems.tiandao.L4_0_engines.infra.integration.integration_manager` | IntegrationManager | common.L4_0_engines.infra.extraction.manager<br>common.L4_0_engines.infra.integration.manager | 1处: common\L2_0_tools\training\trainer_core.py |
| `systems.tiandao.L4_0_engines.toolkit.thin_modules.diffusion.local_diffusion_engine` | LocalDiffusionEngine | common.L2_0_tools.engines_toolkit.diffusion.local.diffusion.engine<br>common.L4_0_engines.research.local.diffusion.benchmark | 1处: common\L4_1_models\multimodal\bridges\ppvctrl_bridge.py |
| `systems.tiandao.L4_0_engines.vision.core_modules.strip_rcnn_detector_adapter` | StripRCNDetectorAdapter | common.L4_0_engines.vision.algorithms.strip.rcnn.detector_adapter<br>common.L5_2_services.strip.rcnn.detector_adapter | 1处: common\L2_0_tools\plugins\strip\rcnn\plugin.py |
| `systems.tiandao.L5_0_core.continuous.video.understanding` | ContinuousVideoUnderstanding | common.L3_0_base.vision_core.continuous.video.understanding<br>common.L5_2_services.continuous.video.understanding | 1处: common\L5_2_services\neuro\visual\fusion.py |
| `systems.tiandao.L5_0_core.parameter_pass_manager_types` | ParameterValidationError | common.L2_0_tools.modeling.parameters.parameter.pass.manager<br>common.L5_2_services.parameter.pass.manager_handler | 1处: common\L5_2_services\parameter\pass\manager_handler.py |
| `systems.tiandao.genetics.enhanced_genetic_system` | EnhancedGeneticSystem | common.L4_0_engines.evolution.genetics<br>common.L4_0_engines.evolution.genetics.enhanced.genetic.system | 1处: common\L5_2_services\tiandao\stc\orchestrator.py |

## 多候选歧义(3) （18个）

| 断链模块 | 所需符号 | 候选新位置 | 引用源(数) |
|---|---|---|---|
| `common.L0_0_adapters.hardware.camera_config` | get_camera_owner, open_camera_silently, read_camera_device_index, register_camera_owner | common.L0_0_adapters.hardware.camera.config<br>common.L1_0_definitions.config.camera_config<br>common.L5_0_core.camera.config | 1处: common\L1_0_definitions\config\camera_config.py |
| `common.L2_0_tools.training.teaching.ollama_teacher_adapter` | OllamaTeacherAdapter | common.L2_0_tools.training.distill_trainer<br>common.L2_0_tools.training.teaching.multi.teacher.manager<br>common.L2_0_tools.training.teaching.ollama.teacher.adapter | 1处: common\L4_0_engines\cognitive\distillation\alg3\distillation\pipeline.py |
| `common.L3_0_base.mixins.trainer_forward_mixin` | ForwardModelMixin | common.L2_0_tools.training.trainer.forward.mixin<br>common.L2_0_tools.training.trainer_core<br>common.L2_0_tools.training.unified_trainer | 2处: common\L2_0_tools\training\trainer_core.py |
| `common.L4_0_engines.infra.backup.adaptive_frequency_attention` | AdaptiveFrequencyAttention | common.L4_0_engines.cognitive.attention.adaptive.frequency.attention<br>common.L4_0_engines.infra.unified.perception.loop.modules<br>common.L5_2_services.adaptive.frequency.attention | 1处: common\L4_0_engines\infra\unified\perception\loop\modules.py |
| `common.L4_0_engines.language.chinese.glyph.encoder` | GlyphFeatures, GlyphSemanticEncoder | common.L4_0_engines.language.chinese.glyph.chinese_glyph_encoder<br>common.L4_0_engines.vision.algorithms.chinese.multimodal.encoder<br>common.L5_2_services.chinese.multimodal.encoder | 2处: common\L4_0_engines\language\chinese\semantic\fusion.py |
| `common.L4_0_engines.toolkit.core_modules.code_introspector_resolver` | SymbolResolver | common.L2_0_tools.engines_toolkit.introspector.resolver<br>common.L4_0_engines.cognitive.introspection.introspect_integration<br>common.L4_0_engines.pipelines.meta.introspector | 1处: common\L4_0_engines\cognitive\introspection\introspect_integration.py |
| `common.L4_1_models.cognitive.cognitive_matrix` | CognitiveMatrix | common.L4_1_models.cognitive.bidirectional.loop.components<br>common.L4_1_models.cognitive.bidirectional.loop.core<br>common.L4_1_models.cognitive.bidirectional.verification.loop | 1处: common\L4_1_models\neural\architectures\gpt.py |
| `common.L4_1_models.cognitive.deep_thinking_engine` | DeepThinkingEngine | common.L3_0_base.models_cognitive.thinking.engine<br>common.L4_1_models.cognitive.codegraph.integration<br>common.L4_1_models.cognitive.deep.thinking.framework | 1处: common\L4_1_models\cognitive\codegraph\integration.py |
| `common.L4_1_models.cognitive.unified_world_model` | UnifiedWorldModel | common.L4_1_models.cognitive.unified.world.model_pkg<br>common.L4_1_models.world_model.models<br>common.L4_1_models.world_model.models.unified | 1处: common\L4_1_models\cognitive\unified\vision\system.py |
| `systems.tiandao.L4_0_engines.api.core_modules.stream_server_handlers` | _ensure_virtual_screen, _push_screen_update | common.L4_0_engines.cognitive.streaming.stream.server.handlers<br>common.L5_2_services.api.servers.stream<br>common.L5_2_services.api.stream.server.dashboard | 1处: common\L5_2_services\api\stream\server\dashboard.py |
| `systems.tiandao.L4_0_engines.language.chinese.glyph.encoder` | GlyphFeatures, GlyphSemanticEncoder | common.L4_0_engines.language.chinese.glyph.chinese_glyph_encoder<br>common.L4_0_engines.vision.algorithms.chinese.multimodal.encoder<br>common.L5_2_services.chinese.multimodal.encoder | 2处: common\L5_2_services\chinese\multimodal\encoder.py |
| `systems.tiandao.L4_1_models.cognitive.frequency_memory_system` | FrequencyMemoryManager, IntegratedConsciousnessSystem | common.L4_0_engines.memory.cleaner<br>common.L4_1_models.cognitive.frequency.memory.system<br>common.L5_0_core.memory.ops.cleaner | 1处: common\L5_0_core\memory\ops\cleaner.py |
| `systems.tiandao.L5_0_core.end_to_end_training_pipeline_core` | EndToEndTrainingPipeline | common.L2_0_tools.training.e2e.pipeline.loader<br>common.L2_0_tools.training.end.to.end.training.pipeline<br>common.L5_2_services.end.to.end.training.pipeline.trainer | 1处: common\L5_2_services\end\to\end\training\pipeline\trainer.py |
| `systems.tiandao.L5_0_core.hardware_aware_encoder` | HardwareKnowledgeGraph | common.L4_0_engines.hardware.aware.encoder<br>common.L5_2_services.hardware.aware_core<br>common.L5_2_services.performance.constrained.decoder | 1处: common\L5_2_services\performance\constrained\decoder.py |
| `systems.tiandao.L5_0_core.model_management.model_factory` | ModelManager, register_model | common.L3_0_base.models_base.model_factory<br>common.L4_1_models.base<br>common.L4_1_models.base.model_factory | 2处: common\L3_0_base\models_neural\transformer.py |
| `systems.tiandao.L5_0_core.smolvm_sandbox_adapter` | SmolvmSandboxAdapter, SmolvmSandboxConfig | common.L4_0_engines.cognitive.tianlao.isolation.chamber<br>common.L4_0_engines.evolution.genetic.isolation.evaluator<br>common.L4_0_engines.infra.sandbox.smolvm.sandbox.adapter | 1处: common\L5_2_services\tianbing\vm\orchestrator.py |
| `systems.tiandao.core.kg_self_builder` | KGSelfBuilder | common.L4_0_engines.knowledge.graph.kg.self.builder<br>common.L4_0_engines.knowledge.graph.kg.self.builder_builder<br>common.L4_1_models.cognitive.historical.time.axis | 1处: common\L5_0_core\annotation\pipeline.py |
| `systems.tiandao.core.yolo_vision_chain` | YOLOVisionChain | common.L4_0_engines.vision.shared.vision<br>common.L4_0_engines.vision.yolo.vision.chain<br>common.L5_0_core.vision.yolo.chain_pipeline | 1处: common\L5_0_core\annotation\core.py |

## 多候选歧义(4) （7个）

| 断链模块 | 所需符号 | 候选新位置 | 引用源(数) |
|---|---|---|---|
| `common.L4_0_engines.api.core_modules.stream_server_handlers` | _ensure_virtual_screen | common.L4_0_engines.cognitive.streaming.stream.server.handlers<br>common.L4_0_engines.knowledge.stream.server.routes.misc<br>common.L5_2_services.api.servers.stream | 1处: common\L4_0_engines\knowledge\stream\server\routes\misc.py |
| `common.L5_0_core.constants` | DATA_DIR, LOGS_DIR, PROJECT_ROOT | common.L1_0_definitions<br>common.L1_0_definitions.constants<br>common.L5_2_services.path | 2处: common\L5_0_core\memory\ops\preloader.py |
| `common.L5_0_core.stream_server` | STATE, _get_system_singleton | common.L4_0_engines.cognitive.streaming.stream.server.handlers<br>common.L4_0_engines.knowledge.stream.server.routes.misc<br>common.L5_2_services.api.servers.stream | 1处: common\L5_0_core\camera\eye\processor.py |
| `common.L5_0_core.yolo_vision_chain` | YOLODetectorBackend | common.L4_0_engines.vision.yolo.vision.chain<br>common.L5_0_core.camera.eye.processor<br>common.L5_0_core.vision.yolo.chain_detector | 1处: common\L5_0_core\camera\eye\processor.py |
| `systems.tiandao.L5_0_core.constants` | PROJECT_ROOT, resolve | common.L1_0_definitions<br>common.L1_0_definitions.constants<br>common.L5_2_services.path | 4处: common\L5_2_services\api_registry\registry\endpoint_registry.py |
| `systems.tiandao.L5_0_core.manager.config` | ConfigManager | common.L1_0_definitions<br>common.L1_0_definitions.config<br>common.L1_0_definitions.config.manager | 1处: common\L5_2_services\manager\system.py |
| `systems.tiandao.L5_0_core.runtime_self_validator_engine` | get_validator | common.L4_0_engines.cognitive.validator.runtime.self.validator_engine<br>common.L4_0_engines.infra.validation.runtime.self.validator<br>common.L5_2_services.runtime_validator.checkpoint | 1处: common\L5_2_services\runtime_validator\checkpoint.py |

## 多候选歧义(5) （7个）

| 断链模块 | 所需符号 | 候选新位置 | 引用源(数) |
|---|---|---|---|
| `common.L4_0_engines.api.core_modules.stream_server_core` | STATE | common.L4_0_engines.cognitive.streaming.stream.server.handlers<br>common.L4_0_engines.knowledge.stream.server.routes.misc<br>common.L4_0_engines.pipelines.streaming.stream_integration | 1处: common\L4_0_engines\cognitive\integrations\variants\touch.py |
| `common.L4_0_engines.language.chinese.semantic.encoder` | SemanticConceptEncoder | common.L4_0_engines.language.chinese.semantic.chinese_semantic_encoder<br>common.L4_0_engines.language.chinese.semantic.fusion<br>common.L4_0_engines.vision.algorithms.chinese.multimodal.encoder | 2处: common\L4_0_engines\language\chinese\semantic\fusion.py |
| `systems.tiandao.L4_0_engines.language.chinese.semantic.encoder` | SemanticConceptEncoder | common.L4_0_engines.language.chinese.semantic.chinese_semantic_encoder<br>common.L4_0_engines.language.chinese.semantic.fusion<br>common.L4_0_engines.vision.algorithms.chinese.multimodal.encoder | 2处: common\L5_2_services\chinese\multimodal\encoder.py |
| `systems.tiandao.L5_0_core.agent_thor_types` | EventType | common.L4_0_engines.agents.thor.engine<br>common.L5_2_services.agent.thor.broadcast<br>common.L5_2_services.orchestrators.action.recorder | 1处: common\L5_2_services\agent\thor\broadcast.py |
| `systems.tiandao.L5_0_core.extraction_types` | ExtractResult, ModelIdentity | common.L1_0_definitions<br>common.L1_0_definitions.types<br>common.L1_0_definitions.types.extraction_types | 1处: common\L5_2_services\runtime\extraction_base.py |
| `systems.tiandao.L5_0_core.runtime_self_validator_types` | DiffReport, DiffSeverity | common.L4_0_engines.cognitive.validator.runtime.self.validator_engine<br>common.L4_0_engines.infra.validation.runtime.self.validator<br>common.L5_2_services.runtime_validator.comparator | 1处: common\L5_2_services\runtime_validator\comparator.py |
| `systems.tiandao.L5_0_core.self_evolving_pipeline` | TrainingLogReplay | common.L4_0_engines.evolution.self_evolving.self.evolving.pipeline<br>common.L4_0_engines.evolution.self_evolving.self.evolving.system<br>common.L5_2_services.orchestrators.self.evolving.orchestrator | 1处: common\L5_2_services\self\evolving\orchestrator\checkpoint.py |

## 多候选歧义(8) （1个）

| 断链模块 | 所需符号 | 候选新位置 | 引用源(数) |
|---|---|---|---|
| `systems.tiandao.L5_0_core.trunk_types` | TrunkStepResult | common.L1_0_definitions<br>common.L1_0_definitions.types<br>common.L1_0_definitions.types.trunk_types | 1处: common\L5_2_services\trunk\gradient_mixin.py |

## 多候选歧义(10) （1个）

| 断链模块 | 所需符号 | 候选新位置 | 引用源(数) |
|---|---|---|---|
| `systems.tiandao.L5_0_core.claw_tool_system` | AgentOrchestrator, PermissionLevel, ToolRegistry, ToolSpec | common.L4_0_engines.cognitive.introspection.introspect_integration<br>common.L4_0_engines.evolution.integration<br>common.L4_0_engines.evolution.self.improvement.integration | 2处: common\L5_2_services\api_registry\knowledge\kb_integration.py |

## 多候选歧义(13) （1个）

| 断链模块 | 所需符号 | 候选新位置 | 引用源(数) |
|---|---|---|---|
| `common.L4_0_engines.infra.backup.agent_plugin_registry` | PluginContext | common.L2_0_tools.plugins.agent.plugin.registry<br>common.L2_0_tools.plugins.plugin.confidence.booster<br>common.L2_0_tools.plugins.plugin.detection.logger | 1处: common\L4_0_engines\pipelines\neuroflow\loop_engine.py |

# 连接普查清单 (P1 自动生成)

> 由 `scripts/scan_connections.py` 生成，纯只读扫描结果。

## 概况

| 指标 | 值 |
|------|----|
| 总 .py 文件 | 3914 |
| 连接节点(模块) | 3914 |
| 内部 import 边 | 3513 |
| 连接型文件(胶水) | 459 (11.7%) |
| **薄胶水文件(可优先降解为配置)** | **79** |

## 连接变换类型分布（同一种变换重复多少次）

| 变换类型 | 出现文件数 |
|----------|-----------|
| gate | 176 |
| encode | 176 |
| fuse | 173 |
| align | 104 |
| project | 103 |
| decode | 74 |
| calibrate | 40 |

## 薄胶水文件 TOP 40（连接多、自身逻辑少 → 降解为「配置边+通用算子」候选）

| 模块 | 连接数 | 方法数 | 变换类型 | 连接的组件(前3) |
|------|:------:|:------:|----------|----------------|
| `common.L4_0_engines.knowledge.stream.server.routes.misc` | 34 | 0 | gate | core, handlers, loader |
| `common.L1_0_definitions.types.__init__` | 25 | 0 | align | evolution_types, programming_types, security_types |
| `common.L5_2_services.opencli.runtime.runtime` | 12 | 5 | - | L3_0_base, errors, types |
| `common.L4_0_engines.cognitive.introspection.introspect_integration` | 8 | 0 | align,gate | types, ast, resolver |
| `common.L4_0_engines.research.integrated.module_collection.bridge` | 8 | 6 | align,gate | L3_0_base, event_bus, hallucination_suppressor |
| `common.L5_2_services.orchestrators.self.evolving.orchestrator.__init__` | 7 | 1 | project,fuse,decode | bootstrap, trainer, response |
| `common.L2_0_tools.research.shannon.pipeline` | 6 | 0 | fuse | agent_registry, orchestrator, manager |
| `common.L4_0_engines.evolution.integration` | 6 | 0 | gate | engine, optimizer, monitor |
| `common.L4_1_models.cognitive.codegraph.integration` | 6 | 0 | project,align,gate,encode | engine, graph, semantic_bridge |
| `common.L4_1_models.cognitive.ds4.patterns.integration` | 6 | 5 | align,gate,encode | monitor, signal_pipeline, signal_pipeline |
| `common.L5_2_services.opencli.integration` | 6 | 0 | gate | system, context, tool_integration |
| `systems.tiandao.unified_imports` | 6 | 0 | align | security, command, resolver |
| `common.L2_0_tools.seeds.model_adapter` | 5 | 6 | - | tool_base, compliance, provenance |
| `common.L2_0_tools.training.unified_trainer` | 5 | 0 | - | trainer_config, data_pipeline, trainer_forward_mixin |
| `common.L4_0_engines.agents.tools.real_tools` | 5 | 3 | - | integrator, tool_registry, canon |
| `common.L4_0_engines.infra.registry.auto.register.service` | 5 | 6 | - | L3_0_base, scanner, reloader |
| `common.L4_0_engines.vision.algorithms.chinese.multimodal.encoder` | 5 | 0 | align,fuse,encode | encoder, encoder, encoder |
| `common.L5_0_core.kg.self.builder_knowledge` | 5 | 0 | fuse | L3_0_base, knowledge, knowledge |
| `common.L5_2_services.chinese.multimodal.encoder` | 5 | 0 | align,fuse,encode | encoder, encoder, encoder |
| `common.L5_2_services.weight.export.bridge` | 5 | 0 | fuse | L3_0_base, export_bridge, export_bridge |
| `common.L2_0_tools.seeds.pretrained_inject` | 4 | 0 | project,gate | extractors, extractors, model_adapter |
| `common.L3_0_base.omni.pipeline` | 4 | 5 | fuse,encode | module, config, encoder |
| `common.L4_0_engines.evolution.self.improvement.integration` | 4 | 0 | gate | improvement, context, system |
| `common.L4_0_engines.infra.health.boot_health` | 4 | 0 | encode | config_loader, reporter, engine |
| `common.L4_0_engines.research.claw.integration` | 4 | 0 | gate,encode | system, version, context |
| `common.L4_0_engines.research.memetics.integration` | 4 | 0 | gate | connectors, engine, engine |
| `common.L4_1_models.cognitive.optimization.__init__` | 4 | 0 | fuse | turboquant_optimizer, joint_accelerator, model_fusion |
| `common.L4_1_models.core.__init__` | 4 | 0 | project,align,fuse | align_fc, fusion_weight, modeling |
| `common.L5_2_services.training.worldview_constructor` | 4 | 0 | - | L3_0_base, worldview_constructor, worldview_constructor |
| `systems.tiangong.__init__` | 4 | 5 | - | L3_0_base, ponytail_filter, work_monitor |
| `common.L2_0_tools.plugins.packages.types` | 3 | 0 | align | core_types, cognition_types, tool_base |
| `common.L2_0_tools.vision.visualization.graph_builder` | 3 | 0 | - | base, base, base |
| `common.L4_0_engines.cognitive.integrations.variants.touch` | 3 | 3 | - | L3_0_base, system_registry, stream_server_core |
| `common.L4_0_engines.cognitive.wave_monitor.monitor` | 3 | 0 | - | wave_monitor, core, analyzer |
| `common.L4_0_engines.knowledge.graph.kg.self.builder.__init__` | 3 | 0 | align,fuse | builder_types, storage, builder_builder |
| `common.L4_0_engines.knowledge.graph.kg.verify.bridge` | 3 | 0 | project,encode | canon, output_validator, verification |
| `common.L4_0_engines.research.sana.world.opt.optimizer` | 3 | 6 | fuse,gate,calibrate,encode | L3_0_base, world, world |
| `common.L4_0_engines.vision.__init__` | 3 | 0 | align,fuse | matrix, ancps_engine, subpixel_registration |
| `common.L4_1_models.cognitive.protocol.__init__` | 3 | 0 | - | mcp_protocol, integrator, permission_system |
| `common.L4_1_models.cognitive.retrieval.__init__` | 3 | 0 | align,fuse,gate | knowledge_queries, hybrid_retriever, semantic_bridge |

## 厚连接文件 TOP 20（连接多但含独立算法 → 算法抽基类，连接部分再降解）

| 模块 | 连接数 | 方法数 | 变换类型 |
|------|:------:|:------:|----------|
| `common.L4_0_engines.desktop.virtual_desktop` | 2 | 72 | project,gate,encode,decode |
| `common.L4_0_engines.cognitive.perception.fire_source` | 1 | 54 | fuse,encode |
| `common.L4_0_engines.agents.thor.engine` | 3 | 52 | gate,encode,decode |
| `common.L4_0_engines.research.oma.engine` | 2 | 49 | gate |
| `common.L4_1_models.cognitive.temporal.signal_pipeline` | 1 | 49 | gate |
| `common.L4_0_engines.pipelines.infra.adapters` | 1 | 48 | align,fuse,decode |
| `common.L4_0_engines.desktop.services.social.channel.adapter` | 2 | 47 | decode |
| `common.L5_1_system.tiandao_system` | 31 | 46 | project,encode,decode |
| `common.L4_0_engines.agents.strategy.core.strategy.engine` | 2 | 46 | project,fuse,gate,encode |
| `common.L4_0_engines.research.autoglm.engine` | 2 | 46 | - |
| `common.L4_1_models.hilbert.consciousness_space` | 2 | 45 | project,fuse,gate,encode |
| `common.L4_0_engines.pipelines.infra.scheduler` | 5 | 44 | calibrate,encode |
| `common.L4_1_models.matrix.variants.multimodal` | 5 | 44 | project,align,fuse,gate,encode,decode |
| `common.L4_1_models.snn.brain.fluid.orchestrator` | 5 | 44 | project,gate,encode,decode |
| `common.L4_0_engines.infra.distributed.global_compute` | 3 | 42 | gate,encode,decode |
| `common.L2_0_tools.communication.networking.oss_connector` | 2 | 42 | project,decode |
| `common.L2_0_tools.path.manager` | 2 | 42 | project,encode |
| `common.L2_0_tools.training.optimization.convergence_optimizer` | 1 | 42 | project,gate,calibrate,decode |
| `common.L4_1_models.cognitive.integration.flow.config` | 2 | 41 | fuse,gate |
| `common.L4_0_engines.cognitive.consciousness.variants.continuity` | 3 | 40 | gate,decode |
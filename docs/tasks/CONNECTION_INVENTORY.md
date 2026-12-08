# 连接普查清单 (P1 自动生成)

> 由 `scripts/scan_connections.py` 生成，纯只读扫描结果。

## 概况

| 指标 | 值 |
|------|----|
| 总 .py 文件 | 2932 |
| 连接节点(模块) | 2932 |
| 内部 import 边 | 2922 |
| 连接型文件(胶水) | 420 (14.3%) |
| **薄胶水文件(可优先降解为配置)** | **63** |

## 连接变换类型分布（同一种变换重复多少次）

| 变换类型 | 出现文件数 |
|----------|-----------|
| gate | 179 |
| encode | 169 |
| fuse | 161 |
| project | 95 |
| align | 88 |
| decode | 68 |
| calibrate | 40 |

## 薄胶水文件 TOP 40（连接多、自身逻辑少 → 降解为「配置边+通用算子」候选）

| 模块 | 连接数 | 方法数 | 变换类型 | 连接的组件(前3) |
|------|:------:|:------:|----------|----------------|
| `systems.tiandao.L4_0_engines.knowledge.stream.server.routes.misc` | 34 | 0 | gate | stream_server_core, stream_server_handlers, loader |
| `systems.tiandao.L4_0_engines.research.integrated.module_collection.bridge` | 8 | 6 | align,gate | L3_0_base, event_bus, hallucination_suppressor |
| `systems.tiandao.L4_0_engines.cognitive.introspection.introspect_integration` | 7 | 0 | align,gate | code_introspector_ast, code_introspector_resolver, introspector |
| `systems.tiandao.L4_0_engines.evolution.integration` | 7 | 0 | align,gate | engine, context, optimizer |
| `systems.tiandao.unified_imports` | 6 | 0 | align | tools, security, command |
| `systems.tiandao.L4_0_engines.research.memetics.integration` | 6 | 0 | gate,calibrate | engine, engine, context |
| `systems.tiandao.L4_1_models.cognitive.codegraph.integration` | 6 | 0 | project,align,gate,encode | deep_thinking_engine, graph, semantic_bridge |
| `systems.tiandao.L4_1_models.cognitive.ds4.patterns.integration` | 6 | 5 | align,gate,encode | monitor, signal_pipeline, signal_pipeline |
| `systems.tiandao.L5_2_services.orchestrators.self.evolving.orchestrator.__init__` | 6 | 1 | project,fuse | self_evolving_orchestrator_bootstrap, self_evolving_orchestrator_trainer, self_evolving_orchestrator_response |
| `common.L2_0_tools.seeds.model_adapter` | 5 | 6 | - | tool_base, compliance, provenance |
| `common.L2_0_tools.training.unified_trainer` | 5 | 0 | - | trainer_config, data_pipeline, trainer_forward_mixin |
| `systems.tiandao.L4_0_engines.agents.tools.real_tools` | 5 | 3 | - | integrator, tool_registry, canon |
| `systems.tiandao.L4_0_engines.infra.registry.auto.register.service` | 5 | 6 | - | L3_0_base, scanner, reloader |
| `systems.tiandao.L4_0_engines.research.micro.integration` | 5 | 1 | gate | context, system, system |
| `systems.tiandao.L4_0_engines.research.shannon.integration` | 5 | 1 | gate | context, system, system |
| `systems.tiandao.L4_0_engines.vision.algorithms.chinese.multimodal.encoder` | 5 | 0 | align,fuse,encode | encoder, encoder, encoder |
| `systems.tiandao.L5_2_services.chinese.multimodal.encoder` | 5 | 0 | align,fuse,encode | encoder, encoder, encoder |
| `common.L3_0_base.omni.pipeline` | 4 | 5 | fuse,encode | module, config, encoder |
| `systems.tiandao.L4_0_engines.desktop.mano.integration` | 4 | 0 | gate | context, system, system |
| `systems.tiandao.L4_0_engines.evolution.self.improvement.integration` | 4 | 0 | gate | improvement, context, system |
| `systems.tiandao.L4_0_engines.infra.health.boot_health` | 4 | 0 | encode | config_loader, reporter, engine |
| `systems.tiandao.L4_0_engines.knowledge.graph.kg.self.builder.__init__` | 4 | 0 | align,fuse | builder_types, storage, knowledge |
| `systems.tiandao.L4_0_engines.language.llama.integration` | 4 | 0 | gate | context, system, system |
| `systems.tiandao.L4_0_engines.pipelines.streaming.stream_integration` | 4 | 0 | gate | context, system, system |
| `systems.tiandao.L4_0_engines.research.claw.integration` | 4 | 0 | gate,encode | system, version, context |
| `systems.tiandao.L4_0_engines.world.simulation.integration` | 4 | 0 | fuse,gate | context, system, system |
| `systems.tiandao.L4_1_models.cognitive.optimization.__init__` | 4 | 0 | fuse | turboquant_optimizer, joint_accelerator, model_fusion |
| `systems.tiandao.L4_1_models.core.__init__` | 4 | 0 | project,align,fuse | align_fc, fusion_weight, modeling |
| `systems.tiandao.L5_2_services.api.kb.integration` | 4 | 0 | gate | context, system, system |
| `systems.tiangong.__init__` | 4 | 5 | - | L3_0_base, ponytail_filter, work_monitor |
| `systems.tianbing.__init__` | 3 | 5 | - | L3_0_base, army, scheduler |
| `systems.tiandao.L4_0_engines.cognitive.integrations.variants.touch` | 3 | 3 | - | L3_0_base, system_registry, stream_server_core |
| `systems.tiandao.L4_0_engines.cognitive.wave_monitor.monitor` | 3 | 0 | - | wave_monitor, core, analyzer |
| `systems.tiandao.L4_0_engines.knowledge.graph.kg.verify.bridge` | 3 | 0 | project,encode | canon, output_validator, verification |
| `systems.tiandao.L4_0_engines.research.sana.world.opt.optimizer` | 3 | 6 | fuse,gate,calibrate,encode | L3_0_base, world, world |
| `systems.tiandao.L4_0_engines.vision.__init__` | 3 | 0 | align,fuse | matrix, ancps_engine, subpixel_registration |
| `systems.tiandao.L4_1_models.cognitive.protocol.__init__` | 3 | 0 | - | mcp_protocol, integrator, permission_system |
| `systems.tiandao.L4_1_models.cognitive.retrieval.__init__` | 3 | 0 | align,fuse,gate | knowledge_queries, hybrid_retriever, semantic_bridge |
| `systems.tiandao.L4_1_models.transformer.msa.block.sparse.attention` | 3 | 6 | project,align,gate | L3_0_base, indexer, attention |
| `systems.tiandao.L5_2_services.api.integration.llama_integration` | 3 | 0 | gate | executor, claw_tool, context |

## 厚连接文件 TOP 20（连接多但含独立算法 → 算法抽基类，连接部分再降解）

| 模块 | 连接数 | 方法数 | 变换类型 |
|------|:------:|:------:|----------|
| `systems.tiandao.L4_0_engines.cognitive.perception.fire_source` | 2 | 57 | fuse,encode |
| `systems.tiandao.L4_0_engines.agents.thor.engine` | 2 | 52 | gate,encode,decode |
| `systems.tiandao.L4_1_models.cognitive.temporal.signal_pipeline` | 1 | 49 | gate |
| `systems.tiandao.L4_0_engines.pipelines.infra.adapters` | 1 | 48 | align,fuse,decode |
| `systems.tiandao.L4_0_engines.desktop.services.social.channel.adapter` | 1 | 47 | decode |
| `systems.tiandao.L4_0_engines.research.autoglm.engine` | 1 | 47 | - |
| `systems.tiandao.L5_1_system.tiandao_system` | 28 | 46 | project,encode,decode |
| `systems.tiandao.L4_0_engines.agents.strategy.core.strategy.engine` | 1 | 46 | project,fuse,gate,encode |
| `common.L2_0_tools.communication.distributed.global.compute.network` | 2 | 45 | gate,encode,decode |
| `systems.tiandao.L4_0_engines.cognitive.consciousness.variants.continuity` | 2 | 45 | gate,encode,decode |
| `common.L2_0_tools.training.render.pipeline_core` | 1 | 45 | gate,calibrate,encode |
| `systems.tiandao.L4_0_engines.pipelines.infra.scheduler` | 4 | 44 | calibrate,encode |
| `common.L4_1_models.snn.brain.fluid.orchestrator` | 3 | 44 | gate,encode,decode |
| `common.L4_1_models.hilbert.consciousness_space` | 1 | 44 | project,fuse,gate,encode |
| `common.L2_0_tools.communication.networking.oss_connector` | 2 | 42 | project,decode |
| `common.L2_0_tools.path.manager` | 2 | 42 | project,encode |
| `common.L2_0_tools.training.optimization.convergence_optimizer` | 1 | 42 | project,gate,calibrate,decode |
| `systems.tiandao.L4_1_models.cognitive.integration.flow.config` | 2 | 41 | fuse,gate |
| `systems.tiandao.L4_0_engines.hardware.sensors.sensor.pool.orchestrator` | 1 | 41 | align,fuse,gate,encode |
| `systems.tiandao.L4_1_models.cognitive.historical.time.axis` | 4 | 40 | align,gate |

---

## 配置文件联动矩阵（2026-07-09）

> 来源：[CONFIG_ECOSYSTEM_UNIFICATION_PLAN.md](./CONFIG_ECOSYSTEM_UNIFICATION_PLAN.md)
> 校验脚本：[scripts/_sync_alias_from_migration.py](../../scripts/_sync_alias_from_migration.py)

### 配置加载链

```
configs/alias_registry.yaml ──→ ConfigIntegrator ──→ LazyModuleAlias（sys.modules 拦截）
                                    │
configs/system_migration/    ──→ MigrationResolver ──→ resolve_path / resolve_class
  file_migration.yaml                                 （独立，与上面未打通 ⚠️）
  model_alias.yaml

configs/foundation_baseclasses.yaml ──→ FUNCTION_ALIASES ──→ L3_0_base.__getattr__

configs/wiring/wiring_*.yaml  ──→ scripts only ──→ （运行时未加载 🟡）
```

### 互检脚本清单

| 脚本 | 检查项 | 状态 |
|------|--------|------|
| `scripts/_sync_alias_from_migration.py` | alias_registry ↔ file_migration 同步 | ✅ 通过（0 缺失） |
| `scripts/_check_fallback_coverage.py` | yaml 是否全覆盖 5 个薄壳 fallback | ✅ 通过（100%） |
| `scripts/_rewrite_dynamic_imports.py` | dynamic_imports.yaml 路径过期检测+重写 | 🟡 部分（1/21 安全重写） |
| `scripts/_cross_check_model_alias_baseclasses.py` | model_alias ↔ foundation_baseclasses 互检 | ⚪ 待创建 |

### 配置真相源规则（v4，2026-07-09 生效）

1. **alias_registry.yaml 为唯一真相源** — 5 个薄壳 + PipelineValidator 的硬编码 fallback 已全部清空
2. **新增/删除映射只改 yaml** — 不再需要同步改代码
3. **file_migration 独立管理** — 与 alias_registry 通过互检脚本保持同步
4. **wiring/* 非权威配置** — 由 scripts 自动生成，运行时不加载
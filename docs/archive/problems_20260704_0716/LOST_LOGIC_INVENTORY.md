# 751 条真丢失功能域语义盘点报告

> 来源: configs/wiring/name_migration_map.json lost 列表
> 总数: 786 条

---

## 总体分布

| 功能域 | 数量 | 占比 |
|--------|:---:|:---:|
| 工具集成 | 184 | 23.4% |
| 认知系统 | 148 | 18.8% |
| 配置管理 | 112 | 14.2% |
| 基础设施 | 66 | 8.4% |
| 世界模型 | 65 | 8.3% |
| 学习进化 | 53 | 6.7% |
| 感知系统 | 42 | 5.3% |
| 安全防护 | 32 | 4.1% |
| 代理执行 | 30 | 3.8% |
| 神经网络 | 18 | 2.3% |
| 记忆系统 | 15 | 1.9% |
| 知识图谱 | 13 | 1.7% |
| 语言处理 | 8 | 1.0% |

---

## 各域详细分析


### 工具集成（184 条）

**典型样本:**

```
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 152, 'old': 'systems.tiandao.core.stc_tool_registry', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 276, 'old': 'tiandao.L2_0_tools.dependency_compatibility', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 281, 'old': 'tiandao.L2_0_tools.dependency_manager', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 286, 'old': 'tiandao.L2_0_tools.dynamic_importer', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 316, 'old': 'tiandao.L2_0_tools.function_aliases_data', 'class': None}
```

**判断: 大规模历史重构残留** — 整个命名空间迁移后未清理配置引用。


### 认知系统（148 条）

**典型样本:**

```
  {'yaml': 'configs/cognitive_matrix_assembly.yaml', 'line': 91, 'old': 'common.L4_1_models.perception.touch.touch_encoder', 'class': None}
  {'yaml': 'configs/cognitive_matrix_assembly.yaml', 'line': 348, 'old': 'common.L4_1_models.neural.subspace.universal_subspace', 'class': None}
  {'yaml': 'configs/cognitive_matrix_assembly.yaml', 'line': 434, 'old': 'common.L4_1_models.neural.learning.stdp_learning', 'class': None}
  {'yaml': 'configs/cognitive_matrix_assembly.yaml', 'line': 450, 'old': 'common.L4_1_models.snn.spike.spike_processing', 'class': None}
  {'yaml': 'configs/cognitive_matrix_assembly.yaml', 'line': 588, 'old': 'systems.tiandao.L4_0_engines.modeling.corpus_callosum', 'class': None}
```

**判断: 大规模历史重构残留** — 整个命名空间迁移后未清理配置引用。


### 配置管理（112 条）

**典型样本:**

```
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 349, 'old': 'tiandao.refine', 'class': None}
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 365, 'old': 'tiandao.detect', 'class': None}
  {'yaml': 'configs/trunk_pipeline.yaml', 'line': 189, 'old': 'systems.tiandao.L4_0_engines.modeling', 'class': None}
  {'yaml': 'configs/layers/layer1_adapters/layer1_adapters_part1.yaml', 'line': 39, 'old': 'tiandao.base.base_composer', 'class': None}
  {'yaml': 'configs/layers/layer1_adapters/layer1_adapters_part1.yaml', 'line': 63, 'old': 'tiandao.base.base_device', 'class': None}
```

**判断: 大规模历史重构残留** — 整个命名空间迁移后未清理配置引用。


### 基础设施（66 条）

**典型样本:**

```
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 33, 'old': 'systems.tiandao.core.concept_label_bridge', 'class': None}
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 44, 'old': 'tiandao.L5_0_core.unified_separated_architecture', 'class': None}
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 49, 'old': 'systems.tiandao.core.stable_inheritance_system', 'class': None}
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 54, 'old': 'systems.tiandao.core.deployment_tier', 'class': None}
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 76, 'old': 'systems.tiandao.core.game_theory_integrator', 'class': None}
```

**判断: 大规模历史重构残留** — 整个命名空间迁移后未清理配置引用。


### 世界模型（65 条）

**典型样本:**

```
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 60, 'old': 'systems.tiandao.core.environment_health_monitor', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 139, 'old': 'systems.tiandao.models.world_model.pe_field_world_model', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 566, 'old': 'tiandao.L2_0_tools.infra.core_modules.environment_health_monitor', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 766, 'old': 'tiandao.L2_0_tools.infra.runtime.runtime_environment', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 1026, 'old': 'tiandao.L2_0_tools.plugins.plugin_nvidia_world_model', 'class': None}
```

**判断: 大规模历史重构残留** — 整个命名空间迁移后未清理配置引用。


### 学习进化（53 条）

**典型样本:**

```
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 81, 'old': 'systems.tiandao.core.model_evolution_system', 'class': None}
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 200, 'old': 'common.L3_0_base.core.evolution_velocity_limiter', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 531, 'old': 'tiandao.L2_0_tools.infra.architecture.architecture_evolution', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 536, 'old': 'tiandao.L2_0_tools.infra.architecture.architecture_evolver', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 911, 'old': 'tiandao.L2_0_tools.modeling_model.model_evolution_system', 'class': None}
```

**判断: 大规模历史重构残留** — 整个命名空间迁移后未清理配置引用。


### 感知系统（42 条）

**典型样本:**

```
  {'yaml': 'configs/hardware_registry.yaml', 'line': 203, 'old': 'systems.tiandao.core.visual_perception_adapter', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 611, 'old': 'tiandao.L2_0_tools.infra.core_modules.unified_perception_loop_modules', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 1126, 'old': 'tiandao.L2_0_tools.plugins.packages.meta_feature_visualizer', 'class': None}
  {'yaml': 'configs/perception_subscriptions.yaml', 'line': 18, 'old': 'tiandao.L5_0_core.knowledge_graph_integration', 'class': None}
  {'yaml': 'configs/perception_subscriptions.yaml', 'line': 41, 'old': 'tiandao.scripts.tiandao_auto_master', 'class': None}
```

**判断: 中等规模丢失** — 部分子系统/模块被重构或移除。


### 安全防护（32 条）

**典型样本:**

```
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 175, 'old': 'systems.tiandao.core.tiandao_security_orchestra', 'class': None}
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 180, 'old': 'systems.tiandao.core.ai_virus_defense', 'class': None}
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 190, 'old': 'systems.tiandao.core.autonomous_safety_protocol', 'class': None}
  {'yaml': 'configs/layers/layer1_adapters/layer1_adapters_part2.yaml', 'line': 601, 'old': 'tiandao.L4_0_engines.pipelines.execution.execution_guard', 'class': None}
  {'yaml': 'configs/layers/layer1_adapters/layer1_adapters_part2.yaml', 'line': 735, 'old': 'tiandao.L4_0_engines.safety.permissions.four_level_permissions', 'class': None}
```

**判断: 中等规模丢失** — 部分子系统/模块被重构或移除。


### 代理执行（30 条）

**典型样本:**

```
  {'yaml': 'configs/module_registry.yaml', 'line': 193, 'old': 'systems.tiandao.core.spatialclaw_agent', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 246, 'old': 'tiandao.L2_0_tools.agent_tool_registry', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 641, 'old': 'tiandao.L2_0_tools.infra.extraction.extraction_detector', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 646, 'old': 'tiandao.L2_0_tools.infra.extraction.extraction_factory', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 651, 'old': 'tiandao.L2_0_tools.infra.extraction.extraction_hf', 'class': None}
```

**判断: 中等规模丢失** — 部分子系统/模块被重构或移除。


### 神经网络（18 条）

**典型样本:**

```
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 327, 'old': 'systems.tiandao.models.neural.subspace.universal_subspace', 'class': None}
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 330, 'old': 'systems.tiandao.models.neural.model_subspace_integration', 'class': None}
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 334, 'old': 'systems.tiandao.models.transformer.sana_attention', 'class': None}
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 337, 'old': 'systems.tiandao.models.transformer.transformer_base', 'class': None}
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 357, 'old': 'tiandao.liquid', 'class': None}
```

**判断: 小规模丢失** — 个别文件被删除或合并。


### 记忆系统（15 条）

**典型样本:**

```
  {'yaml': 'configs/module_registry.yaml', 'line': 81, 'old': 'systems.tiandao.core.memory_hall_layer', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 93, 'old': 'systems.tiandao.tianlao.tianlao_memory_bridge', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 786, 'old': 'tiandao.L2_0_tools.infra.storage.storage_layer', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 791, 'old': 'tiandao.L2_0_tools.infra.storage.storage_manager', 'class': None}
  {'yaml': 'configs/module_registry.yaml', 'line': 796, 'old': 'tiandao.L2_0_tools.infra.storage.unified_storage', 'class': None}
```

**判断: 小规模丢失** — 个别文件被删除或合并。


### 知识图谱（13 条）

**典型样本:**

```
  {'yaml': 'configs/module_registry.yaml', 'line': 233, 'old': 'systems.tiandao.core.kg_verify_bridge', 'class': None}
  {'yaml': 'configs/layers/layer1_adapters/layer1_adapters_part5.yaml', 'line': 149, 'old': 'tiandao.L5_0_core.kg_active_explorer', 'class': None}
  {'yaml': 'configs/layers/layer1_adapters/layer1_adapters_part5.yaml', 'line': 163, 'old': 'tiandao.L5_0_core.kg_decay_scheduler', 'class': None}
  {'yaml': 'configs/layers/layer1_adapters/layer1_adapters_part5.yaml', 'line': 177, 'old': 'tiandao.L5_0_core.kg_learner', 'class': None}
  {'yaml': 'configs/layers/layer1_adapters/layer1_adapters_part5.yaml', 'line': 195, 'old': 'tiandao.L5_0_core.kg_open_generator', 'class': None}
```

**判断: 小规模丢失** — 个别文件被删除或合并。


### 语言处理（8 条）

**典型样本:**

```
  {'yaml': 'configs/dynamic_imports.yaml', 'line': 369, 'old': 'tiandao.language', 'class': None}
  {'yaml': 'configs/layers/layer1_adapters/layer1_adapters_part1.yaml', 'line': 51, 'old': 'tiandao.base.base_context', 'class': None}
  {'yaml': 'configs/layers/layer1_adapters/layer1_adapters_part2.yaml', 'line': 42, 'old': 'tiandao.base.base_language_plugin', 'class': None}
  {'yaml': 'configs/layers/layer1_adapters/layer1_adapters_part5.yaml', 'line': 244, 'old': 'tiandao.L5_0_core.language_plugin_interface', 'class': None}
  {'yaml': 'configs/layers/layer4_foundation/foundation_base_context.yaml', 'line': 9, 'old': 'foundation.L3_0_base.base_context', 'class': None}
```

**判断: 小规模丢失** — 个别文件被删除或合并。


---

## 处置建议


| 优先级 | 处置方式 | 适用域 |
|:---:|--------|--------|
| P0 | 配置中标记废弃/删除引用 | 基础设施、core 旧命名空间 |
| P1 | 人工核查是否有替代实现 | 认知系统、记忆系统、感知系统 |
| P2 | 确需则重新实现，否则废弃 | 梦境睡眠、情感系统、奖励动机 |
| P3 | 保持现状，后续迭代逐步处理 | 零星/边缘模块 |

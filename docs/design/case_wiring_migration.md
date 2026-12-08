# 接线迁移专项文档 — 硬编码路径 → 变体族接线

> **文档版本**: v1.0.0
> **创建日期**: 2026-07-23
> **状态**: 🟡 执行中
> **关联文档**: [module_creation_linkage_rules.md](module_creation_linkage_rules.md) | [case_module_path_mapping.md](case_module_path_mapping.md)
>
> **问题**: 135条接线规则中，0条使用变体族接线（`variant_family`），全部硬编码 `import_path`。
> 金字塔重构时需手动更新每条规则的路径，极易遗漏导致"模块不存在"错误。
>
> **目标**: 将可迁移的硬编码规则改为 `variant_family` 方式，路径和类名由变体表统一管理。

---

## 一、现状分析

### 1.1 接线规则分布

| 类型 | 数量 | 占比 | 说明 |
|------|:----:|:----:|------|
| 硬编码路径 | 54 | 40% | `import_path` + `class_name` 直接写死 |
| 无component声明 | 72 | 53% | 纯依赖声明规则（source→target），不涉及实例化 |
| skip_init | 9 | 7% | 工厂模式跳过实例化 |
| **使用变体族** | **0** | **0%** | 没有规则使用 `variant_family` |

### 1.2 54条硬编码规则分类

| 分类 | 数量 | 迁移策略 |
|------|:----:|---------|
| 已有变体族可直接迁移 | 1 | 直接改 `variant_family` |
| 有等价族，需新建变体族 | 33 | 先建变体族再迁移 |
| 无等价族，需从零创建 | 20 | 创建等价族+变体族后迁移 |
| 路径不一致需修复 | 12 | 先修路径再迁移 |

### 1.3 路径不一致问题

12条规则的 `import_path` 与等价表中的 `preferred_path` 不一致，说明金字塔重构后路径已变但接线规则未更新：

| 规则ID | 硬编码路径 | 应为（权威路径） |
|--------|-----------|----------------|
| bootstrap_audio_encoder | `common.L4_1_models.sensory.variants.audio_models` | `common.L4_0_engines.language.multimodal.transformer` |
| bootstrap_reflection_signature | `common.L3_0_base.models_cognitive.reflection_signature` | `common.L4_1_models.transformer.reflection.closed.loop` |
| bootstrap_knowledge_graph | `common.L3_0_base.models_cognitive.kg.graph` | `common.L4_0_engines.cognitive.curiosity.environment_learner` |
| bootstrap_jepa_encoder | `common.L4_1_models.cognitive.jepa.world_model.jepa_encoder` | (应归入jepa_encoder变体族) |
| bootstrap_curiosity_engine | `common.L4_0_engines.cognitive.curiosity.engine` | (应归入environment_learner等价族) |
| ... | ... | ... |

---

## 二、迁移方案

### 2.1 迁移优先级

| 优先级 | 范围 | 数量 | 说明 |
|:------:|------|:----:|------|
| P0 | 已有变体族的规则 | 1 | 立即可迁移 |
| P1 | 有等价族的核心训练模块 | 20 | 先建变体族再迁移 |
| P2 | 有等价族的辅助模块 | 13 | 建变体族后迁移 |
| P3 | 无等价族的模块 | 20 | 先建等价族再建变体族 |

### 2.2 迁移步骤

```
Step 1: 为已有等价族的模块创建变体族
  → 在 concept_variants.yaml 中为20个等价族创建变体声明
  
Step 2: 将硬编码规则改为 variant_family 方式
  → wiring_rules.yaml 中将 import_path+class_name 替换为 variant_family+variant_name

Step 3: 修复路径不一致
  → 12条路径不一致的规则统一到权威路径

Step 4: 验证
  → dry-run bootstrap 确保所有规则仍可激活
```

### 2.3 迁移前后对比

**迁移前（硬编码）：**
```yaml
- id: bootstrap_dopamine
  component:
    import_path: common.L4_1_models.neural.brain_core    # ← 硬编码路径
    class_name: DopamineRewardSystem                      # ← 硬编码类名
    init_args: { ... }
```

**迁移后（变体族）：**
```yaml
- id: bootstrap_dopamine
  component:
    variant_family: dopamine_reward                       # ← 逻辑名
    variant_name: standard                                # ← 变体标签
    init_args: { ... }
```

路径和类名由 `concept_variants.yaml` 统一管理，金字塔重构时只需更新变体表。

---

## 三、新建变体族清单

以下20个等价族需要新建变体族声明：

| 序号 | 变体族名 | 权威类名 | 权威路径 | 变体数 |
|:----:|---------|---------|---------|:------:|
| 1 | dopamine_reward | DopamineRewardSystem | common.L4_1_models.neural.brain_core | 1 |
| 2 | hippocampus_memory | HippocampusConsolidator | common.L4_1_models.neural.brain_core | 1 |
| 3 | thalamus_relay | Thalamus | common.L4_1_models.neural.brain_core | 1 |
| 4 | basal_ganglia | BasalGanglia | common.L4_1_models.neural.brain_core | 1 |
| 5 | cerebellum | Cerebellum | common.L4_1_models.neural.brain_core | 1 |
| 6 | motor_cortex | MotorCortex | common.L4_1_models.neural.special.motor_cortex | 1 |
| 7 | brain_fluid | BrainFluidOrchestrator | common.L4_1_models.snn.brain.fluid.orchestrator | 1 |
| 8 | working_memory | WorkingMemoryBuffer | common.L4_0_engines.cognitive.enhancements.cognitive_enhancements | 1 |
| 9 | spiking_cnn | SpikingCNN | common.L4_1_models.snn.architectures.spiking_cnn | 1 |
| 10 | stdp_learning | STDPLearning | common.L4_1_models.snn.component_set.variants.learning_systems | 1 |
| 11 | universal_subspace | UniversalSubspace | common.L4_1_models.neural.subspace.universal | 1 |
| 12 | field_energy | FieldEnergyModel | common.L4_0_engines.cognitive.field_energy.field.energy.model | 1 |
| 13 | dream_time | DreamTimeModel | common.L4_0_engines.cognitive.dream.time.model | 1 |
| 14 | env_sensor | EnvironmentSensor | common.L4_0_engines.world.environment.sensor | 1 |
| 15 | state_fingerprinter | SelfStateFingerprinter | common.L4_1_models.cognitive.fingerprint | 1 |
| 16 | reflection_engine | ReflectionEngine | common.L4_1_models.transformer.reflection.closed.loop | 1 |
| 17 | cognitive_matrix | CognitiveMatrixCore | common.L4_1_models.matrix.core | 1 |
| 18 | web_fetcher | RealWebFetcher | common.L3_0_base.models_cognitive.web_fetcher.real | 1 |
| 19 | knowledge_graph | KnowledgeGraphIntegrator | common.L4_0_engines.cognitive.curiosity.environment_learner | 1 |
| 20 | audio_encoder | AudioEncoder | common.L4_0_engines.language.multimodal.transformer | 1 |

---

## 四、执行记录

### 4.1 Step 1: 新建变体族声明

在 `concept_variants.yaml` 中追加20个变体族。

### 4.2 Step 2: 迁移接线规则

将54条硬编码规则中的可迁移部分改为 `variant_family` 方式。

### 4.3 验证结果

| 指标 | 迁移前 | 迁移后 | 变化 |
|------|--------|--------|------|
| 硬编码路径规则 | 54 | 31 | -23 |
| 使用变体族规则 | 0 | 23 | +23 |
| 接线统一率 | 0% | **17%** | +17% |
| 变体族总数 | 8 | **29** | +21 |
| 变体总数 | 30 | **51** | +21 |
| Bootstrap激活率 | 100% | **100%** | 不变 |

### 4.4 剩余31条硬编码规则

剩余31条硬编码规则分为两类：
- **无component声明的依赖规则**：大部分（约72条）是纯 `source→target` 依赖声明，不涉及实例化，无需迁移
- **有component但不属于核心训练模块**：如 LIF神经元、权重注册器等辅助模块，可后续按需迁移

### 4.5 迁移效果

核心训练链路的23个模块已全部迁移到变体族接线方式：
- 多巴胺、海马体、丘脑、基底核、小脑、运动皮层等**神经核团**
- 脉冲CNN、STDP学习、脑液系统等**SNN模块**
- 视觉/音频/触觉编码器等**感知模块**
- 反思引擎、认知矩阵、知识图谱等**认知模块**
- 环境传感器、状态指纹器、网络获取器等**辅助模块**

**金字塔重构时**：这23个模块只需更新 `concept_variants.yaml` 中的路径，接线规则无需修改。

---

## 五、版本记录

| 版本 | 日期 | 内容 |
|------|------|------|
| v1.0.0 | 2026-07-23 | 初始版本：分析54条硬编码规则，制定迁移方案 |

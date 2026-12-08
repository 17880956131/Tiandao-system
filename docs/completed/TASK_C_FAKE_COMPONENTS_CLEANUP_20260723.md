# Task C — 假可训练组件审计与清理专项文档

**日期**: 2026-07-23  
**任务**: 审计并清理 `unified_training.yaml` 中的非可训练组件  
**状态**: 已完成  
**关联文档**: 
- [FAKE_NEURAL_COMPONENTS_AUDIT_20260723.md](FAKE_NEURAL_COMPONENTS_AUDIT_20260723.md) — 初版假组件审计
- [UNIFIED_TRAINING_COMPONENTS_CLASSNAME_MAPPING_20260723.md](UNIFIED_TRAINING_COMPONENTS_CLASSNAME_MAPPING_20260723.md) — Task B 类名映射

---

## 一、审计结果

对 `configs/unified_training.yaml` 中全部 47 个组件和 `configs/cognitive_matrix_assembly.yaml` 进行交叉审计。

### 1.1 分类统计

| 类别 | 数量 | 说明 |
|------|------|------|
| **真 nn.Module（可训练）** | 28 | 继承 `torch.nn.Module`，有 `forward()` 和 `nn.Parameter` |
| **假可训练（非 nn.Module）** | 17 | 在 config 中列有 `lr_scale > 0` 但实际不是 `nn.Module` |
| **废弃壳** | 3 | 重导出壳，指向已下沉的逻辑 |
| **lr_scale 本已为 0** | 1 | `knowledge_graph`，正确标记 |
| **Assembly-only 假组件** | 4 | 仅在 assembly 配置中，同属非 nn.Module |

### 1.2 17 个假可训练组件清单

| # | YAML 名称 | 类名 | 问题 |
|---|-----------|------|------|
| 1 | `triple_verification` | `TripleLineVerification` | 纯验证逻辑，无 forward |
| 2 | `working_memory` | `WorkingMemoryBuffer` | 纯 deque 数据结构 |
| 3 | `gaba_network` | `GABAInhibitoryNetwork` | 纯 numpy 侧抑制 |
| 4 | `dual_memory` | `DualHilbertMemory` | 纯 Dict 数据结构 |
| 5 | `env_sensor` | `EnvironmentSensor` | 硬件 I/O 包装器 |
| 6 | `field_energy` | `FieldEnergyModel` | 纯 numpy 能量分析 |
| 7 | `concept_projector` | `ConceptProjector` | 纯 numpy/logic |
| 8 | `web_fetcher` | `RealWebFetcher` | HTTP 搜索引擎 |
| 9 | `self_organizing` | `SelfOrganizingSystem` | 管道编排器 |
| 10 | `reflection_engine` | `ReflectionEngine` | forward 仅在其嵌套类中 |
| 11 | `moe_router` | `CognitiveMoERouter` | 路由/编排逻辑 |
| 12 | `reasoning_engine` | `ReasoningEngine` | 符号逻辑引擎 |
| 13 | `godel_agent` | `GodelAgent` | 编排代理 |
| 14 | `config_integrator` | `ConfigIntegrator` | 纯配置工具 |
| 15 | `brainstorm_engine` | `BrainstormEngine` | 无参数/无 forward |
| 16 | `lif_neuron` | `BaseLIFNeuron` | 抽象基类（BaseModule） |
| 17 | `episodic_memory` | `EpisodicMemory` | 废弃壳 → L3 |

### 1.3 3 个废弃壳

| # | YAML 名称 | 类名 | 问题 |
|---|-----------|------|------|
| 18 | `dual_cognitive` | `ConsciousCognitiveMatrix` | DEPRECATED → CognitiveMatrixCore |
| 19 | `episodic_memory` | `EpisodicMemory` | DEPRECATED → L3 spatiotemporal_axis |
| 20 | `consciousness_bridge` | `TrainableConsciousnessBridge` | DeprecationWarning → OmniCrossModalFusion |

### 1.4 24 个验证为真的 nn.Module

`VisionEncoder`, `AudioEncoder`, `TouchEncoder`, `HilbertConsciousnessSpace`, `CognitiveMatrixCore`, `DreamTimeModel`, `DeepTransformerStack`, `ActionExecutor`, `MultimodalFusion`, `FeedbackLearningSystem`, `TinyEncoder`, `SNNProcessor`, `UnifiedRLSystem`, `SleepConsolidationSystem`, `AmygdalaEmotionModule`, `CerebellumCMACController`, `LiquidCognitiveBridge`, `GenerativeVisionEncoder`, `SelfAssemblingModel`, `GraphEngine`, `DopamineRewardSystem`, `BasalGanglia`, `Cerebellum`, `MotorCortex`

---

## 二、修复方案

### 核心决策

17 个假组件可分为两类：

1. **本质为基建/服务**（14 个）：`env_sensor`, `web_fetcher`, `config_integrator`, `godel_agent`, `self_organizing`, `triple_verification`, `brainstorm_engine`, `moe_router`, `reasoning_engine` 等 — 它们的功能是 I/O、编排、逻辑推理，不适合转换为 `nn.Module`

2. **可改造但已有替代**（3 个）：`dual_cognitive` → `CognitiveMatrixCore`, `episodic_memory` → L3 版本, `lif_neuron` → `LIFNeuron` — 已有真正的 nn.Module 版本

**方案**: 将所有 19 个假组件的 `lr_scale` 改为 `0`，并添加注释说明不可训练的原因。不删除条目以保持向后兼容。

### 修改文件

**`configs/unified_training.yaml`** — 19 个组件 `lr_scale: 0.5` / `lr_scale: 0.3` / `lr_scale: 0.2` → `lr_scale: 0`

```
lr_scale 变更汇总:
  0.5 → 0: working_memory, gaba_network, dual_memory, env_sensor,
           field_energy, concept_projector, web_fetcher, self_organizing,
           godel_agent, config_integrator, episodic_memory, moe_router,
           reasoning_engine, lif_neuron
  0.3 → 0: triple_verification, reflection_engine
  0.2 → 0: brainstorm_engine
  0.5 → 0: dual_cognitive (废弃壳)
  0   → 0: knowledge_graph (已正确)
```

---

## 三、影响

### 优化器层面

修改前：优化器遍历 47 个组件，其中 19 个返回空参数列表（浪费 CPU 周期）

修改后：优化器跳过 19 个 `lr_scale=0` 组件（`collect_param_groups` 中 `lr=0` 等价于禁用），只有 28 个真正的 nn.Module 组件参与训练。

### 配置清晰度

每个不可训练组件都有明确注释说明原因：
- `# 非 nn.Module，纯 deque 数据结构`
- `# 非 nn.Module，硬件 I/O 包装器`
- `# 废弃壳 → 实际逻辑已下沉到 CognitiveMatrixCore`

---

## 四、与已完成任务的关系

```
Task B (类名映射) → 确保所有声明的组件可被发现
     ↓
Task A (辅助损失) → 确保 nn.Module 组件参与梯度计算
     ↓
Task C (假组件清理) → 明确区分可训练/不可训练，避免浪费
     ↓
P0 (安全护栏) → 保护训练过程不被异常破坏
```

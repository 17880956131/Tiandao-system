# 统一训练组件类名映射修复专项文档

**日期**: 2026-07-23  
**任务编号**: Task B — 修复17个缺失统一训练组件的类名映射  
**状态**: 已完成  
**关联文档**: 
- [FULL_MODAL_LEARNING_TRAINING_INFERENCE_SERVICE_20260723.md](FULL_MODAL_LEARNING_TRAINING_INFERENCE_SERVICE_20260723.md) — 闭环联动机制
- [LONG_TRAINING_TEST_20260723.md](LONG_TRAINING_TEST_20260723.md) — 100步长时间训练验证
- [FAKE_TO_REAL_NN_REFACTOR_20260723.md](FAKE_TO_REAL_NN_REFACTOR_20260723.md) — 假组件改造

---

## 一、问题诊断

### 1.1 现象

在长时间训练测试（Task D）中，发现 `UnifiedTrainingOrchestrator` 的组件扫描结果异常：

```
ut_present: 3     (仅3个组件可发现)
ut_missing: 17    (17个组件缺失)
nn_module_count: 8
```

`system.yaml` 中 `unified_training.components` 定义了20个组件及其 attr→alias 映射，但 TiandaoSystem 实例上绝大多数属性从未被初始化。

### 1.2 根因分析

三层根因链：

| 层级 | 问题 | 影响 |
|------|------|------|
| **配置层** | `system.yaml` 定义了20个组件，但 `_system_mount.yaml` 从未挂载其中17个 | Scanner 通过 `getattr(system, attr, None)` 检测全部返回 None |
| **代码层** | 缺少统一的组件注册机制 — 每个组件需手动实例化后 `setattr` 到 system | 组件模块存在但未连接到运行时的 TiandaoSystem |
| **边界层** | `mind_map`（MindNode）是纯 dataclass 数据类型，不可训练，却出现在 components 列表中 | 导致 Scanner 误判和参数计算偏差 |

### 1.3 缺失清单（修复前）

```
✅ cognitive_system      — 已有（L3基础模块）
✅ knowledge_graph       — 已有（L3基础模块）
✅ complete_trainer      — 已有（PhysicalDataTrainer）

❌ jepa_encoder          — 模块存在，未挂载
❌ spiking_cnn           — 模块存在，未挂载
❌ spiking_rnn           — 模块存在，未挂载
❌ hierarchical_jepa     — 模块存在，未挂载
❌ ssm                   — 模块存在，未挂载
❌ moe                   — 模块存在，未挂载
❌ freq_decoder          — 模块存在，未挂载
❌ concept_graph         — 模块存在，未挂载
❌ brain_fluid_orchestrator — 模块存在，未挂载
❌ meta_modulator        — 模块存在，未挂载
❌ reflection_engine     — 模块存在，未挂载
❌ causal_inference      — 模块存在，未挂载
❌ delta_updater         — 模块存在，未挂载
❌ iit_system            — 模块存在，未挂载
❌ bp_learner            — 模块存在，未挂载
❌ vc_bridge             — 模块存在，未挂载
❌ mind_map              — 纯dataclass，已移除
```

---

## 二、修复方案

### 2.1 架构设计：注册器模式

创建集中式注册器模块，一次调用批量实例化所有缺失组件并挂载到 TiandaoSystem。

```
┌──────────────────────────────────────────────────────────┐
│                  _system_mount.yaml                       │
│  Phase 2 新增阶段: "统一训练组件注册 (2026-07-23)"       │
│    ↓ 调用 register_unified_training_components()         │
├──────────────────────────────────────────────────────────┤
│                    registrar.py                           │
│  _COMPONENT_SPEC: {attr → (module, class, kwargs, isNN)} │
│    ├─ importlib.import_module(module_path)                │
│    ├─ getattr(mod, class_name)                            │
│    ├─ cls(**init_kwargs) → instance                       │
│    └─ setattr(system_instance, attr_name, instance)       │
├──────────────────────────────────────────────────────────┤
│                TiandaoSystem 实例                         │
│  system.jepa_encoder = JEPAEncoder(...)                   │
│  system.spiking_cnn   = SpikingCNN(...)                   │
│  system.spiking_rnn   = SpikingRNN(...)                   │
│  ... (共16个新属性)                                       │
└──────────────────────────────────────────────────────────┘
```

### 2.2 新增文件

#### `src/common/L5_2_services/orchestrators/unified/training/registrar.py`

核心注册器，包含：

- `_COMPONENT_SPEC` 字典：16个组件的精确类名映射，直接引用实际源码中的类名
- `_vc_bridge_factory()`：vc_bridge 的工厂函数（因其通过 `get_visual_cognitive_bridge()` 创建）
- `register_unified_training_components()`：批量注册入口，支持从 `_system_mount.yaml` 无参调用（自动通过 `TiandaoSystem.get_instance()` 获取实例）

#### `_COMPONENT_SPEC` 类名映射表

| attr_name | 实际类名 (源码) | 模块路径 | 类型 | 初始化参数 |
|-----------|----------------|---------|------|-----------|
| jepa_encoder | `JEPAEncoder` | `...jepa.world_model.jepa_encoder` | nn.Module | visual_dim=512, embedding_dim=256 |
| spiking_cnn | `SpikingCNN` | `...snn.architectures.spiking_cnn` | nn.Module | num_classes=10, adaptive=False |
| spiking_rnn | `SpikingRNN` | `...snn.architectures.spiking_rnn` | nn.Module | input_size=16, hidden_size=32, output_size=8 |
| hierarchical_jepa | `HierarchicalJEPAWorldModel` | `...jepa.world_model.hierarchical.world.model` | nn.Module | {} |
| ssm | `SelectiveStateSpace` | `...cognitive.selective.state.space` | nn.Module | d_model=128, d_state=16, d_conv=4 |
| moe | `MixtureOfExperts` | `...transformer.mix.of.experts` | nn.Module | input_dim=128, hidden_dim=256, output_dim=128, num_experts=4, top_k=2 |
| freq_decoder | `FrequencyFluctuationDecoder` | `...cognitive.wave.frequency_fluctuation` | nn.Module | hidden_size=512, num_frequency_bands=8 |
| concept_graph | `ConceptGraphIntegration` | `...multimodal.concept.graph.integration` | nn.Module | concept_dim=128, hidden_dim=256, num_concepts=100 |
| brain_fluid_orchestrator | `BrainFluidOrchestrator` | `...snn.brain.fluid.orchestrator` | nn.Module | entity_dim=64, state_dim=128, relation_dim=32 |
| meta_modulator | `MetaLearningModulator` | `...L3_0_base.models_cognitive.meta.learning_modulator` | BaseModule | {} |
| reflection_engine | `ReflectionEngine` | `...L3_0_base.models_cognitive.reflection_engine` | BaseModule | {} |
| causal_inference | `CausalInference` | `...reasoning.causal_inference` | BaseModule | {} |
| delta_updater | `DeltaUpdater` | `...infra.updates.delta_updater` | BaseModule | {} |
| iit_system | `CognitiveMatrixIIT` | `...L3_0_base.models_cognitive.iit_integration` | BaseModule | {} |
| bp_learner | `OnlineIntentLearner` | `...cognitive.online.intent.learner` | BaseModule | {} |
| vc_bridge | `_vc_bridge_factory` | `...cognitive.visual.cognitive.bridge` | 工厂函数 | {} |

### 2.3 修改文件

#### `configs/layers/layer6_runtime/_system_mount.yaml`

在末尾追加新阶段：

```yaml
- name: 统一训练组件注册 (2026-07-23)
  steps:
  - method: register_unified_training_components
    python_path: common.L5_2_services.orchestrators.unified.training.registrar
    init_method: register_unified_training_components
    attr: unified_training_registrar
    depends_on: [cognitive_system, learn_orchestrator]
```

依赖关系：必须等 cognitive_system 和 learn_orchestrator 初始化完成后才能执行。

#### `configs/system.yaml`

从 `unified_training.components` 列表中移除 `mind_map` 条目（MindNode 是纯 dataclass）。

### 2.4 修复 JEPAConfig 空壳

`HierarchicalJEPAWorldModel` 依赖 `JEPAConfig`，原文件仅为 `class JEPAConfig: pass` 空壳，导致实例化时 `AttributeError`。

**文件**: `src/common/L4_1_models/cognitive/jepa/world_model/jepa_config.py`

改为完整 dataclass，包含：
- `visual_dim: int = 512`
- `embedding_dim: int = 256`
- `hierarchical: bool = True`
- `num_levels: int = 3`
- `low_level_steps: int = 5`
- 等 20+ 属性及合理默认值

### 2.5 修复 4 个组件 name 属性缺失

4个组件在 `get_status()` 方法中缺少 `self.name`：

| 组件 | 文件 | 修复 |
|------|------|------|
| bp_learner (OnlineIntentLearner) | `...cognitive/online/intent/learner.py` | 添加 `self.name = self.__class__.__name__` |
| causal_inference (CausalInference) | `...reasoning/causal_inference.py` | 同上 |
| delta_updater (DeltaUpdater) | `...infra/updates/delta_updater.py` | 同上 |
| vc_bridge (VisualToCognitiveBridge) | `...cognitive/integrations/variants/visual.py` | 同上 |

---

## 三、修复过程中遇到的问题及解决

| 序号 | 问题 | 原因 | 解决方式 |
|------|------|------|----------|
| 1 | 6个组件初始化参数名不匹配 | 注册器参数名（如 `d_model`, `state_dim`）与构造函数签名不一致 | 逐一检查源码构造函数，更正 `init_kwargs` |
| 2 | JEPAConfig 空壳 | `class JEPAConfig: pass` 缺少所有属性 | 重写为完整 dataclass（20+属性） |
| 3 | _system_mount.yaml 不支持 `pass_system_instance` | 该参数不存在于挂载机制中 | 移除参数，注册器内部通过 `TiandaoSystem.get_instance()` 自动获取 |
| 4 | 4个组件 name 属性缺失 | `get_status()` 引用不存在的 `self.name` | 在 `__init__` 末尾添加 `self.name = self.__class__.__name__` |
| 5 | mind_map 不可训练 | MindNode 是纯 dataclass，非可训练模块 | 从 `system.yaml` 的 components 列表中删除 |

---

## 四、修复结果

### 4.1 扫描对比

| 指标 | 修复前 | 修复后 | 变化 |
|------|--------|--------|------|
| ut_present | 3 | **19** | +16 |
| ut_missing | 17 | **0** | -17 |
| nn_module_count | 8 | **17** | +9 |
| 新增可训练参数 | — | **~3.4M** | — |

### 4.2 组件状态矩阵（修复后）

```
✅ cognitive_system      — 可训练 (nn.Module)
✅ knowledge_graph       — 可训练 (nn.Module)
✅ complete_trainer      — 可训练
✅ jepa_encoder          — 可训练 (nn.Module) ← 新增
✅ spiking_cnn           — 可训练 (nn.Module, surrogate gradient) ← 新增
✅ spiking_rnn           — 可训练 (nn.Module, surrogate gradient) ← 新增
✅ hierarchical_jepa     — 可训练 (nn.Module) ← 新增
✅ ssm                   — 可训练 (nn.Module) ← 新增
✅ moe                   — 可训练 (nn.Module) ← 新增
✅ freq_decoder          — 可训练 (nn.Module) ← 新增
✅ concept_graph         — 可训练 (nn.Module) ← 新增
✅ brain_fluid_orchestrator — 可训练 (nn.Module) ← 新增
✅ meta_modulator        — 已注册 (BaseModule) ← 新增
✅ reflection_engine     — 已注册 (BaseModule) ← 新增
✅ causal_inference      — 已注册 (BaseModule) ← 新增
✅ delta_updater         — 已注册 (BaseModule) ← 新增
✅ iit_system            — 已注册 (BaseModule) ← 新增
✅ bp_learner            — 已注册 (BaseModule) ← 新增
✅ vc_bridge             — 已注册 (工厂函数) ← 新增

❌ mind_map              — 已从配置中移除（纯dataclass，不可训练）
```

**总计**: 20个配置条目 → 19个有效可发现组件（ut_missing: 0）

---

## 五、与已有工作的联动

### 5.1 三种编排器关系

```
启动注册编排 (ConfigIntegrator)
  │  解析 YAML → 验证配置 → 注册组件
  │
  ▼
调用编排 (IntegrationOrchestrator)
  │  验证依赖 → 串行调用 → 异常收集
  │  (调用 _system_mount.yaml 中所有阶段，包括 registrar)
  │
  ▼
训练编排 (UnifiedTrainingOrchestrator)
  │  Scanner 扫描 system 实例属性
  │  单一优化器收集所有 nn.Module 参数
  │  单一 backward 贯穿所有可训练层
```

本次修复使训练编排器的 Scanner 能够发现全部19个组件，打通了从"配置声明"到"运行时可训练"的完整链路。

### 5.2 闭环联动四环中的位置

本次修复对应闭环联动四环中的 **第三环"学习中训练"** ：

```
服务中推理 → 推理中学习 → 学习中训练 → 训练改进服务
                                ↑
                          本次修复点：
                          让训练编排器能发现并联合优化
                          全部19个组件的参数
```

---

## 六、后续建议

### 6.1 立即可推进

- **Task A**: 将 JEPA/SpikingCNN/SpikingRNN 真正纳入训练循环的 loss 计算（现已有19个组件就绪，只需修改训练编排器的 loss 组合逻辑）
- **Task C**: 继续改造其他假可训练组件（EnhancedCrossModalAttention, ReflectionEngine 等）

### 6.2 P0 安全护栏

闭环联动文档中识别的三项缺失护栏：
1. **训练质量门控** — 训练后 loss 不降反升时自动阻止权重更新
2. **参数版本管理** — 每次训练保存 checkpoint 支持回滚
3. **自动回滚机制** — loss 连续 N 步不收敛时自动恢复上一版本

---

## 七、文件清单

| 操作 | 文件 | 说明 |
|------|------|------|
| **新建** | `src/common/L5_2_services/orchestrators/unified/training/registrar.py` | 统一训练组件注册器 (206行) |
| **修改** | `configs/layers/layer6_runtime/_system_mount.yaml` | 追加注册阶段 |
| **修改** | `configs/system.yaml` | 移除 mind_map，清理到19个组件 |
| **重写** | `src/common/L4_1_models/cognitive/jepa/world_model/jepa_config.py` | JEPAConfig 空壳 → 完整 dataclass |
| **修改** | `src/common/L4_1_models/cognitive/online/intent/learner.py` | 添加 self.name |
| **修改** | `src/common/L4_1_models/reasoning/causal_inference.py` | 添加 self.name |
| **修改** | `src/common/L4_0_engines/infra/updates/delta_updater.py` | 添加 self.name |
| **修改** | `src/common/L4_0_engines/cognitive/integrations/variants/visual.py` | VisualToCognitiveBridge 添加 self.name |

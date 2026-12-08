# 专项文档：训练配置体系分析与优化方案

## 1. 问题背景

天道系统已完成大量组件的 `nn.Module` 改造（common.L4_1_models 下 97.4%），并创建了配置驱动的层构建工具 `ModuleBuilder`。但训练配置体系存在以下问题：

- 训练配置与组件注册配置不联动
- 大量已改造组件未加入统一训练
- 多套训练配置并行，存在孤岛
- 权重格式不统一（numpy vs state_dict）

## 2. nn.Module 与训练配置的关系

### 2.1 核心关系：三级联动

```
nn.Module (代码层)                训练配置 (配置层)
     │                                 │
     │  1. 注册可学习参数               │  定义层结构
     ├── self.xxx = nn.Linear(...)  ←──┤  component_layer_configs.yaml
     │                                 │
     │  2. 追踪参数                     │  定义训练超参
     ├── parameters() / state_dict() ←─┤  unified_training.yaml (optimizer/scheduler)
     │                                 │
     │  3. 优化更新                     │  定义训练阶段
     ├── loss.backward() + step()   ←──┤  unified_training.yaml (phases/loss_weights)
     │                                 │
```

### 2.2 各层职责

| 层级 | 文件/模块 | 职责 | 性质 |
|------|----------|------|------|
| L3 基础 | `models_neural/module_builder.py` | 配置→层动态构建 | 构建工具 |
| L4 组件 | `sensory/vision_encoder.py` 等 | nn.Module 子类，注入 layer_config | 被训练对象 |
| L5 编排 | `orchestrators/.../bootstrap.py` | 自动发现 trainable_parts | 训练调度 |
| 配置层 | `training/component_layer_configs.yaml` | 27个组件的层结构定义 | 层配置 |
| 配置层 | `unified_training.yaml` | 优化器/调度器/训练阶段/组件列表 | 训练编排 |

### 2.3 关键结论

- nn.Module 是 PyTorch 训练的**基础容器**（必须继承才能参与训练）
- 训练配置是**调度与定义**（决定训练什么、怎么训练、训练多少）
- 两者通过 ModuleBuilder 解耦——层结构不再硬编码在 Python 源文件中，而是从 YAML 配置注入

## 3. 现有配置文件对接情况

### 3.1 已对接的配置链路（正常工作）

```
cognitive_matrix_assembly.yaml
    ↓ (组件注册表)
whole_brain/assembler/registry.py
    ↓ (动态组装)
CognitiveMatrixCore + 70个组件
    ↓ (ModuleBuilder注入)
component_layer_configs.yaml  ←── 层配置 (27组件/62层)
    ↓
unified_training.yaml
    ↓ (phases + components + lr_scale)
SelfEvolvingOrchestrator._unified_init_optimizer()
    ↓ (自动发现 nn.Module)
统一优化器 → 单一 backward
```

### 3.2 配置孤岛（未完全对接）

| 配置文件 | 状态 | 问题 | 优先级 |
|----------|------|------|--------|
| `unified_training.yaml` | ⚠️ 部分对接 | `components` 列表硬编码 15 个组件，没跟 assembly 联动 | 高 |
| `training_core.json` | ⚠️ 老配置 | TiandaoCoreModel 专用，与新统一训练并行但不互通 | 中 |
| `continuous_learning.json` | ❌ 空壳 | 只有 version，无实质内容 | 低 |
| `weight_registry.yaml` | ⚠️ 半对接 | 定义了权重路径，但 nn.Module 的 state_dict 保存路径未对齐 | 高 |
| `pretrained.yaml` | ⚠️ 独立 | 预训练模型提取，与实时训练流程不交叉 | 低 |
| `train_topology.yaml` | ❌ 引用失效 | 引用 `configs/modules/_model_architecture.yaml`（已归档到 archive） | 中 |
| `cognitive_matrix_assembly.yaml` | ✅ 组件注册 | 定义有哪些组件，但未定义"哪些参与训练" | 高 |
| `component_layer_configs.yaml` | ✅ 层配置 | 27 个组件的层结构，但未被 unified_training 引用 | 高 |

### 3.3 实时推理 vs 训练的配置分离

| 维度 | 实时推理 | 训练学习 | 联动点 | 问题 |
|------|---------|---------|--------|------|
| 主配置 | `cognitive_matrix_assembly.yaml` | `unified_training.yaml` | 组件 class_path 应该共享 | 两套列表，不同步 |
| 权重加载 | `four_separation_manager.py` | `bootstrap.py` checkpoint | 权重格式不统一 | numpy vs state_dict |
| 运行模式 | `pretrained.yaml` (realtime) | `unified_training.yaml` phases | 模式切换无统一入口 | 各管各的 |

## 4. 全脑认知意识模型训练现状

### 4.1 whole_brain 的定位

- `whole_brain/` 是"魂"——**组装层**，不造零件，只从 L4_1_models 拿组件组装
- 核心逻辑在 `common.L4_1_models.matrix`，whole_brain 只是薄壳
- 训练实际上是在 L5 编排层（SelfEvolvingOrchestrator）做的

### 4.2 已加入统一训练的全脑相关组件

| 组件 | 训练状态 | lr_scale | 来源 |
|------|---------|----------|------|
| vision_encoder / audio_encoder / touch_encoder | ✅ 训练 | 0.5 | unified_training.yaml |
| model (SelfAssemblingModel) | ✅ 训练 | 1.0 | unified_training.yaml |
| consciousness_bridge | ✅ 训练 | 0.6 | unified_training.yaml |
| hilbert_bridge | ✅ 训练 | 0.5 | unified_training.yaml |
| dream_time_model | ✅ 训练 | 0.3 | unified_training.yaml |
| brainstorm_engine | ✅ 训练 | 0.2 | unified_training.yaml |
| knowledge_graph | ❌ 冻结 | 0 | unified_training.yaml |

**共 15 个组件在 unified_training.yaml 中注册**

### 4.3 缺失的全脑核心组件（已改造但未加入训练）

已改造为 `nn.Module` 但未在 `unified_training.yaml` 注册的组件（共约 20+ 个）：

| 类别 | 组件 |
|------|------|
| 核心矩阵 | CognitiveMatrixCore, MultimodalCognitiveMatrix, MultimodalFusion |
| 反馈学习 | FeedbackLearningSystem |
| 液态神经元 | HorizontalLiquidNeurons, VerticalLiquidNeurons, LiquidCognitiveBridge, LiquidCoordinationEngine |
| 强化学习 | PPOAgent, UnifiedRLSystem, IntrinsicRewardSystem, SubgoalDiscovery |
| 情感/小脑/意识 | AmygdalaEmotionModule, CerebellumCMACController, RecursiveConsciousnessCore |
| 其他 | GraphEngine, CognitiveLanguageGenerator, PulseEncoder, STDP, SleepConsolidationSystem, BrainFluidOrchestrator, ActionExecutor, KnowledgeTransferEngine, HybridVLASystem |

### 4.4 核心问题

`unified_training.yaml` 的 `components` 列表是**手写的 15 个**，没有跟 `cognitive_matrix_assembly.yaml` 的 70 个组件联动，也没有利用 `component_layer_configs.yaml` 里的 27 个可训练配置。

## 5. 优化方案

### 5.1 优化目标

1. **消除配置孤岛**：unified_training 的组件列表从 assembly 配置联动生成
2. **补全训练覆盖**：27 个已改造组件全部加入统一训练
3. **打通层配置引用**：unified_training 引用 component_layer_configs
4. **修复失效引用**：train_topology.yaml 指向正确位置

### 5.2 优化1：assembly → 训练配置联动

**方案**：在 `unified_training.yaml` 中通过 `assembly_ref` 引用 `cognitive_matrix_assembly.yaml`，自动提取可训练组件。

```yaml
# unified_training.yaml
assembly_ref:
  enabled: true
  source: configs/cognitive_matrix_assembly.yaml
  filter:
    - only_nn_module: true      # 只包含 nn.Module 子类
    - exclude_system: true      # 排除 systems.tiandao 下的
  default_lr_scale: 0.3
```

**实现位置**：`config_loader.py` 加载时自动合并 assembly 中的组件。

### 5.3 优化2：补全统一训练组件列表

将 `component_layer_configs.yaml` 中注册的 27 个可训练组件全部加入 `unified_training.yaml` 的 `components` 列表，按模块分组，每个组件设置合理的 `lr_scale`。

### 5.4 优化3：打通层配置引用

在 `unified_training.yaml` 中添加 `layer_config_ref` 字段，引用 `component_layer_configs.yaml`，训练时自动读取层配置注入到组件。

```yaml
layer_config_ref:
  enabled: true
  source: configs/training/component_layer_configs.yaml
```

### 5.5 优化4：修复 train_topology.yaml 失效引用

将引用从已归档的 `configs/modules/_model_architecture.yaml` 改为当前有效的配置源。

## 6. 执行记录

### 6.1 已完成

- [x] 27 个组件层配置注册表（component_layer_configs.yaml）
- [x] ModuleBuilder 下沉到 L3
- [x] bootstrap.py 硬编码 trainable_parts 改为自动发现
- [x] unified_training.yaml 添加 assembly_ref 联动配置
- [x] unified_training.yaml 添加 layer_config_ref 引用配置
- [x] config_loader.py 新增联动加载功能
- [x] train_topology.yaml 修复 4 处失效引用
- [x] unified_training.yaml 修复 5 处组件路径错误
- [x] 权重格式统一：numpy ↔ state_dict 双向转换
- [x] continuous_learning.json 补充完整配置
- [x] checkpoint 与四分离管理器集成（保存+加载双向）

### 6.2 验证结果

| 验证项 | 结果 |
|--------|------|
| YAML 配置文件加载 | ✅ 全部通过（4 个文件） |
| 组件路径验证 | ✅ 17/17 有效，0 无效 |
| TrainingConfigLoader 初始化 | ✅ 正常加载，66 个可训练组件 |
| assembly_ref 联动 | ✅ enabled: true，自动发现 62 个 nn.Module |
| layer_config_ref 引用 | ✅ enabled: true，27 个组件层配置 |
| 四分离权重保存/加载 | ✅ state_dict 格式正常 |
| numpy ↔ state_dict 转换 | ✅ 双向一致 |
| numpy 格式保存/加载 | ✅ 正常工作 |
| 格式迁移 (numpy→state_dict) | ✅ 正常工作 |

### 6.3 无需执行的任务

| 任务 | 原因 |
|------|------|
| systems.tiandao.L4_1_models 组件改造 | 只是薄壳重导出层，实际实现都在 common.L4_1_models，已完成改造 |

### 6.4 待执行

- [ ] 权重格式统一全面落地（老的 numpy 权重批量迁移）
- [ ] training_core.json 迁移到统一训练体系
- [ ] pretrained.yaml 与实时训练联动
- [ ] EpisodicMemory 改造（L3 重导出薄壳）

## 7. 四分离兼容性

| 分离维度 | 对应配置/目录 | 状态 |
|---------|--------------|------|
| 权重分离 | `data/weights/separated/` | ✅ checkpoint 自动同步，支持 numpy/state_dict 双格式 |
| 参数分离 | `data/params/` + `component_layer_configs.yaml` | ✅ 层配置已可配置化 |
| 数据分离 | `data/datasets/` | ✅ 由数据集配置管理 |
| 记忆分离 | `data/memory/` | ✅ 由运行时记忆管理 |

配置驱动的构建方案与四分离机制完全兼容：
- 权重：state_dict 存储到 `data/weights/separated/{component_name}/`
- 参数：层结构从 `configs/services/training/unified/component_layer_configs.yaml` 加载
- 数据：训练数据使用 `data/datasets/`
- 记忆：运行时记忆使用 `data/memory/`

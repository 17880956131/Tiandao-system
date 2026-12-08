# 功能装配系统 — 配置驱动的功能组合与统一训练

> **文档版本**：v1.3.0
> **更新日期**：2026-07-04
> **文档状态**：已发布
> **维护者**：天道系统架构组
> **关联规范**：[CONFIG_DRIVEN_ARCHITECTURE.md](CONFIG_DRIVEN_ARCHITECTURE.md)、[PYRAMID_DEPOSITION_ARCHITECTURE.md](PYRAMID_DEPOSITION_ARCHITECTURE.md)、[SYSTEM_TREE_ARCHITECTURE.md](SYSTEM_TREE_ARCHITECTURE.md)

---

## 一、概述

### 1.1 设计背景

天道系统拥有大量算法组件（认知矩阵变体、感知编码器、记忆系统、验证模块等），但存在以下问题：

1. **功能组合靠代码**：要组合一个新功能，需要写新的 Python 文件、新建目录，物理文件膨胀
2. **连接关系硬编码**：组件之间的连接拓扑写死在代码里，改连接就要改源码
3. **训练策略分散**：不同功能的训练策略各自实现，没有统一的训练调度框架
4. **变体管理混乱**：同一概念下的多个变体（如认知矩阵的 7 个变体）各自独立，没有统一的装配入口

**功能装配系统（Feature Assembly System）** 旨在解决以上问题，实现"**改配置就能组合新功能，不新建物理文件**"。

### 1.2 核心思想

```
组件（Component）= 可复用的算法单元
   ↓ 配置驱动装配
功能（Feature）= 组件 + 拓扑 + 训练策略
   ↓ 统一调用
主模型 / 系统层 = 按名字调用功能包
```

**核心原则**：
- **配置驱动**：新增功能不改 Python 代码，只改 YAML 配置
- **组件复用**：同一组件可被多个功能包引用，一份实现多处使用
- **拓扑可配**：组件之间的连接关系由配置定义，支持顺序/并行/图拓扑
- **统一训练**：所有功能包共享统一的训练框架，支持多种训练策略
- **向后兼容**：通过 `__getattr__` 懒加载机制，旧导入路径不受影响

### 1.3 在系统架构中的位置

```
        Layer 6 (6,*): 业务层 — C4 同级独立系统
             ↑
        Layer 5 (5,*): 应用层 — FeatureAssembler ← 本系统所在层
             ↑
        Layer 4 (4,*): 模块层 — 组件实现（Component）
             ↑
        Layer 3 (3,*): 基类层 — BaseComponent, BaseFeature
             ↑
        Layer 2 (2,*): 工具层
             ↑
        Layer 1 (1,*): 定义层
             ↑
        Layer 0 (0,*): 外部依赖
```

---

## 二、系统架构

### 2.1 三层抽象模型

```
┌─────────────────────────────────────────┐
│  Feature (功能包)                        │
│  ├─ name / description / category       │
│  ├─ components: [组件引用列表]           │
│  ├─ topology: 连接拓扑定义               │
│  │   └─ type + connections              │
│  └─ training: 训练策略配置               │
│      └─ strategy + consistency_loss     │
└─────────────────────────────────────────┘
           ↕ 配置映射
┌─────────────────────────────────────────┐
│  Component (组件)                        │
│  ├─ class / path (Python 实现路径)       │
│  ├─ inputs / outputs (输入输出规格)      │
│  ├─ dim / 其他初始化参数                 │
│  └─ description                          │
└─────────────────────────────────────────┘
           ↕ 继承基类
┌─────────────────────────────────────────┐
│  BaseComponent (基类)                    │
│  ├─ step() / forward()                  │
│  ├─ wire() 连接接口                      │
│  ├─ get_trainable_params()              │
│  └─ 继承自 BaseModule                    │
└─────────────────────────────────────────┘
```

### 2.2 核心组件

| 组件 | 位置 | 作用 |
|------|------|------|
| `BaseComponent` | `L3_0_base/base/feature/` | 组件基类，定义 step/wire/params 接口 |
| `BaseFeature` | `L3_0_base/base/feature/` | 功能包基类，定义 forward/train 接口 |
| `FeatureTopology` | `L3_0_base/base/feature/` | 拓扑数据结构（节点/边/拓扑类型） |
| `BaseComponentRegistry` | `L3_0_base/base/feature/` | 组件注册表基类，支持懒加载 |
| `FeatureAssembler` | `L5_0_core/feature_assembler/` | 功能装配器，从配置构建功能实例 |
| `FeatureInstance` | `L5_0_core/feature_assembler/` | 功能实例，可直接调用 |
| `feature_registry.yaml` | `configs/` | 功能注册配置文件 |

### 2.3 文件结构

```
configs/
└── feature_registry.yaml        # 功能注册表（组件库 + 功能包）

src/common/
├── L3_0_base/
│   └── base/
│       └── feature/             # 基类层
│           ├── __init__.py
│           ├── base_component.py
│           ├── base_feature.py
│           ├── topology.py
│           └── registry.py
│
└── L5_0_core/
    └── feature_assembler/       # 装配器层
        ├── __init__.py
        └── assembler.py
```

---

## 三、配置文件详解

### 3.1 文件位置

[`configs/common/registries/feature_registry.yaml`](../configs/feature_registry.yaml)

### 3.2 配置结构

```yaml
version: "1.0.0"
description: "功能装配注册表"

components:
  # 组件库 — 所有可复用的算法单元
  <component_id>:
    class: <ClassName>
    path: <python.module.path>
    inputs: [<input_name>, ...]
    outputs: [<output_name>, ...]
    <init_arg>: <value>
    description: "描述"

features:
  # 功能包 — 组件的组合方式
  <feature_id>:
    description: "功能描述"
    category: "分类"
    enabled: true
    components:
      - name: <实例名>
        component: <component_id>
    topology:
      type: sequential | parallel | parallel_with_fusion | graph
      fusion_strategy: <融合策略名>   # parallel_with_fusion 时
      connections:
        - from: <源组件名>
          to: <目标组件名>
    training:
      strategy: <训练策略名>
      consistency_loss: true | false
      layers: <层数>

topology_types:
  # 拓扑类型说明（文档性质）
  ...
```

### 3.3 组件（Component）配置

组件是最小的可复用算法单元。每个组件配置包含：

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `class` | string | ✅ | 实现类名 |
| `path` | string | ✅ | Python 模块路径（点分隔） |
| `inputs` | list[string] | - | 输入维度名称列表 |
| `outputs` | list[string] | - | 输出维度名称列表 |
| `dim` | int | - | 特征维度 |
| `description` | string | - | 组件描述 |
| `<其他>` | any | - | 传递给类构造函数的参数 |

**示例**：

```yaml
components:
  cognitive_matrix_unified:
    class: CognitiveMatrixUnified
    path: tiandao.L4_1_models.cognitive.matrix.variants.unified
    inputs: [multimodal_features]
    outputs: [cognitive_state]
    dim: 128
    description: "统一认知矩阵 - 聚合所有认知矩阵功能"
```

### 3.4 功能包（Feature）配置

功能包是组件的组合方式，定义了用哪些组件、怎么连接、怎么训练。

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `description` | string | ✅ | 功能描述 |
| `category` | string | ✅ | 分类（reasoning/perception/cognitive/...） |
| `enabled` | bool | - | 是否启用，默认 true |
| `components` | list | ✅ | 组件列表 |
| `topology` | dict | ✅ | 拓扑结构 |
| `training` | dict | - | 训练配置 |

#### 3.4.1 components 列表

每个元素是一个组件实例定义：

```yaml
components:
  - name: "perception"          # 实例名（在本功能包内唯一）
    component: "ttt_visual_encoder"  # 引用 components 段中的组件 ID
```

#### 3.4.2 topology 拓扑

支持 4 种拓扑类型：

| 类型 | 说明 | 适用场景 |
|------|------|---------|
| `sequential` | 顺序执行，组件串联 | 流水线式处理 |
| `parallel` | 并行执行，所有组件同时计算 | 多路径特征提取 |
| `parallel_with_fusion` | 并行后融合 | 多模态融合、多专家系统 |
| `graph` | 任意有向无环图 | 复杂认知架构 |

**sequential 示例**：

```yaml
topology:
  type: "sequential"
  connections:
    - from: "perception"
      to: "cognition"
    - from: "cognition"
      to: "memory"
    - from: "memory"
      to: "output"
```

**parallel_with_fusion 示例**：

```yaml
topology:
  type: "parallel_with_fusion"
  fusion_strategy: "gated_attention"
  connections:
    - from: "vision"
      to: "fusion"
    - from: "audio"
      to: "fusion"
    - from: "text"
      to: "fusion"
```

**graph 示例**：

```yaml
topology:
  type: "graph"
  connections:
    - from: "feature_extractor"
      to: "spatio_temporal"
    - from: "feature_extractor"
      to: "wave_processor"
    - from: "spatio_temporal"
      to: "unified_matrix"
    - from: "wave_processor"
      to: "unified_matrix"
    - from: "unified_matrix"
      to: "output"
```

#### 3.4.3 training 训练配置

| 字段 | 类型 | 说明 |
|------|------|------|
| `strategy` | string | 训练策略：`end_to_end` / `layerwise_pretrain_then_finetune` / `progressive_layerwise` / `distill_from_ensemble` |
| `consistency_loss` | bool | 是否启用层间一致性损失 |
| `layers` | int | 层数 |
| `layer_groups` | list[list[string]] | 渐进式训练的层分组 |
| `teacher_feature` | string | 蒸馏策略的教师功能名 |

---

## 四、API 使用指南

### 4.1 基本用法

```python
from tiandao.L5_0_core.feature_assembler import FeatureAssembler

# 1. 创建装配器（自动加载配置）
fa = FeatureAssembler()

# 2. 查看可用功能
print(fa.list_features())
# ['anti_hallucination_qa', 'multimodal_perception', ...]

# 3. 查看可用组件
print(fa.list_components())
# ['cognitive_matrix_unified', 'ttt_visual_encoder', ...]

# 4. 构建功能包
feature = fa.build_feature('cognitive_lightweight')

# 5. 直接调用
result = feature(input_data)
# 等同于 result = feature.forward(input_data)
```

### 4.2 装配器 API

**FeatureAssembler** 类提供以下方法：

| 方法 | 参数 | 返回值 | 说明 |
|------|------|--------|------|
| `__init__(config_path=None)` | 配置文件路径 | - | 创建装配器，默认加载 `configs/common/registries/feature_registry.yaml` |
| `reload_config()` | - | - | 重新加载配置文件，清空缓存 |
| `list_components()` | - | list[string] | 列出所有已注册的组件 ID |
| `list_features()` | - | list[string] | 列出所有已注册的功能 ID |
| `get_component_info(name)` | 组件 ID | dict \| None | 获取组件配置信息 |
| `get_feature_info(name)` | 功能 ID | dict \| None | 获取功能配置信息 |
| `build_feature(name)` | 功能 ID | FeatureInstance | 构建功能实例（带缓存） |
| `has_component(name)` | 组件 ID | bool | 检查组件是否存在 |
| `has_feature(name)` | 功能 ID | bool | 检查功能是否存在 |

### 4.3 功能实例 API

**FeatureInstance** 是构建好的功能包实例，可直接调用：

| 方法/属性 | 说明 |
|----------|------|
| `name` | 功能名 |
| `description` | 功能描述 |
| `category` | 分类 |
| `components` | 组件字典 {name: instance} |
| `topology` | 拓扑配置 dict |
| `training_config` | 训练配置 dict |
| `forward(input_data)` | 前向推理 |
| `__call__(input_data)` | 等同于 forward |
| `get_all_params()` | 收集所有组件的可训练参数 |

### 4.4 基类扩展

**BaseComponent**：所有组件的基类，继承自 `BaseModule`。

```python
from common.L3_0_base.base.feature import BaseComponent

class MyComponent(BaseComponent):
    def __init__(self, dim=128):
        super().__init__()
        self.dim = dim
        self.input_spec = ["input"]
        self.output_spec = ["output"]
    
    def _step(self, input_data):
        # 子类实现具体逻辑
        return processed_data
    
    def wire(self, source_name, source_component):
        # 连接其他组件
        self._connections[source_name] = source_component
    
    def get_trainable_params(self):
        return {"weight": self.weight}
```

---

## 五、拓扑执行机制

### 5.1 Sequential（顺序执行）

执行流程：

```
input → comp1 → comp2 → comp3 → ... → output
```

逻辑：
1. 按 `components` 列表顺序依次执行
2. 每个组件接收前一个组件的输出
3. 最后一个组件的输出作为功能包的输出

### 5.2 Parallel（并行执行）

执行流程：

```
        ┌→ comp1 ─┐
input ─┼→ comp2 ─┤→ (各自输出存字典)
        └→ comp3 ─┘
```

逻辑：
1. 所有组件接收相同的输入
2. 并行执行（实际为顺序遍历，但语义上是并行）
3. 输出为字典 {component_name: output}

### 5.3 Parallel with Fusion（并行后融合）

执行流程：

```
        ┌→ path1 ─┐
input ─┼→ path2 ─┤→ fusion → output
        └→ path3 ─┘
```

逻辑：
1. 前 N-1 个组件并行执行
2. 最后一个组件（融合器）接收所有并行输出
3. 融合器的输出作为最终输出

### 5.4 Graph（图拓扑）

执行流程：
1. 根据 `connections` 构建有向无环图
2. 拓扑排序确定执行顺序
3. 每个节点接收所有前驱节点的输出
4. 没有后继的节点输出作为最终输出

> **注意**：v1.0 中 graph 拓扑的完整 DAG 排序在 `BaseFeature` 基类中实现，`FeatureInstance` 提供基础支持。

---

## 六、训练策略

### 6.1 支持的训练策略

| 策略 | 说明 | 适用场景 |
|------|------|---------|
| `end_to_end` | 端到端联合训练 | 简单功能，组件少 |
| `layerwise_pretrain_then_finetune` | 逐层预训练后联合微调 | 深度堆叠的功能 |
| `progressive_layerwise` | 渐进式逐层训练 | 复杂的多层认知架构 |
| `distill_from_ensemble` | 从大功能包蒸馏 | 轻量化功能包 |

### 6.2 层间一致性损失

当 `training.consistency_loss: true` 时，训练时在相邻层/路径的输出之间加入一致性约束：

```python
loss = task_loss + λ * consistency_loss(prev_output, curr_output)
```

作用：
- 强制各层达成"认知共识"
- 防止某一层偏离整体方向太远
- 提升多层系统的稳定性

### 6.3 渐进式训练示例

配置：

```yaml
training:
  strategy: "progressive_layerwise"
  consistency_loss: true
  layers: 7
  layer_groups:
    - ["feature_extractor"]
    - ["spatio_temporal", "wave_processor"]
    - ["unified_matrix"]
    - ["multimodal_matrix"]
    - ["orchestrator", "hallucination_check"]
```

训练流程：

```
Phase 1: 只训练 group 1 (feature_extractor)
Phase 2: 加入 group 2，联合训练 group 1+2
Phase 3: 加入 group 3，联合训练 group 1+2+3
...
Phase N: 全部组联合训练
```

每个阶段都有一致性损失约束新加入层与已有层的输出对齐。

---

## 七、与现有系统的整合

### 7.1 模块注册

已在 [`configs/model/module_registry/_index.yaml`](../configs/module_registry.yaml) 中注册：

```yaml
- module_id: "tiandao.L5_0_core.feature_assembler"
  python_path: "tiandao.L5_0_core.feature_assembler"
  module_type: "submodule"
  description: "功能装配器 - 用配置组合功能"
  parent_id: "tiandao.L5_0_core"
  aliases: ["功能装配器", "FeatureAssembler", "feature_registry"]
```

### 7.2 模块导出

已在 [`configs/common/registries/module_exports.yaml`](../configs/module_exports.yaml) 中注册：

```yaml
tiandao.L5_0_core:
  module_map:
    FeatureAssembler: .feature_assembler
    FeatureInstance: .feature_assembler
  exports:
    - FeatureAssembler
    - FeatureInstance
```

### 7.3 与其他配置系统的关系

| 系统 | 配置文件 | 关系 |
|------|---------|------|
| 模块注册 | `module_registry.yaml` | 模块级注册，FeatureAssembler 本身作为模块注册 |
| 管道配置 | `pipelines/*.yaml` | 执行步骤级配置，与 Feature 的 topology 概念互补 |
| 空壳衍射 | `shell_resolution.yaml` | 虚拟路径映射，可将 Feature 映射到任意位置 |
| 集合配置 | `consciousness_ensemble.yaml` | 特定领域的集合配置，可迁移为 Feature 配置 |
| 训练拓扑 | `train_topology.yaml` | 训练拓扑配置，与 Feature.training 概念对齐 |

### 7.4 迁移路径

现有系统中的以下模式可迁移为 Feature：

1. **`consciousness_ensemble.yaml`** → `cognitive_consciousness_ensemble` 功能包
2. **`pipelines/default_pipeline.yaml`** → `default_cognitive_pipeline` 功能包
3. **各种 `*_integrated.py` / `*_unified.py`** → 拆解为组件 + 功能包配置

---

## 八、使用示例

### 示例 1：构建反幻觉问答功能

```python
from tiandao.L5_0_core.feature_assembler import FeatureAssembler

fa = FeatureAssembler()
qa = fa.build_feature('anti_hallucination_qa')

# 使用
question = "What is the capital of France?"
answer = qa(question)
print(f"Answer: {answer}")
```

### 示例 2：检查功能包信息

```python
fa = FeatureAssembler()

info = fa.get_feature_info('cognitive_matrix_ensemble')
print(f"Description: {info['description']}")
print(f"Components: {len(info['components'])}")
print(f"Topology: {info['topology']['type']}")
print(f"Training strategy: {info['training']['strategy']}")
```

### 示例 3：自定义配置路径

```python
custom_fa = FeatureAssembler(config_path="configs/my_custom_features.yaml")
custom_feature = custom_fa.build_feature('my_feature')
```

### 示例 4：热重载配置

```python
fa = FeatureAssembler()

# ... 修改了 yaml 文件 ...

fa.reload_config()
new_feature = fa.build_feature('newly_added_feature')
```

---

## 九、最佳实践

### 9.1 组件设计原则

1. **单一职责**：每个组件只做一件事
2. **标准接口**：实现 `step()` / `forward()`，输入输出格式统一
3. **可训练参数**：通过 `get_trainable_params()` 暴露
4. **可连接性**：通过 `wire()` 方法支持与其他组件连接
5. **无状态优先**：尽量保持无状态，状态通过外部传入

### 9.2 功能包设计原则

1. **命名清晰**：功能 ID 使用 `snake_case`，语义明确
2. **分类准确**：`category` 字段使用统一分类（reasoning/perception/cognitive/memory/...）
3. **拓扑最简**：能用 sequential 不用 graph，减少复杂度
4. **渐进增强**：先做简单版本，再逐步增加组件
5. **版本兼容**：修改配置时保持向后兼容，旧功能包不删除，标记 deprecated

### 9.3 性能优化

1. **组件缓存**：`FeatureAssembler` 自动缓存组件实例，同一组件在多个功能包中共享
2. **懒加载**：组件只有在构建功能包时才实例化
3. **功能缓存**：构建过的功能包缓存，重复调用不重建
4. **配置热重载**：运行时可重新加载配置，不需要重启

### 9.4 命名规范

| 类型 | 规范 | 示例 |
|------|------|------|
| 组件 ID | `{领域}_{具体功能}` | `cognitive_matrix_unified` |
| 功能 ID | `{描述性名称}` | `anti_hallucination_qa` |
| 分类 | 小写英文单数 | `reasoning`, `perception` |
| 拓扑类型 | snake_case | `sequential`, `parallel_with_fusion` |

---

## 十、路线图

### v1.0（已完成）

- ✅ BaseComponent / BaseFeature 基类
- ✅ FeatureAssembler 装配器
- ✅ feature_registry.yaml 配置文件骨架
- ✅ 4 种拓扑类型支持（sequential/parallel/parallel_with_fusion/graph）
- ✅ 与 module_registry / module_exports 整合
- ✅ 13 个组件注册 + 4 个功能包示例

### v1.1（已完成）

- ✅ SkillOrchestrator 技能编排器（基类 + 实现 + 配置文件）
- ✅ 三种统筹模式（1_to_n / n_to_1 / n_to_n）
- ✅ 三种协作流程（pipeline_with_feedback / parallel_voting / hierarchical）
- ✅ skill_orchestration.yaml 配置文件 + 3 个编排示例
- ✅ 文档第十三章"SkillOrchestrator 技能编排器"

### v1.2（计划）

- [ ] DAG 拓扑排序完整实现
- [ ] 训练策略执行框架（端到端/逐层/渐进式/蒸馏）
- [ ] 层间一致性损失实现
- [ ] 与语言模型组件 SelfAssemblingModel 整合（脑区13，非主模型）
- [ ] 与 consciousness_ensemble.yaml 迁移
- [ ] 功能包版本管理（semver）
- [ ] 功能包 A/B 测试框架
- [ ] 动态编排（运行时根据任务类型自动选择编排）

### v2.0（远期）

- [ ] 可视化功能装配编辑器
- [ ] 自动功能包发现（从代码中反向推导组件关系）
- [ ] 功能包市场（社区共享组件和功能包）
- [ ] 跨系统功能包（天网/天书/天兵系统间共享）

---

## 十一、Feature 与 Skill 的区别与关系

### 11.1 核心定位对比

| 维度 | **Feature（功能装配）** | **Skill（技能蒸馏）** |
|------|-------------------------|----------------------|
| **本质** | 组件的**结构组合**（怎么拼） | 知识的**迁移载体**（学什么） |
| **解决的问题** | "用哪些模块、怎么连接、怎么训练" | "哪些能力可以从一个模型迁移到另一个" |
| **配置内容** | 拓扑结构、组件列表、训练策略 | 软标签、温度、概念、成功率 |
| **作用层级** | L5 应用层（系统编排） | L2/L4 训练层（知识迁移） |
| **数据形态** | 代码组件（类/函数） | 数据（软标签、权重） |
| **动静属性** | 静态结构（定义后较少变化） | 动态积累（越训练越多） |
| **类比** | 设计图 + 施工方案 | 施工队的技术和经验 |

### 11.2 架构位置对比

```
┌─────────────────────────────────────────────────┐
│  Layer 5 - 应用层                               │
│  ┌──────────────────────────────────────────┐   │
│  │  FeatureAssembler（功能装配）             │   │
│  │  - 把组件拼成可调用的功能                 │   │
│  │  - 拓扑/训练策略配置                     │   │
│  └──────────────────────────────────────────┘   │
│                    ↑ 调用                       │
├─────────────────────────────────────────────────┤
│  Layer 4 - 模块层                               │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐        │
│  │ 组件A   │  │ 组件B   │  │ 组件C   │  ...    │
│  └─────────┘  └─────────┘  └─────────┘        │
│                    ↑ 被装配                     │
├─────────────────────────────────────────────────┤
│  Layer 2 - 工具层                               │
│  ┌──────────────────────────────────────────┐   │
│  │  KnowledgeDistiller（技能蒸馏）           │   │
│  │  - DistilledSkill 数据结构               │   │
│  │  - 跨Agent技能迁移                       │   │
│  │  - skills_store 持久化                   │   │
│  └──────────────────────────────────────────┘   │
└─────────────────────────────────────────────────┘
```

### 11.3 互补关系

Feature 和 Skill 不是竞争关系，而是**互补关系**：

```
用 Feature 定义"这是什么功能"（骨架）
        ↓
用 Skill 注入"这个功能的水平如何"（血肉）
        ↓
得到一个"有结构、有能力"的完整功能
```

**具体场景**：

1. **Feature 是骨架**：定义了反幻觉问答 = 感知 + 认知 + 记忆 + 验证（4个组件串联）
2. **Skill 是血肉**：把"反幻觉"这个具体能力的软标签蒸馏进去，让它真的能做好
3. **配合使用**：先有 Feature 结构，再用 Skill 提升能力

### 11.4 类比理解

| 类比 | Feature（功能） | Skill（技能） |
|------|----------------|--------------|
| **做菜** | 菜谱（食材清单 + 烹饪步骤） | 老师傅的手艺（经验、火候把控） |
| **建房子** | 设计图（房间布局 + 结构） | 施工队的技术水平 |
| **AI模型** | 网络架构（几层、怎么连） | 预训练权重（学会了什么知识） |
| **公司** | 组织架构（部门设置 + 汇报线） | 员工的技能和经验 |
| **乐器** | 乐器本身（结构、材质） | 演奏者的技巧 |

### 11.5 一句话总结

**Feature 解决"系统长什么样"的问题，Skill 解决"系统能力有多强"的问题。**
两者配合，才能构建出结构清晰、能力强大的智能系统。

---

## 十二、功能如何逐步产生技能

功能（Feature）和技能（Skill）之间不是孤立的，而是一个**"结构 → 训练 → 提炼 → 迁移"**的完整闭环。
一个功能从定义出来，到产生可迁移的技能，通常经历以下 6 个阶段。

### 12.1 六阶段生命周期

```
┌──────────┐    ┌──────────┐    ┌──────────┐
│ Stage 1  │ →  │ Stage 2  │ →  │ Stage 3  │
│ 功能定义  │    │ 训练增强  │    │ 能力评估  │
│ (Feature)│    │ (Training)│    │ (Eval)   │
└──────────┘    └──────────┘    └──────────┘
                                       ↓
┌──────────┐    ┌──────────┐    ┌──────────┐
│ Stage 6  │ ←  │ Stage 5  │ ←  │ Stage 4  │
│ 技能应用  │    │ 技能迁移  │    │ 技能提炼  │
│ (Apply)  │    │ (Transfer)│    │ (Distill)│
└──────────┘    └──────────┘    └──────────┘
```

### 12.2 Stage 1：功能定义（Feature Definition）

**目标**：用配置定义一个功能包的结构

**输入**：需求（"我要一个反幻觉问答功能"）

**输出**：`feature_registry.yaml` 中的功能配置

**过程**：
```yaml
# 1. 选组件
components:
  - perception: ttt_visual_encoder
  - cognition: cognitive_matrix_unified
  - memory: working_memory
  - verification: triple_line_verification

# 2. 定拓扑
topology:
  type: sequential
  connections: [...]

# 3. 配训练策略
training:
  strategy: end_to_end
  consistency_loss: true
```

**结果**：一个有结构但能力空白的"功能骨架"

---

### 12.3 Stage 2：训练增强（Training Enhancement）

**目标**：通过训练让功能具备实际能力

**输入**：功能骨架 + 训练数据 + 训练策略

**输出**：训练好的功能实例 + 权重参数

**过程**：

```
训练数据
   ↓
[功能包 forward] → 预测输出
   ↓
[损失计算] → task_loss + consistency_loss
   ↓
[反向传播] → 更新所有组件参数
   ↓
多轮迭代 → 功能能力逐步提升
```

**训练策略的影响**：

| 策略 | 效果 | 技能产出 |
|------|------|---------|
| `end_to_end` | 整体联合训练 | 整体技能（整个功能包） |
| `layerwise_pretrain` | 逐层预训练 | 每层单独的技能 |
| `progressive_layerwise` | 渐进式加入 | 分层技能 + 融合技能 |
| `distill_from_ensemble` | 从大模型蒸馏 | 轻量化技能 |

---

### 12.4 Stage 3：能力评估（Capability Evaluation）

**目标**：量化评估功能在各项能力上的水平

**输入**：训练好的功能 + 评估数据集

**输出**：能力评分矩阵（每个子任务的成功率、置信度）

**过程**：

```
评估数据集（按能力维度分类）
   ↓
功能包推理 → 每个样本的输出
   ↓
[评分器]
  ├─ 准确率 (accuracy)
  ├─ 置信度 (confidence)
  ├─ 成功率 (success_rate)
  └─ 错误模式分析
   ↓
能力画像：
  {
    "fact_checking": 0.85,
    "logical_reasoning": 0.72,
    "hallucination_detection": 0.91,
    ...
  }
```

**关键指标**：
- `confidence`：功能对自己输出的确信程度
- `success_rate`：在验证集上的成功率
- `error_patterns`：容易犯什么类型的错误

---

### 12.5 Stage 4：技能提炼（Skill Distillation）

**目标**：把功能的能力提炼成可迁移的"技能包"（DistilledSkill）

**输入**：训练好的功能 + 能力评估结果

**输出**：`DistilledSkill` 对象，保存到 `skills_store`

**核心机制**：知识蒸馏（Knowledge Distillation）

```
教师模型（训练好的功能）
   ↓
[软标签生成]
  - 对训练数据的输出 logits
  - 用温度 T 软化（temperature=2.0）
  - soft_labels = softmax(logits / T)
   ↓
[DistilledSkill 数据结构]
  {
    skill_id: "anti_hallucination_v1",
    source_agent: "cognitive_matrix_ensemble",
    target_agent: "cognitive_lightweight",
    concept: "hallucination_detection",
    soft_labels: <float32 array>,
    confidence: 0.91,
    temperature: 2.0,
    success_rate: 0.87,
    distilled_count: 1
  }
   ↓
持久化到 data/distilled_skills/
```

**提炼维度**（一个功能可产生多个技能）：

| 技能类型 | 来源 | 说明 |
|---------|------|------|
| 整体功能技能 | 整个 Feature | 把整个功能包的能力蒸馏出来 |
| 组件级技能 | 单个 Component | 每个组件的专项能力 |
| 层间过渡技能 | 层间一致性 | 层与层之间的映射关系 |
| 概念级技能 | 特定能力维度 | 如"反幻觉"、"事实核查"等 |

**关键参数**（来自 [`training_types.py`](../src/common/L1_0_definitions/types/training_types.py) 中的 `DistilledSkill`）：

| 参数 | 作用 | 典型值 |
|------|------|--------|
| `temperature` | 软标签软化程度，越高越平滑 | 2.0 |
| `alpha` | 蒸馏损失占比（与真实损失混合） | 0.7 |
| `top_k` | 只保留前 K 个最高概率的标签 | 10 |

---

### 12.6 Stage 5：技能迁移（Skill Transfer）

**目标**：把提炼出的技能应用到另一个功能/模型上

**输入**：源功能的技能包 + 目标功能（学生）

**输出**：能力增强后的目标功能

**迁移方式**：

#### 方式 A：知识蒸馏迁移（最常用）

```
源技能 (DistilledSkill)
   ↓
学生功能（目标 Feature）
   ↓
[蒸馏训练]
  loss = α * distill_loss + (1-α) * task_loss
  distill_loss = KL(student_output || teacher_soft_labels)
   ↓
学生功能获得源功能的能力
```

#### 方式 B：权重初始化迁移

```
源技能的权重 → 作为目标功能的初始权重
   ↓
目标功能在此基础上微调
   ↓
更快收敛，性能更好
```

#### 方式 C：课程学习迁移

```
把源技能的成功率作为课程难度参考
   ↓
目标功能按难度递进学习
   ↓
从简单任务到复杂任务，逐步掌握
```

**跨功能迁移示例**：

```
cognitive_matrix_ensemble（大而全的功能）
   ↓ 蒸馏技能
DistilledSkill: "cognitive_core_v1"
   ↓ 迁移注入
cognitive_lightweight（轻量功能）
   ↓
轻量功能获得了重型功能的核心能力
   但体积小、推理快
```

---

### 12.7 Stage 6：技能应用与迭代（Skill Application & Iteration）

**目标**：技能在新功能中使用，并持续迭代优化

**过程**：

```
技能被应用到目标功能
   ↓
目标功能在实际使用中产生新数据
   ↓
新数据反馈回来，重新评估技能效果
   ↓
如果效果好：
  - 提升技能的 success_rate
  - 增加 distilled_count
如果效果不好：
  - 调整温度/alpha 参数
  - 补充更多训练数据
  - 重新蒸馏
   ↓
技能版本迭代：v1 → v2 → v3 ...
```

**技能进化路径**：

```
v1.0: 初始蒸馏，成功率 0.72
v1.1: 补充数据，成功率 0.78
v1.2: 调优温度，成功率 0.81
v2.0: 重新蒸馏（源功能也升级了），成功率 0.88
...
```

---

### 12.8 Feature → Skill 的完整闭环

```
┌─────────────────────────────────────────────────┐
│                                                 │
│   Feature（功能定义）                            │
│       ↓ 训练                                    │
│   Feature（训练完成）                            │
│       ↓ 评估                                    │
│   能力画像                                       │
│       ↓ 提炼                                    │
│   DistilledSkill（技能包）                      │
│       ↓ 迁移                                    │
│   另一个 Feature（获得能力）                    │
│       ↓ 使用 + 反馈                             │
│   新的训练数据                                   │
│       ↓ 回到顶部                                │
│   Feature（迭代升级）                            │
│                                                 │
└─────────────────────────────────────────────────┘
```

### 12.9 与 FeatureAssembler 的整合

在功能装配系统中，技能的产生和使用通过以下方式整合：

```python
from tiandao.L5_0_core.feature_assembler import FeatureAssembler
from tiandao.L5_0_core.training.optimization.distiller import KnowledgeDistiller

fa = FeatureAssembler()
distiller = KnowledgeDistiller()

# 1. 构建教师功能（大模型）
teacher_feat = fa.build_feature('cognitive_matrix_ensemble')

# 2. 训练教师功能
# ...（训练过程，产生实际能力）

# 3. 蒸馏出技能
skill = distiller.distill_concept(
    source_feature=teacher_feat,
    concept="hallucination_detection",
    temperature=2.0
)

# 4. 构建学生功能（小模型）
student_feat = fa.build_feature('cognitive_lightweight')

# 5. 把技能迁移给学生
distiller.transfer_to(
    skill=skill,
    target_feature=student_feat,
    alpha=0.7
)

# 6. 学生功能获得了反幻觉能力
result = student_feat(input_data)
```

---

**记住：Feature 是功能的骨架，Skill 是功能的血肉。骨架靠配置定义，血肉靠训练生长，两者缺一不可。**

---

## 十三、SkillOrchestrator 技能编排器

### 13.1 设计动机

第十二章解释了一个 Skill 如何统筹**多个 Feature**协同工作，但当前 [`KnowledgeDistiller`](../src/common/L5_2_services/training/optimization/distiller.py) 只支持**1对1**模式（一个 source_agent 蒸馏给一个 target_agent）。

实际场景需要更复杂的统筹：

| 场景 | 模式 | 例子 |
|------|------|------|
| 一个技能分发到多个功能 | **1 对 N** | 把"反幻觉"技能同时应用到问答、对话、摘要三个功能 |
| 多个技能注入一个功能 | **N 对 1** | 把"感知+认知+反幻觉"三技能注入一个综合功能 |
| 多技能 × 多功能协同 | **N 对 N** | 认知协作编排：感知→认知→验证的完整闭环，每个环节都有专属技能 |

**SkillOrchestrator（技能编排器）** 位于 FeatureAssembler 之上，用配置文件回答这些问题：
- **哪个 Skill 用在哪个 Feature 上**（绑定关系）
- **按什么顺序协作**（流水线/并行投票/层级）
- **何时切换/回溯**（置信度阈值、最大迭代次数）
- **失败时怎么降级**（fallback 功能）

### 13.2 三种统筹模式

```python
# 来源：tiandao.L3_0_foundation.base.feature.base_orchestrator
class OrchestrationMode(Enum):
    ONE_TO_N = "1_to_n"   # 一个 Skill → 多个 Feature
    N_TO_ONE = "n_to_1"   # 多个 Skill → 一个 Feature
    N_TO_N   = "n_to_n"   # 多个 Skill ↔ 多个 Feature
```

| 模式 | 配置关键字 | 适用场景 |
|------|----------|---------|
| `1_to_n` | 同一 `skill_required` 出现在多个 feature slot | 技能广播：一个核心能力分发到多个功能 |
| `n_to_1` | 多个 slot 引用同一个 `feature`，但 `skill_required` 不同 | 技能叠加：给一个功能注入多种能力 |
| `n_to_n` | 多个 feature × 多个 skill 自由组合 | 复杂认知协作 |

### 13.3 三种协作流程

```python
class CollaborationType(Enum):
    PIPELINE_WITH_FEEDBACK = "pipeline_with_feedback"  # 管道+反馈
    PARALLEL_VOTING        = "parallel_voting"         # 并行投票
    HIERARCHICAL           = "hierarchical"            # 层级协作
```

| 类型 | 执行方式 | 适用场景 |
|------|---------|---------|
| `pipeline_with_feedback` | 按 slot 顺序执行，置信度不足时回溯重跑（最多 `max_iterations` 次） | 需要质量保障的推理链 |
| `parallel_voting` | 所有 slot 并行执行同一输入，对结果投票/聚合 | 需要稳定性的高可用场景 |
| `hierarchical` | 按 `role` 字段排序后从底层到高层执行 | 有明确层级关系的认知架构 |

### 13.4 配置文件结构

[`configs/services/skill_orchestration.yaml`](../configs/skill_orchestration.yaml)：

```yaml
version: "1.0.0"
description: "技能编排注册表"

orchestrations:
  <orchestration_id>:
    description: "编排描述"
    mode: "1_to_n | n_to_1 | n_to_n"   # 统筹模式
    enabled: true

    features:                            # Feature × Skill 绑定列表
      - name: "<slot_name>"              # 实例名（同一编排内唯一）
        feature: "<feature_id>"          # 引用 feature_registry.yaml
        role: "<role_name>"              # 角色标识（用于 hierarchical 排序）
        skill_required: "<skill_concept>"# 需要注入的 Skill concept

    collaboration:                       # 协作流程定义
      type: "pipeline_with_feedback | parallel_voting | hierarchical"
      flow:                              # 流程步骤说明（文档性）
        - step: 1
          action: "<action_name>"
          description: "步骤描述"
          fallback: "<fallback_action>"  # 可选降级动作

    scheduling:                          # 调度参数
      mode: "adaptive | fixed"           # adaptive=动态切换, fixed=固定顺序
      confidence_threshold: 0.7          # 置信度阈值（pipeline_with_feedback 用）
      max_iterations: 3                  # 最大回溯次数
```

### 13.5 已注册编排示例

当前注册了 3 个编排示例（覆盖三种统筹模式）：

| 编排 ID | 模式 | 协作类型 | Feature 数 | Skill 数 | 说明 |
|---------|------|---------|-----------|---------|------|
| `cognitive_collaboration` | n_to_n | pipeline_with_feedback | 4 | 3 | 完整认知闭环：感知→认知→验证，置信度不足回溯 |
| `hallucination_skill_broadcast` | 1_to_n | parallel_voting | 3 | 1 | 反幻觉技能广播到问答/认知/感知三功能 |
| `multi_skill_injection` | n_to_1 | hierarchical | 3 | 3 | 感知+认知+反幻觉三技能注入综合功能 |

### 13.6 架构位置

```
┌──────────────────────────────────────────────────┐
│  Layer 5 - 应用层                                │
│  ┌────────────────────────────────────────────┐  │
│  │  SkillOrchestrator（技能编排器）           │  │
│  │  - 编排 Skill × Feature 的协同关系         │  │
│  │  - 三种统筹模式 + 三种协作流程             │  │
│  │  - 配置驱动，不改代码                      │  │
│  └────────────────────────────────────────────┘  │
│              ↑ 调用                              │
│  ┌────────────────────────────────────────────┐  │
│  │  FeatureAssembler（功能装配器）            │  │
│  │  - 把组件拼成可调用的功能                  │  │
│  │  - 拓扑/训练策略配置                       │  │
│  └────────────────────────────────────────────┘  │
│              ↑ 调用                              │
├──────────────────────────────────────────────────┤
│  Layer 4 - 模块层（组件实现）                    │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐         │
│  │ 组件A   │  │ 组件B   │  │ 组件C   │  ...    │
│  └─────────┘  └─────────┘  └─────────┘         │
│              ↑ 蒸馏/迁移                        │
├──────────────────────────────────────────────────┤
│  Layer 2 - 工具层                                │
│  ┌────────────────────────────────────────────┐  │
│  │  KnowledgeDistiller（技能蒸馏）            │  │
│  │  - DistilledSkill 数据结构                 │  │
│  │  - 跨 Agent 技能迁移                       │  │
│  └────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────┘
```

### 13.7 API 使用指南

```python
from tiandao.L5_0_core.feature_assembler import (
    FeatureAssembler, SkillOrchestrator,
)
from tiandao.L5_0_core.training.optimization.distiller import KnowledgeDistiller

# 1. 创建底层依赖
fa = FeatureAssembler()
distiller = KnowledgeDistiller()

# 2. 创建编排器，注入 FeatureAssembler 和 Distiller
orch = SkillOrchestrator(feature_assembler=fa, distiller=distiller)

# 3. 查看可用编排
print(orch.list_orchestrations())
# ['cognitive_collaboration', 'hallucination_skill_broadcast', 'multi_skill_injection']

# 4. 查看编排详情
info = orch.get_orchestration_info('cognitive_collaboration')
print(info['mode'])           # 'n_to_n'
print(info['collaboration']['type'])  # 'pipeline_with_feedback'

# 5. 构建编排实例（带缓存）
instance = orch.build_orchestration('cognitive_collaboration')
print(instance.describe())    # 人类可读的编排说明

# 6. 执行编排
result = orch.orchestrate('cognitive_collaboration', input_data)

# 7. 查看统计
stats = orch.get_stats()
# {'orchestrations_run': 1, 'successful': 1, 'failed': 0, 'skills_applied': 3}
```

### 13.8 SkillOrchestrator API 速查

| 方法 | 参数 | 返回值 | 说明 |
|------|------|--------|------|
| `__init__(config_path=None, feature_assembler=None, distiller=None)` | 配置路径 + 依赖 | - | 创建编排器 |
| `set_feature_assembler(fa)` | FeatureAssembler | - | 注入功能装配器 |
| `set_distiller(d)` | KnowledgeDistiller | - | 注入技能蒸馏器 |
| `list_orchestrations()` | - | list[string] | 列出所有编排名 |
| `get_orchestration_info(name)` | 编排名 | dict \| None | 获取编排配置 |
| `has_orchestration(name)` | 编排名 | bool | 检查编排是否存在 |
| `build_orchestration(name)` | 编排名 | OrchestrationInstance | 构建编排实例（带缓存） |
| `orchestrate(name, input_data)` | 编排名 + 输入 | Any | 执行编排 |
| `get_stats()` | - | dict | 获取统计（运行/成功/失败/技能应用数） |
| `clear_cache()` | - | - | 清空编排缓存 |
| `reload_config()` | - | - | 重新加载 YAML 配置 |

### 13.9 OrchestrationInstance API

| 方法/属性 | 说明 |
|----------|------|
| `name` | 编排名 |
| `description` | 编排描述 |
| `mode` | 统筹模式（1_to_n/n_to_1/n_to_n） |
| `collaboration_type` | 协作流程类型 |
| `feature_slots` | Feature × Skill 绑定列表 |
| `flow` | 流程步骤列表 |
| `scheduling` | 调度参数（阈值/迭代次数） |
| `describe()` | 生成人类可读的编排说明 |

### 13.10 与现有系统的整合

**依赖注入关系**：

```
SkillOrchestrator
    ├─ 依赖 → FeatureAssembler（构建 Feature 实例）
    └─ 依赖 → KnowledgeDistiller（迁移 Skill）
```

- **不创建独立模块**：SkillOrchestrator 作为 `feature_assembler` 的子模块（[`orchestrator.py`](../src/common/L5_2_services/feature_assembler/orchestrator.py)），不新建独立目录
- **配置驱动**：所有编排关系写在 `skill_orchestration.yaml`，新增编排不改代码
- **基类继承**：继承 `BaseSkillOrchestrator`（位于 [`L3_0_base/base/feature/`](../src/common/L3_0_base/base/feature/base_orchestrator.py)），遵循基类统一原则
- **模块注册**：已在 `module_registry.yaml` 和 `module_exports.yaml` 注册（total 232→233）

### 13.11 一个 Skill 统筹多少个功能？

| 模式 | 一个 Skill 统筹的 Feature 数 | 实现状态 |
|------|----------------------------|---------|
| **1 对 1** | 1 个 | ✅ KnowledgeDistiller 已支持 |
| **1 对 N** | N 个（广播） | ✅ SkillOrchestrator 已支持（`1_to_n` 模式） |
| **N 对 1** | 1 个功能接收 N 个 Skill | ✅ SkillOrchestrator 已支持（`n_to_1` 模式） |
| **N 对 N** | M 个 Skill × N 个 Feature | ✅ SkillOrchestrator 已支持（`n_to_n` 模式） |

**经验阈值**：
- 一个 Skill 同时统筹的 Feature 数建议 **≤ 5**（避免技能稀释）
- 一个 Feature 接收的 Skill 数建议 **≤ 4**（避免能力冲突）
- 一个编排内的 Feature slot 数建议 **≤ 7**（符合人类工作记忆容量）

### 13.12 完整执行流程示例

以 `cognitive_collaboration`（N 对 N 模式，pipeline_with_feedback）为例：

```
输入数据
    ↓
┌──────────────────────────────────────────┐
│  Iteration 1                             │
│  ┌─ perception (multimodal_perception)  │
│  │  └─ 注入 skill: perception_v2        │
│  ├─ cognition (cognitive_matrix_ensemble)│
│  │  └─ 注入 skill: cognitive_core_v1    │
│  ├─ verification (anti_hallucination_qa) │
│  │  └─ 注入 skill: hallucination_detection_v1 │
│  └─ 提取置信度 → 0.65                   │
└──────────────────────────────────────────┘
    ↓ 置信度 0.65 < 阈值 0.7，触发回溯
┌──────────────────────────────────────────┐
│  Iteration 2                             │
│  └─ 同一流程重跑（可能用 fallback）     │
│     └─ 提取置信度 → 0.78                 │
└──────────────────────────────────────────┘
    ↓ 置信度 0.78 ≥ 阈值 0.7，返回结果
最终输出
```

### 13.13 与第十二章的对应关系

第十二章六阶段生命周期中，SkillOrchestrator 主要作用于 **Stage 5（技能迁移）** 和 **Stage 6（技能应用与迭代）**：

| 阶段 | SkillOrchestrator 的作用 |
|------|------------------------|
| Stage 1-4（功能定义→训练→评估→提炼） | 不参与，由 FeatureAssembler 和 Distiller 完成 |
| Stage 5（技能迁移） | **核心参与**：决定哪个 Skill 迁移到哪个 Feature |
| Stage 6（技能应用与迭代） | **核心参与**：编排多 Feature × 多 Skill 协同，收集反馈 |

### 13.14 路线图

- ✅ v1.1（本次）：基类 + 实现 + 配置文件 + 3 个编排示例
- [ ] v1.2：动态编排（运行时根据任务类型自动选择编排）
- [ ] v1.3：编排模板继承（子编排复用父编排的 feature/skill 配置）
- [ ] v1.4：编排效果追踪（每个编排的成功率/延迟统计）
- [ ] v2.0：跨系统编排（天网/天书/天兵系统间共享编排）

---

## 十四、模型与 Skill 的主从关系（反向操控防护）

### 14.1 核心原则

**模型是主动操控者，Skill 是被动能力载体。**

```
┌──────────────────────────────────────────┐
│  模型（主动操控者）                       │
│  ├─ 主动调用 step()/train()/forward()    │
│  ├─ 主动调用 SkillOrchestrator.orchestrate()│
│  └─ 主动读取 Skill 的 soft_labels 数据   │
│         ↓ 主动调用                       │
│  SkillOrchestrator（编排器）             │
│  └─ 协调 Feature 协同工作                │
│         ↓ 主动调用                       │
│  Feature / Skill（被动响应）             │
│  ├─ Feature: 接收输入，返回输出          │
│  └─ Skill: 提供软标签数据，不参与控制流  │
└──────────────────────────────────────────┘

❌ 禁止：Skill → 模型（反向操控）
❌ 禁止：Skill → SkillOrchestrator（反向触发）
❌ 禁止：Skill 包含可执行代码（必须为纯数据）
```

### 14.2 模型操控什么来实现工作

模型通过以下**核心操作**主动操控整个系统：

| 核心操作 | 方法 | 说明 | 是否保护 |
|---------|------|------|---------|
| 训练 | `step()` / `train_step()` / `train_sensory_step()` | 一次训练迭代（前向+反向） | ✅ 保护 |
| 推理 | `forward()` | 前向传播产生输出 | ✅ 保护 |
| 权重保存 | `save_weights()` | 持久化模型参数 | ✅ 保护 |
| 权重加载 | `load_weights()` | 加载模型参数 | ✅ 保护 |
| 编排触发 | `SkillOrchestrator.orchestrate()` | 主动触发功能编排 | ✅ 保护 |

**保护方法清单**（[`_PROTECTED_METHODS`](../src/common/L5_2_services/feature_assembler/orchestrator.py#L74)）：

```python
_PROTECTED_METHODS = {
    "step", "train", "forward",
    "save_weights", "load_weights",
    "_step", "_train", "_forward",
    "train_step", "train_sensory_step",
}
```

### 14.3 三层防护机制

为防止 Skill 反向操控模型，系统实现了三层防护：

#### 第一层：数据层防护（DistilledSkill）

[`DistilledSkill`](../src/common/L1_0_definitions/types/training_types.py#L32) 是纯数据载体，禁止包含任何可执行字段：

```python
@dataclass
class DistilledSkill:
    # 只允许：str / float / int / np.ndarray
    # 禁止：函数、方法、类、lambda
    skill_id: str
    soft_labels: np.ndarray
    confidence: float
    ...

    def __setattr__(self, name, value):
        if callable(value):
            raise ValueError(
                f"禁止为 DistilledSkill 设置可执行属性 '{name}': "
                f"Skill 是纯数据载体，不能包含函数/方法/类"
            )
        super().__setattr__(name, value)
```

**防护范围**：
- 直接字段赋值：`skill.callback = lambda x: x` → 拒绝
- 嵌套字典/列表中的可执行代码：递归检测并拒绝
- 初始化时的可执行字段：`__post_init__` 调用 `_validate_no_executable()` 检查

#### 第二层：蒸馏器防护（KnowledgeDistiller）

[`KnowledgeDistiller`](../src/common/L5_2_services/training/optimization/distiller.py#L42) 在技能迁移时主动校验 Skill 的纯数据性：

```python
class KnowledgeDistiller:
    _PROTECTED_METHODS = {"step", "train", "forward", ...}

    def _block_reverse_call(self, method_name):
        """阻止从 Skill 反向调用模型的核心操作"""
        if method_name in self._PROTECTED_METHODS:
            raise RuntimeError(
                f"禁止从 Skill 反向调用模型方法 '{method_name}'"
            )

    def transfer_to(self, target_agent, concept):
        # 迁移前再次校验 Skill 没有可执行字段
        if hasattr(best, '_validate_no_executable'):
            best._validate_no_executable()
```

**统计追踪**：`get_stats()` 返回 `blocked_reverse_calls` 字段，记录被阻止的反向调用次数。

#### 第三层：编排器防护（SkillOrchestrator）

[`SkillOrchestrator`](../src/common/L5_2_services/feature_assembler/orchestrator.py#L65) 在 `orchestrate()` 入口处检查调用者身份：

```python
def orchestrate(self, name, input_data):
    self._check_caller_permission()  # 调用者身份检查
    ...

def _check_caller_permission(self):
    # 检查 1：调用者是否为模型保护方法
    if caller_name in self._PROTECTED_METHODS:
        raise RuntimeError("禁止从 Skill 反向调用编排器")

    # 检查 2：调用者模块是否为 Skill 相关模块
    if self._is_skill_module(caller_module):
        raise RuntimeError("禁止从 Skill 模块反向调用编排器")
```

**Skill 模块识别**（[`_is_skill_module`](../src/common/L5_2_services/feature_assembler/orchestrator.py#L352)）：

```python
skill_indicators = (
    "distiller", "skill", "DistilledSkill",
    "training.optimization",
)
```

### 14.4 允许的调用方向

| 调用方 → 被调方 | 允许？ | 说明 |
|----------------|-------|------|
| 模型 → SkillOrchestrator.orchestrate() | ✅ | 模型主动触发编排 |
| 模型 → KnowledgeDistiller.distill_concept() | ✅ | 模型主动蒸馏技能 |
| 模型 → FeatureAssembler.build_feature() | ✅ | 模型主动构建功能 |
| SkillOrchestrator → Feature.forward() | ✅ | 编排器调用功能（受模型委托） |
| Skill → 模型.step() | ❌ | **禁止**：Skill 不能反向操控模型 |
| Skill → SkillOrchestrator.orchestrate() | ❌ | **禁止**：Skill 不能反向触发编排 |
| Skill → 模型.save_weights() | ❌ | **禁止**：Skill 不能操作模型权重 |
| Skill 包含可执行代码 | ❌ | **禁止**：Skill 必须为纯数据 |

### 14.5 与"模型-系统分离"原则的关系

本防护机制是 [AGENT_RULES.md 规则 I](../.trae/rules/AGENT_RULES.md) 的延伸：

| 原则 | 规则 I（模型-系统分离） | 规则 14（本节） |
|------|----------------------|---------------|
| 关注点 | 模型组件 vs 独立系统 | 模型 vs Skill 数据载体 |
| 核心要求 | 不要把模型组件叫"子系统" | 不要让 Skill 反向操控模型 |
| 概念分级 | 层 < 组件 < 模块 < 系统 | 模型 > 编排器 > Feature > Skill |

### 14.6 类比理解

| 类比 | 模型 | Skill |
|------|------|-------|
| **公司** | CEO（决策者） | 员工的技能档案（被动数据） |
| **汽车** | 驾驶员（操控者） | 驾驶技能（不能反向操控驾驶员） |
| **大脑** | 大脑（主动思考） | 记忆（被动存储，被调用） |
| **电脑** | CPU（主动执行） | 硬盘数据（被动读取） |

### 14.7 一句话总结

**模型主动操控一切，Skill 只是被读取的数据。任何让 Skill "反过来控制模型"的设计都是错误的。**

---

## 十五、层级整治案例：Skill 与 Feature 的七层架构定位

> **案例编号**：CASE-001  
> **整治日期**：2026-07-04  
> **涉及规则**：规则 C（基类统一）、规则 J（概念合并）、规则 K（横向vs纵向依赖）  
> **问题类型**：同概念命名混淆 + 层级错位 + 重复实现

### 15.1 问题发现

在分析"Skill 和 Feature 在七层架构中的位置"时，发现以下问题：

#### 问题1：DistilledSkill 数据结构重复（2个实现）

| 位置 | 类名 | 防护 | 问题 |
|------|------|------|------|
| L1/training_types.py | `DistilledSkill` | ✅ 有（_validate_no_executable） | 权威实现 |
| L2/training/optimize.py | `DistilledSkill` | ❌ 无 | 重复定义，数据结构应在 L1 |

#### 问题2：KnowledgeDistiller 命名混淆（4个实现，概念不同）

| 位置 | 类名 | 基类 | 实际概念 | 问题 |
|------|------|------|---------|------|
| L2/training/optimize.py | `KnowledgeDistiller` | `ToolBase` | numpy版通用蒸馏（工具层轻量） | 命名正确但层级低 |
| L4_0/knowledge/distiller.py | `KnowledgeDistiller` | (无) | 基因/权重层面蒸馏 | **命名错误**：是基因权重蒸馏，不是通用蒸馏 |
| L4_1/neural/learning/distillation.py | `KnowledgeDistiller` | `nn.Module` | PyTorch版神经网络蒸馏 | **命名错误**：是神经网络蒸馏，不是通用蒸馏 |
| L5/training/optimization/distiller.py | `KnowledgeDistiller` | `UnifiedTrainingLoop` | 通用蒸馏器（带防护） | 权威实现 |

### 15.2 根因分析

**违反的规则**：

1. **规则 J（基类共享与概念合并）**：同概念（DistilledSkill）2个实现碎片
2. **规则 C（基类统一管理）**：4个同名类但概念不同，造成命名污染
3. **规则 L（目录层级冗余）**：概念名称未反映层级差异

**核心问题**：
- "知识蒸馏"是一个大概念，但不同层级、不同技术栈的实现应该有不同的名字
- 把所有蒸馏器都叫 `KnowledgeDistiller`，就像把"汽车发动机"和"火箭发动机"都叫"发动机"一样
- 数据结构（DistilledSkill）应该在 L1，不应该在 L2 重复定义

### 15.3 整治方案

| 位置 | 原类名 | 处置 | 新类名 | 原因 |
|------|--------|------|--------|------|
| L1/training_types.py | `DistilledSkill` | ✅ 保留 | - | 数据结构在 L1，权威实现，带防护 |
| L2/training/optimize.py | `DistilledSkill` | 🔄 删除本地定义 | - | 从 L1 导入，消除重复 |
| L2/training/optimize.py | `KnowledgeDistiller` | ✅ 保留（加注释） | - | L2 工具层轻量版，ToolBase 基类，与 L5 版定位不同 |
| L4_0/knowledge/distiller.py | `KnowledgeDistiller` | 🔄 改名 | `GeneWeightDistiller` | 基因权重层面蒸馏，不同概念 |
| L4_1/neural/learning/distillation.py | `KnowledgeDistiller` | 🔄 改名 | `NeuralKnowledgeDistiller` | PyTorch版神经网络蒸馏，不同概念 |
| L5/training/optimization/distiller.py | `KnowledgeDistiller` | ✅ 保留 | - | L5 应用层权威实现，UnifiedTrainingLoop基类，带防护 |

### 15.4 整治前后对比

**整治前（混乱状态）**：

```
L1: DistilledSkill（权威，带防护）
L2: DistilledSkill（重复，无防护） ← 重复
L2: KnowledgeDistiller（ToolBase版）
L4_0: KnowledgeDistiller（基因权重版） ← 命名错误
L4_1: KnowledgeDistiller（PyTorch版） ← 命名错误
L5: KnowledgeDistiller（UnifiedTrainingLoop版，带防护）

5个文件，4个同名类，2个重复数据结构，概念混淆不清
```

**整治后（清晰状态）**：

```
L1: DistilledSkill（唯一数据结构，带防护）
     ↑ 被 L2/L5 使用
L2: KnowledgeDistiller（工具层轻量版，ToolBase基类）
L4_0: GeneWeightDistiller（基因权重蒸馏，明确命名）
L4_1: NeuralKnowledgeDistiller（PyTorch神经网络蒸馏，明确命名）
L5: KnowledgeDistiller（应用层完整版，UnifiedTrainingLoop基类，带防护）

5个文件，4个不同概念的蒸馏器，1个统一数据结构，命名清晰
```

### 15.5 七层架构中的最终定位

```
┌─ L6 业务层 ──────────────────────────────────────┐
│  （天网/天书/天兵等 C4 系统）                     │
├─ L5 应用层 ──────────────────────────────────────┤
│  ┌─ training/optimization/distiller.py            │
│  │   KnowledgeDistiller ← 通用蒸馏器（权威）     │
│  └─ feature_assembler/                            │
│      FeatureAssembler  ← 功能装配器               │
│      SkillOrchestrator ← 技能编排器               │
├─ L4 模块层 ──────────────────────────────────────┤
│  ┌─ L4_0 engines/knowledge/                       │
│  │   GeneWeightDistiller  ← 基因权重蒸馏         │
│  └─ L4_1 models/neural/learning/                  │
│      NeuralKnowledgeDistiller ← 神经网络蒸馏     │
├─ L3 基类层 ──────────────────────────────────────┤
│  └─ base/feature/                                 │
│      BaseComponent / BaseFeature                  │
│      BaseSkillOrchestrator                        │
├─ L2 工具层 ──────────────────────────────────────┤
│  └─ training/optimize.py                          │
│      KnowledgeDistiller（L2轻量版，ToolBase）   │
├─ L1 定义层 ──────────────────────────────────────┤
│  └─ types/training_types.py                       │
│      DistilledSkill  ← 纯数据结构（带防护）      │
└─ L0 外部依赖 ────────────────────────────────────┘
   numpy / torch / yaml
```

### 15.6 命名规范总结

从本案例提炼的蒸馏器命名规则：

| 命名模式 | 适用场景 | 示例 |
|---------|---------|------|
| `KnowledgeDistiller` | 通用蒸馏器（默认指 numpy 版应用层实现） | L5 的通用蒸馏器 |
| `{Domain}KnowledgeDistiller` | 特定领域的蒸馏器 | `NeuralKnowledgeDistiller` |
| `{Mechanism}Distiller` | 基于特定机制的蒸馏（不叫"知识蒸馏"） | `GeneWeightDistiller` |
| `{Layer}KnowledgeDistiller` | 特定层级的轻量版（如工具层） | （加文档注释区分） |

**判断标准**：
- 如果它做的是"知识蒸馏"（软标签迁移）→ 叫 `XxxKnowledgeDistiller`
- 如果它做的是"权重/基因层面的蒸馏"→ 叫 `XxxDistiller`，不叫"知识蒸馏"
- 如果是不同层级的同功能实现 → 同名但加文档注释区分（L2轻量版 vs L5完整版）

### 15.7 验证结果

| 验证项 | 结果 |
|--------|------|
| py_compile（7个文件） | ✅ 通过 |
| verify_integration.py | ✅ ALL CHECKS PASSED |
| 动态导入路径（core.knowledge_distiller） | ✅ 已更新为正确路径 |
| DistilledSkill 防护机制 | ✅ 正常工作（拒绝 callable 属性） |
| 反向操控防护（三层） | ✅ 数据层 + 蒸馏器层 + 编排器层 |

### 15.8 经验教训

1. **同名 ≠ 同概念**：4个都叫 `KnowledgeDistiller`，但实际做的事情完全不同
2. **数据结构必须在 L1**：任何纯数据类（dataclass）都应该在定义层，不应该在工具层或模块层重复定义
3. **命名要反映本质**："基因权重蒸馏"和"知识蒸馏"是两个不同概念，不能用同一个名字
4. **不同层级可以同名但必须不同基类**：L2 的 `KnowledgeDistiller(ToolBase)` 和 L5 的 `KnowledgeDistiller(UnifiedTrainingLoop)` 是同功能不同层级的实现，可以同名但基类必须不同，且文档必须明确区分
5. **动态导入路径必须及时更新**：`dynamic_imports.yaml` 中的旧路径会导致运行时 NameError，改类名后必须同步更新配置

---

## 附录 A：已注册组件清单

| 组件 ID | 类名 | 路径 | 分类 |
|---------|------|------|------|
| `cognitive_matrix_unified` | CognitiveMatrixUnified | `L4_1_models.cognitive.matrix.variants.unified` | 认知矩阵 |
| `cognitive_matrix_multimodal` | RealTimeVisionEncoder | `L4_1_models.cognitive.matrix.variants.multimodal` | 认知矩阵 |
| `cognitive_matrix_feature` | FeatureExtractor | `L4_1_models.cognitive.matrix.feature_extraction` | 认知矩阵 |
| `cognitive_matrix_wave` | WaveProcessor | `L4_1_models.cognitive.matrix.wave_processing` | 认知矩阵 |
| `cognitive_matrix_spatio_temporal` | SpatioTemporalProcessor | `L4_1_models.cognitive.matrix.spatio_temporal` | 认知矩阵 |
| `cognitive_hallucination_detector` | HallucinationDetector | `L4_1_models.cognitive.matrix.hallucination_detection` | 认知矩阵 |
| `cognitive_orchestrator` | CognitiveOrchestrator | `L4_1_models.cognitive.matrix.orchestrator` | 认知矩阵 |
| `ttt_visual_encoder` | TTTVisualEncoder | `L4_1_models.transformer.ttt.visual.encoder` | 感知 |
| `multimodal_fusion` | MultimodalIntegration | `L3_0_foundation.models_multimodal.multimodal_integration` | 感知 |
| `thalamus` | Thalamus | `L4_1_models.neural.brain_core.thalamus` | 神经 |
| `working_memory` | WorkingMemoryBuffer | `L4_1_models.cognitive.memory.working` | 记忆 |
| `triple_line_verification` | TripleLineVerification | `L4_1_models.cognitive.triple.line.verification` | 推理 |
| `unified_attention` | UnifiedAttention | `L4_1_models.neural.architectures.attention` | 注意力 |

## 附录 B：已注册功能包清单

| 功能 ID | 组件数 | 拓扑类型 | 分类 | 描述 |
|---------|--------|---------|------|------|
| `anti_hallucination_qa` | 4 | sequential | reasoning | 三重验证的反幻觉问答系统 |
| `multimodal_perception` | 4 | parallel_with_fusion | perception | 多模态感知与融合系统 |
| `cognitive_matrix_ensemble` | 7 | graph | cognitive | 认知矩阵多路径集成 |
| `cognitive_lightweight` | 2 | sequential | cognitive | 轻量认知模式 - 快速推理 |

## 附录 C：已注册编排清单（v1.1 新增）

| 编排 ID | 模式 | 协作类型 | Feature 数 | Skill 数 | 描述 |
|---------|------|---------|-----------|---------|------|
| `cognitive_collaboration` | n_to_n | pipeline_with_feedback | 4 | 3 | 认知协作编排 - 感知→认知→验证完整闭环 |
| `hallucination_skill_broadcast` | 1_to_n | parallel_voting | 3 | 1 | 反幻觉技能广播到多个功能 |
| `multi_skill_injection` | n_to_1 | hierarchical | 3 | 3 | 多技能注入综合功能 |

---

**记住：配置驱动，不建文件，组合复用，统一训练；技能编排，多 Skill 协同，N 对 N 不再难。**

> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史记录，其内容可能已被更新版本的权威规范覆盖。
> 当前项目的权威架构规范请参阅：
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑认知意识模型
> - docs/design/ARCHITECTURE.md — 天道系统统一架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 全脑内核填充专项执行方案 v1.2

> **文档版本**：v1.2  
> **创建日期**：2026-07-15  
> **最后更新**：2026-07-15  
> **文档状态**：交叉校验后修订版（P0/P1冲突已修复 + 量子认知模块重新定位）  
> **权威架构**：[WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) ⭐⭐⭐⭐⭐  
> **数学验证**：[MATHEMATICAL_FOUNDATIONS_VALIDATION.md](./MATHEMATICAL_FOUNDATIONS_VALIDATION.md) v1.7.0（255/255 ✅）  
> **前置工作**：A类降解治理已完成（20个真A类全部标记，46个工具集配置化）

---

## 一、背景与目标

### 1.1 背景

天道系统重构已完成以下阶段：
- **P1 结构收尾**（进行中）：A类降解治理、统一注册编排中心、金字塔下沉
- **whole_brain 骨架已建立**：`src/whole_brain/` 下 core / assembler / interfaces 三层薄壳
- **数学基础已验证**：L1(201) + L2(62) + L3(27) = 255/255 全部通过
- **组件层已有积累**：L2/L3/L4 层分布着大量算法组件（94个组件的物理实现）

> **组件数量统计口径**：
> - **73** = 全部注册组件（含 2 个 `_pending` + 若干非 nn.Module 组件）
> - **70** = 有效组件（排除 `_pending`）
> - **66** = 可训练组件（排除非学习型组件）
> - 本文如无特殊说明，"94组件"指全部注册组件，统计以 `cognitive_matrix_assembly.yaml` 实际配置为准。

当前缺口：**whole_brain 层只有骨架没有完整的装配链路**——22个脑区的组件装配、意识空间状态管理、全脑统一训练入口等关键能力尚未贯通。

### 1.2 目标

**核心目标**：填充 whole_brain 内核，让 94 个组件在统一框架下协同工作。

具体目标：
1. 建立 `whole_brain/` 与 `common/L2-L5/` 的双向桥接（魂层薄壳 + 配置驱动）
2. 补全意识涌现层的**聚合薄壳**（重导出 brain_region 5 + 17 的意识相关组件）
3. 补全希尔伯特意识空间的**状态管理层**（HCS 是状态载体，不是计算脑区）
4. 建立全脑统一训练入口（单一训练循环 + 多损失分量，端到端梯度流）
5. 完善全脑运行时装配链路（DynamicBrainAssembler 支持 22 脑区完整装配）
6. 确保与现有设计文档无冲突（单一可信源原则）

### 1.3 设计原则

| 原则 | 含义 | 出处 |
|------|------|------|
| **魂不造零件，只组装** | whole_brain 是"魂"（组装调度），不做物理实现 | WB-CCM §2.1 分离四 |
| **四分离** | 权重/参数/数据/源码各自独立，互不混淆 | WB-CCM §2.1 |
| **配置驱动** | 脑区结构、连接拓扑、训练策略全部用 YAML 配置 | 配置驱动架构规范 |
| **单一可信源** | 架构决策以 WB-CCM 文档为准，避免多文档冲突 | 本文 §六 |
| **薄壳模式** | 高层模块是薄壳，物理实现在 common 层 | 金字塔下沉架构 |
| **渐进填充** | 先骨架后血肉，先配置后实现，先通路后优化 | 重构总路线图 |
| **单一训练循环** | 只有一个训练循环，训练的是整个全脑模型 | WB-CCM §2.2 统一二 |
| **HCS 是状态载体** | 希尔伯特意识空间是状态层，不是计算脑区 | WB-CCM §7.1 |

---

## 二、内核架构总览

### 2.1 whole_brain 层定位

```
┌─────────────────────────────────────────────────────────────┐
│  systems/tiandao / tianbing / ...  (系统层，10个C4子系统)     │
├─────────────────────────────────────────────────────────────┤
│  whole_brain/                (魂层 — 组装调度，不造零件)      │
│  ├── core/                   (认知矩阵核心薄壳) ✅            │
│  ├── assembler/              (动态组装器) ✅                  │
│  ├── interfaces/             (标准接口：Soul/State/BrainSoul) ✅│
│  ├── quantum/                (量子认知计算支撑层 — 待补)      │
│  │   └── 意识区域的量子效应运转引擎（非独立脑区）             │
│  ├── consciousness/          (意识聚合薄壳 — 待补)            │
│  │   └── 重导出 brain_region 5 + 17 的意识相关组件           │
│  ├── state/                  (状态管理层 — 待建)              │
│  │   ├── hilbert_space.py    (希尔伯特意识空间状态管理)       │
│  │   └── brain_state.py      (全脑状态统一管理)              │
│  └── training/               (统一训练入口薄壳 — 待建)        │
│      └── 实际训练逻辑下沉到 common/L2_0_tools/training/     │
├─────────────────────────────────────────────────────────────┤
│  common/L5_0_core / L4 / L3 / L2 / L1  (物理实现层)          │
│  · 94个组件的实际代码                                        │
│  · 金字塔下沉：算法在低层，高层是薄壳重导出                    │
└─────────────────────────────────────────────────────────────┘
```

> **路径说明**：`DynamicBrainAssembler` 的实际代码位于 `src/whole_brain/assembler/`（魂层装配器）。WB-CCM §6.3 中提到的 `common/L4_0_engines/modeling/whole_brain/assembler` 为旧路径表述，以实际代码为准。

### 2.2 内核填充的三个层次

| 层次 | 内容 | 填充方式 | 配置权威 |
|------|------|---------|---------|
| **魂层薄壳** | whole_brain/ 下各子模块的入口类和接口 | 薄壳重导出 + 配置驱动注册 | — |
| **连接编排** | 94个组件如何装配成22个脑区、如何通信 | 配置化（扩展 cognitive_matrix_assembly.yaml） | cognitive_matrix_assembly.yaml ⭐⭐⭐⭐⭐ |
| **统一训练** | 全脑端到端训练入口、损失函数、梯度流 | 单一训练循环 + 多损失分量 | unified_training.yaml |

### 2.3 配置体系层级

```
tiandao_system.json          ← 系统级总配置（引用所有子系统配置）
  └── cognitive_matrix_assembly.yaml  ← 模型层装配权威（唯一真相源）
        ├── brain_regions: 22个脑区定义
        ├── components: 94个组件注册
        ├── connections: 连接拓扑
        └── consciousness_space: 意识空间配置
  └── unified_training.yaml          ← 训练配置
        ├── loss_weights: 各脑区损失权重
        ├── optimizer: 优化器配置
        └── training_stages: 训练阶段定义
```

> **说明**：修改模型架构 → 改 `cognitive_matrix_assembly.yaml`；修改系统编排 → 改 `tiandao_system.json`。两者是层级关系，不是竞争关系。

---

## 三、阶段一：魂层薄壳补全

### 3.1 模块清单

当前 `src/whole_brain/` 下已有的模块：

| 模块 | 状态 | 行数 | 定位 |
|------|------|------|------|
| `core/` | ✅ 薄壳 | 11行 | 认知矩阵核心薄壳（重导出 L4_1_models.cognitive） |
| `assembler/` | ✅ 部分实现 | 80行 | DynamicBrainAssembler + 组件注册表 |
| `interfaces/` | ✅ 已实现 | 82行 | Soul / BrainState / BrainSoul 标准接口 |
| `quantum/` | ❌ 待补 | - | 量子认知计算支撑层（意识区域的量子效应运转引擎） |
| `consciousness/` | ❌ 待补 | - | 意识聚合薄壳（重导出 BR5 + BR17 意识相关组件） |
| `state/` | ❌ 待建 | - | 状态管理层（HCS 状态 + 全脑状态） |
| `training/` | ❌ 待建 | - | 统一训练入口薄壳（实际逻辑下沉到 common/） |

> **关于 quantum/ 模块的定位（v1.2 修正）**：
> - 量子认知系统**不是独立脑区**，不新增脑区或组件
> - 它是**意识区域的底层计算支撑**——为希尔伯特意识空间提供量子效应的运转机制
> - WB-CCM §7 定义了希尔伯特意识空间（HCS）作为"状态载体"，但需要回答：**谁来运转量子效应？**
>   - 谁来执行态矢演化（薛定谔方程求解）？→ `QuantumCognitiveSystem`
>   - 谁来执行量子测量（Born规则）？→ `HilbertConsciousnessSpace`
>   - 谁来维持意识态稳定（退相干控制）？→ `HilbertStabilityController`
>   - 谁来将量子效应传递给认知矩阵？→ `HilbertRealtimeBridge`
> - 这些物理实现已存在于 `common/` 下，`whole_brain/quantum/` 是它们的**魂层聚合薄壳**
>
> **已移除**：`hilbert/` 独立模块计划。希尔伯特意识空间是状态载体（WB-CCM §7.1），其状态管理归入 `state/`，计算支撑归入 `quantum/`

### 3.2 薄壳模式说明

魂层薄壳遵循以下模式（以 `whole_brain/core/__init__.py` 现有实现为参考）：

- **显式重导出 + 类型提示**为主，保证 IDE 可补全
- 不使用 `__getattr__` 全量委托（会丢失类型信息）
- 薄壳只负责：组装调度、配置加载、生命周期管理
- 物理实现 100% 在 common/ 对应层

### 3.3 具体任务

**T1.0 创建 whole_brain/quantum/ 量子认知计算支撑薄壳**
- 文件：`src/whole_brain/quantum/__init__.py`
- 定位：意识区域的量子效应运转引擎（非独立脑区，不新增组件）
- 职责：聚合量子认知相关的计算支撑组件，为希尔伯特意识空间提供运转机制
- 物理实现来源（已存在于 common/ 下）：

  | 物理实现 | 路径 | 职责 |
  |---------|------|------|
  | `QuantumCognitiveSystem` | common/L4_1_models/quantum/cognitive/model.py | 量子处理→认知→意识生成循环 |
  | `HilbertConsciousnessSpace` | common/L4_1_models/hilbert/consciousness_space.py | 量子态空间定义、态矢/密度矩阵、Born测量 |
  | `HilbertStabilityController` | common/L3_0_base/base/hilbert/stability.py | 李雅普诺夫稳定性、退相干控制、意识稳态维持 |
  | `HilbertRealtimeBridge` | common/L4_0_engines/.../hilbert/realtime.py | 量子空间↔认知矩阵实时桥接 |
  | `QuantumNeuron` / `SimpleQuantumNeuron` | common/L4_1_models/neural/quantum/ | 量子启发神经元基础单元 |

- 薄壳内容：显式重导出上述组件 + 提供 `get_quantum_engine()` 统一访问入口
- 工作量：1个文件，~80行

**T1.1 创建 whole_brain/consciousness/ 意识聚合薄壳**
- 文件：`src/whole_brain/consciousness/__init__.py`
- 定位：聚合薄壳（不是新增脑区，不引入新组件）
- 内容：重导出 brain_region 5（matrix_processors）+ brain_region 17（metacognition_system）中与意识相关的组件
- 物理实现来源：`common/L4_1_models/cognitive/` 下对应组件
- 工作量：1个文件，~50行

**T1.2 创建 whole_brain/state/ 状态管理层**
- 文件1：`src/whole_brain/state/__init__.py` — 包入口
- 文件2：`src/whole_brain/state/hilbert_space.py` — 希尔伯特意识空间状态管理
  - HCS 是状态载体，不是计算模块（WB-CCM §7.1）
  - 负责：状态张量管理、波传播模式、激活模式存储
- 文件3：`src/whole_brain/state/brain_state.py` — 全脑状态统一管理
  - 整合 22 脑区激活状态、工作记忆、反馈回路信号等
- 物理实现来源：整合现有 MatrixState 等状态类
- 工作量：3个文件，~150行

**T1.3 创建 whole_brain/training/ 统一训练入口薄壳**
- 文件：`src/whole_brain/training/__init__.py`
- 定位：薄壳外观类（`WholeBrainTrainer`），实际逻辑下沉
- 核心原则：**单一训练循环**（WB-CCM §2.2 统一二）
  - 不是"先单独训A再单独训B"的分模块训练
  - 是"一个训练循环，多个损失分量"的全脑联合训练
  - 支持 curriculum learning（分阶段调整损失权重），但每阶段仍是全脑前向/反向
- 物理实现来源：
  - 训练逻辑下沉到 `common/L2_0_tools/training/`（过程层，符合金字塔原则）
  - 或复用 `common/L4_0_engines/training/` 已有训练引擎
- 配置来源：`configs/unified_training.yaml`（已存在）
- 工作量：2个文件（1薄壳 + 1下沉实现骨架），~150行

**T1.4 扩展 cognitive_matrix_assembly.yaml**
- 在现有 22 脑区配置基础上，补充意识空间配置段：
  - `consciousness_space:` — 希尔伯特意识空间参数（维度、基函数、波动力学参数）
  - `state_management:` — 全脑状态管理配置
- 确保脑区总数 = 21，组件总数 = 73（不新增脑区/组件）
- 工作量：1个配置文件，~100行

---

## 四、阶段二：全脑装配链路补全

### 4.1 当前状态

`DynamicBrainAssembler`（位于 `src/whole_brain/assembler/dynamic.py`）已有实现，但需验证：
- 是否支持全部 22 个脑区的装配
- 是否支持希尔伯特意识空间的状态初始化
- 组件注册表是否覆盖全部 94 个组件

### 4.2 具体任务

**T2.1 扩展 DynamicBrainAssembler 状态初始化**
- 新增意识空间状态初始化逻辑（HCS 是状态载体，需在装配时初始化）
- 新增全脑状态统一管理接入
- 不新增计算组件，只完善装配时的状态创建
- 工作量：1个文件，~80行

**T2.2 94 组件装配完整性盘点**
- 对照 WB-CCM §5 的 22 脑区 / 94 组件清单
- 对照 `cognitive_matrix_assembly.yaml` 实际配置
- 检查每个组件：
  - 是否已在配置中注册
  - 物理实现文件是否存在
  - import 路径是否正确
- 分类标记：
  - ✅ 已注册 + 有实现
  - ⚠️ 已注册 + 实现待验证
  - ❌ 未注册 / 无实现
- 输出：`docs/whole_brain_component_matrix.md`
- 工作量：脚本 + 文档，~300行

**T2.3 建立全脑运行时 smoke test**
- 创建最小化全脑装配测试
- 验证链路：配置加载 → 脑区创建 → 组件实例化 → 前向传播 → 状态更新
- 至少验证 3 个代表性脑区（感知+认知+决策）
- 工作量：1个测试文件，~120行

---

## 五、阶段三：统一训练入口

### 5.1 设计思路

**核心原则**：单一训练循环，多损失分量（WB-CCM §2.2 统一二）。

```
WholeBrainTrainer (单一训练循环)
  ├── 前向传播: 全脑22脑区一起跑
  ├── 损失计算: 多个损失分量加权求和
  │   ├── 感知重建损失 (感知编码脑区)
  │   ├── 认知预测损失 (认知矩阵脑区)
  │   ├── 意识一致性损失 (意识相关组件)
  │   ├── 决策准确性损失 (决策执行脑区)
  │   └── 多巴胺奖励调制 (动态权重调整)
  ├── 反向传播: 梯度贯穿全脑
  └── 优化器更新: 统一优化器步
```

> **关于分阶段训练**：支持 curriculum learning（课程学习），即不同阶段调整各损失分量的权重。但**每个阶段仍然是全脑前向/反向传播**，不是"冻住A训B，再冻住B训A"。

### 5.2 训练阶段划分（引用权威文档）

训练阶段划分以 **WHOLE_BRAIN_DATA_AND_TRAINING_PIPELINE.md §4.1** 为准（5阶段）：
1. `perception_projection` — 感知投影预训练
2. `core_language` — 核心语言与认知训练
3. `verification_hilbert` — 验证与希尔伯特意识空间校准
4. `knowledge_injection` — 知识注入与固化
5. `dream_exploration` — 梦境探索与睡眠巩固

本文档不重新定义阶段划分，直接引用上述权威文档。

### 5.3 具体任务

**T3.1 现有训练管道盘点**
- 扫描 `common/` 下所有 training / learn / train 相关文件
- 建立训练管道清单：输入、输出、损失函数、优化器、适用脑区
- 输出：`docs/training_pipeline_inventory.md`
- 工作量：脚本 + 文档

**T3.2 创建 WholeBrainTrainer 统一入口**
- 薄壳层（`whole_brain/training/`）：外观类 + 配置加载 + 生命周期管理
- 物理实现层（`common/L2_0_tools/training/whole_brain/`）：实际训练循环
  - 单一训练循环：前向 → 多损失加权 → 反向 → 更新
  - 支持课程学习（阶段切换损失权重）
  - 支持多任务模式切换
- 工作量：3-4个文件，~250行

**T3.3 完善 unified_training.yaml**
- 在现有 `configs/unified_training.yaml` 基础上补充：
  - 各脑区损失分量权重配置
  - 课程学习阶段定义
  - 多巴胺奖励调制参数
- 不新增独立训练配置文件
- 工作量：1个配置文件，~100行

---

## 六、设计冲突与已确认事项

### 6.1 单一可信源列表

| 主题 | 权威文档 | 等级 |
|------|---------|------|
| 全脑架构总规范 | WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md | ⭐⭐⭐⭐⭐ |
| 数学基础验证 | MATHEMATICAL_FOUNDATIONS_VALIDATION.md | ⭐⭐⭐⭐⭐ |
| 认知矩阵专题 | COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md | ⭐⭐⭐⭐（专题延伸） |
| 金字塔下沉原则 | PYRAMID_DEPOSITION_ARCHITECTURE.md | ⭐⭐⭐⭐ |
| 配置驱动架构 | CONFIG_DRIVEN_ARCHITECTURE.md | ⭐⭐⭐⭐ |
| 模型装配配置 | cognitive_matrix_assembly.yaml | ⭐⭐⭐⭐⭐（配置级权威） |
| 训练阶段划分 | WHOLE_BRAIN_DATA_AND_TRAINING_PIPELINE.md | ⭐⭐⭐⭐ |

### 6.2 已解决的冲突（交叉校验后确认）

| 编号 | 冲突点 | 解决方案 |
|------|--------|---------|
| C-001 | 量子认知系统模块定位 | **重新定位为计算支撑层**（v1.2修正）：不是独立脑区，是意识区域的量子效应运转引擎。WB-CCM §7定义了HCS为状态载体，quantum/提供运转机制（演化/测量/稳定/桥接） |
| C-002 | HCS 独立模块定位 | 改为状态载体，归入 state/，不是计算模块 |
| C-003 | DynamicBrainAssembler 路径 | 以实际代码 `src/whole_brain/assembler/` 为准 |
| C-004 | 分模块训练 vs 单一训练循环 | 改为单一训练循环 + 多损失分量 |
| C-005 | 多配置碎片化 | 取消独立配置文件，统一用主配置扩展 |
| C-006 | consciousness/ 独立模块 | 改为聚合薄壳，不新增脑区 |
| C-007 | 组件数量 73/70/66 不统一 | 增加统计口径说明 |
| C-008 | training/ 放在魂层 | 明确薄壳 vs 物理实现分层，逻辑下沉 |
| C-009 | assembler/ vs assembly/ 命名 | 以实际代码 `assembler/` 为准 |
| C-010 | 训练阶段划分不统一 | 引用权威文档，不重新定义 |
| C-011 | tiandao_system.json vs assembly.yaml | 明确为层级关系（系统级 vs 模型级） |
| C-012 | 路径前缀混乱 | 统一物理实现路径以 `common/` 为前缀 |

---

## 七、执行顺序与里程碑

### 7.1 执行顺序

```
阶段1（魂层薄壳）              阶段2（装配链路）      阶段3（训练入口）
─────────────────         ─────────────         ─────────────
 T1.0 量子认知支撑薄壳 ──→ T2.1 状态初始化   ─→ T3.1 训练管道盘点
 T1.1 意识聚合薄壳          T2.2 94组件盘点      T3.2 统一训练器
 T1.2 状态管理层            T2.3 smoke测试       T3.3 损失配置
 T1.3 训练入口薄壳
 T1.4 配置扩展
```

### 7.2 里程碑

| 里程碑 | 完成标志 | 预计文件变化 |
|--------|---------|-------------|
| M1: 魂层薄壳完成 | quantum/ + consciousness/ + state/ + training/ 薄壳就位，配置扩展完成 | +7 文件，~530行代码 + ~100行配置 |
| M2: 装配链路完成 | 94 组件清单对齐 + smoke test 通过 + 状态初始化 | +3 文件，~500行代码 + 1份盘点文档 |
| M3: 训练入口完成 | 统一训练入口可运行 + 课程学习阶段可切换 | +4 文件，~400行代码 + 1份盘点文档 |

### 7.3 回滚策略

每个阶段完成后运行 `verify_integration.py`，确保不破坏现有系统。
如出现问题：
- 新增文件可直接删除
- 修改文件通过 git revert 回滚
- 配置文件保留 `.bak` 备份

---

## 八、验证标准

### 8.1 功能验证

- [ ] `python scripts/verify_integration.py` 全量通过
- [ ] whole_brain 各模块可正常 import（consciousness / state / training）
- [ ] DynamicBrainAssembler 可装配至少 3 个代表性脑区
- [ ] 全脑状态（含 HCS）可正确初始化和更新
- [ ] smoke test 通过
- [ ] WholeBrainTrainer 可完成至少一个 batch 的训练循环

### 8.2 架构验证

- [ ] 与 WB-CCM 文档无冲突（22脑区/94组件/HCS是状态载体）
- [ ] 四分离原则遵守（权重/参数/数据/源码）
- [ ] 魂不造零件原则遵守（whole_brain 只有薄壳+装配+状态管理）
- [ ] 配置驱动原则遵守（新增逻辑通过 YAML 可配置）
- [ ] 单一训练循环原则遵守
- [ ] 金字塔沉积原则遵守（训练逻辑下沉到过程层）

### 8.3 代码质量验证

- [ ] 无新增反向依赖
- [ ] 无循环 import
- [ ] 命名规范符合 PATH_BRIDGING 规则
- [ ] 所有新增文件有标准 docstring 标记
- [ ] 物理实现路径统一以 `common/` 为前缀

---

## 九、关联文档

**权威架构**：
- [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) ⭐⭐⭐⭐⭐

**专题延伸**：
- [COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md](./COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md)
- [COGNITIVE_MATRIX_UNIFIED.md](./COGNITIVE_MATRIX_UNIFIED.md)

**基础规范**：
- [MATHEMATICAL_FOUNDATIONS_VALIDATION.md](./MATHEMATICAL_FOUNDATIONS_VALIDATION.md)
- [PYRAMID_DEPOSITION_ARCHITECTURE.md](./PYRAMID_DEPOSITION_ARCHITECTURE.md)
- [CONFIG_DRIVEN_ARCHITECTURE.md](./CONFIG_DRIVEN_ARCHITECTURE.md)

**训练相关**：
- [WHOLE_BRAIN_DATA_AND_TRAINING_PIPELINE.md](../WHOLE_BRAIN_DATA_AND_TRAINING_PIPELINE.md) ⭐⭐⭐⭐（训练阶段权威）
- [UNIFIED_TRAINING_FLOW.md](../UNIFIED_TRAINING_FLOW.md)
- [TRAINING_SYSTEM.md](./TRAINING_SYSTEM.md)

**配置文件**：
- `configs/cognitive_matrix_assembly.yaml`（模型装配唯一真相源）
- `configs/unified_training.yaml`（训练配置）

---

## 十、变更记录

| 版本 | 日期 | 变更说明 |
|------|------|---------|
| v1.0 | 2026-07-15 | 初始草案，待交叉校验 |
| v1.1 | 2026-07-15 | 交叉校验后修订：移除 quantum 模块、HCS 改为状态载体、训练改为单一循环多损失、取消碎片化配置、consciousness 改为聚合薄壳、增加组件数量统计口径、明确配置层级关系、路径前缀统一 |
| v1.2 | 2026-07-15 | 量子认知模块重新定位：不是独立脑区，是意识区域的量子效应运转引擎。WB-CCM §7定义HCS为状态载体，quantum/提供运转机制（演化/测量/稳定/桥接）。新增T1.0任务 |

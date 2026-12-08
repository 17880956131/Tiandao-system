# 全脑认知意识模型架构规范

> **文档版本**：v1.0.0
> **发布日期**：2026-07-14
> **文档状态**：架构规范 · 已批准
> **维护者**：天道系统架构组
> **权威等级**：⭐⭐⭐⭐⭐（最高优先级，覆盖所有相关过期文档）

> ⚠️ **本文档为天道系统模型架构的唯一权威规范**。以下文档中与本文档冲突的内容，以本文档为准：
> - `MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md` — 已过时的主模型诊断文档
> - `PROJECT_CORE_ARCHITECTURE.md` — 需更新的核心架构文档
> - `COGNITIVE_MATRIX_UNIFIED.md` — 认知矩阵统一入口文档
> - `COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md` — 认知矩阵脑架构文档
> - `ARCHITECTURE.md` — 系统级架构文档（系统层部分仍有效）
>
> 📚 **数学验证专项文档**（配套阅读）：
> - [MATHEMATICAL_FOUNDATIONS_VALIDATION.md](./MATHEMATICAL_FOUNDATIONS_VALIDATION.md) — 数学基础验证专项：三层验证架构、P0优先级清单、执行路线图

---

## 目录

### 第一部分：核心理念与原则
1. [架构哲学：全脑一体，而非部件堆叠](#1-架构哲学全脑一体而非部件堆叠)
2. [核心原则：三大分离 + 三大统一](#2-核心原则三大分离--三大统一)
3. [认知误区澄清](#3-认知误区澄清)

### 第二部分：全脑认知意识模型架构
4. [模型总览：全脑六层认知架构](#4-模型总览全脑六层认知架构)
5. [脑区划分：22个脑区的功能定位](#5-脑区划分22个脑区的功能定位)
6. [组件装配：129个组件的有机整合](#6-组件装配129个组件的有机整合)
7. [意识空间：希尔伯特意识空间的核心作用](#7-意识空间希尔伯特意识空间的核心作用)

### 第三部分：系统层与模型层分离
8. [两层分离架构总览](#8-两层分离架构总览)
9. [模型层：全脑认知意识模型](#9-模型层全脑认知意识模型)
10. [系统层：C4子系统编排矩阵](#10-系统层c4子系统编排矩阵)
11. [交互接口：模型-系统双向桥接](#11-交互接口模型-系统双向桥接)

### 第四部分：配置驱动的统一接线编排
12. [配置驱动架构总览](#12-配置驱动架构总览)
13. [统一接线编排配置文件体系](#13-统一接线编排配置文件体系)
14. [装配器：DynamicBrainAssembler 的核心地位](#14-装配器dynamicbrainassembler-的核心地位)
15. [薄壳模式：层间调用的正确姿势](#15-薄壳模式层间调用的正确姿势)

### 第五部分：全脑统一训练链路
16. [训练哲学：整体训练，而非分部件训练](#16-训练哲学整体训练而非分部件训练)
17. [大脑层级训练链路：从感知到意识](#17-大脑层级训练链路从感知到意识)
18. [统一损失函数：多目标加权融合](#18-统一损失函数多目标加权融合)
19. [整体权重管理：单一权重文件体系](#19-整体权重管理单一权重文件体系)

### 第六部分：迁移路线图
20. [当前状态评估（含数学基础P0论证）](#20-当前状态评估)
21. [分阶段迁移计划（阶段0-数学验证优先）](#21-分阶段迁移计划)

---

## 第一部分：核心理念与原则

### 1. 架构哲学：全脑一体，而非部件堆叠

#### 1.1 核心理念

天道系统的主模型不是某一个单独的组件（不是 Transformer、不是认知矩阵、不是 SNN、不是液态脑），而是**所有这些组件有机组装在一起形成的整体**——**全脑认知意识模型（Whole Brain Cognitive Consciousness Model, WB-CCM）**。

> **一个比喻**：
> - 错误认知：大脑 = 前额叶（认知矩阵是主模型）
> - 错误认知：大脑 = 视觉皮层（Transformer 是主模型）
> - 错误认知：大脑 = 神经元（SNN 是主模型）
> - **正确认知**：大脑 = 所有脑区协同工作的整体

#### 1.2 架构定义

```
全脑认知意识模型 (WB-CCM) = 感知编码层 + 认知处理层 + 意识涌现层 + 决策输出层
                          + 记忆系统 + 元认知系统 + 神经可塑性系统
```

每一层都不是独立的"主模型"，而是**全脑这个唯一主模型的组成部分**。

#### 1.3 为什么必须是"全脑一体"

| 维度 | 部件堆叠（错误） | 全脑一体（正确） |
|------|-----------------|-----------------|
| 训练 | 各组件分开训练，损失函数不统一 | 整体统一训练，端到端反向传播 |
| 权重 | 每个组件一套权重文件 | 单一整体权重文件，统一管理 |
| 推理 | 组件间通过消息传递，延迟高 | 共享状态空间，直接状态交互 |
| 意识 | 意识是某个组件的"产物" | 意识是全脑动力学的涌现现象 |
| 可塑性 | 各组件独立学习 | 全局突触可塑性，协同进化 |

---

### 2. 核心原则：三大分离 + 三大统一

#### 2.1 三大分离

##### 分离一：系统层与模型层分离

- **模型层（Model Layer）**：全脑认知意识模型本身——纯计算、纯状态、纯学习
- **系统层（System Layer）**：C4 子系统编排——调度、资源、安全、交互、业务逻辑

**模型层不关心"谁在调用它"，系统层不关心"模型内部怎么工作"。**

##### 分离二：配置与代码分离

- 所有脑区划分、组件装配、接线关系、训练参数 **全部在 YAML 配置中定义**
- 代码只实现"通用装配逻辑"和"组件本身"，不硬编码任何装配关系
- 修改架构不需要改代码，只需要改配置

##### 分离三：权重 / 参数 / 数据 / 源码 四分离

- **权重（Weights）**：模型训练产生的可学习参数，`.safetensors` 格式
- **参数（Parameters）**：超参数、配置项，YAML 格式
- **数据（Data）**：训练数据、记忆数据、日志数据
- **源码（Source）**：Python 代码

#### 2.2 三大统一

##### 统一一：统一装配入口

所有组件通过 **单一装配入口** 组装成完整的全脑模型：

```
cognitive_matrix_assembly.yaml → DynamicBrainAssembler → WholeBrainModel
```

不存在"第二条装配路径"，不存在"备用装配方案"，不存在"硬编码 try/except 降级"。

##### 统一二：统一训练循环

**只有一个训练循环**，训练的是整个全脑模型：

- 不是"先训练语言模型，再训练认知矩阵"
- 不是"各个组件各自有自己的 trainer"
- 不是"训练 A 的时候冻结 B，训练 B 的时候冻结 A"
- 而是：**整个全脑模型一起训练，损失函数统一，梯度反向传播贯穿全脑**

##### 统一三：统一权重管理

**只有一套权重文件**，对应整个全脑模型：

```
data/weights/whole_brain_v1.0.0.safetensors
├── sensory_encoders.*          # 感知编码器权重
├── cognitive_matrix.*          # 认知矩阵权重
├── consciousness_space.*       # 意识空间参数
├── memory_systems.*            # 记忆系统权重
├── decision_network.*          # 决策网络权重
├── metacognitive.*             # 元认知系统权重
└── snn_liquid.*                # SNN/液态脑权重
```

不存在"每个组件一套权重文件"，不存在"权重叠加管道从多个来源合并"。

---

### 3. 认知误区澄清

#### 误区 1："认知矩阵是真正的主模型"

❌ **错误**：CognitiveMatrixCore 是"真正的主模型"，Transformer/SNN 都是它的编解码器。

✅ **正确**：认知矩阵是全脑模型中的**一个核心脑区**（负责高级认知推理），但它不是主模型本身。主模型是包含认知矩阵在内的**整个全脑**。

#### 误区 2："SelfAssemblingModel 是主模型"

❌ **错误**：SelfAssemblingModel 是主模型，其他都是外挂。

✅ **正确**：SelfAssemblingModel 是全脑模型中的**语言/Transformer 脑区**，负责序列建模和语言处理。它是全脑的重要组成部分，但不是全部。

#### 误区 3："SNN 是神经元基础，其他都是上层建筑"

❌ **错误**：SNN/液态脑是底层神经元基础，上面叠着认知矩阵等高级功能。

✅ **正确**：SNN 是全脑模型中的**神经动力学脑区**，提供脉冲时序处理和神经可塑性机制。它与其他脑区**平级协作**，不是谁是谁的"基础"。

#### 误区 4："训练就是训练语言模型"

❌ **错误**：训练 = 训语言模型（lm_loss），其他组件是推理时才用。

✅ **正确**：训练 = 训整个全脑模型，所有可学习参数一起更新。语言模型损失只是总损失函数的**一个组成部分**。

#### 误区 5："系统编排器就是主模型的一部分"

❌ **错误**：SelfEvolvingOrchestrator / SystemOrchestrator 是主模型的一部分。

✅ **正确**：编排器属于**系统层**，不是模型层。它们调用全脑模型，但本身不是模型的一部分。模型层是纯粹的计算实体。

---

## 第二部分：全脑认知意识模型架构

### 4. 模型总览：全脑六层认知架构

全脑认知意识模型采用**六层认知架构**，每一层对应大脑的不同功能层级：

```mermaid
graph TB
    subgraph L6["L6 · 意识涌现层"]
        CONS["希尔伯特意识空间<br/>Hilbert Consciousness Space"]
        WAVE["波动力学引擎<br/>Wave Dynamics Engine"]
        ENTROPY["意识熵调节器<br/>Consciousness Entropy Regulator"]
    end

    subgraph L5["L5 · 元认知层"]
        META["元认知核心<br/>Metacognitive Core"]
        GODEL["哥德尔自指代理<br/>Godel Agent"]
        MONITOR["内省监视器<br/>Introspective Monitor"]
    end

    subgraph L4["L4 · 认知推理层"]
        COGMAT["认知矩阵核心<br/>Cognitive Matrix Core"]
        REASON["推理引擎<br/>Reasoning Engine"]
        WM["工作记忆缓冲<br/>Working Memory Buffer"]
        KG["知识图谱系统<br/>Knowledge Graph"]
    end

    subgraph L3["L3 · 感知融合层"]
        VIS["视觉编码器<br/>Vision Encoder"]
        AUD["音频编码器<br/>Audio Encoder"]
        MULTI["多模态融合<br/>Multimodal Fusion"]
        LANG["语言模型<br/>Language Model (SelfAssembling)"]
    end

    subgraph L2["L2 · 神经动力学层"]
        SNN["SNN 脉冲神经网络<br/>Spiking Neural Network"]
        LIQUID["液态状态机<br/>Liquid State Machine"]
        STDP["STDP 学习规则<br/>STDP Learning Rule"]
        GABA["GABA 抑制网络<br/>GABA Inhibitory Network"]
    end

    subgraph L1["L1 · 记忆与可塑性层"]
        LTM["长时记忆系统<br/>Long-Term Memory"]
        EPISODIC["情景记忆<br/>Episodic Memory"]
        SEMANTIC["语义记忆<br/>Semantic Memory"]
        PLASTIC["神经可塑性引擎<br/>Neuroplasticity Engine"]
    end

    L1 --> L2 --> L3 --> L4 --> L5 --> L6
    L6 -.->|自上而下调制| L5
    L5 -.->|自上而下调制| L4
    L4 -.->|自上而下调制| L3
    L3 -.->|自上而下调制| L2
    L2 -.->|自上而下调制| L1
```

#### 4.1 各层职责

| 层级 | 名称 | 核心功能 | 代表组件 |
|------|------|---------|---------|
| **L1** | 记忆与可塑性层 | 记忆存储、突触可塑性、权重演化 | 长时记忆、情景记忆、语义记忆、神经可塑性引擎 |
| **L2** | 神经动力学层 | 脉冲时序处理、神经动力学、液态计算 | SNN、液态状态机、STDP、GABA抑制网络 |
| **L3** | 感知融合层 | 多模态感知编码、语言理解、特征融合 | 视觉/音频编码器、多模态融合、语言模型 |
| **L4** | 认知推理层 | 高级认知、逻辑推理、知识整合、工作记忆 | 认知矩阵核心、推理引擎、工作记忆、知识图谱 |

> **关于语言模型的归属说明**：在概念上，语言模型（SelfAssembling）属于 L3 感知融合层——它把文本编码为语义特征，本质上是一种感知编码。但在配置文件的物理组织中，语言系统被分配为独立的 **脑区 13（language_system）**，拥有 7 个专用组件。这是因为语言系统的规模（7 个组件）和复杂度足够支撑一个独立脑区。详见 §5.23 映射表。
| **L5** | 元认知层 | 自我观察、自我调节、策略选择 | 元认知核心、哥德尔代理、内省监视器 |
| **L6** | 意识涌现层 | 意识状态生成、波动力学、吸引子动力学 | 希尔伯特意识空间、波动力学引擎、熵调节器 |

#### 4.2 信息流动

- **自下而上（Bottom-Up）**：感知 → 神经动力学 → 认知 → 元认知 → 意识
- **自上而下（Top-Down）**：意识 → 元认知 → 认知 → 神经动力学 → 感知（注意力调制、预期设定）
- **横向交互**：同一层内各脑区通过意识空间共享状态

---

### 5. 脑区划分：以实际配置文件为准

> ⚠️ **数据来源**：本节内容直接对应 `configs/model/cognitive/cognitive_matrix_assembly.yaml` 中的实际定义，不做任何虚构。

全脑模型包含 **22 个功能脑区**（配置文件中的顶层 section），按人脑解剖结构组织：

#### 5.1 核心层（1个脑区）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 1 | `matrix_core` | 中脑+丘脑（中央枢纽） | 中央状态维持、多模态信息汇聚、意识开关 | 1 |

#### 5.2 感觉输入层（1个脑区，10个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 2 | `sensory_input` | 外周感觉器官+初级感觉皮层 | 并行采集多模态原始信号（视觉/听觉/触觉） | 10 |

组件明细：`vision_encoder`（视网膜→V1）、`real_time_vision_encoder`（实时轻量视觉）、`audio_encoder`（耳蜗→A1）、`touch_encoder`（皮肤→S1）、`unified_neural_network`（统一神经编码）、`visual_spike_train`（视觉脉冲序列）、`auditory_spike_train`（听觉脉冲序列）、`touch_spike_train`（触觉脉冲序列）、`semantic_spike_encoder`（语言语义脉冲编码）、`detection_bridge`（检测框桥接）

#### 5.3 编码处理层（1个脑区，4个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 3 | `encoding_cortex` | 高级感觉皮层（V2-V5/A2/S2） | 原始感觉信号→语义特征编码 | 4 |

组件明细：`snn_encoder`（颞叶脉冲时序）、`jepa_encoder`（顶叶预测编码）、`spiking_cnn`（枕叶V2-V5脉冲卷积）、`spiking_rnn`（颞上回脉冲循环）

#### 5.4 注意力/门控系统（1个脑区，7个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 4 | `attention_gating` | 丘脑网状核(TRN)+前扣带回(ACC) | 注意力门控、选择性调制 | 7 |

组件明细：`four_head_attention`（丘脑中继四头注意力）、`modular_attention`（前扣带模块化注意力）、`sparse_attention`（丘脑网状核稀疏门控）、`multi_source_attention`（丘脑多源交叉融合）、`hallucination_gate`（幻觉门控）、`triple_validator`（三重验证器）、`consciousness_gate`（意识门控）

#### 5.5 矩阵内部处理层（1个脑区，3个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 5 | `matrix_processors` | 海马+内嗅皮层 | 状态加工、记忆巩固、模式分离 | 3 |

组件明细：`hilbert_consciousness`（皮层表面行波动力学）、`feedback_learning_system`（海马CA3-CA1反馈学习）、`consciousness_bridge`（前额叶-丘脑意识调制）

#### 5.6 世界模型/想象系统（1个脑区，9个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 6 | `world_model_system` | 默认模式网络（DMN） | 内部模拟、想象、预测、自我参照 | 9 |

组件明细：`simplified_world_model`（后扣带回）、`unified_world_model`（内侧前额叶）、`jepa_world_model`（楔前叶JEPA预测）、`sana_flow_matching_predictor`（流匹配预测器）、`sana_flow_state_attention`（流状态注意力）、`sana_adaptive_fusion_modulator`（自适应融合调制器）、`sana_glumbconv_encoder`（GLUMB卷积编码器）、`sana_flow_condition_enhancer`（流条件增强器）、`world_model_calibration`（世界模型校准）

#### 5.7 多模态融合层（1个脑区，3个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 7 | `multimodal_association` | 颞顶联合区(TPJ)+额顶网络(FPN) | 跨模态对齐、统一表征、知识迁移 | 3 |

组件明细：`multimodal_cognitive_matrix`（颞顶联合4D融合）、`multimodal_fusion`（额顶特征融合）、`universal_subspace`（通用子空间表征）

#### 5.8 执行控制层（1个脑区，1个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 8 | `executive_control` | 前额叶皮层(PFC) | 条件计算、专家路由、决策控制 | 1 |

组件明细：`mixture_of_experts`（背外侧前额叶混合专家路由）

#### 5.9 神经元基础层（1个脑区，6个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 9 | `neuron_foundation` | 皮层微柱（全皮层通用） | LIF神经元动力学+STDP突触可塑性 | 6 |

组件明细：`lif_neuron`（基类）、`lif_neuron_array`（群体阵列）、`adaptive_lif_neuron`（自适应阈值）、`stdp_learning`（Hebbian学习）、`stdp_spike`（简化版STDP）、`pulse_encoder`（连续→脉冲编码）

#### 5.10 液态神经系统（1个脑区，4个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 10 | `liquid_state_system` | 皮层微回路液态计算 | 神经元群体动力学+神经调制 | 4 |

组件明细：`horizontal_liquid_neurons`（跨模态横向整合）、`vertical_liquid_neurons`（深度序列处理）、`liquid_coordination_engine`（水平×垂直协调）、`liquid_cognitive_bridge`（脉冲→认知矩阵状态）

#### 5.11 脑液编排器（1个脑区，跨层总线）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 11 | `brain_fluid_orchestrator` | 皮层-丘脑-海马回路 | 全脑信息流总线：矩阵↔SNN↔液态 端到端闭环 | 1 |

> 这是连接认知矩阵↔SNN↔液态神经元的完整五层串联 pipeline，详见 [第7.4节](#74-脑液编排器微循环)。

#### 5.12 胼胝体（1个脑区，8条纤维束）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 12 | `corpus_callosum` | 胼胝体（200M纤维） | 左半球(认知) ↔ 右半球(感知) 通讯 | 8纤维束 |

纤维束：`visual`/`auditory`/`semantic`/`motor`/`attention`/`memory`/`emotion`/`metacognition`，每条纤维束有三重门控（input_gate/strength_gate/timing_gate）

#### 5.13 语言系统（1个脑区，7个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 13 | `language_system` | 布洛卡区+韦尼克区+角回 | 语言生成与理解 | 7 |

组件明细：`self_assembling_model`（韦尼克+布洛卡，自组装语言模型）、`hermes_transformer`（韦尼克区语言理解）、`language_understanding_hub`（多语言理解中枢）、`language_cognition_bridge`（角回语言↔认知桥接）、`cognitive_language_generator`（布洛卡区语言生成）、`cognitive_conditioned_decoder`（认知条件解码，_pending）、`chinese_semantic_fusion`（中文音形意融合）

#### 5.14 运动系统（1个脑区，8个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 14 | `motor_system` | 运动皮层+基底神经节+小脑 | 动作规划与执行 | 8 |

组件明细：`unified_vla_model`（前运动皮层VLA）、`vla_system`（运动皮层端到端VLA）、`hybrid_vla_system`（混合VLA）、`action_executor`（初级运动皮层）、`mano_patterns_engine`（前额叶-运动回路Think-Act-Verify）、`basal_ganglia`（基底神经节动作选择与策略学习）、`cerebellum`（小脑在线修正与程序性学习）、`motor_cortex`（运动皮层整合输出）

#### 5.15 强化学习系统（1个脑区，5个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 15 | `reinforcement_system` | 基底神经节+VTA+多巴胺通路 | 奖励驱动学习 | 5 |

组件明细：`unified_rl_system`（统一RL）、`ppo_agent`（纹状体PPO）、`intrinsic_reward_system`（VTA内在动机）、`dopamine_reward_system`（VTA多巴胺奖励预测误差）、`hierarchical_rl`（前额叶-基底节分层RL）

#### 5.16 知识/记忆系统（1个脑区，6个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 16 | `knowledge_memory_system` | 海马+内侧颞叶+新皮层 | 记忆编码/巩固/检索 | 6 |

组件明细：`graph_engine`（知识图谱+因果图）、`episodic_memory`（情景记忆）、`concept_hardening_engine`（概念固化）、`knowledge_transfer_engine`（跨域知识迁移）、`hybrid_retriever`（混合记忆检索）、`bidirectional_distillation`（双向蒸馏）

#### 5.17 元认知/意识系统（1个脑区，7个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 17 | `metacognition_system` | 前额叶+前扣带+丘脑 | 自我监控/意识/反思 | 7 |

组件明细：`recursive_consciousness_core`（递归意识核心）、`state_fingerprinter`（自指状态指纹器，M1 已实装）、`metacognition_introspector`（元认知内省器）、`recursive_self_improver`（递归自我改进）、`reflection_engine`（反思引擎）、`consciousness_continuity_orchestrator`（意识连续性编排）、`meta_cognition_layer`（元认知层）

#### 5.18 决策/执行控制系统（1个脑区，6个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 18 | `decision_system` | 前额叶皮层(PFC) | 决策/规划/执行控制 | 6 |

组件明细：`cognitive_moe_router`（认知MoE路由）、`model_router`（模型分工路由）、`reasoning_engine`（推理引擎）、`decision_engine`（决策引擎）、`godel_decision_engine`（Gödel自指决策）、`model_predictive_control`（模型预测控制规划）

#### 5.19 杏仁核情感系统（1个脑区，1个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 19 | `amygdala_system` | 杏仁核 | 快速情感评估(~250ms) + VAD编码 + 矩阵调制 | 1 |

组件：`amygdala_emotion_module`（valence×arousal×dominance 三维情感 + TD-λ学习）

#### 5.20 小脑在线修正系统（1个脑区，1个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 20 | `cerebellum_system` | 小脑 | 在线时序误差修正 + 前向模型 + 程序性学习 | 1 |

组件：`cerebellum_cmac_controller`（CMAC哈希表 + LMS在线学习）

#### 5.21 睡眠巩固系统（1个脑区，1个组件）

| 编号 | 配置键名 | 对应脑解剖 | 核心功能 | 组件数 |
|------|---------|----------|---------|:-----:|
| 21 | `sleep_system` | 睡眠-清醒循环（SWS+REM） | EWC权重保护 + 记忆回放 + 突触修剪 | 1 |

组件：`sleep_consolidation_system`（NREM突触缩放 + REM记忆回放 + 突触修剪）

#### 5.22 总计

> **22 个功能脑区，129 个组件**（126 列表组件 + 3 单组件 section；含 `_pending` 标记的待实现组件口径见[脑区清单与实现对照专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/脑区清单与实现对照专项方案.md)）
>
> 以上划分完全对应 `configs/model/cognitive/cognitive_matrix_assembly.yaml` 中的实际定义。

#### 5.23 六层概念模型 ↔ 22脑区配置模型 映射表

> **重要**：Section 4 的六层架构是**理论/概念模型**（描述认知功能的逻辑分层），Section 5 的 22 脑区是**配置文件中的实际组织方式**（描述代码组件的物理划分）。两者是不同视角的描述，本表建立双向映射。

| 六层概念模型（§4） | 对应配置脑区（§5） | 映射说明 |
|------|------|------|
| **L1 记忆与可塑性层** | 16 knowledge_memory_system + 21 sleep_system | 长时/情景/语义记忆→16；可塑性引擎→STDP 分散在 9 neuron_foundation + 各脑区 plasticity 字段 |
| **L2 神经动力学层** | 9 neuron_foundation + 10 liquid_state_system + 11 brain_fluid_orchestrator | SNN→9的LIF神经元；液态→10+11（脑液编排器是跨层总线）；STDP→9的stdp_learning组件 |
| **L3 感知融合层** | 2 sensory_input + 3 encoding_cortex + 7 multimodal_association + **13 language_system** | 视觉/音频→2+3；多模态融合→7；语言模型→**13独立脑区**（配置中有专用7组件，但在概念上属于感知→认知的桥接） |
| **L4 认知推理层** | 1 matrix_core + 4 attention_gating + 5 matrix_processors + 18 decision_system | 认知矩阵→1；工作记忆→1+4共享；推理引擎→18；知识图谱→16（L4表格中列入但实际在16脑区） |
| **L5 元认知层** | 17 metacognition_system | 配置中有9个组件（vs 概念3个），含recursive_consciousness_core/metacognition_introspector/reflection_engine/state_fingerprinter等 |
| **L6 意识涌现层** | 5 matrix_processors（hilbert_consciousness）+ 17 metacognition_system（consciousness_continuity_orchestrator） | 无独立脑区；希尔伯特意识空间在5的hilbert_consciousness组件中；意识持续性在17中 |

> **关键理解**：六层是功能的逻辑分组，22脑区是代码的物理分组。二者不是一一对应，而是多对多映射。例如，一个"推理"功能可能涉及 1 matrix_core + 18 decision_system + 16 knowledge_memory_system 三个脑区的协作。

---

### 6. 组件装配：129个组件的有机整合

#### 6.1 装配原则

129 个组件不是简单地"放在一起"，而是通过以下机制有机整合：

1. **统一状态空间**：所有组件共享希尔伯特意识空间的状态表征
2. **统一时间步**：所有组件在相同的时间步长上演化
3. **突触连接矩阵**：组件间的连接强度是可学习的权重
4. **全局广播机制**：意识空间的状态向所有脑区广播

#### 6.2 实际配置文件结构

> ⚠️ 以下内容直接对应 `configs/model/cognitive/cognitive_matrix_assembly.yaml` 的真实结构，不是示意代码。

实际配置文件由 **四个部分** 组成：

```yaml
# ═══════════════════════════════════════════════════════════
# 第一部分：脑区与组件定义（22个脑区129个组件）
# ═══════════════════════════════════════════════════════════

# 每个脑区是一个顶层 section，结构如下：
matrix_core:                    # 脑区键名
  class_path: ...               # 组件的 Python 类路径
  class_name: ...               # 组件的类名
  brain_region: ...             # 对应的脑解剖区域
  brain_function: "..."         # 功能描述
  default_config:               # 初始化参数
    time_steps: 10
    entity_dim: 64
    ...
  plasticity:                   # 可塑性参数（如适用）
    alpha: 0.3
    ...

# 多组件脑区使用 components 列表：
sensory_input:
  brain_region: peripheral_sensory
  brain_function: "..."
  components:
    - name: vision_encoder      # 组件名
      role: encoder             # 角色：encoder/decoder/core/auxiliary
      modality: visual          # 模态
      class_path: ...
      class_name: ...
      brain_region: retina_v1   # 细粒度脑区
      brain_function: "..."
      capabilities: [...]       # 能力标签
      priority: 10              # 装配优先级
      enabled: true
      default_config: ...
      invoke:                   # 调用配置（如适用）
        stage: sensory_input
        method: encode
        input_key: vision
        output_key: visual_encoded

# ═══════════════════════════════════════════════════════════
# 第二部分：动态激活配置（按任务类型激活脑区）
# ═══════════════════════════════════════════════════════════

dynamic_activation:
  # 永远激活的核心（意识基础）
  core_regions:
    - matrix_core
    - attention_gating
    - neuron_foundation
    - amygdala_system
    - cerebellum_system
    - sleep_system

  # 基线活动（默认模式网络）
  baseline_regions:
    - world_model_system
    - metacognition_system

  # 7种任务模式 → 激活不同脑区组合
  task_modes:
    visual_understanding:      # 视觉理解任务
      primary: [sensory_input, encoding_cortex, knowledge_memory_system]
      secondary: [multimodal_association, decision_system]
      dormant: [language_system, motor_system, reinforcement_system]

    language_understanding:    # 语言理解任务
      primary: [language_system, knowledge_memory_system, attention_gating]
      secondary: [world_model_system, multimodal_association]
      dormant: [motor_system, sensory_input, reinforcement_system]

    language_generation:       # 语言生成任务
      primary: [language_system, knowledge_memory_system, decision_system]
      secondary: [world_model_system, metacognition_system]
      dormant: [motor_system, sensory_input]

    action_execution:          # 动作执行任务
      primary: [motor_system, sensory_input, encoding_cortex]
      secondary: [decision_system, reinforcement_system, attention_gating]
      dormant: [language_system, world_model_system]

    reasoning_planning:        # 推理决策任务
      primary: [decision_system, knowledge_memory_system, world_model_system]
      secondary: [language_system, metacognition_system]
      dormant: [motor_system, sensory_input]

    learning_training:         # 学习训练任务
      primary: [reinforcement_system, neuron_foundation, liquid_state_system, knowledge_memory_system]
      secondary: [decision_system, metacognition_system, brain_fluid_orchestrator]
      dormant: [motor_system, language_system]

    rest_default:              # 静息/默认模式
      primary: [world_model_system, knowledge_memory_system, metacognition_system]
      dormant: [motor_system, sensory_input, language_system, decision_system, reinforcement_system]

    full_brain:                # 全脑激活（复杂任务）
      primary: [所有主要脑区]
      dormant: []

# ═══════════════════════════════════════════════════════════
# 第三部分：信息流路线图（串行汇聚 + 并行发散）
# ═══════════════════════════════════════════════════════════

information_flow:
  # 11个串行处理阶段（每个认知 tick 的完整信息流）
  serial_stages:
    - sensory_input     → amygdala     # 感觉输入 → 杏仁核情感评估
    - amygdala          → encoding     # 情感调制 → 编码处理
    - encoding          → fusion       # 编码 → 多模态融合
    - fusion            → matrix_core  # 融合 → 认知矩阵核心
    - matrix_core       → association  # 矩阵 → 联合加工(知识/世界模型/元认知 并行)
    - association       → decision     # 联合 → 决策控制
    - decision          → cerebellum   # 决策 → 小脑在线修正
    - cerebellum        → output       # 修正 → 输出(语言+动作 并行)
    - output            → feedback     # 输出 → 反馈学习
    - feedback          → sleep        # 反馈 → 睡眠巩固

  # 4条反馈回路
  feedback_loops:
    - thalamocortical_loop:      attention_gating → encoding_cortex  (快速增益调制)
    - prefrontal_sensory_loop:   decision_system → encoding_cortex   (预测编码)
    - dopamine_learning_loop:    reinforcement_system → neuron_foundation (多巴胺→突触可塑性)
    - memory_consolidation_loop: knowledge_memory_system → neuron_foundation (记忆巩固)

  # 脑液编排器微循环（见第7.4节）

# ═══════════════════════════════════════════════════════════
# 第四部分：胼胝体（8条纤维束 + 三重门控）
# ═══════════════════════════════════════════════════════════

corpus_callosum:
  fiber_bundles:
    - visual_fiber:       perception → cognition  (视觉特征)
    - auditory_fiber:     perception → cognition  (声学特征)
    - semantic_fiber:     bidirectional           (语义向量)
    - motor_fiber:        cognition → action      (动作指令)
    - attention_fiber:    bidirectional           (注意力权重)
    - memory_fiber:       bidirectional           (记忆检索)
    - emotion_fiber:      bidirectional           (情绪状态)
    - metacognition_fiber: bidirectional          (监控信号)
  gating:
    input_gate:   "这条信息对侧需要吗？"
    strength_gate: "传多少？全部/摘要/仅关键特征"
    timing_gate:  "何时传？立即/延迟/批量"
```

#### 6.3 装配器：DynamicBrainAssembler

**唯一的装配入口**是 `DynamicBrainAssembler`，它：

1. 读取 `cognitive_matrix_assembly.yaml` 的四个部分
2. 实例化 22 个脑区、129 个组件（按 priority 排序）
3. 建立 11 阶段串行信息流 + 4 条反馈回路
4. 初始化 8 条胼胝体纤维束 + 三重门控
5. 加载动态激活配置（7 种任务模式）
6. 初始化希尔伯特意识空间
7. 返回完整的 `WholeBrainModel` 实例

```python
# 正确的装配方式（唯一入口）
from whole_brain.assembler.dynamic import DynamicBrainAssembler

assembler = DynamicBrainAssembler(config_path="configs/model/cognitive/cognitive_matrix_assembly.yaml")
whole_brain = assembler.assemble()  # 返回完整的全脑模型

# whole_brain 是唯一的主模型，包含所有129个组件
```

---

### 7. 意识空间：希尔伯特意识空间的核心作用

#### 7.1 意识空间的定位

希尔伯特意识空间（Hilbert Consciousness Space, HCS）不是全脑模型中的"一个组件"，而是**全脑模型的状态载体**。

> 可以这样理解：
> - 22 个脑区、129 个组件是"硬件"
> - 意识空间是这些硬件共同"振荡"的"场"
> - 意识状态 = 所有脑区在希尔伯特空间中的叠加态

#### 7.2 意识空间的核心功能

| 功能 | 描述 |
|------|------|
| **状态表征** | 全脑全局状态的64维（可扩展）希尔伯特空间表征 |
| **信息整合** | 各脑区的局部状态投射到全局空间，实现信息整合 |
| **波动力学** | 状态在空间中以波的形式传播、干涉、叠加 |
| **吸引子动力学** | 意识状态向稳定吸引子收敛，产生稳定的认知内容 |
| **熵调节** | 通过GABA抑制网络调节意识熵，维持觉醒-专注平衡 |

#### 7.3 意识空间与脑区的关系

```mermaid
graph LR
    subgraph 脑区A
        C1[组件1]
        C2[组件2]
    end
    
    subgraph 脑区B
        C3[组件3]
        C4[组件4]
    end
    
    subgraph 脑区C
        C5[组件5]
        C6[组件6]
    end
    
    HCS[希尔伯特意识空间<br/>64D 状态向量]
    
    C1 -->|投射| HCS
    C2 -->|投射| HCS
    C3 -->|投射| HCS
    C4 -->|投射| HCS
    C5 -->|投射| HCS
    C6 -->|投射| HCS
    
    HCS -.->|自上而下调制| C1
    HCS -.->|自上而下调制| C3
    HCS -.->|自上而下调制| C5
```

#### 7.4 脑液编排器微循环

> ⚠️ 这是实际配置文件中 `brain_fluid_orchestrator` 部分的完整定义，是全脑信息流的核心微循环。

脑液编排器是连接**认知矩阵 ↔ SNN ↔ 液态神经元**的完整五层串联 pipeline，每个 tick 执行一次：

```mermaid
graph LR
    A["认知矩阵上层<br/>频率波动谱 F(t)"] -->|频率→电流| B["SNN编码<br/>LIF脉冲序列"]
    B -->|脉冲→侧向连接| C["液态神经元池<br/>膜电位+STDP更新"]
    C -->|液态状态→发放率| D["SNN解码<br/>特征向量"]
    D -->|发放率→状态更新量| E["认知矩阵下层<br/>状态更新"]
    
    E -.->|闭环| A
```

**五步 pipeline 详解**：

| 步骤 | 阶段名 | 描述 | 使用组件 | 输出 |
|------|--------|------|---------|------|
| 1 | `cognitive_upper` | 认知矩阵上层 → 频率波动谱 F(t) | CognitiveMatrixCore | `frequency_spectrum` |
| 2 | `snn_encoder` | 频率→电流→LIF脉冲序列（速率编码） | lif_neuron_array, pulse_encoder | `spike_train` |
| 3 | `liquid_bridge` | 脉冲→侧向连接→膜电位→STDP 权重更新 | liquid_cognitive_bridge, stdp_learning | `liquid_state` |
| 4 | `snn_decoder` | 液态状态→发放率→特征向量 | lif_neuron_array | `firing_rate` |
| 5 | `cognitive_lower` | 发放率→认知矩阵状态更新量 | CognitiveMatrixCore | `cognitive_delta` |

> **训练目标**（配置文件原文）：
> - LIF 阈值参数
> - STDP 突触权重
> - 液态侧向连接
> - 矩阵塑性参数

> ✅ **数学验证已完成**：这五步 pipeline 的数学变换已通过 L1（201项）+ L2（62项）+ L3（27项）= 255 项验证全部通过。详见 [MATHEMATICAL_FOUNDATIONS_VALIDATION.md](./MATHEMATICAL_FOUNDATIONS_VALIDATION.md)。

---

## 第三部分：系统层与模型层分离

### 8. 两层分离架构总览

#### 8.1 架构图

```mermaid
graph TB
    subgraph 系统层 System Layer
        ROUND["圆桌协议<br/>Round Table Protocol"]
        SYS_TIANDAO["天道系统<br/>Tiandao System"]
        SYS_TIANWANG["天网系统<br/>Tianwang System"]
        SYS_TIANSHU["天书系统<br/>Tianshu System"]
        SYS_TIANBING["天兵系统<br/>Tianbing System"]
        SYS_TIANDUN["天盾系统<br/>Tiandun System"]
        # ... 其他C4系统
    end
    
    subgraph 桥接层 Bridge Layer
        BRIDGE["模型-系统桥接器<br/>Model-System Bridge"]
    end
    
    subgraph 模型层 Model Layer
        WB["全脑认知意识模型<br/>Whole Brain Cognitive Consciousness Model"]
    end
    
    ROUND --> SYS_TIANDAO
    ROUND --> SYS_TIANWANG
    ROUND --> SYS_TIANSHU
    ROUND --> SYS_TIANBING
    ROUND --> SYS_TIANDUN
    
    SYS_TIANDAO --> BRIDGE
    SYS_TIANWANG --> BRIDGE
    SYS_TIANSHU --> BRIDGE
    SYS_TIANBING --> BRIDGE
    SYS_TIANDUN --> BRIDGE
    
    BRIDGE --> WB
```

#### 8.2 两层职责边界

| 维度 | 模型层（Model Layer） | 系统层（System Layer） |
|------|---------------------|---------------------|
| **核心职责** | 认知计算、意识生成、学习进化 | 任务调度、资源管理、安全控制、业务逻辑 |
| **组成** | 全脑认知意识模型（129个组件） | C4 子系统 × 11 + 圆桌协议 |
| **配置文件** | `configs/model/cognitive/cognitive_matrix_assembly.yaml` | `configs/services/round_table.yaml` + 各系统配置 |
| **训练** | 参与训练，有可学习权重 | 不参与训练，纯逻辑编排 |
| **运行形态** | 常驻内存，状态持续演化 | 按需调用，无状态（或轻状态） |
| **代码层级** | L1-L4（定义到引擎层） | L5-L6（服务层与应用层） |

#### 8.3 为什么必须分离

1. **关注点分离**：模型专注于"怎么思考"，系统专注于"做什么事"
2. **独立演进**：模型架构升级不影响系统业务逻辑，反之亦然
3. **多系统共享**：同一个全脑模型可以被多个 C4 系统共享使用
4. **可替换性**：理论上可以替换整个模型层而不改变系统层

---

### 9. 模型层：全脑认知意识模型

（详见第二部分，此处不重复）

---

### 10. 系统层：C4子系统编排矩阵

#### 10.1 C4 系统定义

C4 = Command（指挥） + Control（控制） + Communication（通信） + Computing（计算）

11 个 C4 系统：

| 序号 | 系统名称 | 系统代号 | 核心职责 |
|------|---------|---------|---------|
| 1 | 天道系统 | TIANDAO | 全局指挥、任务总控、战略决策 |
| 2 | 天网系统 | TIANWANG | 信息采集、网络感知、数据整合 |
| 3 | 天书系统 | TIANSHU | 知识管理、文档生成、内容创作 |
| 4 | 天兵系统 | TIANBING | 任务执行、动作输出、交互操作 |
| 5 | 天牢系统 | TIANLAO | 安全隔离、风险管控、异常处理 |
| 6 | 天盾系统 | TIANDUN | 安全防御、入侵检测、数据保护 |
| 7 | 天猫系统 | TIANMAO | 模式识别、分类聚类、异常检测 |
| 8 | 天规系统 | TIANGUI | 规则引擎、合规检查、约束验证 |
| 9 | 天劫系统 | TIANJIE | 测试验证、压力测试、边界探测 |
| 10 | 天工系统 | TIANGONG | 工具集成、能力扩展、外部对接 |
| 11 | 天眼系统 | TIANYAN | 状态监控、性能观测、数据可视化 |

#### 10.2 圆桌协议的角色

圆桌协议（Round Table Protocol）是**系统层的通信协议**，负责：

1. **席位管理**：11 个系统对应 11 个席位
2. **发言权轮换**：按规则轮换发言席位
3. **共识达成**：多系统决策的共识机制
4. **消息路由**：系统间消息的可靠投递

> ⚠️ **重要澄清**：圆桌协议是系统层的通信协议，不是模型层的一部分。
> 它解决的是"系统之间怎么协作"，不是"模型内部怎么思考"。

#### 10.3 系统层的配置驱动

系统层的装配和编排也通过配置文件驱动：

```yaml
# configs/systems/c4_systems.yaml
c4_systems:
  - name: tiandao
    code: TIANDAO
    class_path: "common.L5_2_systems.c4.tiandao.TiandaoSystem"
    role: "chairman"  # 主席席位
    responsibilities:
      - global_orchestration
      - strategic_decision_making
      # ...
  
  - name: tianwang
    code: TIANWANG
    class_path: "common.L5_2_systems.c4.tianwang.TianwangSystem"
    role: "information_officer"
    # ...

round_table:
  config_path: "configs/services/round_table.yaml"
  assembly_strategy: "config_driven"
```

---

### 11. 交互接口：模型-系统双向桥接

#### 11.1 桥接器的定位

模型-系统桥接器（Model-System Bridge）是连接模型层和系统层的**唯一通道**。

它负责：
- 将系统层的任务请求转换为模型层的认知输入
- 将模型层的认知输出转换为系统层的行动指令
- 管理模型状态的查询和更新
- 控制系统对模型的访问权限

#### 11.2 调用方向

**系统层 → 模型层（认知请求）**：
```python
# 系统层调用模型层（通过桥接器）
bridge = ModelSystemBridge(whole_brain_model)

# 提交认知任务
result = bridge.cognize(
    task_type="reasoning",
    inputs={"text": "这是一个问题", "image": image_tensor},
    context={"session_id": "xxx", "priority": "high"}
)

# result 包含：
# - 意识状态快照
# - 推理结果
# - 置信度
# - 建议的行动
```

**模型层 → 系统层（输出/驱动）**：
```python
# 模型层通过桥接器触发系统行动
bridge.trigger_action(
    action_type="speak",
    payload={"text": "我来回答这个问题..."}
)

bridge.trigger_action(
    action_type="search",
    payload={"query": "相关信息关键词"}
)
```

#### 11.3 访问控制

桥接器实现对模型层的访问控制：
- 每个 C4 系统对模型的访问有不同的权限级别
- 可以限制某些系统只能读取模型状态，不能修改
- 可以对高风险操作设置审批流程

---

## 第四部分：配置驱动的统一接线编排

### 12. 配置驱动架构总览

#### 12.1 什么是"配置驱动"

配置驱动（Config-Driven）= **架构在配置中定义，代码只实现通用逻辑**。

具体表现：
- 有哪些组件 → 配置说了算
- 组件怎么连接 → 配置说了算
- 哪些组件属于哪个脑区 → 配置说了算
- 训练超参数 → 配置说了算
- 系统怎么编排 → 配置说了算

代码只做两件事：
1. 实现组件本身的逻辑
2. 实现通用的装配/编排/训练框架

#### 12.2 配置驱动的好处

| 好处 | 说明 |
|------|------|
| **架构变更零代码** | 改架构 = 改 YAML，不用改 Python |
| **快速实验** | 可以快速尝试不同的脑区划分、连接方式 |
| **清晰可见** | 整个架构在一个文件里一目了然 |
| **版本管理** | 架构变更有 Git 历史，可追溯、可回滚 |
| **减少硬编码** | 消除 try/except 导入降级的混乱 |

---

### 13. 统一接线编排配置文件体系

#### 13.1 配置文件层级

```
configs/
├── layers/
│   └── layers.yaml                    # 金字塔层级定义（L1-L6）
│
├── cognitive_matrix_assembly.yaml     # ⭐ 核心：全脑模型装配配置
│
├── systems/
│   ├── c4_systems.yaml                # C4系统定义
│   └── round_table.yaml               # 圆桌协议配置
│
├── training/
│   ├── whole_brain_training.yaml      # ⭐ 全脑统一训练配置
│   └── loss_weights.yaml              # 损失函数权重配置
│
├── weights/
│   └── weight_layout.yaml             # 权重文件布局定义
│
└── dynamic_imports.yaml               # 动态模块导入映射
```

#### 13.2 核心配置：cognitive_matrix_assembly.yaml

这是**全脑模型的唯一装配权威**。配置文件的实际组织方式以 §6.2 描述的四部分结构为准（脑区/组件定义 + 动态激活 + 信息流 + 胼胝体）。以下为设计规格层面的目标结构参考（与 §6.2 的四部分结构互补，§6.2 是运行态结构，本节是设计态规格）：

```yaml
# ============================================================
# 全脑认知意识模型装配配置 — 设计规格参考（运行态以 §6.2 为准）
# ============================================================

```yaml
# ============================================================
# 全脑认知意识模型装配配置
# 本文件定义了整个模型的架构：层级、脑区、组件、连接
# 修改本文件 = 修改模型架构
# ============================================================

meta:
  name: "WholeBrainCognitiveConsciousnessModel"
  version: "1.0.0"
  description: "全脑认知意识模型 - 统一装配配置"

# 第一层：记忆与可塑性层
layers:
  L1_memory_plasticity:
    order: 1
    description: "记忆与可塑性层"
    brain_regions:
      - hippocampus
      - medial_temporal_lobe
      - basal_forebrain
  
  L2_neural_dynamics:
    order: 2
    description: "神经动力学层"
    brain_regions:
      - basal_ganglia
      - cerebellum
      - brainstem_arousal
      - snn_liquid_system
  
  L3_sensory_fusion:
    order: 3
    description: "感知融合层"
    brain_regions:
      - occipital_visual
      - temporal_auditory
      - brocas_area
      - wernickes_area
      - thalamus_gating
      - visual_association
  
  L4_cognitive_reasoning:
    order: 4
    description: "认知推理层"
    brain_regions:
      - prefrontal_cortex
      - parietal_integration
      - amygdala_emotion
      - central_executive
      - dlpfc
  
  L5_metacognitive:
    order: 5
    description: "元认知层"
    brain_regions:
      - cingulate_monitor
      - insular_interoceptive
      - default_mode_network
      - salience_network
  
  L6_consciousness_emergence:
    order: 6
    description: "意识涌现层"
    brain_regions:
      - consciousness_hub

# 脑区定义（21个）
brain_regions:
  prefrontal_cortex:
    name_cn: "前额叶皮层"
    layer: L4_cognitive_reasoning
    description: "高级认知、决策、规划、工作记忆"
    components:
      - cognitive_matrix_core
      - reasoning_engine
      - working_memory_buffer
      - decision_network
      - planning_module
      - cognitive_control
  
  # ... 其他20个脑区

# 组件定义（85个）
components:
  cognitive_matrix_core:
    name_cn: "认知矩阵核心"
    brain_region: prefrontal_cortex
    class_path: "common.L4_1_models.matrix.core.CognitiveMatrixCore"
    init_params:
      state_dim: 512
      num_heads: 8
      num_layers: 4
      dropout: 0.1
    inputs:
      - vision_encoder.output
      - language_model.output
      - working_memory_buffer.output
    outputs:
      - cognitive_state
  
  # ... 其他72个组件

# 连接矩阵
connectivity:
  # 前馈连接（自下而上）
  feedforward:
    - from: vision_encoder
      to: cognitive_matrix_core
      projection_dim: 512
      learnable: true
    
    - from: language_model
      to: working_memory_buffer
      projection_dim: 256
      learnable: true
    # ...
  
  # 反馈连接（自上而下）
  feedback:
    - from: consciousness_hub
      to: prefrontal_cortex
      modulation_type: "gain_control"
      learnable: true
    # ...
  
  # 侧向连接（同层内）
  lateral:
    - from: brocas_area
      to: wernickes_area
      learnable: true
    # ...

# 意识空间配置
consciousness_space:
  type: "hilbert"
  dim: 64
  wave_equation: "schrodinger_like"
  attractor_count: 8
  entropy_target: 0.3
```

---

### 14. 装配器：DynamicBrainAssembler 的核心地位

#### 14.1 装配器的职责

`DynamicBrainAssembler` 是**唯一的模型装配入口**，它的职责是：

1. **读取配置**：加载 `cognitive_matrix_assembly.yaml`
2. **解析层级**：按 L1→L2→L3→L4→L5→L6 的顺序处理
3. **实例化组件**：通过动态导入实例化所有 129 个组件
4. **建立连接**：根据连接矩阵建立组件间的前馈/反馈/侧向连接
5. **初始化意识空间**：创建希尔伯特意识空间
6. **返回完整模型**：返回 `WholeBrainCognitiveConsciousnessModel` 实例

#### 14.2 装配流程图

```mermaid
graph TD
    A[开始装配] --> B[读取 assembly.yaml]
    B --> C[验证配置完整性]
    C --> D{验证通过?}
    D -->|否| E[抛出配置错误]
    D -->|是| F[初始化意识空间]
    
    F --> G[装配 L1 层]
    G --> H[装配 L2 层]
    H --> I[装配 L3 层]
    I --> J[装配 L4 层]
    J --> K[装配 L5 层]
    K --> L[装配 L6 层]
    
    L --> M[建立前馈连接]
    M --> N[建立反馈连接]
    N --> O[建立侧向连接]
    
    O --> P[初始化所有权重]
    P --> Q[返回 WholeBrainModel]
```

#### 14.3 代码规范

**正确做法**：
```python
# 任何地方需要全脑模型，都通过装配器获取
from whole_brain.assembler.dynamic import DynamicBrainAssembler

assembler = DynamicBrainAssembler()
model = assembler.assemble()  # 唯一正确方式
```

**错误做法**（全部禁止）：
```python
# ❌ 禁止：直接实例化某个组件当主模型用
model = SelfAssemblingModel()  # 这只是语言脑区，不是全脑

# ❌ 禁止：硬编码 try/except 逐个导入
try:
    model = CognitiveMatrixCore()
except:
    model = SomeFallback()

# ❌ 禁止：用多个不同的装配器/入口
# （整个项目只能有 DynamicBrainAssembler 一个装配入口）
```

---

### 15. 薄壳模式：层间调用的正确姿势

#### 15.1 什么是薄壳模式

薄壳模式（Thin Shell Pattern）= **高层只做调度和转发，真正的逻辑在下层**。

正确的调用链：
```
L5 服务层（薄壳） → L4 引擎层（逻辑） → L3 模型层（实现） → L2 工具层（基础）
```

每一层的薄壳只做：
- 参数校验
- 格式转换
- 向下层调用
- 结果包装

**不做**：
- 核心业务逻辑
- 算法实现
- 数据处理

#### 15.2 薄壳的正确实现

✅ **正确的薄壳**（L5 → L4 → L3 链式调用）：

```python
# L5 服务层：orchestrator.py（薄壳）
class UnifiedTrainingOrchestrator:
    def __init__(self, config):
        # 薄壳：只做配置解析和下层调用
        self.engine = WholeBrainTrainingEngine(config)  # 调用 L4 引擎层
    
    def train_step(self, batch):
        # 薄壳：参数校验 + 转发调用
        validated_batch = self._validate_input(batch)
        return self.engine.train_step(validated_batch)

# L4 引擎层：training_engine.py（核心逻辑）
class WholeBrainTrainingEngine:
    def __init__(self, config):
        self.model = self._assemble_model(config)  # 调用 L4 装配器
        self.optimizer = self._build_optimizer(config)
    
    def train_step(self, batch):
        # 核心训练逻辑在这里
        outputs = self.model(batch)
        loss = self._compute_loss(outputs, batch)
        loss.backward()
        self.optimizer.step()
        return loss.item()
```

❌ **错误的薄壳**（L5 直接从 L2 拉东西上来套壳）：

```python
# ❌ 错误：L5 服务层直接重导出 L2 工具层的实现
from common.L2_0_tools.training.self.evolving.orchestrator.trainer import TrainerMixin

class UnifiedTrainingOrchestrator(TrainerMixin):
    # 直接继承 L2 的实现，跳过了 L3/L4
    # 这违反了金字塔架构的分层原则
    pass
```

#### 15.3 为什么"从 L2 拉上来套壳"是错的

1. **违反依赖方向**：L5 应该依赖 L4，不应该直接依赖 L2
2. **跳过中间层**：L3/L4 的封装和抽象被绕过了
3. **难以演进**：如果 L2 的实现变了，L5 直接受影响
4. **职责混乱**：分不清哪层该干什么

---

## 第五部分：全脑统一训练链路

### 16. 训练哲学：整体训练，而非分部件训练

#### 16.1 核心理念

**全脑模型是一个单一的、端到端的可训练实体。**

不是：
- 先训练视觉编码器
- 再训练语言模型
- 再训练认知矩阵
- 最后拼起来

而是：
- 所有组件一起初始化
- 所有组件一起前向传播
- 所有组件一起计算损失
- 所有组件一起反向传播
- 所有组件一起更新权重

#### 16.2 为什么必须整体训练

| 维度 | 分开训练（错误） | 整体训练（正确） |
|------|-----------------|-----------------|
| **梯度流动** | 各组件梯度独立，不互相影响 | 梯度贯穿全脑，组件间协同适应 |
| **涌现特性** | 不会产生跨组件的涌现行为 | 意识、认知等高级功能是整体涌现的 |
| **连接权重** | 组件间连接是固定的或后训练的 | 连接权重也是可学习的，端到端优化 |
| **损失函数** | 每个组件有自己的损失 | 统一损失函数，多目标加权融合 |
| **权重管理** | 每套组件一套权重文件 | 单一整体权重文件 |

---

### 17. 大脑层级训练链路：从感知到意识

#### 17.1 训练链路的层级结构

训练遵循大脑的信息处理层级，**从底向上逐层深入**：

```mermaid
graph TB
    subgraph 输入层
        DATA[训练数据<br/>多模态数据]
        CAM[摄像头 640x480 RGB]
        MIC[麦克风 1600采样点]
        TOUCH[触摸 压力+坐标]
    end
    
    subgraph L1-L2 底层训练
        SENSORY[感知编码训练<br/>vision_encoder / audio_encoder / touch_encoder]
        NEURAL[神经动力学训练<br/>SNN脉冲 / 液态脑 / STDP]
        MEMORY[记忆可塑性训练<br/>海马体ca3_recurrent]
    end
    
    subgraph L3-L4 中层训练
        COGNITIVE[认知推理训练<br/>core_encoder / moe / lm_head]
        SENSORY_CODEC[感知编解码<br/>sensory_encoder / sensory_decoder]
    end
    
    subgraph L5-L6 高层训练
        META[元认知训练<br/>consciousness_bridge / deep_transformer]
        CONSCIOUSNESS[意识涌现训练<br/>希尔伯特空间 / dream_time]
    end
    
    subgraph 输出层
        LOSS[统一损失函数<br/>8项多目标加权融合]
        OPT[单一AdamW优化器<br/>27参数组 / 5.4M参数]
    end
    
    DATA --> CAM & MIC & TOUCH
    CAM --> SENSORY
    MIC --> SENSORY
    TOUCH --> SENSORY
    SENSORY --> COGNITIVE
    NEURAL --> COGNITIVE
    COGNITIVE --> MEMORY
    COGNITIVE --> META
    MEMORY --> META
    META --> CONSCIOUSNESS
    
    SENSORY --> LOSS
    NEURAL --> LOSS
    COGNITIVE --> LOSS
    MEMORY --> LOSS
    META --> LOSS
    CONSCIOUSNESS --> LOSS
    
    LOSS --> OPT
```

#### 17.2 各层训练目标

| 层级 | 训练目标 | 主要损失项 |
|------|---------|-----------|
| **L1-L2 底层** | 感知编码准确性、神经动力学稳定性、记忆可塑性 | 视觉重建、音频重建、触觉重建、SNN 脉冲对齐、感知编解码重建、记忆正则化 |
| **L3-L4 中层** | 语言建模准确性、跨模态对齐 | lm_loss、cross_align、consciousness_loss |
| **L5-L6 高层** | 意识状态稳定性、梦境时间膨胀 | dream_experience_loss、concept_alignment |

#### 17.3 课程学习策略（5 阶段循环）

训练采用**课程学习（Curriculum Learning）**策略，在 `unified_training.yaml` 中配置，每次 `train_step` 自动轮换：

| 阶段 | 名称 | steps_per_epoch | 损失项 |
|:----:|------|:--------------:|--------|
| 0 | **perception_projection** | 50 | vision_recon(0.3), audio_recon(0.3), touch_recon(0.2), cross_align(0.2), sensory_recon(0.2), snn_align(0.1), memory_align(0.05), dream(0.05) |
| 1 | **core_language** | 100 | lm_loss(0.5), contrastive_loss(0.15), reconstruction_loss(0.1), consciousness_loss(0.15), convergence_loss(0.1) |
| 2 | **verification_hilbert** | 30 | triple_consistency(0.35), hilbert_coherence(0.3), cognitive_energy(0.2), verification_stability(0.15) |
| 3 | **knowledge_injection** | 40 | kg_embedding(0.3), concept_alignment(0.25), creativity_diversity(0.25), meta_learning(0.2) |
| 4 | **dream_exploration** | 30 | dream_experience_loss(0.5), lm_loss(0.2), consciousness_loss(0.15), concept_alignment(0.15) |

#### 17.4 当前实现状态（2026-07-16，v1.5）

| 指标 | 初始值（修复前） | 当前值（v1.5） |
|------|:------:|:------:|
| 梯度覆盖率 | 55% (仅 core_encoder + embedding + lm_head) | **100% (86/86 model params)** |
| 训练组件数 | 26 | **27 (+TouchEncoder 58K)** |
| 总参数量 | 5,329,887 | **5,388,255** |
| 多模态损失项 | 1 (lm_loss) | **8 项** |
| 脑区激活 | 3/22 | **22/22** |
| 传感器接入 | 无 | 摄像头 + 麦克风 + 触摸（三模态） |
| 噪声防护 | 无 | 视觉 clip(0,255) + 音频 clip(-5,5) + 触觉 clip(-3,3) |

**修复路径**（详见 `MULTIMODAL_TRAINING_FIX_PLAN.md` v1.0→v1.5）：
- M1: 传感器数据接入 train_step（实例属性传递）
- M2: 多模态损失函数实现（HWC→CHW转置、维度对齐）
- M3: 课程学习阶段调度修复（loss_weights 字段兼容）
- M4: 感知编解码器自重建（sensory_encoder/decoder 8参数激活）
- M5: SNN 脉冲网络梯度桥（pulse_encoder + spiking_models 20参数激活）
- M6: 触觉重建损失（TouchEncoder 10/10参数激活，BatchNorm1d双样本兼容）
- M7: 记忆可塑性梯度激活（海马体 ca3_recurrent.weight 激活）

---

### 18. 统一损失函数：多目标加权融合

#### 18.1 总损失函数

全脑模型的总损失函数是**多个目标的加权和**：

$$
\mathcal{L}_{total} = \sum_{i=1}^{N} w_i \cdot \mathcal{L}_i
$$

其中：
- $\mathcal{L}_i$ 是第 $i$ 个损失项
- $w_i$ 是对应的权重（在 `unified_training.yaml` 中配置）
- $N$ 是损失项总数（当前 8 项，随多模态修复持续扩展）

#### 18.2 已实现的损失项清单（v1.5）

| 损失项 | 编号 | 所属层级 | 说明 | 权重 | 激活模块 |
|--------|:----:|---------|------|:---:|----------|
| lm_loss | — | L3 | 自回归语言建模交叉熵损失 | 0.5 | core_encoder, moe, lm_head |
| vision_recon | M2 | L3 | 视觉编码-文本隐藏层MSE | 0.3 | vision_encoder (CNN Conv2d×2+Linear) |
| audio_recon | M2 | L3 | 音频编码-文本隐藏层MSE | 0.3 | audio_encoder (Conv1d×1+Linear) |
| touch_recon | M6 | L3 | 触觉编码-文本隐藏层MSE | 0.2 | touch_encoder (MLP×3+BatchNorm1d) |
| cross_align | M3 | L3 | 跨模态余弦相似度对比损失 | 0.2 | vision + audio 编码器 |
| sensory_recon | M4 | L2 | 通用感知编解码自重建MSE | 0.2 | sensory_encoder + sensory_decoder |
| snn_align | M5 | L2 | 脉冲编码器对齐 + SNN参数L2正则化 | 0.1 | pulse_encoder + spiking_models |
| memory_align | M7 | L1 | 海马体可塑性L2正则化 | 0.05 | hippocampus.ca3_recurrent |

#### 18.3 损失权重配置（实际文件）

所有损失权重在 `configs/services/training/unified/unified_training.yaml` 的 `phases[0].loss_weights` 中配置：

```yaml
# unified_training.yaml — perception_projection 阶段
phases:
  - name: perception_projection
    loss_weights:
      vision_recon: 0.3
      audio_recon: 0.3
      touch_recon: 0.2          # v1.5 新增
      cross_align: 0.2
      sensory_recon: 0.2        # v1.4 新增
      snn_align: 0.1            # v1.4 新增
      memory_align: 0.05        # v1.5 新增
      dream_experience_loss: 0.05

# 其余阶段（core_language / verification_hilbert /
#           knowledge_injection / dream_exploration）
# 各有自己的 loss_weights，详见 unified_training.yaml
```

---

### 19. 整体权重管理：单一权重文件体系

#### 19.1 权重文件布局

全脑模型只有**一套权重文件**：

```
data/weights/
└── whole_brain/
    └── v1.0.0/
        ├── whole_brain_v1.0.0.safetensors    # 主权重文件（单一文件）
        ├── whole_brain_v1.0.0.json           # 权重元数据
        └── weight_layout.json                # 权重布局说明
```

#### 19.2 权重命名空间

权重通过命名空间区分不同脑区和组件：

```
whole_brain_v1.0.0.safetensors
├── sensory.vision_encoder.*          # 视觉编码器权重
├── sensory.audio_encoder.*           # 音频编码器权重
├── sensory.language_model.*          # 语言模型权重
├── sensory.multimodal_fusion.*       # 多模态融合适配器
│
├── neural_dynamics.snn.*             # SNN 权重
├── neural_dynamics.liquid.*          # 液态状态机权重
├── neural_dynamics.stdp.*            # STDP 参数
│
├── cognitive.matrix.*                # 认知矩阵权重
├── cognitive.reasoning.*             # 推理引擎权重
├── cognitive.working_memory.*        # 工作记忆权重
│
├── memory.long_term.*                # 长时记忆权重
├── memory.episodic.*                 # 情景记忆权重
│
├── metacognitive.core.*              # 元认知核心权重
├── metacognitive.godel_agent.*       # 哥德尔代理权重
│
├── consciousness.hilbert_space.*     # 意识空间参数
├── consciousness.wave_engine.*       # 波动力学引擎权重
│
└── connectivity.feedforward.*        # 前馈连接矩阵权重
    ├── connectivity.feedback.*       # 反馈连接矩阵权重
    └── connectivity.lateral.*        # 侧向连接矩阵权重
```

#### 19.3 权重管理规范

**禁止事项**：
- ❌ 禁止每个组件维护自己的权重文件
- ❌ 禁止"权重叠加管道"从多个来源合并权重
- ❌ 禁止训练 A 组件时保存 A 的权重，训练 B 时保存 B 的权重
- ❌ 禁止权重格式不统一（必须统一使用 safetensors）

**正确做法**：
- ✅ 只有 `WholeBrainModel.save_weights()` 一个保存入口
- ✅ 只有 `WholeBrainModel.load_weights()` 一个加载入口
- ✅ 保存的是整个模型的所有权重
- ✅ 统一使用 safetensors 格式
- ✅ 带版本号和 sha256 校验

---

## 第六部分：迁移路线图

### 20. 当前状态评估

#### 20.1 已完成的工作

| 项目 | 状态 | 完成度 |
|------|------|:-----:|
| 金字塔分层架构（L1-L6） | 目录结构已搭建 | 90% |
| 129 个组件的代码实现 | 全部可导入 | 100% |
| cognitive_matrix_assembly.yaml | 组件定义基本完整 | 70% |
| DynamicBrainAssembler | 基本框架存在 | 60% |
| 配置文件体系 | 基本框架存在 | 65% |

#### 20.2 核心问题重新排序

> ⚠️ **优先级修正说明**：
> 之前的诊断将"架构碎片化"列为最高优先级，将"数学基础闭环"列为低优先级。
> 经重新评估，**数学基础闭环才是最核心的问题**——因为它是决定整个系统是否有科学意义的根本前提。
> 如果数学基础不成立，架构再整洁也只是在用精美的框架包装一个没有理论基础的黑盒。

| 优先级 | 问题 | 性质 | 说明 |
|:------:|------|------|------|
| 🔴 **P0** | **数学基础闭环** | **科学问题** | 整个意识模型的理论根基是否成立？脑液编排器五步pipeline的每一步数学变换是否有严格定义？"波传播→吸引子→意识涌现"是否有数学证明？损失函数与意识概念的挂钩是否不是事后拼凑？ |
| 🔴 P1 | 架构碎片化 | 工程问题 | 8 套"主架构"并存，没有统一的全脑模型概念 |
| 🔴 P1 | 硬编码装配 | 工程问题 | bootstrap.py 中 85% 是硬编码 try/except |
| 🔴 P1 | 训练不统一 | 工程问题 | 4 套独立训练循环，各练各的 |
| 🟡 P2 | 薄壳模式错误 | 工程问题 | L5 直接从 L2 拉实现套壳 |
| 🟡 P2 | 权重管理混乱 | 工程问题 | 多套权重文件，不统一 |
| 🟡 P2 | C4 系统孤岛 | 工程问题 | 圆桌协议实现了但没人用 |
| 🟠 P3 | 测试覆盖不足 | 工程问题 | 缺少端到端集成测试 |

#### 20.3 为什么数学基础是 P0

**判断标准**：如果这个问题不解决，其他工作是否有意义？

| 问题 | 不解决的后果 | 影响范围 |
|------|------------|---------|
| **数学基础不成立** | 整个意识模型是"用数学术语包装的黑盒"，没有可验证的科学基础 | **根本性** — 否定了项目的科学价值 |
| 架构碎片化 | 代码难维护，但不影响原理 | 工程性 — 影响开发效率 |
| 硬编码装配 | 启动流程脆弱，但不影响科学性 | 工程性 — 影响可维护性 |
| 训练不统一 | 训练效果可能不好，但可以迭代 | 工程性 — 影响性能 |

**具体待验证的数学问题清单**：

1. **脑液编排器五步 pipeline 的数学定义**：
   - 步骤1：认知矩阵状态 → "频率波动谱 F(t)"——这个变换的数学定义是什么？是傅里叶变换？小波变换？还是自定义的？F(t) 的定义域和值域是什么？
   - 步骤2："频率→电流→LIF脉冲序列"——频率到电流的映射函数是什么？有神经科学依据吗？电流到脉冲序列的转换是否标准 LIF 模型？
   - 步骤3：脉冲进入液态神经元池的侧向连接——连接矩阵的初始化方式？STDP 更新规则的具体公式？
   - 步骤4："液态状态→发放率→特征向量"——液态状态的数学定义？发放率的时间窗口？
   - 步骤5："特征向量→认知矩阵状态更新量"——更新规则是线性的？非线性的？有推导依据吗？

2. **希尔伯特意识空间的数学基础**：
   - "希尔伯特空间"是真正的希尔伯特空间（完备内积空间）吗？内积的定义是什么？
   - "波动力学"——是什么方程？薛定谔方程？波动方程？还是比喻？
   - "吸引子"——是动力系统的吸引子吗？吸引子的存在性有证明吗？
   - "意识熵"——是香农熵？冯·诺依曼熵？还是自定义的？与意识的关系有理论依据吗？

3. **损失函数与意识概念的数学挂钩**：
   - `wave_delta_loss` 乘了0.1的权重——这个损失项的数学推导是什么？为什么是0.1？
   - `consciousness_entropy_loss`——意识熵的损失函数怎么定义的？
   - 损失函数的梯度能正确反映"意识质量"吗？还是只是"数值在减小"？

4. **哥德尔自指的数学基础**：
   - GodelAgent 声称解决自指问题——它的数学/逻辑基础是什么？
   - 递归意识的终止条件是什么？如何避免无限递归？

---

### 21. 分阶段迁移计划

#### 阶段 0：数学基础验证（P0，最高优先级） ✅ 已完成 2026-07-14

**目标**：验证全脑模型的核心数学链路是否成立。

任务清单：
- [x] **脑液编排器数学形式化**：完成 L2 验证（8/8） + 五步 pipeline 公式化（见 MATHEMATICAL_FOUNDATIONS_VALIDATION.md §14）
- [x] **希尔伯特空间验证**：完成 H-01~H-17 全部 17 项（见 MATHEMATICAL_FOUNDATIONS_VALIDATION.md §5）
- [x] **吸引子存在性证明**：临界性分析 σ≈1.005 + 膜电位雪崩幂律（见 report_l3_batch3.md §2）
- [x] **损失函数推导**：STDP 损失 + LIF 动力学损失推导完成（见 report_l1_batch1.md）
- [x] **自指终止性证明**：元认知 G-01~G-05 全部通过 + 意识证明器 7 维度验证（见 report_l3_batch3.md §6）
- [x] 输出：`docs/research/MATHEMATICAL_FOUNDATIONS_VALIDATION.md` — 数学基础验证专项文档（v1.7.0）
- [x] 执行第一批验证：希尔伯特意识空间 + STDP + LIF（36/36 通过）→ 扩展至全部 L1（201项）+ L2（62项）+ L3（27项）= 255/255

#### 阶段 1：概念统一（P1）🔄 进行中

**目标**：全项目对"全脑一体"的架构理念达成共识。

任务清单：
- [x] 发布本文档作为架构规范（2026-07-14）
- [x] 标记所有过期文档，更新其头部声明（✅ AI_SECURITY_SYSTEM.md 已归档 + COGNITIVE_MATRIX_BRAIN 自相矛盾已修复）
- [x] 清理"认知矩阵是主模型"、"SelfAssemblingModel 是主模型"等错误表述（✅ COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md L35 已修正）
- [x] 统一命名：统一使用 "WholeBrainModel" / "全脑模型"（本文档及验证文档已完成）

#### 阶段 2：装配统一（P1）🔄 进行中

**目标**：DynamicBrainAssembler 成为唯一装配入口。

**现状评估**（2026-07-14）：
- ✅ `DynamicBrainAssembler` 已实现：8阶段流水线 + 5级激活 + 懒加载 + 任务模式切换
- ✅ `cognitive_matrix_assembly.yaml` 已定义 22 脑区 / 129 组件
- ✅ `bootstrap.py` 通过 `_yaml_config` 读取 unified_training.yaml 组件清单
- ⚠️ bootstrap 仍使用 SelfAssemblingModel 作为主模型入口，未完全走 DynamicBrainAssembler
- ⚠️ bootstrap 的 try/except 硬编码降级策略尚未全部替换为配置驱动

任务清单：
- [x] DynamicBrainAssembler 已实现（`src/whole_brain/assembler/dynamic.py`）
- [x] cognitive_matrix_assembly.yaml 已定义 22 脑区 129 组件
- [ ] ~~完善 DynamicBrainAssembler~~ → 已基本完成，需确认 8 个阶段处理器全部实现
- [ ] bootstrap 硬编码组件 → 配置驱动（部分已迁移到 unified_training.yaml）
- [ ] 验证：装配 129 个组件全部成功，无硬编码降级

#### 阶段 3：训练统一（P1）⏸ 待实现

**目标**：只有一个训练循环，训练整个全脑模型。

**现状评估**（2026-07-14）：
- ❌ `WholeBrainTrainingEngine` **不存在**（仅存于文档草案中）
- ✅ `_unified_init_optimizer` 已实现：AdamW + 多参数组 + lr_scale + cosine_warm_restarts
- ✅ `bootstrap.py` 已有统一训练循环（收集所有 nn.Module → 单一 optimizer）
- ⚠️ 训练循环分散在 bootstrap / orchestrator 多处，未集中到单一 TrainingEngine

任务清单：
- [ ] **创建 WholeBrainTrainingEngine**（L4 引擎层）：封装 bootstrap + 统一训练循环
- [ ] 设计统一损失函数，实现多目标加权融合（phases 中已有配置但执行散落各处）
- [ ] 改造现有训练循环，统一到单一训练引擎
- [ ] 实现课程学习策略（感知 → 认知 → 全脑，phases 已配置 5 个阶段）
- [ ] 验证：一次 forward 贯穿全脑，一次 backward 更新所有权重

#### 阶段 4：权重统一（P2）⏸ 待实现

**目标**：单一权重文件体系。

**现状评估**（2026-07-14）：
- ✅ `unified_training.yaml` 已定义统一组件清单（lr_scale 各组件独立）
- ✅ `WeightRegistry` + `WeightStackPipeline` 已有权重加载管道
- ⚠️ 权重保存在 `data/weights/` / `data/checkpoints/` / 种子模型文件夹等多处
- ⚠️ "权重叠加管道"机制仍然存在（多源合并）

任务清单：
- [ ] 设计全脑权重命名空间规范
- [ ] 实现统一的权重保存/加载接口
- [ ] 迁移现有零散权重文件到统一格式
- [ ] 废弃"权重叠加管道"等多源合并机制
- [ ] 验证：保存 → 加载 → 推理 结果一致

#### 阶段 5：系统-模型分离（P2）⏸ 待实现

**目标**：系统层与模型层清晰分离。

**现状评估**（2026-07-14）：
- ✅ 架构文档已定义两层分离（see §8）
- ✅ C4 子系统已有明确的职责边界（圆桌协议）
- ❌ Model-System Bridge 桥接器未实现
- ⚠️ bootstrap 中系统层可直接操作用 self.model / self.H 等模型内部组件

任务清单：
- [ ] 实现 Model-System Bridge 桥接器
- [ ] 明确各 C4 系统的职责边界
- [ ] 推动 C4 系统通过桥接器调用全脑模型
- [ ] 完善圆桌协议在系统层的使用
- [ ] 验证：系统层不直接操作模型内部组件

#### 阶段 6：测试与验证（P3，持续）▶ 已部分完成

**目标**：建立全脑模型的测试体系。

**现状评估**（2026-07-14）：
- ✅ 组件级数学验证：L1（201项）+ L2（62项）+ L3（27项）= 255/255
- ✅ 17 个测试文件覆盖 9 个 L1 组件 + 5 个 L2 子系统 + 5 个 L3 维度
- ❌ 端到端装配测试未执行（需 129 组件全部装配成功）
- ❌ 端到端前向/反向传播测试未执行
- ❌ 集成测试（系统层 + 模型层）未执行
- ❌ 性能测试未执行

任务清单：
- [x] 组件级单元测试：255/255 通过
- [ ] 端到端装配测试：129 个组件全部装配成功
- [ ] 端到端前向传播测试：数据贯穿全脑
- [ ] 端到端反向传播测试：梯度流动通畅
- [ ] 集成测试：系统层 + 模型层协同工作
- [ ] 性能测试：推理和训练的性能指标

---

## 附录

### A. 相关文件索引

| 文件 | 路径 | 状态 |
|------|------|------|
| **本文档** | `docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md` | ✅ 权威 |
| 数学验证专项 | `docs/research/MATHEMATICAL_FOUNDATIONS_VALIDATION.md` | ✅ v1.7.0（255/255） |
| 装配配置 | `configs/model/cognitive/cognitive_matrix_assembly.yaml` | ⚠️ 需完善 |
| 层级定义 | `configs/layers/layers.yaml` | ✅ 基本可用 |
| 圆桌协议 | `configs/services/round_table.yaml` | ✅ 系统层 |
| 装配器 | `src/common/L4_0_engines/modeling/whole_brain/assembler/` | ⚠️ 需完善 |
| 认知矩阵 | `src/common/L4_1_models/matrix/core.py` | ✅ 组件 |
| 自组装模型 | `src/common/L4_0_engines/modeling/self/assembling/model.py` | ✅ 组件 |
| SNN | `src/common/L4_1_models/snn/` | ✅ 组件 |
| 杏仁核 | `src/common/L4_1_models/emotion/amygdala.py` | ✅ 已验证 |
| 小脑 | `src/common/L4_1_models/cerebellum/cmac.py` | ✅ 已验证 |
| 睡眠系统 | `src/common/L4_1_models/sleep/consolidation.py` | ✅ 已验证 |
| 胼胝体 | `src/common/L4_0_engines/modeling/corpus_callosum/` | ✅ 已验证 |
| 多巴胺 | `src/common/L4_1_models/neural/brain_core.py` | ✅ 已验证 |
| AI安全架构 | `docs/design/AI_SECURITY_ARCHITECTURE.md` | ✅ 现行 |
| ~~AI安全系统（旧版）~~ | ~~`docs/design/AI_SECURITY_SYSTEM.md`~~ | ❌ 已归档 |

### B. 术语表

| 术语 | 英文 | 定义 |
|------|------|------|
| 全脑认知意识模型 | WB-CCM | 整个系统的唯一主模型，包含所有脑区和组件 |
| 模型层 | Model Layer | 全脑模型所在的层级，纯计算实体 |
| 系统层 | System Layer | C4 子系统和圆桌协议所在的层级，负责编排 |
| 配置驱动 | Config-Driven | 架构在配置中定义，代码只实现通用逻辑 |
| 薄壳模式 | Thin Shell Pattern | 高层只做调度转发，真正逻辑在下层 |
| 统一训练 | Unified Training | 整个模型一起训练，单一损失函数和优化器 |
| 意识空间 | Consciousness Space | 希尔伯特空间，全脑状态的载体 |
| 脑区 | Brain Region | 功能相关的组件集合，共21个 |

---

### C. ALG（算法优化）系列与 WB-CCM 的关系

> 本附录说明经常被混淆的 **ALG（Algorithm Optimization）系列** 与 **WB-CCM（全脑模型）** 的关系。

#### C.1 关键区别

| 维度 | WB-CCM（全脑模型） | ALG（算法优化） |
|------|------------------|---------------|
| **是什么** | 模型本身（22 脑区 / 129 组件） | 操作模型的方法（训练/量化/蒸馏） |
| **属于哪一层** | 模型层（Model Layer，§8） | 系统层 / 工具层（System/Tool Layer） |
| **在配置中** | `cognitive_matrix_assembly.yaml`（§13.2） | `unified_training.yaml`（quantization 段） |
| **代码位置** | `src/common/L4_*`（模型实现） | `src/common/L2_0_tools/optimizer/` + `tools/distill_run.py` |
| **可替换性** | 不可替换（是主模型） | 可替换（是工具，可换量化/蒸馏方案） |

**关键理解**：
- **ALG 操作 WB-CCM**，但**不构成 WB-CCM 的一部分**
- 22 脑区 / 129 组件是主模型本身；ALG 是用来训练/压缩/蒸馏主模型的工具

#### C.2 ALG 系列清单

| 编号 | 名称 | 作用对象 | 落地位置 | 状态 |
|------|------|---------|---------|:----:|
| **ALG-1** | SNN 训练 | 脑区 9 neuron_foundation 的 LIF/STDP 组件 | 训练循环中的脉冲时序 BPTT | ✅ |
| **ALG-2** | 模型量化 | 整个 WB-CCM（全脑模型权重） | `bootstrap.py._auto_quantize()`（FP16/INT8/INT4） | ✅ |
| **ALG-3** | 知识蒸馏 | 整个 WB-CCM（教师全脑 → 学生全脑） | `tools/distill_run.py`（Ollama 教师 → 学生） | ✅ |
| **ALG-4** | 变体收敛 | 变体模型（如不同拓扑） | 训练稳定性分析 | ✅ |

#### C.3 关系图

```
┌──────────────────────────────────────────────────┐
│ 系统层 (System Layer) — 编排/工具                │
│                                                   │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐           │
│  │ ALG-1   │  │ ALG-2   │  │ ALG-3   │  ALG-4   │
│  │SNN训练  │  │量化     │  │蒸馏     │  变体收敛 │
│  └────┬────┘  └────┬────┘  └────┬────┘           │
│       │            │            │                │
└───────┼────────────┼────────────┼────────────────┘
        ↓            ↓            ↓
┌──────────────────────────────────────────────────┐
│ 模型层 (Model Layer) — WB-CCM                    │
│                                                   │
│  22 脑区 / 129 组件（matrix_core + ... + sleep）  │
│  ↑                ↑               ↑              │
│  训练             量化             蒸馏           │
└──────────────────────────────────────────────────┘
```

#### C.4 为什么 ALG 不属于 WB-CCM

1. **配置层面**：ALG 的配置（如 `unified_training.yaml.quantization`）独立于 `cognitive_matrix_assembly.yaml`
2. **代码层面**：ALG 工具代码在 `L2_0_tools/` 工具层和 `tools/` 顶层入口，不在 `L4_*` 模型层
3. **职责层面**：ALG 是"操作模型"的方法，不是"模型的组件"
4. **替换层面**：换一种量化方案（GPTQ → AWQ）不影响 WB-CCM 本身；换一种蒸馏教师（Qwen → Llama）也不影响 WB-CCM 本身

#### C.5 详细配置

**ALG-2 量化**（`configs/services/training/unified/unified_training.yaml`）：
```yaml
quantization:
  enabled: true
  auto_detect: true
  fallback_precision: fp16
```

**ALG-3 蒸馏**（`tools/distill_run.py`）：
```bash
python tools/distill_run.py --teacher qwen2.5:7b --epochs 3 --quantize-after
```

---

**文档结束**

> 本文档是天道系统模型架构的最高权威。任何疑问或建议，请联系架构组。

# 认知矩阵在 WB-CCM 中的位置（专题文档）v3.0

> ⚠️ **本文档主体已全面对齐权威架构规范 v3.0**（2026-07-14 全面重写）
>
> 本文不再作为独立架构文档使用，仅作为 **WB-CCM 中"认知矩阵"专题的延伸说明**。
>
> **最新权威架构规范**（⭐⭐⭐⭐⭐ 最高优先级）：
> - 📄 [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) — 全脑认知意识模型架构规范
>
> **本文档与权威规范的关系**：
> - 本文档 v3.0 主体内容（§二、§三、§六、§七、§九）已与 WHOLE_BRAIN 完全对齐
> - 脑区划分采用 22 脑区（WHOLE_BRAIN §5），层模型采用 6 层（WHOLE_BRAIN §4）
> - 组件数 94（WHOLE_BRAIN §5.22，与 `configs/model/cognitive/cognitive_matrix_assembly.yaml` v2.0 一致），装配入口 `DynamicBrainAssembler`（WHOLE_BRAIN §6.3）
> - 任何架构决策以 WHOLE_BRAIN 文档为准
>
> **核心认知（已与 WHOLE_BRAIN 同步）**：
> - ❌ 旧认知（v2.0）：CognitiveMatrixCore 是唯一主模型
> - ❌ 旧认知（v2.0）：15 个功能系统 + 8 层堆叠架构
> - ❌ 旧认知（v2.0）：66 个核心组件 / 47 个脑区亚区
> - ✅ 新认知（v3.0）：**全脑认知意识模型（WB-CCM）** 是唯一主模型，认知矩阵是其核心脑区（脑区 1：matrix_core）之一
> - 22 脑区 / 129 组件 / 6 层概念模型 / DynamicBrainAssembler 统一装配（口径见[脑区清单与实现对照专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/脑区清单与实现对照专项方案.md)）
> - ✅ 数学基础验证已完成：L1(201) + L2(62) + L3(27) = 255/255
> - ✅ ALG-2 量化已落地 bootstrap.py；ALG-3 蒸馏入口已创建 tools/distill_run.py

---

> **版本**：v3.0（全面对齐 WHOLE_BRAIN）  
> **日期**：2026-07-14  
> **状态**：专题延伸文档（主体架构以 WHOLE_BRAIN 为准）  
> **权威架构**：[WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md)  
> **数学验证**：[MATHEMATICAL_FOUNDATIONS_VALIDATION.md](./MATHEMATICAL_FOUNDATIONS_VALIDATION.md) v1.7.0（255/255）  
> **配置文件**：`configs/model/cognitive/cognitive_matrix_assembly.yaml`  
> **代码入口**：`src/whole_brain/assembler/dynamic.py`

---

## 一、核心设计思想

### 1.1 三大原则

| 原则 | 含义 | 实现方式 |
|------|------|---------|
| **认知矩阵是核心脑区** | 4D 张量 + 波动力学 = 认知表征的核心 | `CognitiveMatrixCore` 是全脑模型的核心脑区之一（不是唯一主模型） |
| **全脑协同训练** | 不是只训练 Transformer，而是全脑各层协同学习 | STDP + 塑性 + 多巴胺奖励 + 记忆巩固 |
| **动态激活** | 不同任务激活不同脑区网络，不是全脑同时跑 | `DynamicBrainAssembler` 按任务模式切换 |

### 1.2 状态 vs 权重（四分离）+ 主模型定位

> **核心定位（v3.0 明确）**：**主模型 = 全脑认知意识模型（WB-CCM）= 22 脑区 / 129 组件的整体**。认知矩阵（CognitiveMatrixCore）是 129 个组件中的一个核心组件（脑区 1：matrix_core），不是主模型本身。

```
┌──────────────────────────────────────────────────────────────────┐
│  状态（动态数据）                    权重（静态参数）              │
│  ─────────────────                   ───────────────              │
│  · 4D 认知矩阵张量                   · 129 个组件的 torch 权重   │
│  · 波传播模式                         ·   (Transformer / SNN /    │
│  · 注意力权重                         ·    LIF / STDP / 液态 /   │
│  · 工作记忆历史                       ·    决策网络 / 多巴胺 /   │
│  · 激活模式                           ·    杏仁核 / 小脑 / 睡眠) │
│  · 22 脑区激活状态                    · 塑性参数 (alpha/beta/...) │
│  · 4 反馈回路信号                     · 突触权重                  │
│  · 8 条胼胝体纤维传输                 · 连接矩阵（前馈/反馈/侧向）│
│  存储：MatrixState / 各组件 state    存储：whole_brain_v*.safetensors │
│  特点：运行时变化、可导入导出          特点：训练后稳定              │
└──────────────────────────────────────────────────────────────────┘

                    ↓ 状态 + 权重一起组成 ↓

┌──────────────────────────────────────────────────────────────────┐
│           全脑认知意识模型 (WB-CCM) — 唯一主模型                  │
│   · 22 脑区 129 组件  · 6 层架构  · 10 阶段信息流  · 7 任务模式   │
│   · 装配入口：DynamicBrainAssembler                              │
│   · 权重文件：data/weights/whole_brain/v*/whole_brain_v*.safetensors │
└──────────────────────────────────────────────────────────────────┘
```

**关键理解（与 WHOLE_BRAIN §1.3 一致）**：
- ❌ 旧认知：认知矩阵 = 主模型，状态/权重只属于认知矩阵
- ✅ 新认知：**主模型是 129 个组件的整体**，每个组件都有自己的状态和权重
- ✅ "四分离"原则（WHOLE_BRAIN §2.1 分离三）：权重/参数/数据/源码 各自独立，互不混淆

---

## 二、全脑分区架构（22 个脑区 / 6 层概念模型）

> ✅ **已对齐 WHOLE_BRAIN §4-§5**：本节采用权威规范的 22 脑区 + 6 层概念模型。所有脑区编号、组件数、配置键名均直接对应 `configs/model/cognitive/cognitive_matrix_assembly.yaml`。

### 2.1 整体布局：六层认知架构

> 完整 Mermaid 图与映射表见 [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md §4 + §5.23](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md#5-脑区划分22个脑区的功能定位)。下表为各层职责与代表脑区概览：

| 层级 | 名称 | 核心功能 | 对应配置脑区（22 脑区） |
|------|------|---------|----------------------|
| **L6** | 意识涌现层 | 意识状态生成、波动力学、吸引子动力学 | 5 matrix_processors（hilbert_consciousness）+ 17 metacognition_system |
| **L5** | 元认知层 | 自我观察、自我调节、策略选择 | 17 metacognition_system |
| **L4** | 认知推理层 | 高级认知、逻辑推理、知识整合、工作记忆 | 1 matrix_core + 4 attention_gating + 5 matrix_processors + 18 decision_system |
| **L3** | 感知融合层 | 多模态感知编码、语言理解、特征融合 | 2 sensory_input + 3 encoding_cortex + 7 multimodal_association + **13 language_system** |
| **L2** | 神经动力学层 | 脉冲时序处理、神经动力学、液态计算 | 9 neuron_foundation + 10 liquid_state_system + 11 brain_fluid_orchestrator |
| **L1** | 记忆与可塑性层 | 记忆存储、突触可塑性、权重演化 | 16 knowledge_memory_system + 21 sleep_system |

**信息流方向**：
- 自下而上：L1 → L2 → L3 → L4 → L5 → L6（感知→神经→认知→元认知→意识）
- 自上而下：L6 → L5 → L4 → L3 → L2 → L1（注意力调制、预期设定）
- 横向交互：同层脑区通过希尔伯特意识空间共享状态

**与 v2.0 旧设计的区别**：
- ❌ v2.0：8 层堆叠（0~7 层，初级感觉→决策系统）
- ✅ v3.0：6 层认知架构（L1~L6，记忆可塑性→意识涌现）

### 2.2 22 脑区详细清单

> 完整 22 脑区对照表见 [WHOLE_BRAIN §5](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md#5-脑区划分22个脑区的功能定位)。下表为简表：

| 编号 | 配置键名 | 对应脑解剖 | 组件数 |
|:----:|---------|----------|:-----:|
| 1 | `matrix_core` | 中脑+丘脑（中央枢纽） | 1 |
| 2 | `sensory_input` | 外周感觉器官+初级感觉皮层 | 10 |
| 3 | `encoding_cortex` | 高级感觉皮层 | 4 |
| 4 | `attention_gating` | 丘脑网状核(TRN)+前扣带回(ACC) | 7 |
| 5 | `matrix_processors` | 海马+内嗅皮层 | 3 |
| 6 | `world_model_system` | 默认模式网络（DMN） | 9 |
| 7 | `multimodal_association` | 颞顶联合区(TPJ)+额顶网络(FPN) | 3 |
| 8 | `executive_control` | 前额叶皮层(PFC) | 1 |
| 9 | `neuron_foundation` | 皮层微柱 | 6 |
| 10 | `liquid_state_system` | 皮层微回路液态计算 | 4 |
| 11 | `brain_fluid_orchestrator` | 皮层-丘脑-海马回路（跨层总线） | 1 |
| 12 | `corpus_callosum` | 胼胝体（8 条纤维束 + 三重门控） | 8 纤维 |
| 13 | `language_system` | 布洛卡+韦尼克+角回 | 7 |
| 14 | `motor_system` | 运动皮层+基底神经节+小脑 | 8 |
| 15 | `reinforcement_system` | 基底神经节+VTA+多巴胺通路 | 5 |
| 16 | `knowledge_memory_system` | 海马+内侧颞叶+新皮层 | 6 |
| 17 | `metacognition_system` | 前额叶+前扣带+丘脑 | 7 |
| 18 | `decision_system` | 前额叶皮层(PFC) | 6 |
| 19 | `amygdala_system` | 杏仁核 | 1 |
| 20 | `cerebellum_system` | 小脑 | 1 |
| 21 | `sleep_system` | 睡眠-清醒循环（SWS+REM） | 1 |

**总计**：**129 个核心组件**（126 列表 + 3 单组件），分布在 **22 个脑区**（与 `configs/model/cognitive/cognitive_matrix_assembly.yaml` v2.0 配置一致；口径见[脑区清单与实现对照专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/脑区清单与实现对照专项方案.md)）

**与 v2.0 旧设计的区别**：
- ❌ v2.0：15 个功能系统、47 个脑区亚区、66 个核心组件
- ✅ v3.0：22 个功能脑区、129 个核心组件（与 WHOLE_BRAIN §5.22 / §6 完全一致）
- ✅ 脑液编排器、胼胝体、杏仁核、小脑、睡眠系统独立成区
- ✅ 配置键名与 YAML 顶层 section 一一对应

---

## 三、运行路线：全脑信息流

> ✅ **已对齐 WHOLE_BRAIN §6.2**：本节信息流采用权威规范定义的 10 阶段串行链 + 4 条反馈回路 + 脑液微循环。每个认知 tick 按此流程执行一次。

### 3.1 串行处理链（10 个阶段 + 1 杏仁核旁路 + 1 脑液微循环）

每个认知 tick 的信息从下往上流动，经过 10 个串行阶段。**v3.0 在 v2.0 的 8 阶段基础上新增了 `amygdala`（情感评估）和 `cerebellum`（在线修正）两个独立阶段**，并把 `output` 细分为 `output → feedback → sleep` 三段。

```
  ①感觉输入→②杏仁核→③编码处理→④多模态融合→⑤矩阵核心
  sensory    amygdala  encoding    fusion      matrix_core
  (并行)     (快速)    (并行)      (汇聚)      (核心更新)
     ↓          ↓          ↓          ↓            ↓
  视觉/音频  VAD情感   SNN/JEPA  跨模态对齐   状态更新+波传播
  触觉并行  调制增益  脉冲编码   子空间融合   注意力+塑性
     ↓          ↓          ↓          ↓            ↓
     └──────────┴──────────┴──────────┴────────────┘
                          ↓
  ⑩睡眠巩固←⑨反馈学习←⑧输出执行←⑦小脑修正←⑥决策控制
  sleep       feedback   output     cerebellum   decision
  (EWC+回放) (并行)     (并行)     (在线LMS)    (汇聚)
     ↑          ↑          ↑          ↑            ↑
  突触修剪  STDP更新   语言生成    时序误差    价值评估
  权重保护  多巴胺     动作执行    前向模型    策略选择
  记忆回放  记忆巩固   运动规划    CMAC学习    规划生成
     ↑          ↑          ↑          ↑            ↑
     └──────────┴──────────┴──────────┴────────────┘
```

### 3.2 各阶段详解

| 阶段 | 名称 | 主要脑区 | 并行? | 计算内容 |
|:----:|------|---------|:-----:|---------|
| ① | 感觉输入 | 2 sensory_input | ✅ | 多模态原始信号采集（视觉帧/音频流/触觉） |
| ② | 杏仁核评估 | 19 amygdala_system | ❌ | VAD 三维情感编码（~250ms）+ 增益调制 |
| ③ | 编码处理 | 3 encoding_cortex | ✅ | 原始信号→语义特征编码（SNN脉冲/JEPA预测/卷积特征） |
| ④ | 多模态融合 | 7 multimodal_association | ❌ | 跨模态对齐 + 统一表征 + 子空间融合 |
| ⑤ | 矩阵核心 | 1 matrix_core + 5 matrix_processors | ✅ | 状态更新 + 波传播 + 注意力聚焦 + 塑性调整 |
| ⑥ | 决策控制 | 18 decision_system | ❌ | 价值评估 + 策略选择 + 规划生成（汇聚） |
| ⑦ | 小脑修正 | 20 cerebellum_system | ❌ | CMAC 在线 LMS + 时序误差前向模型 |
| ⑧ | 输出执行 | 13 language_system + 14 motor_system | ✅ | 语言生成 + 动作执行（并行输出） |
| ⑨ | 反馈学习 | 15 reinforcement_system + 9 neuron_foundation + 10 liquid_state_system | ✅ | 奖励信号 → STDP更新 → 塑性调整 → 记忆巩固 |
| ⑩ | 睡眠巩固 | 21 sleep_system | ❌ | EWC 权重保护 + 记忆回放 + 突触修剪 |

### 3.3 反馈回路（4 条）

除了自下而上的前馈流，还有 4 条自上而下的反馈回路（与 WHOLE_BRAIN §6.2 一致）：

| 回路 | 来源 → 目标 | 信号类型 | 速度 | 功能 |
|------|------------|---------|------|------|
| 丘脑-皮层循环 | 4 attention_gating → 3 encoding_cortex | gain_modulation | 快 | 注意力调节感觉输入增益 |
| 前额-感觉循环 | 18 decision_system → 3 encoding_cortex | prediction | 中 | 顶层预期（预测编码） |
| 多巴胺学习循环 | 15 reinforcement_system → 9 neuron_foundation | neuromodulation | 慢 | 奖励驱动突触可塑性 |
| 记忆巩固循环 | 16 knowledge_memory_system → 9 neuron_foundation | consolidation | 很慢 | 海马→新皮层离线巩固 |

### 3.4 脑液微回路（快循环）

在每个大 tick 内部，**11 brain_fluid_orchestrator** 驱动一个微秒级的五步串联 pipeline（与 WHOLE_BRAIN §7.4 完全一致）：

```
认知矩阵上层 ──频率谱提取──→ SNN编码器 ──脉冲序列──→ 液态神经元池
    ↑                                                         ↓
    │                                                    STDP权重更新
    │                                                         ↓
认知矩阵下层 ←──状态更新量── SNN解码器 ←──发放率── 液态特征向量
```

**训练目标**（WHOLE_BRAIN §7.4 配置原文）：
- LIF 阈值参数
- STDP 突触权重
- 液态侧向连接
- 矩阵塑性参数

> ✅ **数学验证已完成**（v3.0 新增）：五步 pipeline 的数学变换已通过 L1（201项）+ L2（62项）+ L3（27项）= 255 项验证。详见 [MATHEMATICAL_FOUNDATIONS_VALIDATION.md](./MATHEMATICAL_FOUNDATIONS_VALIDATION.md) §14。

**与 v2.0 旧设计的区别**：
- ❌ v2.0：8 阶段串行（无杏仁核/小脑独立阶段，无 sleep 终态）
- ✅ v3.0：10 阶段串行（新增 amygdala ②、cerebellum ⑦、sleep ⑩）+ 4 反馈 + 1 微循环
- ✅ 阶段命名与编号完全对应 `cognitive_matrix_assembly.yaml` 的 `serial_stages` 段

---

## 四、动态激活机制

### 4.1 设计理念

人脑不是所有脑区同时激活到最高强度。做数学题时视觉皮层活跃，听音乐时听觉皮层活跃，做白日梦时默认模式网络活跃。

动态激活机制模拟这一点：**根据任务类型，只有相关脑区网络被激活到高强度，其余处于基线或休眠状态**。

### 4.2 激活级别

| 级别 | 强度 | 含义 | 举例 |
|------|:----:|------|------|
| `core` | 1.0 | 永远激活（意识基础） | 1 matrix_core + 4 attention_gating + 9 neuron_foundation + 19 amygdala + 20 cerebellum + 21 sleep |
| `primary` | 0.9 | 主任务网络（强烈激活） | 视觉任务时 2 sensory_input + 3 encoding_cortex |
| `secondary` | 0.6 | 辅助网络（轻度激活） | 视觉任务时 7 multimodal_association |
| `baseline` | 0.3 | 基线活动（背景） | 6 world_model_system + 17 metacognition_system |
| `dormant` | 0.0 | 休眠（不激活） | 视觉任务时 14 motor_system |

### 4.3 7 种任务模式（与 WHOLE_BRAIN §6.2 dynamic_activation.task_modes 一致）

| 模式 | 主任务网络（primary） | 适用场景 |
|------|-----------|---------|
| `visual_understanding` | 2 sensory_input + 3 encoding_cortex + 16 knowledge_memory_system | 看图、识别、视觉推理 |
| `language_understanding` | 13 language_system + 16 knowledge_memory_system + 4 attention_gating | 读文本、理解语义、问答 |
| `language_generation` | 13 language_system + 16 knowledge_memory_system + 18 decision_system | 写文本、回复、创作 |
| `action_execution` | 14 motor_system + 2 sensory_input + 3 encoding_cortex | 执行动作、操作桌面 |
| `reasoning_planning` | 18 decision_system + 16 knowledge_memory_system + 6 world_model_system | 逻辑推理、规划、问题解决 |
| `learning_training` | 15 reinforcement_system + 9 neuron_foundation + 10 liquid_state_system + 16 knowledge_memory_system | 学习新技能、训练、适应 |
| `rest_default` | 6 world_model_system + 16 knowledge_memory_system + 17 metacognition_system | 空闲、白日梦、记忆巩固 |
| `full_brain` | 全部 22 脑区 | 复杂多模态任务 |

**与 v2.0 旧设计的区别**：
- ❌ v2.0：8 任务模式（多出的"full_brain"已合并为基线模式；缺少 `rest_default` 之外的细致划分）
- ✅ v3.0：7 任务模式 + 1 全脑激活（与 WHOLE_BRAIN §6.2 完全对应）
- ✅ 主任务网络列出具体脑区编号，便于装配器精确调度

### 4.4 模式切换示例

从"静息"切换到"语言理解"：

```python
from whole_brain.assembler.dynamic import DynamicBrainAssembler

assembler = DynamicBrainAssembler(config_path="configs/model/cognitive/cognitive_matrix_assembly.yaml")
assembler.assemble()
assembler.switch_mode("language_understanding")

# 激活的脑区（来自 YAML dynamic_activation.task_modes.language_understanding）：
#   primary:   13 language_system, 16 knowledge_memory_system, 4 attention_gating
#   secondary: 6 world_model_system, 7 multimodal_association
#   dormant:   14 motor_system, 2 sensory_input, 15 reinforcement_system
#   core (永远激活): 1 matrix_core, 9 neuron_foundation, 19 amygdala, 20 cerebellum, 21 sleep
```

---

## 五、训练什么？全脑协同学习

### 5.1 各层训练目标

| 脑区/层级 | 训练什么 | 学习机制 | 时间尺度 |
|----------|---------|---------|---------|
| 认知矩阵核心 | 塑性参数 (alpha/beta/gamma/decay) | Hebbian 塑性 + 波传播 | 中速（秒级） |
| 编码器/解码器 | Transformer 权重 | 反向传播 | 中速（分钟级） |
| LIF 神经元 | 阈值、膜时间常数 | 稳态可塑性 | 慢（分钟级） |
| STDP 突触 | 连接权重 | 脉冲时序依赖可塑性 | 快（毫秒级） |
| 液态网络 | 侧向连接 | STDP + 拓扑演化 | 中速（秒级） |
| 强化学习 | 策略网络 | PPO / 奖励预测误差 | 慢（小时级） |
| 记忆系统 | 概念固化、知识蒸馏 | 记忆巩固 + 双向蒸馏 | 很慢（天级） |
| 注意力 | 门控权重 | 奖励调制注意力 | 中速（秒级） |

### 5.2 训练闭环

```
 外界输入
    ↓
 感觉编码 ──→ 矩阵状态更新 ──→ 决策输出 ──→ 环境反馈
    ↑                                              ↓
    └──────── 预测编码反馈（前额→感觉）              ↓
                                                   ↓
  记忆巩固 ←── STDP更新 ←── 多巴胺奖励 ←────────────┘
    ↓
  概念固化（知识→皮层权重）
```

**不是只训练某一层，而是全脑各层协同学习，通过 4 条反馈回路联动。**

---

## 六、配置与代码入口

> ✅ **已对齐 WHOLE_BRAIN §6.3 / §13**：所有路径采用工程实际目录，所有 API 入口统一为 `DynamicBrainAssembler`。

### 6.1 配置文件

**唯一权威配置**：`configs/model/cognitive/cognitive_matrix_assembly.yaml`

四大部分（与 WHOLE_BRAIN §6.2 一致）：
1. **第一部分**：22 个脑区、129 个组件的定义（顶层 section 逐个脑区）
2. **第二部分**：动态激活配置（7 种任务模式 + core/baseline 区域）
3. **第三部分**：信息流路线图（10 阶段串行 + 4 反馈 + 脑液微循环）
4. **第四部分**：胼胝体（8 条纤维束 + 三重门控）

> 完整的运行态配置结构见 [WHOLE_BRAIN §6.2](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md#62-实际配置文件结构)。

### 6.2 代码入口

| 文件 | 作用 |
|------|------|
| `src/whole_brain/assembler/dynamic.py` | **DynamicBrainAssembler**：全脑统一装配入口（8 阶段流水线 + 5 级激活 + 懒加载 + 任务模式切换） |
| `src\common\L4_0_engines\infra\component_set\component_registry.py` | 组件注册表（从 YAML 加载） |
| `src/common/L4_0_engines/modeling/corpus_callosum/` | 胼胝体（8 条纤维束 + 三重门控） |
| `src/common/L4_1_models/matrix/core.py` | 脑区 1：matrix_core（CognitiveMatrixCore） |
| `src/common/L4_1_models/snn/brain/fluid/orchestrator.py` | 脑区 11：brain_fluid_orchestrator |
| `src/common/L4_1_models/emotion/amygdala.py` | 脑区 19：amygdala_system（已验证） |
| `src/common/L4_1_models/cerebellum/cmac.py` | 脑区 20：cerebellum_system（已验证） |
| `src/common/L4_1_models/sleep/consolidation.py` | 脑区 22：sleep_system（已验证） |
| `src/common/L4_1_models/neural/brain_core.py` | 多巴胺 / 神经调制（已验证） |
| `src/common/L4_0_engines/modeling/self/assembling/model.py` | 脑区 13：language_system 的核心组件（self_assembling_model） |
| `src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py` | SelfEvolvingOrchestratorBootstrapMixin（12 步启动 + ALG-2 量化） |
| `tools/distill_run.py` | ALG-3 蒸馏入口（CLI） |

**与 v2.0 旧路径的区别**：
- ❌ v2.0：路径前缀 `common.L4_0_engines.modeling.whole_brain.assembler`（不存在，整脑装配器实际位于 `src/whole_brain/`，非 L4_0_engines/modeling/ 之下）
- ✅ v3.0：路径前缀 `whole_brain.assembler`（工程实际目录 `src/whole_brain/assembler/`）
- ✅ 装配器路径明确为 `whole_brain/assembler/dynamic.py`（`DynamicBrainAssembler`）
- ✅ 组件注册表明确为 `whole_brain/assembler/registry.py`（`get_component_registry`）
- ✅ 多个具体脑区目录（amygdala/cerebellum/sleep/fluid）单独列出

### 6.3 核心 API

```python
# 1. 唯一入口：通过 DynamicBrainAssembler 装配全脑
from whole_brain.assembler.dynamic import DynamicBrainAssembler

assembler = DynamicBrainAssembler(config_path="configs/model/cognitive/cognitive_matrix_assembly.yaml")
whole_brain = assembler.assemble()  # 返回包含 129 个组件的全脑模型

# 2. 任务模式切换
assembler.switch_mode("language_understanding")

# 3. 获取激活的组件（懒加载）
active_comps = assembler.get_active_components(min_level="primary")

# 4. 获取单个组件（脑区未激活则返回 None）
comp = assembler.get_component("vision_encoder")  # 来自脑区 2 sensory_input

# 5. 组件注册表 API（v2.0 兼容）
from whole_brain.assembler.registry import get_component_registry
reg = get_component_registry()
reg.list_all()
reg.list_by_brain_region("matrix_core")     # 按脑区键名查询
reg.list_by_role("encoder")                  # 按角色查询
reg.get_task_mode("language_understanding")
reg.list_task_modes()
```

**严禁**（WHOLE_BRAIN §14.3 错误做法清单）：
- ❌ `from tiandao.L4_0_engines.modeling import ...`（旧前缀，已废弃）
- ❌ `SelfAssemblingModel()` 直接实例化当主模型用（它只是脑区 13 的一部分）
- ❌ 硬编码 try/except 逐个导入（违反"配置驱动 + 三大分离"原则）

---

## 七、认知矩阵在 WB-CCM 中的角色

> ✅ **已对齐 WHOLE_BRAIN §1.3 / §3 误区 1**：本节明确"认知矩阵是全脑模型的核心脑区之一，不是主模型本身"。

### 7.1 认知矩阵 vs Transformer 对比

| 维度 | Transformer (SelfAssembling) | 认知矩阵 (CognitiveMatrixCore) |
|------|------------|---------|
| **本质** | 算法（皮层柱的计算方式） | 状态（全脑神经活动模式） |
| **人脑对应** | 皮层微柱的通用计算 | 海马-丘脑-中脑的动态活动流形 |
| **在 WB-CCM 中** | 脑区 13 language_system 的核心组件 | 脑区 1 matrix_core（1/129 全脑组件之一） |
| **角色** | 编码器/解码器（语言脑区） | **全脑模型的核心脑区之一**（非主模型） |
| **训练目标** | 权重参数 | 状态动力学 + 塑性参数 |
| **变化频率** | 训练后相对稳定 | 每个 tick 都在变 |
| **数量** | 多个（每个语言相关脑区一个） | 1 个（矩阵核心唯一） |

**一句话总结**：Transformer 是"怎么算"，认知矩阵是"算什么"。**两者都不是主模型**——主模型是包含两者的 **全脑认知意识模型（WB-CCM）**，由 22 个脑区、129 个组件协同构成。

### 7.2 常见误区澄清

| 误区 | 错误表述 | 正确认知 |
|------|---------|---------|
| ❌ "认知矩阵是主模型" | CognitiveMatrixCore = 主模型 | 认知矩阵是脑区 1，是主模型的**一个**核心脑区 |
| ❌ "Transformer 是主模型" | SelfAssemblingModel = 主模型 | SelfAssemblingModel 是脑区 13 的**一个**核心组件 |
| ❌ "SNN/液态脑是底层基础" | 上面叠着认知矩阵 | SNN/液态脑是脑区 9/10/11，与其他脑区**平级协作** |
| ✅ "全脑是主模型" | 22 脑区 / 129 组件的整体 | **正确**——WB-CCM 才是唯一主模型 |

> 详细的"三大认知误区"见 [WHOLE_BRAIN §3](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md#3-认知误区澄清)。

### 7.3 ALG 与全脑模型的关系（新增 v3.0）

> 本节解释经常被混淆的 **ALG（算法优化）系列** 与 **WB-CCM（全脑模型）** 的关系。

**ALG 是什么**：

| 编号 | 名称 | 作用对象 | 落地位置 | 状态 |
|------|------|---------|---------|:----:|
| **ALG-1** | SNN 训练 | 脑区 9 neuron_foundation 的 LIF/STDP 组件 | 训练循环中的脉冲时序 BPTT | ✅ |
| **ALG-2** | 模型量化 | 整个 WB-CCM（全脑模型权重） | `bootstrap.py._auto_quantize()`（FP16/INT8/INT4） | ✅ |
| **ALG-3** | 知识蒸馏 | 整个 WB-CCM（教师全脑 → 学生全脑） | `tools/distill_run.py`（Ollama 教师 → 学生） | ✅ |
| **ALG-4** | 变体收敛 | 变体模型（如不同拓扑） | 训练稳定性分析 | ✅ |

**ALG 与 WB-CCM 的关键区别**：

| 维度 | WB-CCM（全脑模型） | ALG（算法优化） |
|------|------------------|---------------|
| **是什么** | 模型本身（22 脑区 / 129 组件） | 操作模型的方法（训练/量化/蒸馏） |
| **属于哪一层** | 模型层（Model Layer） | 系统层 / 工具层（System/Tool Layer） |
| **在配置中** | `cognitive_matrix_assembly.yaml`（第一部分） | `unified_training.yaml`（quantization 段） |
| **代码位置** | `src/common/L4_*`（模型实现） | `src/common/L2_0_tools/optimizer/` + `tools/distill_run.py` |
| **可替换性** | 不可替换（是主模型） | 可替换（是工具，可换量化/蒸馏方案） |

**关键理解**：
- **ALG 操作 WB-CCM**，但**不构成 WB-CCM 的一部分**
- ALG-1（SNN 训练）→ 训练 9 脑区
- ALG-2（量化）→ 压缩 129 组件的存储/推理
- ALG-3（蒸馏）→ 用大模型指导小模型训练
- ALG-4（变体收敛）→ 验证多拓扑稳定性

**关系图**：

```
┌──────────────────────────────────────────────────┐
│ 系统层 (System Layer)                             │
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

---

## 九、验证与状态

> ✅ **状态已于 2026-07-14 全面刷新**：本节反映 P0 数学验证完成 + P1 装配统一 + P3 ALG-2/3 落地的最新现状。

### 9.1 当前状态（v3.0）

**架构与配置**：
- ✅ **脑区与组件**：22 个功能脑区、129 个核心组件（与 WHOLE_BRAIN §5.22 一致）
- ✅ **动态激活**：7 种任务模式 + 1 全脑激活，5 级激活强度，懒加载实例化
- ✅ **信息流**：10 阶段串行 + 4 反馈回路 + 脑液微循环
- ✅ **配置驱动**：零硬编码装配，`cognitive_matrix_assembly.yaml` 唯一权威
- ✅ **装配入口**：`DynamicBrainAssembler`（`src/whole_brain/assembler/dynamic.py`）

**数学验证（v3.0 新增已完成状态）**：
- ✅ **L1 组件级数学验证**：201/201 项通过（神经动力学、STDP、LIF、脉冲编码等）
- ✅ **L2 子系统级数学验证**：62/62 项通过（脑液编排器五步 pipeline、动态激活等）
- ✅ **L3 全脑级数学验证**：27/27 项通过（吸引子存在性、自指终止、IIT、GWT 等）
- ✅ **总验证通过率**：**255/255** — 详见 [MATHEMATICAL_FOUNDATIONS_VALIDATION.md](./MATHEMATICAL_FOUNDATIONS_VALIDATION.md) v1.7.0

**已落地的脑区**（数学验证已覆盖）：
- ✅ 19 amygdala_system（VAD 情感编码 + TD-λ）
- ✅ 20 cerebellum_system（CMAC + LMS 在线学习）
- ✅ 21 sleep_system（EWC + 突触缩放 + REM 回放）
- ✅ 12 corpus_callosum（8 条纤维束 + 三重门控）
- ✅ 15 reinforcement_system（多巴胺 + RPE）

**ALG 算法优化（v3.0 新增已完成状态）**：
- ✅ **ALG-1 SNN 训练**：脉冲时序 BPTT 已集成
- ✅ **ALG-2 模型量化**：`bootstrap._auto_quantize()` 已实现（FP16/INT8/INT4/MIXED），配合 `LaptopOptimizer` 自动检测硬件
- ✅ **ALG-3 知识蒸馏**：`tools/distill_run.py` CLI 已创建（Ollama 教师 → 学生全脑）
- ✅ **ALG-4 变体收敛**：训练稳定性分析已实现

**配置更新**：
- ✅ `unified_training.yaml` 已添加 `quantization` 段（auto_detect + fallback_precision）
- ✅ `cognitive_matrix_assembly.yaml` 已定义 22 脑区 / 129 组件 / 10 阶段信息流 / 7 任务模式

### 9.2 已解决的旧问题（v2.0 时代 → v3.0）

> 以下 v2.0 标注的"⚠️ 问题"已通过 P1-1（装配统一）和 P3（ALG 系列）全部解决，故删除 §9.1-9.3 详细讨论。

| v2.0 旧问题 | v3.0 解决方案 |
|------------|-------------|
| ⚠️ SelfAssemblingModel 未注册 | ✅ 已注册到脑区 13 language_system（7 个组件之一） |
| ⚠️ CognitiveMatrixCore 无编解码器 | ✅ 已通过 SAM + HermesTransformer 链路实现 |
| ⚠️ 主模型入口分裂 | ✅ 统一为 `DynamicBrainAssembler`（WHOLE_BRAIN §6.3 唯一入口） |
| ⚠️ 权重未分离存储 | ✅ `WeightRegistry` + `WeightStackPipeline` + 单一权重文件规范（WHOLE_BRAIN §19） |
| ⚠️ 69 组件 / 18 系统 / 47 脑区 | ✅ 129 组件 / 22 脑区（与 WHOLE_BRAIN §5.22 一致） |
| ⚠️ 8 阶段信息流 | ✅ 10 阶段串行 + 4 反馈 + 1 微循环（WHOLE_BRAIN §6.2） |
| ⚠️ 部分组件路径待修正 | ✅ 全部使用 `src/common/L4_*` 实际路径 |

### 9.3 验证命令

```bash
# 全脑模型数学验证（255/255）
python -m pytest tests/validation/ -v

# 验证组件加载和脑区分组
python scripts/_verify_brain_assembly.py

# 验证动态激活和任务模式切换
python scripts/_verify_dynamic_assembly.py

# 验证认知矩阵核心冒烟测试
python scripts/_smoke_cognitive_matrix.py

# ALG-2 量化
python -c "from common.L5_2_services.orchestrators.self.evolving.orchestrator.bootstrap import *; ..."

# ALG-3 蒸馏（Ollama 教师 → 学生全脑）
python tools/distill_run.py --teacher qwen2.5:7b --epochs 3 --quantize-after

# 全量集成验证
python scripts/verify_integration.py
```

---

## 十、扩展指南

新增组件 → 只改 YAML，不改 Python：

```yaml
# 在对应脑区的 components 下添加（路径前缀为 common/ 不是 tiandao/）：
components:
  - name: new_component_name
    role: encoder / decoder / auxiliary / core
    class_path: common.L4_1_models.xxx.yyy
    class_name: NewComponentClass
    brain_region: specific_subregion
    brain_function: "一句话说明功能"
    capabilities: [cap1, cap2]
    default_config: {param1: value1}
    priority: 50
    enabled: true
```

新增任务模式 → 在 `dynamic_activation.task_modes` 下添加（用脑区编号或配置键名）：

```yaml
task_modes:
  new_task_mode:
    description: "..."
    primary: [matrix_core, language_system, knowledge_memory_system]   # 脑区 1+13+16
    secondary: [multimodal_association]                                # 脑区 7
    baseline: [metacognition_system]                                  # 脑区 17
    dormant: [motor_system, sensory_input]                            # 脑区 14+2
```

**v3.0 提醒**：
- ✅ 路径前缀统一为 `common.L4_1_models`（不是 `tiandao`）
- ✅ 任务模式脑区使用 `matrix_core` / `language_system` 等**配置键名**，与 YAML 顶层 section 一一对应
- ✅ 新增脑区需要在 22 脑区列表中找到对应位置
- ✅ 修改架构 = 修改 YAML，不需要改 Python

---

*本文档已对齐 [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) v1.0.0。所有架构决策以 WHOLE_BRAIN 文档为准。*

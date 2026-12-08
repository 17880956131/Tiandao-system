# 天道系统 — 全脑认知意识模型架构总览

> **DEPRECATED — 已归档（2026-07-27）**
> 本文件已于 2026-07-27 归档到 `docs/archive/design_completed_plans/`。
> **替代文档**：[WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](../../design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) — 全脑认知意识模型架构规范（⭐⭐⭐⭐⭐ 最高权威）
>
> **归档原因**：本文档描述"70 个组件"的旧架构，已被权威文档的"22 脑区 / 94 组件"完全覆盖。继续保留在 design/ 目录会与权威文档冲突，影响判断。

---

> 版本: 1.0.0
> 更新日期: 2026-07-13
> 架构定位: 三才四层架构第 2 层（魂） — 认知主体、思维灵魂

---

## 一、架构总览图

天道系统的核心认知系统采用**三层架构**设计，从底层感知到高层推理逐层递进：

```
┌─────────────────────────────────────────────────────────────────────┐
│                     L5 编排层 (Orchestration Layer)                    │
│  SystemOrchestrator  →  IntegrationOrchestrator  →  SelfEvolving    │
│  configs/unified_training.yaml  ← 唯一训练权威来源                     │
└─────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      L4 模型层 (Model / Engine Layer)                 │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐  │
│  │ 感觉编码器│ │ 核心认知 │ │ 液态神经元│ │ 强化学习 │ │ 情感/小脑 │  │
│  │ Vision   │ │ SelfAssem│ │ Liquid   │ │ Dopamine │ │ Amygdala │  │
│  │ Audio    │ │ blingModel│ │ State    │ │ BasalGan│ │ Cerebellu│  │
│  │ Touch    │ │ TripleVer│ │ SNN      │ │ Hippocamp│ │ Emotion  │  │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘  │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────────────┐    │
│  │ SNN 网络 │ │ 神经学习 │ │ 其他      │ │ 世界模型 / 梦境     │    │
│  │ SpikingCNN│ │ EWC      │ │ KnowledgeG│ │ DreamTimeModel      │    │
│  │ SNNProc  │ │ Continual│ │ Tokenizer │ │ WorldModelFactory   │    │
│  └──────────┘ └──────────┘ └──────────┘ └──────────────────────┘    │
└─────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      L3 基础层 (Foundation Layer)                     │
│  path_constants  /  ConfigIntegrator  /  types /  base models       │
│  cognitive_matrix_assembly.yaml  /  component_layer_configs.yaml     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 二、70 个组件的分类统计

| 类别 | 脑区/分组 | 组件数 | 代表组件 |
|------|----------|--------|---------|
| **感觉编码器** | sensory_input | 4 | VisionEncoder, AudioEncoder, TouchEncoder, LiveCamera |
| **杏仁核系统** | amygdala_system | 2 | AmygdalaEmotionModule, SalienceDetector |
| **高级感觉皮层** | encoding_cortex | 4 | TemporalEncoder, SpatialEncoder, FrequencyEncoder, PatternDetector |
| **注意力门控** | attention_gating | 4 | ThalamusLikeGate, SaliencyMap, AttentionRouter, SelectiveFilter |
| **核心认知** | matrix_processors | 6 | SelfAssemblingModel, CognitiveMatrixCore, WorkingMemory, SequenceMemory, SparseDistRep, TemporalPooler |
| **世界模型** | world_model_system | 4 | JepaEncoder, WorldModelFactory, PredictiveCoder, ForwardModel |
| **多模态融合** | multimodal_association | 4 | MultimodalIntegration, CrossModalMapper, BindingNode, FeatureBinder |
| **执行控制** | executive_control | 5 | StrategyEngine, DecisionMaker, GoalManager, TaskScheduler, ConflictResolver |
| **液态神经元** | liquid_state_system | 4 | LiquidStateMachine, Reservoir, ReadoutLayer, StateFeedback |
| **神经元基础** | neuron_foundation | 4 | UniversalSubspace, SynapticPlasticity, HomeostaticReg, NeuronModel |
| **语言系统** | language_system | 4 | Tokenizer, SemanticEncoder, PinyinProcessor, TextDecoder |
| **运动系统** | motor_system | 3 | MotorCortex, ActionGenerator, MotorPlanner |
| **小脑系统** | cerebellum_system | 3 | Cerebellum, CMAC, MotorErrorCorrector |
| **强化学习** | reinforcement_system | 5 | Dopamine, BasalGanglia, Hippocampus, TDLearning, RewardPredictor |
| **知识/记忆** | knowledge_memory_system | 5 | KnowledgeGraph, MemoryConsolidator, DualMemory, MemoryIndex, RapidLearner |
| **元认知** | metacognition_system | 4 | Introspector, SelfValidator, ConfidenceEstimator, MetacognitiveMonitor |
| **决策系统** | decision_system | 3 | DecisionNetwork, ValueEstimator, PolicyGradient |
| **睡眠系统** | sleep_system | 2 | SleepConsolidation, DreamGenerator |

---

## 三、数据流图

```
                    感知输入 (Perception Input)
  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐
  │  视觉    │  │  音频    │  │  触觉    │  │  文本    │
  │  Camera  │  │  Mic     │  │  Haptic  │  │  Input   │
  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘
       │             │             │             │
       ▼             ▼             ▼             ▼
  ┌─────────────────────────────────────────────────────┐
  │              编码器层 (Encoder Layer)                 │
  │  VisionEncoder  AudioEncoder  TouchEncoder  Tokenizer│
  └───────────────────────┬─────────────────────────────┘
                          │ encoded vectors [batch, 256]
                          ▼
  ┌─────────────────────────────────────────────────────┐
  │              投射层 (Projection Layer)                │
  │  vision_proj  audio_proj  touch_proj  text_proj     │
  │  → 统一维度映射到 d_model=256                         │
  └───────────────────────┬─────────────────────────────┘
                          │ projected features
                          ▼
  ┌─────────────────────────────────────────────────────┐
  │            认知矩阵核心 (Cognitive Matrix)             │
  │  SelfAssemblingModel                                 │
  │  ├── ThalamusLikeGate (门控)                         │
  │  ├── UniversalSubspace (子空间映射)                   │
  │  ├── WorkingMemory (工作记忆)                         │
  │  └── SparseDistRep (稀疏分布表示)                     │
  └───────────────────────┬─────────────────────────────┘
                          │ matrix_state [batch, 256]
                          ▼
  ┌─────────────────────────────────────────────────────┐
  │          液态神经元 (Liquid State Machine)             │
  │  Reservoir → ReadoutLayer → StateFeedback            │
  │  时间序列模式识别、短期动态记忆                          │
  └───────────────────────┬─────────────────────────────┘
                          │ temporal_features
                          ▼
  ┌─────────────────────────────────────────────────────┐
  │          情感/小脑 (Affective & Motor)                 │
  │  Amygdala (情感评估)  Cerebellum (运动修正)            │
  │  EmotionModulator → 情感标记                          │
  └───────────────────────┬─────────────────────────────┘
                          │ modulated_output
                          ▼
  ┌─────────────────────────────────────────────────────┐
  │              运动输出 (Motor Output)                   │
  │  BasalGanglia (动作选择)  MotorCortex (指令生成)        │
  │  → 工具调用 / 物理动作 / 文本回复                        │
  └─────────────────────────────────────────────────────┘
```

---

## 四、训练关系图

```
  ┌─────────────────────────────────────┐
  │  cognitive_matrix_assembly.yaml     │  ← 94 组件注册（唯一权威来源）
  │  22 脑区分组 / component 声明        │
  └──────────────┬──────────────────────┘
                 │ assembly_ref 联动
                 ▼
  ┌─────────────────────────────────────┐
  │  unified_training.yaml              │  ← 统一训练配置
  │  assembly_ref: enabled: true        │     自动发现 94 个可训练组件
  │  layer_config_ref → 62 层注入        │
  └──────────────┬──────────────────────┘
                 │ _merge_assembly_components()
                 ▼
  ┌─────────────────────────────────────┐
  │  config_loader.py                   │  ← 合并 assembly 组件列表
  │  动态生成 trainable_components       │
  └──────────────┬──────────────────────┘
                 │
                 ▼
  ┌─────────────────────────────────────┐
  │  单一优化器 AdamW (base_lr=1e-3)     │
  │  单一 backward()                     │
  │  grad_clip=1.0                      │
  └──────────────┬──────────────────────┘
                 │
    ┌────────────┼────────────┐
    ▼            ▼            ▼
  ┌──────┐  ┌──────┐  ┌──────────┐
  │Trunk │  │Self  │  │Continuous│
  │Train │  │Evolve│  │Learning  │
  └──────┘  └──────┘  └──────────┘
     训练管道   自演化     持续学习
```

**关键联动链路：**
1. `assembly_ref.source` → `configs/cognitive_matrix_assembly.yaml` → 94 组件
2. `layer_config_ref.source` → `configs/training/component_layer_configs.yaml` → 62 层配置
3. `import_mode: realtime` → `configs/pretrained.yaml` → 预训练权重注入
4. 训练结果自动写入 `data/checkpoints/` 和 `data/weights/separated/`

---

## 五、四分离架构

天道系统采用**权重/参数/数据/记忆**四分离架构，确保系统演进时可独立管理各维度。

### 5.1 目录结构

```
data/
├── weights/                    # 权重分离（模型参数）
│   ├── core/                   #   核心模型权重 (.pt / .safetensors)
│   ├── separated/              #   四分离管理器输出
│   ├── modal_vision/           #   视觉模态权重
│   ├── modal_audio/            #   音频模态权重
│   ├── per_module/             #   按模块分离的权重
│   └── current/                #   当前活跃权重快照
│       └── unified/            #     统一训练输出
│
├── params/                     # 参数分离（非权重可训练参数）
│   ├── trunk_params.json       #   主干管道参数
│   └── test_params.json        #   测试参数
│
├── checkpoints/                # 数据分离（训练快照）
│   ├── trunk_step100.pt        #   训练步骤检查点
│   ├── latest.pt               #   最新指针
│   └── continuous_learning/    #   持续学习检查点
│
├── knowledge/                  # 记忆分离（知识存储）
│   ├── knowledge_graph.json    #   主知识图谱
│   ├── vocabulary.json         #   词表
│   └── ownthink_kg_large.json  #   外部知识库
│
├── memory_archive/             # 记忆归档
│   └── *.json                  #   200 个记忆归档文件
│
└── self_evolving/              # 自演化训练数据
    ├── training_log.jsonl      #   训练日志
    └── seed.json               #   种子数据
```

### 5.2 四分离管理器职责

| 维度 | 管理器 | 格式 | 同步策略 |
|------|--------|------|---------|
| **权重** | `FourSeparationManager` | `.pt` (state_dict) + `.npy` (numpy) | 每次 checkpoint 自动同步 |
| **参数** | `TrunkPipeline` | `.json` | 训练阶段切换时写入 |
| **数据** | `CheckpointManager` | `.pt` (完整快照) | `save_every_steps=100` |
| **记忆** | `MemorySystem` | `.json` | 按记忆类型分类归档 |

### 5.3 四分离与训练流程的集成

```
save_checkpoint(step=N)
  │
  ├──→ data/checkpoints/step_N.pt        (完整快照)
  │
  ├──→ data/weights/separated/           (四分离权重)
  │     ├── core_model.pt / .npy
  │     ├── modal_vision.pt / .npy
  │     ├── modal_audio.pt / .npy
  │     └── per_module/*.pt / .npy
  │
  └──→ data/self_evolving/training_log.jsonl  (训练日志)
```

---

## 六、关键设计决策

### 6.1 为什么是 94 组件 → 大部分可训练？

- 绝大多数组件继承 `torch.nn.Module`，有可训练参数
- 少量为非学习组件（如 `KnowledgeGraph`），仅用于推理时的知识检索
- 极少量为纯配置组件（如 `FusionWeight` 用 `torch.nn.Parameter`）

### 6.2 配置驱动的哲学

- **零硬编码**：所有组件列表、层配置、训练参数均从 YAML 读取
- **单一权威源**：`cognitive_matrix_assembly.yaml` 是组件注册的唯一来源
- **联动而非复制**：`unified_training.yaml` 通过 `assembly_ref` 反向发现组件，无需手动同步

### 6.3 动态脑区激活

`DynamicBrainAssembler` 按任务模式（`rest_default` / `visual_perception` / `language_reasoning` 等）动态激活/休眠脑区：

- **core** — 永远激活（矩阵核心 + 丘脑门控）
- **primary** — 主任务网络（强烈激活）
- **secondary** — 辅助网络（轻度激活）
- **baseline** — 基线活动（默认模式网络）
- **dormant** — 休眠（不激活，不实例化）

---

*文档生成时间: 2026-07-13*

## 更新记录 (2026-07-13)

| 变更 | 详情 |
|------|------|
| 组件注册 | unified_training.yaml 从 17 → 36 组件，覆盖全部可训练模块 |
| 配置驱动 | bootstrap.py 新增 `_instantiate_from_config()` +`_load_hilbert_concepts_from_config()` |
| Hilbert 概念 | 26 个硬编码概念 + 11×11 Hamiltonian → configs/hilbert_concepts.yaml |
| 脑液概念 | 32 个硬编码概念 → hilbert_concepts.yaml brain_fluid 段 |
| 金字塔纯净 | L1-L5 六层顶层跨层 import 0 违规（100% 纯净） |
| 金字塔评分 | 58/100 → 91/100 |
| GGUF 预训练 | Qwen3.5-0.8B Q3_K_M → SelfAssemblingModel 完整注入链路 |

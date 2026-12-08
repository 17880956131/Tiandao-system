# 动态自适应拓扑执行引擎 — 设计文档

> **版本**：1.0.0
> **日期**：2026-06-22
> **状态**：草稿，待用户审批（修订版：添加跨配置文件闭环）

---

## 0. 配置文件闭环图（解决"孤立配置文件"问题）

```
         ┌────────────────────────────────────────────────────────────┐
         │              module_integration.yaml (主入口)              │
         │  _import_dir: "modules/"                                    │
         │  _import: ["train_topology.yaml"]  ← 新增显式导入           │
         │  resolved_pipelines: [列出所有管道]                         │
         └──────────────────────────┬─────────────────────────────────┘
                                    │
          ┌─────────────────────────┼─────────────────────────────────┐
          ▼                         ▼                                 ▼
  ┌────────────────┐        ┌────────────────┐              ┌─────────────────┐
  │ _model_arch.  │        │ _pipelines.yaml│              │trunk_pipeline.   │
  │ yaml           │        │ (管道定义)     │              │ yaml (主干训练) │
  │ 8层架构        │        │ (引用架构)     │              │ (引用架构+管道) │
  │ python_path    │        │ (训练触发)     │              │ (超参数/感知)    │
  └──────┬─────────┘        └────────┬───────┘              └────────┬────────┘
         │                           │                                │
         │  architecture_ref         │  pipeline_ref                  │ training_ref
         ▼                           ▼                                ▼
  ┌────────────────────────────────────────────────────────────────────────────┐
  │                       train_topology.yaml (新增)                          │
  │                                                                            │
  │  nodes:                                                                   │
  │    - id: thalamus                                                         │
  │      architecture_ref: attention_layer → Thalamus  ← 从架构读取模块定义   │
  │      inputs: [text_features, vision_features]                             │
  │      outputs: [thalamus_relay, gate_profile]                              │
  │      execution: parallel                                                  │
  │      conditions: []                                                       │
  │                                                                            │
  │    - id: basal_ganglia                                                    │
  │      architecture_ref: execution_layer → BasalGanglia                    │
  │      depends_on: [thalamus, dopamine]  ← 隐式DAG                          │
  │      conditions: [if_dopamine_above: 0.15]                                │
  │                                                                            │
  │  training_ref:  ← 引用 trunk_pipeline.yaml 的训练超参数                   │
  │    - lr, batch_size, max_seq_len                                          │
  │                                                                            │
  │  pipeline_ref:  ← 引用 _pipelines.yaml                                    │
  │    当管道 "end_to_end_training" 触发时，加载本拓扑                        │
  │                                                                            │
  │  feedback:  ← 自适应反馈 (写入后持久化回配置)                              │
  │    module_effectiveness_scores:  [每模块的贡献度]                         │
  │                                                                            │
  └──────────────────────────────┬─────────────────────────────────────────────┘
                                 │ dynamic execution
          ┌──────────────────────▼────────────────────────┐
          │       dynamic_topology_executor.py (新增)      │
          │  ConfigLoader → DAGBuilder → ParallelGrouper  │
          │  → ConditionalRouter → NodeExecutor           │
          │  → FeedbackCollector → AdaptiveScheduler       │
          └──────────────────────┬────────────────────────┘
                                 │ ↓ 结果输出
          ┌──────────────────────▼────────────────────────┐
          │       self_evolving_system.py (简化)           │
          │  不再有23个硬编码调用，只调用 executor.execute()│
          └───────────────────────────────────────────────┘

[反向闭环]：executor 的 module_effectiveness_scores 被写回 train_topology.yaml
(反馈回路，持久化自适应调度的学习结果)
```

---

## 1. 背景与目标

### 1.1 当前问题

`SelfEvolvingOrchestrator.train_step()` 中有 23 个硬编码的模块调用：

```python
if self._extension_modules.get('dream_time_model') is not None ...
if self._extension_modules.get('jepa_encoder') is not None ...
if self._extension_modules.get('thalamus') is not None ...
...
```

每个模块的 **执行顺序**、**触发条件**、**输入输出** 全部写死在 Python 代码里。

**后果**：
- 新增模块必须改 Python 代码（违反配置驱动原则）
- 无法根据运行效果动态调整模块优先级
- 模块间依赖关系不透明，难以审计
- 无法按条件跳过/启用模块
- **没有与已有 `_model_architecture.yaml` / `_pipelines.yaml` / `trunk_pipeline.yaml` 形成闭环**

### 1.2 设计目标

1. **声明式拓扑**：把硬编码改为 YAML 配置，新增模块只需修改配置不动代码
2. **自适应调度**：运行时根据训练效果自动调整模块开关和优先级
3. **多路反馈**：训练指标 + Hilbert 状态 + 模块自报告，三路信号综合评估
4. **混合执行**：依赖 DAG（骨架）+ 并行广播（独立模块）+ 条件分支（自适应开关）
5. **跨配置文件闭环**：`module_integration.yaml` → `modules/*` → `train_topology.yaml` → `executor.py` → 结果写回 `train_topology.yaml`

---

## 2. 架构概览

```
┌──────────────────────────────────────────────────────────────────┐
│                    DynamicTopologyExecutor                         │
│                                                                  │
│  ┌──────────────┐    ┌─────────────┐    ┌────────────────────┐  │
│  │ ConfigLoader │───→│  DAGBuilder │───→│ TopoSorter         │  │
│  │ (YAML加载)   │    │ (自动建图)   │    │ (Kahn拓扑排序)     │  │
│  └──────────────┘    └─────────────┘    └─────────┬──────────┘  │
│                                                    │              │
│  ┌──────────────┐    ┌─────────────┐    ┌─────────▼──────────┐  │
│  │SharedContext │←───│Conditional  │←───│ ParallelGrouper  │  │
│  │ (输入/输出   │    │  Router     │    │ (分组并行)        │  │
│  │  共享)       │    │ (条件过滤)  │    └──────────────────┘  │
│  └──────┬───────┘    └─────────────┘                           │
│         │                                                       │
│  ┌──────▼──────────────────────────────────────────────────┐    │
│  │            AdaptiveFeedbackCollector                    │    │
│  │  训练指标(0.4) + Hilbert状态(0.35) + 模块自报告(0.25) │    │
│  └──────┬──────────────────────────────────────────────────┘    │
│         │                                                       │
│  ┌──────▼───────────────────────┐                               │
│  │    AdaptiveScheduler        │                               │
│  │  skip / promote / demote    │                               │
│  └─────────────────────────────┘                               │
└──────────────────────────────────────────────────────────────────┘
```

---

## 3. 核心数据结构

### 3.1 YAML 配置格式 (`configs/train_topology.yaml`)

**关键改进**：每个节点通过 `architecture_ref` 从 `_model_architecture.yaml` 读取模块定义；
通过 `training_ref` 读取超参数；通过 `pipeline_ref` 与管道关联。

```yaml
version: "1.0"
description: "train_step 动态自适应拓扑配置 — 与 module_integration.yaml / _model_architecture.yaml / trunk_pipeline.yaml 形成闭环"

# ── 跨文件引用链 ──
_config_refs:
  # 1. 从模块架构读取已声明模块（避免重复定义）
  architecture:
    source: configs/modules/_model_architecture.yaml
    layer_map:
      perception: [multimodal_uncertainty_gate, ttt_visual_encoder, unified_vision_system]
      attention_gating: [thalamus, multi_source_attention, unified_attention]
      verification: [triple_line_verification, hallucination_suppressor]
      cognition: [cognitive_matrix_unified, cognitive_execution_loop, cognitive_branch_predictor]
      memory: [dual_memory, working_memory_buffer, hippocampus_consolidator]
      loop_verification: [recursive_verification]
      automation: [basal_ganglia, cerebellum, dopamine_system]
      execution: [motor_cortex, action_executor]

  # 2. 从主干训练管道读取训练超参数
  training:
    source: configs/trunk_pipeline.yaml
    params: [lr, batch_size, max_seq_len, grad_clip, weight_decay]

  # 3. 从管道配置读取触发条件
  pipeline_trigger:
    source: configs/modules/_pipelines.yaml
    pipeline: end_to_end_training
    event: on_train_step

  # 4. 模块注册来源（与 module_integration.yaml 联动）
  module_registry:
    source: configs/module_registry.yaml
    # 节点 id 与 module_id 的映射
    id_map:
      thalamus: tiandao.L4_1_models.neural.brain_core.Thalamus
      basal_ganglia: tiandao.L4_1_models.neural.brain_core.BasalGanglia
      dopamine: tiandao.L4_1_models.neural.brain_core.DopamineRewardSystem
      cerebellum: tiandao.L4_1_models.neural.brain_core.Cerebellum
      hippocampus: tiandao.L4_1_models.neural.brain_core.HippocampusConsolidator
      motor_cortex: tiandao.L4_1_models.neural.motor_cortex.MotorCortex
      dream_time_model: tiandao.L5_0_core.dream_time_model.DreamTimeModel
      jepa_encoder: tiandao.L4_1_models.cognitive.jepa_world_model.jepa_encoder.JepaEncoder
      universal_subspace: tiandao.L4_1_models.neural.universal_subspace.UniversalSubspace
      emotion_modulator: tiandao.L4_1_models.cognitive.emotion_modulator.EmotionModulator
      spiking_cnn: tiandao.L4_1_models.cognitive.spiking_cnn.SpikingCNN
      multimodal_integration: tiandao.L4_1_models.cognitive.multimodal_integration.MultimodalIntegration
      world_model_factory: tiandao.L4_1_models.cognitive.world_model_factory.WorldModelFactory
      deep_transformer: tiandao.L4_1_models.transformer.deep_transformer.DeepTransformerStack
      snn_processor: tiandao.L5_0_core.self_evolving_system._extension_modules.snn_processor

  # 5. 执行结果写回：模块贡献度持久化
  writeback:
    target: configs/train_topology.yaml      # 写回自身
    section: _persisted_state.module_effectiveness_scores
    interval: 100                             # 每 100 步写一次
    format: yaml

# ── 全局执行策略 ──
execution:
  mode: dag_parallel_conditional          # DAG + 并行 + 条件分支
  max_parallel_groups: 8                   # 最多 8 组并行
  step_timeout: 30.0                        # 单步超时 (秒)

# ── 持久化状态 (每 100 步由 executor 写回此处) ──
_persisted_state:
  module_effectiveness_scores: {}          # {node_id: [最近N步的贡献度]}
  total_steps: 0                            # 全局步数
  pipeline_cycles: {}                       # {pipeline_id: 执行次数}

# ── 模块节点定义 ──
# 设计原则：每个节点的 module 定义 → 从 _config_refs.module_registry 读取
# 而不是在此重复定义（避免与 _model_architecture.yaml 冲突）
nodes:
  - id: thalamus
    registry_id: thalamus                      # 从 module_registry 读取
    # 无需重复声明 python_path / class_name / params
    # 由 executor 启动时从 _model_architecture.yaml 加载
    inputs:
      - name: text_features
        source: context.text_embedding
      - name: vision_features
        source: context.vision_embedding
        optional: true
      - name: arousal
        source: context.dopamine_level
    outputs:
      - name: relay
        target: context.thalamus_relay
      - name: gates
        target: context.gate_profile
      - name: arousal
        target: context.thalamus_arousal
    execution: parallel                       # 并行：无依赖
    enabled: true
    conditions: []

  - id: dopamine
    registry_id: dopamine
    inputs:
      - name: current_state_features
        source: context.combined_concepts_vector
      - name: loss_improvement
        source: context.loss_delta
      - name: novelty
        source: context.novelty_score
    outputs:
      - name: dopamine
        target: context.dopamine_level
      - name: rpe
        target: context.rpe_signal
    execution: parallel
    enabled: true
    conditions: []

  - id: basal_ganglia
    registry_id: basal_ganglia
    inputs:
      - name: candidate_weights
        source: context.combined_concepts
      - name: dopamine_level
        source: context.dopamine_level
      - name: reward
        source: context.motor_reward
        optional: true
    outputs:
      - name: selected_actions
        target: context.bg_actions
      - name: value
        target: context.bg_value
      - name: action_probs
        target: context.bg_probs
    execution: sequential                     # 必须在 thalamus + dopamine 之后
    depends_on: [thalamus, dopamine]           # 显式依赖（也可从inputs自动推导）
    enabled: true
    conditions:
      - type: if_dopamine_above
        threshold: 0.15

  - id: dream_time_model
    registry_id: dream_time_model
    inputs:
      - name: curiosity_signal
        source: context.curiosity_signal
      - name: hilbert
        source: context.hilbert
      - name: real_seconds
        source: constant.1.0
    outputs:
      - name: dream_result
        target: context.dream_concepts
    execution: parallel
    enabled: true
    conditions:
      - type: if_curiosity_below
        threshold: 0.15
        else_skip: true

  - id: jepa_encoder
    registry_id: jepa_encoder
    inputs:
      - name: hidden_state
        source: context.model_hidden
      - name: target
        source: context.combined_concepts_vector
    outputs:
      - name: embedding
        target: context.jepa_embedding
      - name: surprise
        target: context.jepa_surprise
    execution: parallel
    enabled: true
    conditions: []

  - id: universal_subspace
    registry_id: universal_subspace
    inputs:
      - name: text_features
        source: context.text_embedding
      - name: visual_features
        source: context.vision_embedding
        optional: true
      - name: cognitive_features
        source: context.jepa_embedding
    outputs:
      - name: unified_embedding
        target: context.unified_embedding
    execution: parallel
    enabled: true
    conditions: []

  - id: emotion_modulator
    registry_id: emotion_modulator
    inputs:
      - name: concepts
        source: context.combined_concepts
      - name: dopamine
        source: context.dopamine_level
    outputs:
      - name: modulated_concepts
        target: context.emotional_concepts
    execution: parallel
    enabled: true
    conditions: []

  - id: hippocampus
    registry_id: hippocampus
    inputs:
      - name: concepts
        source: context.combined_concepts
    outputs:
      - name: consolidated
        target: context.semantic_concepts
      - name: novel_count
        target: context.novel_patterns
    execution: parallel
    enabled: true
    conditions:
      - type: if_step_mod
        divisor: 5
        remainder: 0

  - id: cerebellum
    registry_id: cerebellum
    inputs:
      - name: state
        source: context.combined_concepts_vector
    outputs:
      - name: prediction
        target: context.cerebellum_prediction
      - name: prediction_error
        target: context.cerebellum_error
    execution: parallel
    enabled: true
    conditions: []

  - id: motor_cortex
    registry_id: motor_cortex
    inputs:
      - name: action
        source: context.bg_actions[0]
      - name: state_context
        source: context.combined_concepts
      - name: bg_value
        source: context.bg_value
    outputs:
      - name: command
        target: context.motor_command
      - name: confidence
        target: context.motor_confidence
    execution: sequential
    depends_on: [basal_ganglia]
    enabled: true
    conditions:
      - type: if_bg_value_above
        threshold: 0.3

  - id: deep_transformer
    registry_id: deep_transformer
    inputs:
      - name: x
        source: context.model_hidden
      - name: consciousness_state
        source: context.hilbert_born_vector
    outputs:
      - name: output
        target: context.deep_hidden
      - name: importance_scores
        target: context.layer_importance
    execution: sequential
    depends_on: []                             # 独立于感知层，可提前运行
    enabled: true
    conditions: []

  - id: spiking_cnn
    registry_id: spiking_cnn
    inputs:
      - name: visual_tensor
        source: context.vision_embedding
    outputs:
      - name: spike_features
        target: context.spike_features
    execution: parallel
    enabled: true
    conditions: []

  - id: multimodal_integration
    registry_id: multimodal_integration
    inputs:
      - name: concepts_list
        source: context.all_module_concepts
    outputs:
      - name: fused
        target: context.fused_concepts
    execution: sequential
    depends_on: [dream_time_model, jepa_encoder, universal_subspace, emotion_modulator]
    enabled: true
    conditions: []

  - id: snn_processor
    registry_id: snn_processor
    inputs:
      - name: concept_vector
        source: context.combined_concepts_vector
    outputs:
      - name: temporal_features
        target: context.snn_temporal
    execution: parallel
    enabled: true
    conditions: []

  - id: world_model_factory
    registry_id: world_model_factory
    inputs:
      - name: active_concepts
        source: context.combined_concepts
    outputs:
      - name: model_instance
        target: context.world_model_instance
    execution: parallel
    enabled: true
    conditions:
      - type: if_step_mod
        divisor: 20
        remainder: 0

# ── 最终注入到 Hilbert ──
hilbert_injection:
  sources:
    - context.thalamus_relay
    - context.dream_concepts
    - context.jepa_embedding
    - context.semantic_concepts
    - context.layer_importance
    - context.emotional_concepts
    - context.spike_features
    - context.fused_concepts
    - context.cerebellum_prediction
  weights:
    context.thalamus_relay: 1.0
    context.dream_concepts: 0.3
    context.jepa_embedding: 0.5
    context.semantic_concepts: 0.4
    context.layer_importance: 0.2
    context.emotional_concepts: 0.5
    context.spike_features: 0.3
    context.fused_concepts: 0.8
    context.cerebellum_prediction: 0.4

# ── 自适应反馈配置 ──
feedback:
  enabled: true
  window_size: 10                            # 用最近 N 步评估
  signals:
    training_metric:
      weight: 0.4
      metric: loss_delta                       # loss 下降 = 好
    hilbert_state:
      weight: 0.35
      metric: coherence_delta                 # 相干性上升 = 好
    module_self_report:
      weight: 0.25
      threshold: 0.5                           # 自报告 > 0.5 = 有贡献
  adaptation:
    promote_threshold: 0.7                     # 贡献 > 0.7 → 提升优先级
    demote_threshold: 0.3                     # 贡献 < 0.3 → 降低优先级
    skip_threshold: 0.1                        # 贡献 < 0.1 → 跳过本次执行
    max_skip_per_step: 3                       # 最多跳过 3 个模块
    recovery_steps: 5                          # 跳过 N 步后重新尝试
```

### 3.2 共享上下文 (SharedContext)

所有模块的输入/输出通过 `SharedContext` 共享：

```python
class SharedContext:
    """所有模块节点的输入/输出共享存储"""
    def __init__(self):
        # 数值标量
        self.scalars: Dict[str, float] = {}
        # 向量/张量
        self.tensors: Dict[str, torch.Tensor] = {}
        # 字典 (概念权重等)
        self.dicts: Dict[str, Dict[str, float]] = {}
        # 任意对象
        self.objects: Dict[str, Any] = {}
        # 模块自报告分数
        self.module_scores: Dict[str, float] = {}
```

---

## 4. 执行引擎组件

### 4.1 ConfigLoader

加载 YAML 配置文件，验证 schema，返回节点列表。
**关键职责**：解析跨引用 `_config_refs`，从 `_model_architecture.yaml` 读取模块的真实 `python_path` / `class_name` / `args`。

### 4.2 DAGBuilder

从节点的 `inputs[].source` 和 `depends_on` 字段自动推导依赖关系：

```
inputs.source = "context.X" → 当前节点依赖输出 X 的节点
depends_on = [node_a] → 显式依赖声明
```

自动构建有向图，检测循环依赖并报错。

### 4.3 TopoSorter (Kahn 算法)

对 DAG 做拓扑排序，返回**分层组列表**：

```python
# 示例输出
groups = [
    [node_a, node_b],          # 第0层：可以并行
    [node_c],                   # 第1层：依赖第0层
    [node_d, node_e],          # 第2层：可以并行
    [node_f],                   # 第3层：依赖第1、2层
]
```

### 4.4 ConditionalRouter

根据条件过滤节点（详见 YAML 中的 conditions 节）。

### 4.5 ParallelGrouper

把每层拓扑中的节点分组：
- 同一组内无依赖 → 并行执行
- 不同组 → 等待上一组完成

### 4.6 NodeExecutor

单节点执行器：

```python
def execute_node(node: Node, ctx: SharedContext) -> Dict[str, Any]:
    # 1. 从 ctx 收集输入
    inputs = resolve_inputs(node.inputs, ctx)
    # 2. 调用模块的 forward 方法
    module = get_or_create_module(node)
    outputs = module(**inputs)
    # 3. 写入 ctx
    write_outputs(node.outputs, outputs, ctx)
    # 4. 收集模块自报告
    score = module.get_self_score() if hasattr(module, 'get_self_score') else 0.5
    ctx.module_scores[node.id] = score
    return outputs
```

### 4.7 FeedbackCollector

三路信号加权综合（详见设计文档第4.7节）。

### 4.8 AdaptiveScheduler

根据贡献分数动态调整（skip / promote / demote / normal）。
**关键职责**：将调度结果写回 `train_topology.yaml` 的 `_persisted_state` 节，持久化跨 session。

---

## 5. 接入 SelfEvolvingOrchestrator

**替换前**（硬编码）：
```python
if self._extension_modules.get('thalamus') is not None:
    r = thal(text_feat, arousal=arousal, novelty=nov)
    combined_concepts['丘脑门控'] = ...
# ... 23 个类似的硬编码调用
```

**替换后**（配置驱动）：
```python
def train_step(self, text, ...):
    # 1. 构建上下文
    ctx = self._topology_executor.build_context(text, vision, self.H, ...)

    # 2. 执行拓扑
    result = self._topology_executor.execute(ctx)

    # 3. 收集输出
    combined_concepts = ctx.get('combined_concepts', {})

    # 4. 结果写入配置 (可选，每 N 步)
    if result.global_step % 100 == 0:
        self._topology_executor.persist_effectiveness_scores()

    # 后续不变
    ...
```

---

## 6. 跨文件闭环：4 层配置 + 1 层执行 + 1 层反馈

```
                   配置文件层 (静态)
──────────────────────────────────────────────────
[1] module_integration.yaml
       ↓ _import_dir
[2] modules/*.yaml (含 _model_architecture.yaml)
       ↓ architecture_ref
[3] ── train_topology.yaml (新增) ──┐
       │                            │ 引用
       │                            ├→ _model_architecture.yaml (模块定义)
       │                            ├→ trunk_pipeline.yaml (超参数)
       │                            └→ _pipelines.yaml (管道)
       ↓ execution
                   代码执行层 (动态)
──────────────────────────────────────────────────
[4] dynamic_topology_executor.py
       (读取 [3]，构建 DAG，执行节点，收集反馈)
       ↓ result
[5] self_evolving_system.py
       (调用 executor，不再硬编码)
       ↓ 结果
                   反馈持久化层 (闭环)
──────────────────────────────────────────────────
[6] executor → 写回 [3] 的 _persisted_state
```

---

## 7. 向后兼容

- YAML 配置中的 `enabled: false` 等价于 `if False`（跳过）
- 没有 YAML 配置时，回退到原有硬编码逻辑（零破坏）
- 原有 `train_step` 逻辑中的概念注入格式保持不变
- 模块不需要立即实现 `get_self_score`，默认返回 0.5

---

## 8. 文件清单

| 文件 | 职责 | 是否新增 |
|------|------|----------|
| `configs/train_topology.yaml` | 声明式拓扑配置（含跨文件引用+持久化状态） | 新增 |
| `configs/module_integration.yaml` | 主入口添加 `_import: [train_topology.yaml]` | 修改 |
| `src/common/L5_0_core/dynamic_topology_executor.py` | 核心执行引擎 (8 组件) | 新增 |
| `src/common/L5_0_core/shared_context.py` | 共享上下文存储 | 新增 |
| `src/common/L5_0_core/self_evolving_system.py` | 接入执行引擎，移除硬编码 | 修改 |

---

## 9. 风险与缓解

| 风险 | 缓解 |
|------|------|
| YAML 配置错误导致系统崩溃 | 执行器包裹 try/except，单节点失败不影响整体 |
| 循环依赖检测不到 | DAGBuilder 在构建时做强制的环检测，环存在则报错退出 |
| 自适应调度振荡 | 使用滑动窗口平滑，引入 hysteresis（阈值差） |
| 模块无 get_self_score 方法 | 提供默认 0.5，不要求所有模块实现 |
| 跨文件引用链断裂 | ConfigLoader 启动时验证所有 `_config_refs.source` 存在，不存在则降级 |
| 持久化写回时 YAML 被编辑冲突 | 使用文件锁 + atomic write（先写.tmp，再 rename） |

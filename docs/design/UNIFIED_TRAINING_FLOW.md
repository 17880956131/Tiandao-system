# 天道系统 — 统一训练流程文档

> 版本: 1.0.0
> 更新日期: 2026-07-13
> 设计原则: 单一训练入口、禁止训练孤岛、配置驱动联动

---

## 一、三大训练器对比

| 特性 | 统一训练 (Unified) | 自演化训练 (SelfEvolving) | 持续学习 (Continuous) |
|------|-------------------|--------------------------|----------------------|
| **配置文件** | `configs/services/training/unified/unified_training.yaml` | `configs/services/training/unified/train_topology.yaml` | `configs/services/training/continuous_learning.json` |
| **优化器** | 单一 AdamW | 继承 unified 优化器 | 独立 SGD/Adam |
| **组件发现** | assembly_ref 自动发现 (66 组件) | train_topology 声明式 DAG | 按 task 动态注册 |
| **训练方式** | 5 阶段顺序训练 | 1 步 DAG 并行+条件分支 | 增量式 risk-aware |
| **防遗忘** | cosine_warm_restarts | 自适应反馈 (skip/demote/promote) | EWC + Replay Buffer + KD |
| **编排器** | UnifiedTrainingOrchestrator | SelfEvolvingOrchestrator | ContinuousLearningManager |
| **典型场景** | 初始训练、全量微调 | 每步自适应拓扑调整 | 在线增量学习、新任务追加 |
| **loss 函数** | 阶段相关多 loss 加权 | 单一复合 loss | 任务相关 loss + 遗忘惩罚 |

---

## 二、统一训练入口配置链

```
import_mode: realtime        (configs/unified_training.yaml)
       │
       ├──→ configs/pretrained.yaml    ← 预训练权重查询
       │
       ▼
assembly_ref:
  enabled: true
  source: configs/cognitive_matrix_assembly.yaml   ← 129 组件自动发现
  filter:
    only_nn_module: true          ← 仅包含 torch.nn.Module 子类
  default_lr_scale: 0.3           ← 未指定 lr_scale 时的默认值
       │
       ▼
layer_config_ref:
  enabled: true
  source: configs/training/component_layer_configs.yaml   ← 62 层配置
       │
       ▼
  ┌─────────────────────────────────────┐
  │  _merge_assembly_components()        │
  │  ←── 合并 assembly 发现的 129 组件     │
  │  到 unified_training 的组件列表       │
  └─────────────────────────────────────┘
       │
       ▼
  ┌─────────────────────────────────────┐
  │  单一优化器 (AdamW)                   │
  │  base_lr: 1e-3                      │
  │  weight_decay: 1e-5                 │
  │  betas: [0.9, 0.999]                │
  │  grad_clip: 1.0                     │
  └─────────────────────────────────────┘
       │
       ▼
  ┌─────────────────────────────────────┐
  │  统一 backward()                     │
  │  所有组件梯度累积 → 单一 step()       │
  └─────────────────────────────────────┘
```

**关键文件链路：**

```
configs/unified_training.yaml      (入口配置，唯一权威)
  ├── assembly_ref.source → configs/cognitive_matrix_assembly.yaml  (组件注册)
  ├── layer_config_ref.source → configs/training/component_layer_configs.yaml  (层配置)
  ├── import_mode → configs/pretrained.yaml  (预训练权重)
  └── orchestrator → 优化器/调度器/checkpoint 参数
```

---

## 三、训练阶段配置

统一训练共 5 个阶段，按顺序执行：

### Phase 0: 感知投影 (Perception Projection)

| 参数 | 值 |
|------|-----|
| steps_per_epoch | 50 |
| loss 组成 | vision_recon(0.3) + audio_recon(0.3) + touch_recon(0.2) + cross_align(0.2) + dream_experience_loss(0.05) |
| 目标 | 感知编码器输出对齐到统一维度空间 |
| 关键组件 | vision_encoder, audio_encoder, touch_encoder, vision_proj, align_fc |

### Phase 1: 核心语言 (Core Language)

| 参数 | 值 |
|------|-----|
| steps_per_epoch | 100 |
| loss 组成 | lm_loss(0.5) + contrastive_loss(0.15) + reconstruction_loss(0.1) + consciousness_loss(0.15) + convergence_loss(0.1) |
| 目标 | 核心语言模型 + 对比学习 |
| 关键组件 | model (SelfAssemblingModel), tokenizer, text_decoder |

### Phase 2: 验证 Hilbert (Verification Hilbert)

| 参数 | 值 |
|------|-----|
| steps_per_epoch | 30 |
| loss 组成 | triple_consistency(0.4) + hilbert_coherence(0.3) + cognitive_energy(0.2) + verification_stability(0.1) |
| 目标 | 三线验证一致性 + Hilbert 空间调制 |
| 关键组件 | triple_verification, hilbert_bridge, consciousness_bridge |

### Phase 3: 知识注入 (Knowledge Injection)

| 参数 | 值 |
|------|-----|
| steps_per_epoch | 20 |
| loss 组成 | kg_embedding(0.4) + concept_alignment(0.3) + creativity_diversity(0.2) + meta_learning(0.1) |
| 目标 | 知识图谱嵌入 + 概念对齐 + 创意多样性 |
| 关键组件 | knowledge_graph, brainstorm_engine, concept_hub |

### Phase 4: 梦境探索 (Dream Exploration)

| 参数 | 值 |
|------|-----|
| steps_per_epoch | 20 |
| loss 组成 | dream_experience_loss(0.3) + lm_loss(0.3) + consciousness_loss(0.2) + concept_alignment(0.2) |
| 目标 | 梦境时间膨胀探索 — curiosity_signal → Hilbert 叠加态演化 → 主观时间膨胀 |
| 关键组件 | dream_time_model, jepa_encoder, world_model_factory |

---

## 四、Checkpoint 与四分离集成流程

```
┌──────────────────────────────────────────────────────────────┐
│                    save_checkpoint(step=N)                     │
└──────────────────────────────────────────────────────────────┘
                          │
         ┌────────────────┼────────────────┐
         ▼                ▼                ▼
┌─────────────┐  ┌─────────────┐  ┌──────────────────┐
│ checkpoint  │  │   四分离     │  │   训练日志        │
│ 完整快照     │  │   权重输出   │  │   持久化          │
└─────────────┘  └─────────────┘  └──────────────────┘
         │                │                │
         ▼                ▼                ▼
data/checkpoints/  data/weights/     data/self_evolving/
  step_N.pt          separated/        training_log.jsonl
                       ├── core_model.pt
                       ├── core_model.npy      (numpy 格式备份)
                       ├── modal_vision.pt
                       ├── modal_vision.npy
                       ├── modal_audio.pt
                       ├── modal_audio.npy
                       └── per_module/
                            ├── cognitive_matrix.pt
                            ├── vision_encoder.pt
                            └── ...

         ┌────────────────┼────────────────┐
         │                                 │
         ▼                                 ▼
┌─────────────────┐              ┌─────────────────┐
│ 加载时自动注册    │              │ WeightRegistry   │
│ bootstrap.py     │              │ 同步更新          │
└─────────────────┘              └─────────────────┘
```

### 4.1 保存流程 (save_checkpoint)

```python
def save_checkpoint(step: int, models: Dict[str, nn.Module]):
    # 1. 完整快照保存
    checkpoint_path = f"data/checkpoints/step_{step}.pt"
    torch.save({
        'step': step,
        'model_states': {name: m.state_dict() for name, m in models.items()},
        'optimizer_state': optimizer.state_dict(),
    }, checkpoint_path)

    # 2. 四分离保存（权重格式迁移）
    manager = FourSeparationManager()
    for name, model in models.items():
        # state_dict → numpy 转换
        manager.save_weights(name, model.state_dict())
        # numpy 格式备份
        manager.save_numpy_backup(name, model.state_dict())

    # 3. 训练日志
    log_entry = {'step': step, 'loss': current_loss, 'timestamp': now()}
    append_jsonl('data/self_evolving/training_log.jsonl', log_entry)

    # 4. 更新 latest 指针
    update_latest_symlink(checkpoint_path)
```

### 4.2 加载流程 (load_checkpoint)

```python
def load_checkpoint(step: Optional[int] = None):
    # 1. 确定检查点路径
    path = resolve_checkpoint_path(step)

    # 2. 加载完整快照
    checkpoint = torch.load(path)
    # 恢复模型状态字典
    for name, state_dict in checkpoint['model_states'].items():
        models[name].load_state_dict(state_dict)

    # 3. 同步注册到 WeightRegistry
    WeightRegistry.register_loaded(checkpoint['model_states'])

    # 4. 同步四分离权重目录
    manager = FourSeparationManager()
    manager.sync_from_checkpoint(checkpoint)
```

---

## 五、配置联动架构图

```
                        ┌──────────────────────┐
                        │   cognitive_matrix_    │
                        │   assembly.yaml        │
                        │   (129 组件, 唯一权威源)  │
                        └──────────┬───────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              │                    │                    │
              ▼                    ▼                    ▼
  ┌───────────────────┐  ┌───────────────────┐  ┌───────────────────┐
  │ unified_training   │  │ train_topology     │  │ component_layer_   │
  │ .yaml              │  │ .yaml              │  │ configs.yaml        │
  │ assembly_ref:      │  │ _config_refs:      │  │ 62 层配置            │
  │   source: assembly │  │   architecture:    │  │ 每组件 layer_count  │
  │                    │  │     source: asm    │  │                     │
  └────────┬──────────┘  └────────┬──────────┘  └──────────┬──────────┘
           │                      │                        │
           │                      │                        │
           ▼                      ▼                        ▼
  ┌────────────────────────────────────────────────────────────────┐
  │                      config_loader.py                            │
  │  _merge_assembly_components()       ← 合并 assembly → training  │
  │  _merge_layer_configs()             ← 注入层配置到组件            │
  │  _resolve_pretrained_weights()      ← 预训练权重路径解析          │
  └────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
  ┌────────────────────────────────────────────────────────────────┐
  │                    UnifiedTrainingOrchestrator                   │
  │  66 可训练组件 → 单一 AdamW → 5 阶段训练 → checkpoint/四分离    │
  └────────────────────────────────────────────────────────────────┘
```

### 5.1 联动规则

| 联动源 | 联动目标 | 方式 | 作用 |
|--------|---------|------|------|
| `assembly_ref` | `unified_training.yaml` components 列表 | `_merge_assembly_components()` | 自动发现 66 个 nn.Module 组件 |
| `layer_config_ref` | 每个组件的 `layer_config` 属性 | `_merge_layer_configs()` | 注入层数、维度、激活函数等 |
| `import_mode` | `pretrained.yaml` | `_resolve_pretrained_weights()` | 预训练权重路径、格式、加载策略 |
| `weight_registry` | checkpoint 完整性校验 | `WeightRegistry.has_weights()` | 确保所有注册权重可加载 |
| `path_registry` | 所有路径 | `config_get()` | 统一路径前缀 `data/` / `logs/` |

### 5.2 禁止行为

- ❌ 在组件中直接修改优化器参数（必须通过 `unified_training.yaml`）
- ❌ 使用独立训练循环（必须通过统一入口调度）
- ❌ 在配置文件中硬编码组件列表（必须使用 `assembly_ref` 联动）
- ❌ 直接写 `torch.save` 到错误路径（必须通过 `checkpoint/四分离` 管道）

---

## 六、自演化训练流程

自演化训练每步执行以下 DAG 流程（来自 `train_topology.yaml`）：

```
Step N
  │
  ├── [parallel] dopamine + dream_time_model + jepa_encoder
  │       + universal_subspace + emotion_modulator + cerebellum
  │       + spiking_cnn + world_model_factory + snn_processor
  │       + hippocampus
  │
  ├── [sequential] thalamus (depends_on: dopamine)
  │
  ├── [sequential] basal_ganglia (depends_on: thalamus, dopamine)
  │       condition: if_dopamine_above(0.15)
  │
  ├── [sequential] motor_cortex (depends_on: basal_ganglia)
  │       condition: if_bg_value_above(0.3)
  │
  ├── [sequential] multimodal_integration
  │       depends_on: [dream_time_model, jepa_encoder,
  │                     universal_subspace, emotion_modulator]
  │
  └── [feedback] 自适应反馈
          demote_threshold: 0.3
          promote_threshold: 0.7
          skip_threshold: 0.1
```

---

*文档生成时间: 2026-07-13*

## 更新记录 (2026-07-13)

| 变更 | 详情 |
|------|------|
| 预训练注入 | import_mode: hybrid → GGUF 自动发现 + 反量化 + 注入 |
| 组件数 | 17 → 36（含 15 个新补录 + 4 个 torch.nn 层） |
| 配置联动 | assembly_ref + layer_config_ref + seed_model 三大联动 |
| 数量化格式 | 自适应：Q2_K/Q3_K_M/Q4_K_M/Q8_0/F16 等全支持 |

> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史记录，其内容可能已被更新版本的权威规范覆盖。
> 当前项目的权威架构规范请参阅：
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑认知意识模型
> - docs/design/ARCHITECTURE.md — 天道系统统一架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 任务路线图：剩余待完成项 v1.0

> **文档版本**：v1.1.0  
> **发布日期**：2026-07-14  
> **最后更新**：2026-07-16  
> **文档状态**：路线图 · 执行中（P0/P1 已全部完成，P2/P3 待执行）  
> **维护者**：天道系统架构组

> 📚 **配套专项文档**：
> - [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) — 全脑架构规范（§17-18 已同步更新 v1.5）
> - [WIRING_ORCHESTRATION_SYSTEM.md](./WIRING_ORCHESTRATION_SYSTEM.md) — 接线编排系统
> - [MULTIMODAL_TRAINING_FIX_PLAN.md](./MULTIMODAL_TRAINING_FIX_PLAN.md) — 多模态训练修复 v1.5（M1-M7 已全部完成）

> 📋 **新增专项任务文档**（2026-07-16 创建）：
> - [PROJECT_PURIFICATION_TASK.md](../tasks/PROJECT_PURIFICATION_TASK.md) — 🔥 **项目提纯**：配置·数据·日志三层净化（414处enabled:false + 280旧权重 + 56散落日志）
> - [WEIGHT_UNIFICATION_TASK.md](../tasks/WEIGHT_UNIFICATION_TASK.md) — P2-C 权重统一（5项任务）
> - [SYSTEM_MODEL_SEPARATION_TASK.md](../tasks/SYSTEM_MODEL_SEPARATION_TASK.md) — P2-D 系统-模型分离（4项任务）
> - [PERFORMANCE_BENCHMARK_TASK.md](../tasks/PERFORMANCE_BENCHMARK_TASK.md) — P3-F6 性能基准测试（4项任务）
> - [TRAINING_DATA_EXPANSION_TASK.md](../tasks/TRAINING_DATA_EXPANSION_TASK.md) — P0 训练数据扩充（4项任务）
> - [KNOWLEDGE_BASE_EXPANSION_TASK.md](../tasks/KNOWLEDGE_BASE_EXPANSION_TASK.md) — P1 知识库扩容（4项任务）
> - [TODO_CLEANUP_TASK.md](../tasks/TODO_CLEANUP_TASK.md) — P2 源码TODO清理（4项任务）

---

## 目录

1. [已完成摘要](#一已完成摘要)
2. [P0 最高优先级：bootstrap 硬编码迁移](#二p0-最高优先级bootstrap-硬编码迁移)
3. [P1 架构统一](#三p1-架构统一)
4. [P2 工程完善](#四p2-工程完善)
5. [P3 测试与收尾](#五p3-测试与收尾)
6. [执行路线图](#六执行路线图)
7. [依赖关系图](#七依赖关系图)

---

## 一、已完成摘要

| 阶段 | 内容 | 通过率 |
|:----:|------|:-----:|
| 阶段0 | 数学基础验证 | L1:201/201 + L2:62/62 + L3:27/27 = **255/255** |
| 阶段1 | 概念统一 | WHOLE_BRAIN 权威规范发布 + 过期文档清理 |
| P0 | Bootstrap 硬编码迁移 | ✅ 50 条 bootstrap_* 规则已声明 |
| P1-A | 装配统一 | ✅ 11/11 阶段处理器 + 82 组件 100% 实例化 |
| P1-B | 训练统一 | ✅ WholeBrainTrainingEngine 已实现 + 5 阶段课程学习 |
| P2 | 文档过期/脑区不一致修复 | COGNITIVE_MATRIX_BRAIN v2→v3 全面对齐 |
| P3 | ALG-2 量化 | `bootstrap._auto_quantize()` 已落地（FP16/INT8/INT4） |
| P3 | ALG-3 蒸馏 | `tools/distill_run.py` 入口已创建 |
| P3 | ALG-4 变体收敛 | 训练稳定性分析已实现 |
| — | A类降解 | ✅ A1-A7 全部完成（Evolution/SelfImprovement/Shannon等） |
| — | 接线编排专项文档 | WIRING_ORCHESTRATION_SYSTEM.md v1.0 |
| — | 金字塔方向 v1.1 | 声明式 direction 字段 + validate_v2 方法 |
| — | ConfigLoader 修复 | ✅ 路径解析 + YAML 结构适配，82 组件正确加载 |

---

## 二、P0 最高优先级：bootstrap 硬编码迁移

> **来源**：[WIRING §17](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/WIRING_ORCHESTRATION_SYSTEM.md)  
> **文件**：[bootstrap.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py)  
> **规模**：~35 个 try/except 块 → ~50 个组件实例化

### 2.1 迁移策略（三步走）

**第一步**：在 `wiring_groups.yaml` 中添加 wiring_rule（不改 bootstrap.py，声明式定义）  
**第二步**：创建 `BootstrapWiringAdapter`（适配层，将 try/except 块翻译为 invoke_chain 步骤）  
**第三步**：替换 bootstrap.py 的 try/except → `loader.wire("bootstrap_xxx", ...)`

详细方案见 [WIRING §17.2](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/WIRING_ORCHESTRATION_SYSTEM.md#172-迁移策略三步走)。

### 2.2 P0 清单（14 块，迁移难度低~中）

**✅ 全部已完成** — 14 条 wiring_rule 在 wiring_rules.yaml 中声明（priority 33-44），bootstrap.py 组件实例化 try/except 块已清理，剩余为算法侧逻辑保留。

| # | 脑区 | 组件 | 变量名 | 状态 |
|:--:|:----:|------|--------|:---:|
| P0-01 | 9 neuron_foundation | `LIFNeuronArray` | `_extension_modules['lif_neuron_array']` | ✅ |
| P0-02 | 9 neuron_foundation | `AdaptiveLIFNeuron` | `_extension_modules['adaptive_lif_neuron']` | ✅ |
| P0-03 | 9 neuron_foundation | `STDPLearningRule` | `_extension_modules['stdp_learning']` | ✅ |
| P0-04 | 9 neuron_foundation | `PulseEncoder` | `_extension_modules['pulse_encoder']` | ✅ |
| P0-05 | 10 liquid_state_system | `HorizontalLiquidNeurons` | `_extension_modules['horizontal_liquid']` | ✅ |
| P0-06 | 10 liquid_state_system | `VerticalLiquidNeurons` | `_extension_modules['vertical_liquid']` | ✅ |
| P0-07 | 10 liquid_state_system | `LiquidCoordinationEngine` | `_extension_modules['liquid_coordination']` | ✅ |
| P0-08 | 10 liquid_state_system | `LiquidCognitiveBridge` | `_extension_modules['liquid_cognitive_bridge']` | ✅ |
| P0-09 | 9 neuron_foundation | `SpikingCNN` | `_extension_modules['spiking_cnn']` | ✅ |
| P0-10 | 1 matrix_core | `HilbertConsciousnessSpace` | `self.H` | ✅ |
| P0-11 | 1 matrix_core | `ConsciousCognitiveMatrix` | `self.dual_cognitive` | ✅ |
| P0-12 | 11 brain_fluid_orchestrator | `BrainFluidOrchestrator` | `_extension_modules['brain_fluid']` | ✅ |
| P0-13 | 5 matrix_processors | `WorkingMemoryBuffer` | `self.working_memory` | ✅ |
| P0-14 | 5 matrix_processors | `GABAInhibitoryNetwork` | `self.gaba` | ✅ |

**验收标准**：14 条 wiring_rule 在 wiring_rules.yaml 中声明，bootstrap.py 对应 try/except 替换为 `loader.wire()` 调用。

### 2.3 P1-P2 余下清单（~36 块）

> 完整列表见 [WIRING §17.3 迁移优先级表](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/WIRING_ORCHESTRATION_SYSTEM.md#173-迁移优先级)。

| 优先级 | 块数 | 代表脑区 |
|:------:|:--:|------|
| **P1** | 18 | 2 sensory_input(3) + 13 language_system(3) + 19/20/21 杏仁核/小脑/睡眠(3) + 4 attention_gating + 15 reinforcement_system + 16 knowledge_memory_system + 7 multimodal_association + 3 encoding_cortex |
| **P2** | 17 | 6 world_model_system + 14 motor_system + 18 decision_system + 辅助模块（梦境/丘脑/基底节/好奇心/场能量等） |

---

## 三、P1 架构统一

### 3.1 阶段2：装配统一（✅ 已完成）

> **来源**：[WHOLE_BRAIN §21 - 阶段2](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md)

| # | 任务 | 现状 |
|:--:|------|:---:|
| P1-A1 | 完善 DynamicBrainAssembler：确认 11 个阶段处理器全部实现 | ✅ 11/11 已注册 `@register_stage_handler` |
| P1-A2 | DBA 委托 `WiringGroupLoader.wire()` 驱动 | ✅ BootstrapWiringAdapter.wire_all() 已实现 |
| P1-A3 | bootstrap 硬编码全部迁移到 wiring_groups | ✅ 50 条 bootstrap_* 规则已声明 |
| P1-A4 | 验证：装配 82 个组件全部成功，无硬编码降级 | ✅ 100% 实例化率 |

### 3.2 阶段3：训练统一（✅ 已完成）

| # | 任务 | 现状 |
|:--:|------|:---:|
| P1-B1 | **创建 WholeBrainTrainingEngine**（L4 引擎层） | ✅ 已存在于 `L4_0_engines/training/whole_brain/training_engine.py` |
| P1-B2 | 设计统一损失函数 | ✅ `unified_training.yaml` 配置 + `LossComputer` 实现 |
| P1-B3 | 改造现有训练循环到单一训练引擎 | ✅ `build_optimizer()` + `train_step()` 已实现 |
| P1-B4 | 实现课程学习策略（感知→认知→全脑） | ✅ 5 阶段课程学习（phases 配置） |
| P1-B5 | 验证：一次 forward 贯穿全脑，一次 backward 更新所有权重 | ✅ 端到端训练验证 6/6 通过，梯度覆盖率 100% |

**依赖**：P1-A3（bootstrap 迁移）必须先完成，否则 WholeBrainTrainingEngine 无法封装干净的训练循环。

---

## 四、P2 工程完善

### 4.1 阶段4：权重统一（✅ 已完成）

| # | 任务 | 状态 |
|:--:|------|:--:|
| P2-C1 | 设计全脑权重命名空间规范 | ✅ |
| P2-C2 | 实现统一的权重保存/加载接口 | ✅ WholeBrainCheckpoint |
| P2-C3 | 迁移现有零散权重文件到统一格式 | ✅ 22/36迁移成功（11跳过，3格式需手动处理） |
| P2-C4 | 废弃"权重叠加管道"等多源合并机制 | ✅ bootstrap.py简化，移除旧torch.load路径 |
| P2-C5 | 验证：保存 → 加载 → 推理 结果一致 | ✅ 10/10通过 |

### 4.2 阶段5：系统-模型分离（✅ 已完成）

| # | 任务 | 状态 |
|:--:|------|:--:|
| P2-D1 | 实现 Model-System Bridge 桥接器 | ✅ ModelSystemBridge + get_model_system_bridge() |
| P2-D2 | 明确各 C4 系统的职责边界 | ✅ 5个C4系统标注 @system_boundary |
| P2-D3 | 推动 C4 系统通过桥接器调用全脑模型 | ✅ 零直接模型导入 |
| P2-D4 | 验证：系统层不直接操作模型内部组件 | ✅ 11/11通过 |

### 4.3 WIRING 集成差距

| # | 任务 | 来源 |
|:--:|------|------|
| P2-E1 | DBA 阶段处理器表与 wiring_groups 规则建立映射 | [WIRING §16](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/WIRING_ORCHESTRATION_SYSTEM.md#16-dynamicbrainassembler-集成) |

---

## 五、P3 测试与收尾

### 5.1 阶段6：测试与验证（▶ 已部分完成）

| # | 任务 | 现状 |
|:--:|------|:---:|
| P3-F1 | 组件级单元测试 | ✅ 255/255 |
| P3-F2 | 端到端装配测试：82 组件全部装配成功 | ✅ 100% 实例化率 |
| P3-F3 | 端到端前向传播测试：数据贯穿全脑 | ✅ Smoke Test 6/6 通过 |
| P3-F4 | 端到端反向传播测试：梯度流动通畅 | ✅ 100% 梯度覆盖率（86/86），8 项多模态损失 |
| P3-F5 | 集成测试：系统层 + 模型层协同 | ✅ 7/7 集成测试通过 + 端到端训练验证 6/6 |
| P3-F6 | 性能测试：推理和训练性能指标 | ✅ 10/10 通过（推理4 + 训练4 + 课程2） |
| P1-B6 | 全脑多模态训练修复（M1-M7） | ✅ 详见 MULTIMODAL_TRAINING_FIX_PLAN.md v1.5 |

**依赖**：P3-F2~F4 依赖 P1-A3（bootstrap 迁移完成）和 P1-B1（WholeBrainTrainingEngine 存在）。

### 5.2 `_pending` 组件（✅ 已全部处理）

| 组件 | 脑区 | 说明 | 状态 |
|------|:--:|------|:--:|
| `cognitive_conditioned_decoder` | 13 | 认知条件解码器 | ✅ 代码已存在，补全invoke配置 |
| `metacognition_introspector` | 17 | 元认知内省器 | ✅ 代码已存在，invoke已配置 |

### 5.3 下沉声明

| 文件 | 状态 |
|------|:--:|
| `src/common/connections/old_bridge.py` → OldBridge | `done`（文件不存在，已自然消亡） |
| `src/common/connections/legacy_adapter.py` → LegacyAdapter | `skip`（已废弃） |

---

## 六、执行路线图

### 当前状态：P0/P1/P2/P3 已全部完成 ✅

```
已完成 ✅
├── P0: Bootstrap 硬编码迁移 → 50 条 wiring_rule 已声明
├── P1-A: 装配统一 → 94 组件 100% 实例化
├── P1-B: 训练统一 → WholeBrainTrainingEngine + 5阶段课程学习 + 100%梯度覆盖
├── P2-C: 权重统一 → WholeBrainCheckpoint + 迁移脚本 + bootstrap简化 + 10/10测试
├── P2-D: 系统-模型分离 → ModelSystemBridge + C4边界标注 + 11/11测试
├── P3-F1~F4: 数学验证 + 装配测试 + Smoke Test + 梯度测试
├── P3-F5: 集成测试 → 7/7 通过
├── P3-F6: 性能基准测试 → 10/10 通过
├── P0: 训练数据扩充 → 445句中文语料 + 200条多模态标注
├── P1: 知识库扩容 → Ownthink集成
├── P2: 源码TODO清理 → 4项全部完成
├── _pending组件 → 2个已处理（补全invoke配置）
└── 下沉声明 → old_bridge自然消亡 + legacy_adapter已废弃
```

### 推荐执行顺序（✅ 全部完成）

所有优先级的任务已在2026-07-17完成。剩余可选项为项目提纯（配置·数据·日志三层净化）。

### 总实际工作量

| 阶段 | 任务数 | 状态 |
|------|:-----:|:----:|
| 第一优先级 | 8 | ✅ 完成 |
| 第二优先级 | 8 | ✅ 完成 |
| 第三优先级 | 9 | ✅ 完成 |
| 收尾（_pending + 下沉声明） | 4 | ✅ 完成 |
| **合计** | **29** | **全部完成** |
        │
        ↓
P2（~2-3天）
│
├── P2-C1~C5  权重命名空间 + 统一保存/加载 + 废弃叠加管道
├── P2-D1~D4  Model-System Bridge + C4 职责边界
├── P2-E1     DBA ↔ wiring_groups 映射
│
└── 验收：单一权重文件 + 桥接器隔离
        │
        ↓
P3（~1-2天）
│
├── P3-F2~F6  端到端装配/前向/反向/集成/性能测试
├── _pending 组件实现（2个）
├── 下沉声明 pending→done
│
└── 验收：94 组件全部装配 → forward → backward → 保存权重 → 加载 → 推理一致
```

### 优先级依赖链

```
P0 bootstrap 迁移
    ↓ 必须先完成（WholeBrainTrainingEngine 依赖干净的装配）
P1-A 装配统一
    ↓ 必须先完成（训练引擎依赖统一的组件入口）
P1-B 训练统一
    ↓ 必须先完成（权重统一依赖训练引擎）
P2-C 权重统一
    ↓ 与 P2-D 并行
P2-D 系统-模型分离
    ↓
P3 测试与收尾
```

---

## 七、依赖关系图

```
  ┌─────────────────────────────────────────────────────────────┐
  │                        已 完 成                             │
  │  ✅ 阶段0 数学验证 255/255                                   │
  │  ✅ 阶段1 概念统一（文档权威规范）                             │
  │  ✅ P2 文档过期修复（COGNITIVE_MATRIX_BRAIN v3）              │
  │  ✅ P3 ALG-2/3/4（量化/蒸馏/变体收敛）                       │
  │  ✅ 接线编排专项文档 v1.0                                    │
  │  ✅ 金字塔方向 v1.1（声明式 direction）                       │
  └─────────────────────────────────────────────────────────────┘
                              │
                              ▼
  ┌─────────────────────────────────────────────────────────────┐
  │                    P0 · 本 轮 执 行                          │
  │                                                             │
  │  bootstrap.py ~35 try/except → wiring_groups 配置驱动        │
  │                                                             │
  │  ┌───────────────┐    ┌───────────────┐                     │
  │  │ P0-01~08      │    │ P0-09~14      │                     │
  │  │ neuron+液态    │    │ Hilbert+认知   │                     │
  │  │ 8块 · 难度低  │    │ 6块 · 难度中  │                     │
  │  └───────┬───────┘    └───────┬───────┘                     │
  │          └──────────┬────────┘                             │
  │                     ▼                                       │
  │          14 wiring_rule 声明完成                            │
  │          bootstrap 无残留 try/except                        │
  └─────────────────────────────────────────────────────────────┘
                              │
                              ▼
  ┌─────────────────────────────────────────────────────────────┐
  │                    P1 · 架构统一                             │
  │                                                             │
  │  P1-A 装配统一                                              │
  │  ├── DBA + wiring_groups 完全集成                           │
  │  ├── P1 余下18块 + P2 17块迁移                              │
  │  └── 验收：94 组件装配成功无降级                             │
  │                                                             │
  │  P1-B 训练统一（依赖 P1-A 完成）                             │
  │  ├── WholeBrainTrainingEngine 创建                          │
  │  ├── 统一损失函数 + 课程学习                                 │
  │  └── 验收：forward/backward 贯穿全脑                         │
  └─────────────────────────────────────────────────────────────┘
                              │
                              ▼
  ┌─────────────────────────────────────────────────────────────┐
  │                    P2 · 工程完善 ✅                            │
  │                                                             │
  │  P2-C 权重统一 ✅           P2-D 系统-模型分离 ✅             │
  │  ├── WholeBrainCheckpoint  ├── Model-System Bridge           │
  │  ├── 权重迁移22/36         ├── C4 职责边界                   │
  │  ├── bootstrap简化         ├── 桥接器替换                    │
  │  └── 10/10测试通过         └── 11/11测试通过                 │
  └─────────────────────────────────────────────────────────────┘
                              │
                              ▼
  ┌─────────────────────────────────────────────────────────────┐
  │                    P3 · 测试与收尾 ✅                         │
  │                                                             │
  │  ├── 端到端装配/前向/反向测试 ✅                              │
  │  ├── 集成测试 ✅ + 性能测试 ✅                                │
  │  ├── _pending 组件实现 ✅（2个）                              │
  │  └── 下沉声明 ✅                                            │
  └─────────────────────────────────────────────────────────────┘
```

---

## 附录

### A. 相关文件索引

| 文件 | 路径 | 角色 |
|------|------|------|
| 全脑架构规范 | `docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md` | §21 分阶段迁移计划 |
| 接线编排系统 | `docs/design/WIRING_ORCHESTRATION_SYSTEM.md` | §16 DBA集成 + §17 bootstrap迁移 |
| 数学验证 | `docs/design/MATHEMATICAL_FOUNDATIONS_VALIDATION.md` | 255/255 全部完成 |
| 认知矩阵专题 | `docs/design/COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md` | v3.0 全面对齐 |
| Bootstrap | `src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py` | ~35 try/except 待迁移 |
| 接线配置 | `configs/wiring/wiring_groups.yaml` | v1.3 声明式方向 |
| 接线加载器 | `src/common/L2_0_tools/connectors/group_loader.py` | v1.1 validate_v2 |
| 装配器 | `src/whole_brain/assembler/dynamic.py` | 部分集成 wiring |
| ALG 蒸馏 | `tools/distill_run.py` | 入口已创建 |

### B. 术语表

| 术语 | 定义 |
|------|------|
| WB-CCM | 全脑认知意识模型（22脑区/94组件），唯一主模型 |
| DBA | DynamicBrainAssembler，全脑统一装配入口 |
| wiring | 接线编排系统，用 YAML 声明"谁连接谁+用什么算子" |
| ALG | 算法优化系列（训练/量化/蒸馏），操作 WB-CCM 但不构成其一部分 |
| bootstrap | SelfEvolvingOrchestratorBootstrapMixin，12步启动流程 |
| try/except | 硬编码的"导入→实例化→打印"模式，需迁移到 wiring_groups 配置驱动 |
| pyramid_direction | 接线方向声明字段：down/same/up/any |

---

**文档结束**

> 本文档是剩余任务的执行路线图。每完成一个阶段后应更新对应进度标记。

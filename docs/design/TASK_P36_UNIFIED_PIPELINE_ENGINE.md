# P36: 统一管道引擎 — 合并三场景调度编排

> 状态：诊断完成，执行中 | 日期：2026-07-26
> **关联专项方案**：
>   - [算力利用与并行架构修复专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/算力利用与并行架构修复专项方案.md)（**强联动**：本引擎的 `_execute_stages` 方法是 `parallel:true` 死代码与 dormant 旁路 bug 的所在位置；Phase A 修复落地于此，parallel 字段读取与 dormant 兜底收敛均需修改本引擎）
>   - [脑区工作流动态扩展专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/脑区工作流动态扩展专项方案.md)（工作流 Skill 的执行最终经本引擎的阶段调度落地；并行修复后同阶段多 Skill 可真正并行）

---

## 一、问题发现

在对项目进行全量编排入口搜索后，发现**至少 9 个独立的调度编排入口**分散在项目各处，且三个核心场景（运行时推理、训练时、后台意识）的编排逻辑大量重复。

### 1.1 9 个编排入口

| # | 入口 | 文件 | 场景 | 配置驱动? |
|---|------|------|------|-----------|
| 1 | `run_information_flow` | `whole_brain/assembler/dynamic.py` | 运行时推理 | 部分（stage 列表来自 YAML） |
| 2 | `BrainSoul.think()` | `whole_brain/interfaces/brain_soul.py` | 推理入口 | 否（委托给 #1） |
| 3 | `ConsciousnessDaemon` | `L4_0_engines/.../daemon.py` | 后台意识 | 否（硬编码 8 条管道） |
| 4 | `WholeBrainTrainer` | `whole_brain/training/__init__.py` | 训练时 | 否（硬编码训练循环） |
| 5 | `SystemOrchestrator.run_system` | `L5_2_services/orchestrators/` | 系统级启动 | 否 |
| 6 | `neuroflow/orchestrator.py` | `L4_0_engines/pipelines/neuroflow/` | 感知管道 | 部分 |
| 7 | `spatial/orchestrator.py` | `L4_0_engines/pipelines/spatial/` | 空间管道 | 部分 |
| 8 | `config_driven_trainer.py` | `scripts/` | 脚本训练 | **是** |
| 9 | `config_stage_runner.py` | `scripts/` | 脚本运行时 | **是** |

### 1.2 三场景重复情况

| 能力 | 运行时（`run_information_flow`） | 训练时（`WholeBrainTrainer`） | 后台（`ConsciousnessDaemon`） |
|------|------|------|------|
| 8 阶段管道 | **配置驱动**（`serial_stages` YAML） | 硬编码 | 硬编码 8 合 1 管道 |
| 阶段调度 | wiring_rules.yaml 调度 | 直接 forward() | 线程调度 |
| 组件调用 | `invoke_component` + wiring dispatch | 直接调用 | 直接调用 |
| 多模态路由 | ✅ | ❌ | ❌ |
| ECI/Phi 计算 | ✅ | ❌ | 自己算一套 |
| 情绪调制 | ✅ | ❌ | ❌ |
| 代谢耦合 | ✅ | ❌ | ❌ |
| 神经递质 | ✅ | ❌ | ❌ |

**结论：运行时模式功能最完整，但训练和后台模式完全缺失这些能力，且三份代码各写各的。**

---

## 二、根因分析

### 2.1 为什么配置文件没能统一驱动？

`configs/model/cognitive/cognitive_matrix_assembly.yaml` 已经定义了完整的 `serial_stages` + `brain_regions` 映射，`dynamic.py` 也确实读取了这份配置。但：

1. **编排逻辑和 DynamicBrainAssembler 耦合**：`run_information_flow` 不是一个独立引擎，而是 `DynamicBrainAssembler` 的实例方法。其他模块（WholeBrainTrainer、ConsciousnessDaemon）无法复用，因为它们没有 DynamicBrainAssembler 实例。

2. **训练循环硬编码在 WholeBrainTrainer 中**：训练时只调用 `model.forward()`，完全不经过 8 阶段管道，也不计算意识指标/情绪/代谢。

3. **ConsciousnessDaemon 自成一派**：意识守护进程有自己独立的 Hilbert 空间、自己的 tick 循环，与全脑管道互不相通。

### 2.2 缺失的统一抽象

项目缺少一个**配置驱动的管道引擎**——独立于任何特定类，可以被运行时、训练时、后台三个场景共用。

---

## 三、修复方案

### 3.1 核心设计

创建 `UnifiedPipelineEngine`，位于 `common/L4_0_engines/pipelines/`：

```
UnifiedPipelineEngine（配置驱动，独立可复用）
  │
  ├── 读 YAML 配置（serial_stages + brain_regions）
  ├── 三种执行模式：
  │   ├── run(stages, input) → forward only（运行时推理）
  │   ├── train(stages, batch, optimizer) → forward + backward + step（训练时）
  │   └── daemon_tick(stages, state) → 持续循环（后台意识守护）
  └── 依赖注入：组件注册表、阶段 handler、前后钩子
```

### 3.2 管道配置扩展

在 `cognitive_matrix_assembly.yaml` 的 `information_flow` 节下新增 `run_modes` 配置：

```yaml
information_flow:
  version: '2.0'
  serial_stages: [...]  # 已有，不变
  run_modes:
    runtime:
      enabled: true
      pre_stages: [sensory_input, amygdala, encoding, fusion]
      post_stages: [association, decision, output, feedback]
      compute_consciousness: true
      compute_metabolism: true
    training:
      enabled: true
      pre_stages: [encoding, fusion, matrix_core]
      post_stages: [association, decision]
      compute_loss: true
      compute_consciousness: false
    daemon:
      enabled: true
      pre_stages: [matrix_core]
      post_stages: [association, feedback]
      interval_seconds: 2.0
      compute_consciousness: true
```

### 3.3 调用方改造

**dynamic.py**：
```python
# 之前：
result = self.run_information_flow(input_data)  # 500行方法

# 之后：
result = self._pipeline.run("runtime", input_data, self._regions, self._reg)
```

**WholeBrainTrainer**：
```python
# 之前：
outputs = self.model(inputs)  # 只做 forward
loss = self.loss_fn(outputs, targets)

# 之后：
result = self._pipeline.train("training", batch, optimizer, self._regions, self._reg)
loss = result["loss"]
```

**ConsciousnessDaemon**：
```python
# 之前：
self._tick_consciousness()  # 硬编码循环

# 之后：
result = self._pipeline.run("daemon", state, self._regions, self._reg)
```

---

## 四、执行计划

### Step 1: 创建 `UnifiedPipelineEngine`
- 文件：`common/L4_0_engines/pipelines/unified_pipeline_engine.py`
- 读取 `cognitive_matrix_assembly.yaml` 的 `information_flow` 配置
- 实现 `run()` / `train()` / `daemon_tick()` 三种模式
- 通过依赖注入接收组件注册表、阶段 handler、钩子函数

### Step 2: 扩展 YAML 配置
- 在 `cognitive_matrix_assembly.yaml` 添加 `run_modes` 节

### Step 3: 重构 dynamic.py
- `run_information_flow` → 委托给 `UnifiedPipelineEngine.run("runtime", ...)`

### Step 4: 重构 WholeBrainTrainer
- 训练循环 → 委托给 `UnifiedPipelineEngine.train("training", ...)`

### Step 5: 重构 ConsciousnessDaemon
- daemon tick → 委托给 `UnifiedPipelineEngine.run("daemon", ...)`

### Step 6: 验证
- 三模式分别验证启动和功能正常

---

## 五、相关文件

| 文件 | 角色 |
|------|------|
| [dynamic.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py) | 运行时编排（待改造） |
| [training/__init__.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/training/__init__.py) | 训练编排（待改造） |
| [daemon.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/consciousness/variants/daemon.py) | 后台意识（待改造） |
| [cognitive_matrix_assembly.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/cognitive_matrix_assembly.yaml) | 管道配置（待扩展） |

---

## 六、关联专项方案（双向联动）

本引擎是三场景调度编排的统一入口，其 `_execute_stages` 阶段调度逻辑是若干专项方案的共同落地点。以下专项方案的实施均需修改本引擎代码，已建立双向联动：

### 6.1 算力利用与并行架构修复（强联动）

- **专项方案**：[算力利用与并行架构修复专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/算力利用与并行架构修复专项方案.md)
- **案例文档**：[COMPUTE_UTILIZATION_PARALLEL_ARCHITECTURE_CASE](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/COMPUTE_UTILIZATION_PARALLEL_ARCHITECTURE_CASE.md)
- **联动接口点**：[unified_pipeline_engine.py `_execute_stages`](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py)
- **双向约束**：
  - **本引擎 → 专项方案**：`_execute_stages` 当前未读取 YAML 中的 `parallel: true` 字段，导致 6 个设计为并行的阶段（sensory_input/encoding/matrix_core/association/output/feedback）实际串行执行；同方法的 dormant 兜底分支（有输入时收集所有脑区组件）使休眠脑区仍参与计算，旁路了激活级别机制。
  - **专项方案 → 本引擎**：Phase A 修复要求本引擎 (1) 读取 `parallel` 字段并使用 `ThreadPoolExecutor` 并行执行同阶段组件；(2) 收紧兜底分支为只收集 `core` 级别脑区组件，`dormant` 脑区不参与兜底。Phase B 多卡模型并行将进一步扩展本引擎为多 device 分发。

### 6.2 脑区工作流动态扩展

- **专项方案**：[脑区工作流动态扩展专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/脑区工作流动态扩展专项方案.md)
- **案例文档**：[BRAIN_REGION_WORKFLOW_DYNAMIC_EXTENSION_CASE](file:///c:/Users/17880/Desktop/Tiandao-system/docs/archive/tasks_completed/BRAIN_REGION_WORKFLOW_DYNAMIC_EXTENSION_CASE.md)
- **联动接口点**：本引擎的阶段 handler 钩子（`stage_handler:<name>`）与 `_generic_invoke`
- **双向约束**：
  - **工作流 Skill → 本引擎**：`WorkflowRegistry` 激活的 Skill 通过 Hemisphere 多处理器注入到脑区组件，最终由本引擎的阶段调度统一执行。
  - **本引擎 → 工作流 Skill**：并行修复（6.1）落地后，同阶段多个 Skill 可经 `parallel: true` 真正并行执行；dormant 修复后未激活 Skill 真正不参与计算，与遗忘机制共同保证资源效率。

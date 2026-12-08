> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 基础夯实专项计划

> **创建日期**: 2026-07-12
> **目标**: 在进入 P2 内核填充前，完成结构层最后的收敛工作
> **前置条件**: 导入健康度 0 失败、循环引用 0、重复函数签名 0、目录冗余 0

---

## 一、当前状态

| 指标 | 数值 | 状态 |
|------|------|------|
| 总 .py 文件 | 3,914 | — |
| 导入健康度 | 0 失败 | ✅ |
| 循环引用 | 0 | ✅ |
| 重复函数签名 | 0 | ✅ |
| 重复类名（同名≥2处） | 442 | 🔴 |
| 死包（完全孤立） | 29 | 🟡 |

## 二、重复类名分析

442 个重复类名分为三类：

| 类型 | 数量 | 说明 | 策略 |
|------|------|------|------|
| 全存根 | 7 | 所有定义都是 `class XXX: pass` | 存根改为再导出真实实现 |
| 混合 | 148 | 有存根也有真实实现 | 存根改为再导出真实实现 |
| 全真实 | 287 | 所有定义都有实际代码 | L1 类型统一 + L3 基类提取 |

### 2.1 混合类（148个）— 最优先处理

这类重复的核心模式是：**同一概念在 L1 定义了真实 dataclass，在 L4/L5 又定义了存根**。

处理策略：
1. 找到真实实现（通常是 L1 或 L3）
2. 将存根文件改为 `from <真实路径> import <类名>` 再导出
3. 验证导入健康

高频重复模式（前10组）：

| 类名 | 总定义处 | 真实 | 存根 | 真实位置 |
|------|---------|------|------|---------|
| VerificationReport | 7 | 5 | 2 | L1 verification_types.py |
| FeedbackData | 6 | 3 | 3 | L1 perception_loop types |
| CognitiveState | 6 | 3 | 3 | L3 cognitive/core.py |
| LoopPhase | 5 | 4 | 1 | L1 perception_cognition_loop_types |
| PerceptionData | 5 | 4 | 1 | L1 perception_loop types |
| InputVerificationReport | 5 | 3 | 2 | L1 perception_loop types |
| ActionPlan | 4 | 3 | 1 | L1 perception_loop types |
| PrecisionLevel | 4 | 3 | 1 | L1 precision_types.py |
| ModelConfig | 4 | 3 | 1 | L1 model_config_types.py |
| CheckpointManager | 4 | 3 | 1 | L2 checkpoint/manager.py |

### 2.2 全存根类（7个）— 随混合类一起处理

| 类名 | 定义处 | 策略 |
|------|--------|------|
| DeviationLevel | 3 | L1 定义真实枚举，其余再导出 |
| WorldModelSimulator | 2 | L1 定义真实枚举，L4 再导出 |
| FeatureAdapterRegistry | 2 | 保留真实实现，存根再导出 |
| BaseGenerativeModel | 2 | 保留一个，另一个再导出 |
| JEPAConfig | 2 | 保留真实实现，存根再导出 |
| PINNConfig | 2 | 保留真实实现，存根再导出 |
| HotReloadCore | 2 | 保留真实实现，存根再导出 |

### 2.3 全真实类（287个）— 后续渐进处理

这类是**概念变体**——同一类名在不同模块有不同实现。需要按域分组提取基类。

典型模式：

| 类名 | 定义处 | 性质 |
|------|--------|------|
| ModelRegistry | 5 | 各层各自实现注册表，应提取 L3 基类 |
| HardwareProfile | 4 | L1 类型定义重复，应统一到一处 |
| ValidationResult | 4 | 验证结果类型分散，应统一 L1 定义 |
| TrainingMetrics | 4 | 训练指标类型重复，应统一 L1 定义 |
| DiffSeverity | 4 | 验证器枚举重复，应统一 L1 定义 |
| WorldModelState | 4 | 世界模型状态重复，应统一 L1 定义 |

处理策略：
1. L1 层重复的类型/枚举 → 统一到一处，其余再导出
2. L3/L4 层重复的类 → 提取抽象基类到 L3，变体继承

---

## 三、执行计划

### Phase 1: 清理 29 个死包（快速收尾）

29 个完全孤立的空包，删除后验证导入健康。

### Phase 2: 混合类存根收敛（148 + 7 = 155 个类名）

**策略**: 逐组处理，找到真实实现 → 存根改再导出 → 验证导入健康

**批次划分**:
- 批次 A: perception_loop / neuroflow 相关（约 30 个类名）
  - VerificationReport, FeedbackData, CognitiveState, LoopPhase, PerceptionData,
    InputVerificationReport, ActionPlan, LoopResult, LoopState 等
- 批次 B: validator 相关（约 20 个类名）
  - DiffReport, ModuleTrack, DiffSeverity, ValidationResult 等
- 批次 C: model/config 相关（约 20 个类名）
  - ModelConfig, ModelConfigManager, CheckpointManager, BaseEncoder, IVisionModel 等
- 批次 D: graph/executor 相关（约 15 个类名）
  - PrecisionLevel, ComputeNode, GraphExecutor, SamplerPipeline, GraphMemoryPlanner 等
- 批次 E: render/training 相关（约 15 个类名）
  - CacheEntry, DeterministicSnapshot, ParallelEvaluator, FrameAdapter 等
- 批次 F: hardware/infra 相关（约 15 个类名）
  - HardwareAbstractionLayer, ConfigLoader, ComputeTask, MigrationPlan 等
- 批次 G: 其余混合类（约 40 个类名）

**每批处理流程**:
1. 用 AST 扫描该批所有类名的定义位置
2. 找到真实实现（有非 pass body 的定义）
3. 将存根定义改为 `from <真实路径> import <类名>` 再导出
4. 运行 `check_import_health.py` 验证
5. 运行 `check_duplicate_signatures.py` 验证

### Phase 3: 全真实类收敛（287 个类名）

**策略**: 按域分组，L1 类型统一 + L3 基类提取

**优先级**:
- P0: L1 层重复的类型/枚举（约 80 个）— 统一定义到一处
- P1: L3 层重复的基类（约 60 个）— 提取抽象基类
- P2: L4/L5 层重复的实现类（约 147 个）— 渐进合并

### Phase 4: CI 五合一健康检查验证

全量运行：
- check_import_health.py
- check_directory_redundancy.py
- check_import_cycles.py
- check_duplicate_signatures.py
- check_orphan_classes.py

---

## 四、风险控制

1. **每批处理后验证**: 不积累错误，每批完成立即运行导入健康检查
2. **存根改再导出而非删除**: 保留导入路径兼容性，不破坏现有引用
3. **四重审计**: 每次修改都验证 .py 导入 + 配置引用 + 父目录 __init__.py + 动态导入
4. **AST 精确分析**: 使用 AST 解析（含相对导入），不使用 Grep 模糊匹配

---

## 五、执行记录

### Phase 1: 清理 29 个死包 ✅

- 删除 29 个 C-type 死包（完全孤立的空 `__init__.py`）
- 删除 8 个递归空父目录
- 结果: 0 导入失败，总文件数从 3914 降至 3886

### Phase 2A: perception_loop/neuroflow 存根收敛 ✅

修复 4 个文件:
- `neuroflow/align.py` — 8 个存根改为再导出
- `perception_loop/types/__init__.py` — 删除 2 个覆盖导入的存根
- `perception_loop/verification.py` — 删除 3 个覆盖导入的存根
- `perception_loop/phases.py` — 删除 1 个覆盖导入的 `FeedbackData` 存根

### Phase 2B: validator 存根收敛 ✅

修复 3 个文件:
- `runtime_self_validator_types.py` — 去除重复 `DiffSeverity` 定义，正确再导出 runtime 版本
- `self_validation_types.py` — `ModuleTrack` 存根改为再导出
- `runtime_validator/runtime/self/validator/checkpoint.py` — `ThreeLayerCheckpoint` 存根改为再导出

### Phase 2C: model/config 存根收敛 ✅

修复 5 个文件:
- `L3_0_base/base/encoder/vision/encoder/encoder.py` — `BaseEncoder` 存根→再导出
- `L4_1_models/base/model_interface.py` — 10 个接口存根→再导出 L3
- `L4_1_models/base/model_config_manager.py` — `ModelConfig`/`ModelConfigManager` 存根→再导出
- `L4_1_models/base/model/config/manager.py` — `ModelConfigManager` 存根→再导出
- `L5_2_services/self_optimizing/base.py` — `IVisionModel` 存根→再导出 L3

### Phase 2D-G: 其余混合存根收敛 ✅

- 自动批处理 31 个存根（10 批次，0 回滚）
- 手动修复 18 个存根（5 个复杂文件）
- 跳过 16 个金字塔违规存根（L4 存根 + L5 真实，留待 Phase 3 L3 基类提取）
- 修复 1 个循环导入（`builder_builder.py`）
- 总计: 49 存根收敛完成

### Phase 4: CI 五合一健康检查 ✅

```
=== CI 汇总 ===
  ✓ 导入健康率: 3867/3886 (99.5%), 0 失败
  ✓ 反向依赖: 0 CRITICAL
  ✓ 集成验证: PASS
  ✓ Phase1 守护: 3/3 通过
  ✓ 下沉声明: 204/204 通过
CI HEALTH: ALL PASS
```

### 执行汇总

| 阶段 | 修复文件 | 收敛存根 | 跳过 | CI 状态 |
|------|---------|---------|------|---------|
| Phase 1 | 37 删除 | — | — | PASS |
| Phase 2A | 4 | 14 | 0 | PASS |
| Phase 2B | 3 | 5 | 0 | PASS |
| Phase 2C | 5 | 14 | 0 | PASS |
| Phase 2D-G | 28 | 49 | 16 | PASS |
| **总计** | **77** | **82** | **16** | **ALL PASS** |

### Phase 3 完成：金字塔违规解决（16/16）

#### 已处理的金字塔违规

| 类名 | 违规类型 | 解决方案 | 新增 L3 文件 |
|------|---------|---------|-------------|
| CognitiveState | L1 stub → L3 real | 改为 `CognitiveState = PerceptionLoopState` 别名 | — |
| VisualEncoder | L4 stub → L5 real | L3 已有 `BaseVisionEncoder`，创建 `VisualEncoder` 别名 | `L3_0_base/base/encoder/encoder.py` |
| FrameAdapter | L2 stub → L4 real | 创建 L3 基类，L4 继承扩展 | `L3_0_base/render/pipeline_core.py` |
| DeterministicSnapshot | L2 stub → L4 real | 创建 L3 基类，L4 继承扩展 | `L3_0_base/render/pipeline_core.py` |
| MultiPassPipeline | L2 stub → L4 real | 创建 L3 基类，L4 继承扩展 | `L3_0_base/render/pipeline_core.py` |
| CognitiveFrameAdapter | L2 stub → L4 real | L2 存根改为继承 L3 `FrameAdapter` | — |
| PaintingFrameAdapter | L2 stub → L4 real | L2 存根改为继承 L3 `FrameAdapter` | — |
| TripleEvaluationFrameAdapter | L2 stub → L4 real | L2 存根改为继承 L3 `FrameAdapter` | — |
| PolarStateQuantizer | L2 stub → L4 real | 创建 L3 基类，L4 继承扩展 | `L3_0_base/quant/core.py` |
| QJLSignCompressor | L2 stub → L4 real | 创建 L3 基类，L4 继承扩展 | `L3_0_base/quant/core.py` |
| TurboStateQuantizer | L2 stub → L4 real | 创建 L3 基类，L4 继承扩展 | `L3_0_base/quant/core.py` |
| ToolRegistry | L4 stub → L5 real | L3 已有 `BaseToolRegistry`，创建 `ToolRegistry` 别名 | `L3_0_base/base/tool/__init__.py` |
| AdaptiveScheduler | L4 stub → L5 real | 创建 L3 基类，L5 继承扩展 | `L3_0_base/base/scheduler/scheduler.py` |
| ComputeWorker | L4 stub → L5 real | 创建 L3 基类，L5 继承扩展 | `L3_0_base/compute/worker.py` |
| OutputComparator | L4 stub → L5 real | 创建 L3 基类，L5 继承扩展 | `L3_0_base/validator/base.py` |
| UnifiedCognitiveLoop | L4 stub → L5 real | 创建 L3 基类，L5 继承扩展 | `L3_0_base/loop/cognitive.py` |

#### 新增 L3 基类模块（6个）

1. `L3_0_base/render/pipeline_core.py` — 渲染管道基类
2. `L3_0_base/quant/core.py` — TurboQuant 量化器基类
3. `L3_0_base/compute/worker.py` — 分布式计算 Worker 基类
4. `L3_0_base/validator/base.py` — 验证器基类
5. `L3_0_base/loop/cognitive.py` — 认知闭环基类
6. `L3_0_base/base/scheduler/scheduler.py` — 新增 AdaptiveScheduler 基类

#### 重复类分析结果（Phase 3 补充）

**总类定义数**: 4043，**唯一类名数**: 3652，**同名类(≥2文件)数**: 328

##### L1 层内部重复: 44 个

分析结论: **大部分不是冗余，而是不同域的不同概念同名**。例如:
- `LoopPhase`: 感知认知循环(5阶段) vs 统一感知循环(7阶段) — 语义不同
- `PerceptionData`: 统一感知循环(多模态详细字段) vs 决策循环(通用模态字段) — 语义不同
- `FusionResult`: 认知模型融合 vs 多模态融合 — 不同域
- `ValidationResult`: Shannon验证器 vs 自验证器 — 不同域

**处理策略**: 不强行合并，保留各域独立定义。后续可通过命名空间区分（如 `PerceptionLoopPhase` vs `DecisionLoopPhase`）逐步优化。

##### L3 层内部重复: 8 个

| 类名 | 状态 | 处理建议 |
|------|------|---------|
| TieredMemory | 一主一弃用 | 已处理，旧版有 deprecation warning |
| EnsembleStrategy | 两套不同枚举 | 不同域（基础集成 vs 模型集成），暂不合并 |
| ErrorRecord | 两个不同结构 | 健康追踪 vs 反思引擎，不同域 |
| BasePerception | 两套基类 | base/perception vs cognitive/perception，不同抽象层级 |
| BranchTargetBuffer | 一主一旧 | 旧版可逐步淘汰 |
| TrainingMetrics | 两套结构 | base/trainer vs unified/training，待统一 |
| SpatialGrid | 两套实现 | spatial/axis vs spatiotemporal_axis，待整合 |
| TimeAxis | 两套实现 | time/axis vs spatiotemporal_axis，待整合 |

##### 跨层重复: 236 个

大部分是 L1 类型在 L4 层有对应扩展类，符合金字塔架构（类型→实现），属正常现象。

### Phase 3 补充：剩余混合存根清扫

在完成 16 个金字塔违规后，再次全量扫描发现 **5 个剩余混合存根**：

| 类名 | 处理方式 | 结果 |
|------|---------|------|
| DeterministicSnapshot (L2 stub) | 改为从 L3 `render.pipeline_core` 再导出 | ✅ 已收敛 |
| RuntimeValidatorBase (L5 stub) | 改为从 L3 `validator.base` 再导出 | ✅ 已收敛 |
| CognitiveFrameAdapter (L2) | 标记子类，继承 L3 FrameAdapter | 保留设计 |
| PaintingFrameAdapter (L2) | 标记子类，继承 L3 FrameAdapter | 保留设计 |
| TripleEvaluationFrameAdapter (L2) | 标记子类，继承 L3 FrameAdapter | 保留设计 |

### Phase 3 补充 2：全存根类收敛

全量扫描发现 **7 个全存根类**，逐个分析后处理：

| 类名 | 原存根数 | 处理方式 | 结果 |
|------|---------|---------|------|
| PINNConfig | 2 | 修复概念错位：`pinn/core.py` 保留，`hot_reload_core.py` 删除 | ✅ 降至 1 |
| HotReloadCore | 2 | 修复概念错位：`hot_reload_core.py` 保留，`pinn/core.py` 删除 | ✅ 降至 1 |
| DeviationLevel | 3 | L5 存根删除（已有 L4 导入），L4 `dimension_manager.py` 存根删除（无引用） | ✅ 降至 1 |
| FeatureAdapterRegistry | 2 | L5 存根删除（已有 L4 导入，存根覆盖了导入） | ✅ 降至 1 |
| JEPAConfig | 2 | `hierarchical/world/jepa_config.py` 改为从主定义再导出 | ✅ 降至 1 |
| WorldModelSimulator | 2 | L4 `loop.py` 存根改为从 L1 `lecun_types.py` 再导出 | ✅ 降至 1 |
| NeuroTianwang | 2 | 真实实现在 `systems/tianwang/neuro.py`，common 不能反向导入 systems | 保留存根 |

**最终状态**:
- 总重复类: 321 个（↓6）
- 混合存根: 3 个（均为标记子类，非纯存根）
- 全存根: 1 个（NeuroTianwang，架构限制无法收敛）
- 全真实类重复: 317 个（大部分为不同域同名概念）
- 金字塔违规: 3 个（标记子类，设计合理）

#### 后续工作建议

1. **命名规范化**（中风险）: 为重名但不同义的类型添加域前缀（如 `PerceptionLoopPhase` vs `DecisionLoopPhase`）
2. **L3 基类整合**（低风险）: 评估 SpatialGrid/TimeAxis 两套实现是否有合并价值
3. **按需优化**（低风险）: 优先处理有明确业务价值的合并

#### CI 验证结果

```
CI HEALTH: ALL PASS
导入健康率: 3872/3891 (99.5%)
纵向反向依赖: 0 CRITICAL
集成验证: PASS
Phase1守护: PASS
下沉声明验证: PASS
目录冗余: 0 违规
循环引用: 0 个
重复函数签名: 0
基类继承率: 86%
```

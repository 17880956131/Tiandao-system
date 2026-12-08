> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# Bootstrap 硬编码迁移专项方案 v1.0

> **文档版本**：v1.1
> **创建日期**：2026-07-16
> **更新日期**：2026-07-16
> **文档状态**：已完成
> **优先级**：P0（最高优先级）
> **前置文档**：TASK_ROADMAP_REMAINING.md、WIRING_ORCHESTRATION_SYSTEM.md §17

---

## 1. 背景

`bootstrap.py`（687行）是 SelfEvolvingOrchestratorBootstrapMixin 的核心启动文件。
已有 38 个组件通过 `BootstrapWiringAdapter.wire_all()` 完成配置驱动迁移，
但仍有 **14 个组件实例化块**以 try/except 硬编码形式残留。

**迁移基础设施已就位**：
- `BootstrapWiringAdapter` 适配器已存在（L369-371）
- `wiring_rules.yaml` 已有 38 条 `bootstrap_*` 规则（priority 1-32）
- 迁移模式标准化：`import → instantiate → assign → [post_init]`

## 2. 残留 14 块清单

### 2.1 可直接迁移（10块 — 标准 try/except 模式）

| # | 组件 | 变量名 | 类路径 | 脑区 | 后置操作 |
|:--:|------|--------|--------|:----:|---------|
| B1 | DynamicTopologyExecutor | `self._topology_executor` | `L4_0_engines.infra.topology.dynamic.topology.executor` | 基础设施 | get_stats() |
| B4 | TrainableConsciousnessBridge | `self.bridge` | `L4_0_engines.cognitive.integrations.bridges.trainable.consciousness` | 认知 | set_hilbert(self.H) |
| B5 | GenerativeVisionEncoder | `self.vision_model` | `L4_1_models.vision.generative.vision.encoder` | 视觉 | .train() |
| B6 | EnvironmentSensor | `self.env_sensor` | `L4_0_engines.world.environment.sensor` | 环境感知 | 无 |
| B7 | CuriosityEngine | `self.curiosity` | `L4_0_engines.cognitive.curiosity.engine` | 认知 | 无 |
| B8 | ConfigIntegrator | `self.config_integrator` | `L1_0_definitions.config.integrator` | 配置 | .report() |
| B9 | FieldEnergyModel | `self.field_energy` | `L4_0_engines.cognitive.field_energy.field.energy.model` | 认知 | 无 |
| B10 | ConceptProjector | `self.concept_projector` | `L4_0_engines.cognitive.concepts.concept_projector` | 认知 | 无 |
| B11 | DeepTransformerStack | `self._extension_modules['deep_transformer']` | `L4_1_models.transformer.variants.deep_stack` | 扩展 | 无 |
| B12 | GodelAgent | `self.godel` | `L4_0_engines.research.godel` | 研究 | 无 |

### 2.2 需特殊处理（4块 — 含链式调用或局部变量）

| # | 组件 | 特殊性 | 迁移策略 |
|:--:|------|--------|---------|
| B2 | WeightRegistry | 局部变量 `wr` | 改为 `self._weight_registry` 后迁移 |
| B3 | FourSeparationManager | getter函数 + 局部变量 | 改为 `self._fsm` 后迁移 |
| B13 | WholeBrainTrainingEngine | 链式调用 load_config→build_optimizer→注入 | 保留 Python（算法侧），声明 wiring_rule 但执行委托 |
| B14 | LaptopOptimizer | 局部变量 + 量化算法 | 保留 Python（算法侧），声明 wiring_rule 但执行委托 |

### 2.3 优先级分配

| 区间 | 用途 |
|:----:|------|
| 33-42 | 10个可直接迁移组件 |
| 43-44 | B2/B3 改属性后迁移 |
| 45-46 | B13/B14 算法侧保留声明 |

## 3. 迁移方案

### 3.1 wiring_rules.yaml 新增规则

每条规则格式：
```yaml
- id: bootstrap_<component_name>
  source: bootstrap_orchestrator
  target: <class_path>
  via: invoke
  priority: <N>
  intent: '<描述>'
  pyramid_direction: down
  post_init: '<可选后置方法>'
  init_args: {<初始化参数>}
```

### 3.2 bootstrap.py 修改

1. **删除 14 个 try/except 块** → 替换为注释引用 wiring_rule
2. **B2/B3 局部变量改 self 属性**
3. **B13/B14 保留 Python 但从 wiring_rule 声明**
4. **验证 BootstrapWiringAdapter.wire_all() 覆盖新增规则**

### 3.3 验证标准

- `wire_all()` 成功初始化 48/48 组件（38已有 + 10新增）
- bootstrap.py 中无残留组件实例化 try/except（B13/B14 除外）
- 冒烟测试：`bootstrap()` 正常完成

## 4. 执行步骤

```
Step 1: 在 wiring_rules.yaml 新增 14 条 bootstrap_* 规则
Step 2: 修改 bootstrap.py — 删除 10 个可直接迁移的 try/except
Step 3: 修改 bootstrap.py — B2/B3 局部变量改属性 + 删除 try/except
Step 4: B13/B14 保留但添加 wiring_rule 声明注释
Step 5: 运行验证脚本
```

## 5. 变更记录

| 版本 | 日期 | 变更内容 |
|------|------|---------|
| v1.1 | 2026-07-16 | 全部 14 条 bootstrap_* 规则已在 wiring_rules.yaml 中声明（B1-B14），bootstrap.py 组件实例化 try/except 块已清理，剩余为算法侧逻辑保留 |
| v1.0 | 2026-07-16 | 初始版本，14块迁移方案 |
| v1.1 | 2026-07-16 | 执行完成：12条规则新增+6个factory方法+skip_init机制+group_loader列表修复+_get_component_config修复 |

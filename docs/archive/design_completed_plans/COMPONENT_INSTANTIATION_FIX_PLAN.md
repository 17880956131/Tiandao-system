> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 全脑模型组件实例化修复专项方案 v1.1

> **文档版本**：v1.1  
> **创建日期**：2026-07-15  
> **文档状态**：已完成  
> **优先级**：P0（阻碍核心功能）

---

## 1. 问题概述

内核填充完成后，全脑模型端到端链路检查发现以下P0级问题：

### 1.1 5个组件实例化失败

| 组件名称 | 脑区组 | 错误信息 | 问题类型 |
|---------|--------|---------|---------|
| `triple_validator` | attention_gating | 模块不存在 `common.L4_1_models.base.cognitive` | 模块路径错误 |
| `jepa_world_model` | world_model_system | 抽象类 `PerceptionJEPAPredictor` 无法实例化 | 抽象类未实现 |
| `knowledge_transfer_engine` | knowledge_memory_system | 缺少 `subspace` 参数 | 配置参数缺失 |
| `bidirectional_distillation` | knowledge_memory_system | 缺少4个参数 | 配置参数缺失 |
| `model_predictive_control` | decision_system | 抽象类无法实例化 | 抽象类未实现 |

### 1.2 脑区注册不完整

`DynamicBrainAssembler` 初始化时报告40+个脑区不存在，组件注册表与脑区定义不一致。

### 1.3 状态更新未同步

信息流前向传播成功（6/11阶段），但 `active_regions=0`，状态未正确同步。

---

## 2. 修复方案

### 2.1 修复 `triple_validator` — 模块路径错误

**问题**：配置中 `class_path: common.L4_1_models.base.cognitive` 不存在

**方案**：查找正确的三元验证器实现路径，更新配置

### 2.2 修复 `jepa_world_model` — 抽象类

**问题**：`PerceptionJEPAPredictor` 是抽象类，需要具体实现

**方案**：查找具体实现类，或修改配置使用非抽象实现

### 2.3 修复 `knowledge_transfer_engine` — 参数缺失

**问题**：`KnowledgeTransferEngine.__init__()` 缺少 `subspace` 参数

**方案**：在配置中补充 `init_kwargs` 参数

### 2.4 修复 `bidirectional_distillation` — 参数缺失

**问题**：缺少 `teacher_model`, `student_model`, `symbolic_adapter`, `distiller`

**方案**：简化配置，使用默认参数或降级为薄壳占位

### 2.5 修复 `model_predictive_control` — 抽象类

**问题**：`ModelPredictiveControl` 是抽象类

**方案**：查找具体实现或创建薄壳占位

### 2.6 补全脑区注册

**问题**：组件注册表的脑区定义与配置不一致

**方案**：从配置自动发现脑区并注册

### 2.7 修复状态同步

**问题**：信息流结果未更新到 BrainStateManager

**方案**：在 `run_information_flow` 中添加状态更新逻辑

---

## 3. 执行计划

```
阶段1（组件修复）           阶段2（脑区注册）      阶段3（状态同步）
─────────────           ─────────────         ─────────────
 T1.1 triple_validator ──→ T2.1 脑区自动发现 ─→ T3.1 信息流状态更新
 T1.2 jepa_world_model     T2.2 注册表补全        T3.2 激活状态同步
 T1.3 knowledge_transfer   T2.3 验证              T3.3 测试
 T1.4 bidirectional_distillation
 T1.5 model_predictive_control
```

---

## 4. 预期结果

- 82个组件全部实例化成功（0失败）
- 脑区注册完整（21脑区全部可用）
- 端到端链路状态同步正确
- 集成验证 ALL CHECKS PASSED

---

## 5. 风险与约束

- 部分组件可能需要降级为薄壳占位（功能不全但不阻塞流程）
- 配置修改需保持向后兼容
- 修复后需重新运行集成验证

---

## 6. 执行结果

### 6.1 组件实例化验证
- **注册组件总数**：82个
- **实例化成功**：82个（0失败）
- **验证状态**：✅ ALL CHECKS PASSED

### 6.2 脑区注册验证
- **脑区总数**：74个
- **激活脑区**：10/74

### 6.3 信息流验证
- **执行阶段数**：11个
- **活跃阶段数**：6个
- **状态管理器活跃脑区**：7个
- **全脑同步度**：0.0
- **意识水平**：0.27

### 6.4 修复详情

| 组件名称 | 修复方式 | 修改文件 |
|---------|---------|---------|
| `triple_validator` | 修正模块路径为 `common.L4_1_models.cognitive.triple.line.verification.TripleLineVerification` | `configs/cognitive_matrix_assembly.yaml` |
| `jepa_world_model` | 为 `PerceptionJEPAPredictor` 添加 `process()` 抽象方法实现 | `src/common/L4_1_models/world_model/component_set/perception/jepa/encoder.py` |
| `knowledge_transfer_engine` | 将 `subspace` 参数改为可选，默认使用全局子空间 | `src/common/L4_1_models/neural/subspace/universal.py` |
| `bidirectional_distillation` | 将4个构造参数改为可选，提供默认实现 | `src/common/L4_1_models/neural/learning/distillation.py` |
| `model_predictive_control` | 补全 `action_dim` 属性和抽象方法 `predict()`/`update()` | `src/common/L4_1_models/world_model/component_set/cognitive/hierarchical/planner.py` |

### 6.5 脑区注册修复
- **修改文件**：`src/whole_brain/assembler/dynamic.py`
- **修复内容**：从特殊配置段（matrix_core、corpus_callosum、brain_fluid_orchestrator）自动发现脑区并注册

### 6.6 状态同步修复
- **修改文件**：`src/whole_brain/assembler/dynamic.py`
- **修复内容**：新增 `_sync_information_flow_state()` 方法，在信息流执行完毕后同步状态到 BrainStateManager

---

## 7. 变更记录

| 版本 | 日期 | 变更内容 |
|------|------|---------|
| v1.0 | 2026-07-15 | 初始版本，定义5个P0问题和修复方案 |
| v1.1 | 2026-07-15 | 执行完成，记录修复详情和验证结果 |

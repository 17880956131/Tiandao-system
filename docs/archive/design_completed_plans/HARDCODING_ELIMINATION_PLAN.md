> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 全脑装配器硬编码消除与A类续建专项方案 v1.0

> **文档版本**：v1.1
> **创建日期**：2026-07-15
> **文档状态**：已完成
> **优先级**：P0（阻碍配置驱动架构完整性）
> **前置文档**：COMPONENT_INSTANTIATION_FIX_PLAN.md（已完成）

---

## 1. 问题概述

组件实例化修复（82/82成功）和动态激活级联修复（47/74→71/74）完成后，
进一步摸底发现以下结构性硬编码和遗留问题：

### 1.1 硬编码问题（P0 — 阻碍配置驱动架构）

| 编号 | 位置 | 硬编码内容 | 影响 |
|------|------|----------|------|
| **H1** | `registry.py:L243-L264` | `brain_groups` 列表硬编码 18 个脑区分组名 | 新增 YAML 脑区组必须同步修改代码 |
| **H2** | `dynamic.py:L420-L429` | `_stage_handlers` 方法返回硬编码的 6 对阶段→handler 映射 | 新增阶段 handler 必须改代码 |
| **H3** | `dynamic.py:L755-L770` | `region_mapping` 字典硬编码 14 对脑区名→BR ID 映射 | 脑区重命名或新增映射必须改代码 |

### 1.2 _pending 组件（P1 — 阻碍组件实例化）

| 编号 | 组件名 | 脑区组 | 问题 |
|------|--------|--------|------|
| **P1** | `cognitive_conditioned_decoder` | language_system | `_pending: true` 且 class_path 需确认 |
| **P2** | `metacognition_introspector` | metacognition_system | `_pending: true` 且 class_path 需确认 |

### 1.3 A类接线文件（P2 — 架构债务）

14 个文件标记为"A类接线型保留"，含 monkey-patch、硬编码 handler 等模式。
当前不阻塞功能运行，但形成架构债务。本次不处理P2级。

---

## 2. 修复方案

### 2.1 H1 — brain_groups 硬编码消除

**问题**：`registry.py` 的 `load_from_yaml()` 中 `brain_groups` 列表硬编码 18 个组名。

**方案**：从 YAML 配置的顶层 key 自动发现脑区分组。
- 排除标准元数据 key（version、description、matrix_core、corpus_callosum、brain_fluid_orchestrator、dynamic_activation、information_flow）
- 保留原列表作为 `_known_brain_groups` 的 fallback
- 优先从 YAML 动态发现

**修改文件**：`src/whole_brain/assembler/registry.py`

### 2.2 H2 — _stage_handlers 硬编码消除

**问题**：`dynamic.py` 中 `_stage_handlers()` 返回硬编码的 6 对映射。

**方案**：改为配置驱动。
- 从 `information_flow.yaml`（或 `cognitive_matrix_assembly.yaml` 的 `information_flow` 段）的每个 stage 配置中新增可选 `handler_method` 字段
- 无 `handler_method` 的阶段走 fallback 通用 invoke 循环（已有逻辑）
- 保留 `_stage_handlers()` 作为"已知 handler 注册表"，但注册表本身由方法上的装饰器自动发现

**修改文件**：
- `src/whole_brain/assembler/dynamic.py` — 添加 handler 自动发现机制
- `configs/cognitive_matrix_assembly.yaml` — 信息流阶段新增 `handler_method` 字段

### 2.3 H3 — region_mapping 硬编码消除

**问题**：`dynamic.py` 中 `region_mapping` 硬编码 14 对映射。

**方案**：将映射表移入 YAML 配置。
- 在 `dynamic_activation` 段新增 `region_id_mapping` 子段
- `_sync_information_flow_state()` 从配置读取映射，无映射则直接使用原名
- 保留代码中映射作为 fallback

**修改文件**：
- `configs/cognitive_matrix_assembly.yaml` — 新增 `region_id_mapping`
- `src/whole_brain/assembler/dynamic.py` — 从配置读取映射

### 2.4 P1 — 2个 _pending 组件修复

**方案**：
- 确认正确的类路径和类名
- 在 YAML 配置中修复路径
- 如类不存在，降级为薄壳占位

---

## 3. 执行计划

```
阶段1（硬编码消除）              阶段2（_pending修复）         阶段3（验证）
─────────────                  ──────────────              ─────────────
 H1. 自动发现brain_groups  ──→ P1. cognitive_conditioned  → V1. 集成测试
 H2. handler自动发现装饰器       _decoder 修复
 H3. region_mapping 配置化      P2. metacognition_
                                 introspector 修复
```

---

## 4. 预期结果

- registry.py 的 `brain_groups` 从 YAML 自动发现（0 硬编码）
- dynamic.py 的 `_stage_handlers` 通过装饰器自动注册（0 硬编码）
- dynamic.py 的 `region_mapping` 从配置读取（0 硬编码）
- 2 个 _pending 组件完成修复或薄壳占位
- 集成验证通过：82 组件实例化，47+/74 脑区激活

---

## 5. 风险与约束

- 自动发现 brain_groups 需要排除非脑区的 YAML 顶层 key
- 装饰器自动发现依赖 Python 类加载机制
- _pending 组件如实际类缺失，降级为薄壳占位（不影响整体流程）

---

## 6. 变更记录

| 版本 | 日期 | 变更内容 |
|------|------|---------|
| v1.0 | 2026-07-15 | 初始版本，定义 H1-H3 硬编码消除和 P1-P2 _pending 修复 |
| v1.1 | 2026-07-15 | 执行完成，记录修复详情和验证结果 |

---

## 7. 执行结果

### 7.1 组件实例化
- ✅ 82/82 组件全部实例化成功

### 7.2 动态激活
- ✅ rest_default: 47/74 脑区激活
- ✅ full_brain: 71/74 脑区激活

### 7.3 信息流
- ✅ 11/11 阶段全部活跃
- ✅ 状态管理器活跃脑区: 13
- ✅ 意识水平: 0.500

### 7.4 硬编码消除验证

| 编号 | 修复项 | 修改文件 | 验证结果 |
|------|--------|---------|---------|
| H1 | brain_groups 自动发现 | `registry.py` | ✅ 18 个分组从 YAML key 自动发现 |
| H2 | handler 装饰器注册 | `dynamic.py` | ✅ 6 个 handler 通过 `@register_stage_handler` 自动注册 |
| H3 | region_mapping 配置化 | `dynamic.py` + `cognitive_matrix_assembly.yaml` | ✅ 14 对映射从 YAML 读取 |

### 7.5 _pending 组件修复

| 编号 | 组件 | 修复方式 | 结果 |
|------|------|---------|------|
| P1 | cognitive_conditioned_decoder | 移除 `_pending: true`，类路径 `L4_0_engines.cognitive.nlg.cognitive.transformer.nlg` 确认存在 | ✅ |
| P2 | metacognition_introspector | 移除 `_pending: true`，类路径 `L4_0_engines.cognitive.metacognition.introspector` 确认存在 | ✅ |

### 7.6 修改文件汇总

| 文件 | 修改内容 |
|------|---------|
| `src/whole_brain/assembler/registry.py` | `load_from_yaml()`: 硬编码 18 个 brain_groups 列表 → YAML key 自动过滤发现 |
| `src/whole_brain/assembler/dynamic.py` | 新增 `register_stage_handler()` 模块级装饰器 + `_stage_handler_registry`；`_stage_handlers()` 改为装饰器自动发现；`region_mapping` 改为从 YAML 读取 |
| `configs/cognitive_matrix_assembly.yaml` | 动态激活段新增 `region_id_mapping`（14 对脑区名→BR ID）；移除 2 个 `_pending: true` |

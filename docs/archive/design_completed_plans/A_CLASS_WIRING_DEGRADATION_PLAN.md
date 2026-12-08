> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# A类接线文件降解续建专项方案 v1.0

> **文档版本**：v1.1
> **创建日期**：2026-07-15
> **更新日期**：2026-07-16
> **文档状态**：已完成
> **优先级**：P1（架构债务，非阻塞功能）
> **前置文档**：HARDCODING_ELIMINATION_PLAN.md（已完成）

---

## 1. 背景

全脑装配器的硬编码消除（H1-H3）和组件实例化修复（5个P0问题）已完成。
当前遗留 14 个标记为"A类接线型"的文件，包含 monkey-patch、硬编码路由表、
硬编码 handler 映射等接线模式。这些文件不阻塞功能运行，但违反配置驱动架构原则，
形成架构债务。

## 2. 14个文件分类

### 2.1 可降解（高优先级 — 3个文件）

| 文件 | 行数 | 硬编码模式 | 降解方案 |
|------|------|----------|---------|
| `L4_0_engines/evolution/integration.py` | ~150 | monkey-patch 动态替换类方法 | monkey-patch 注册到 wiring_integrations，原文件委托给通用 loader |
| `L4_0_engines/evolution/self/improvement/integration.py` | ~120 | 硬编码 handler 回调列表 | handler 列表提取到 wiring_integrations 的 integration_config 段 |
| `L2_0_tools/research/shannon/pipeline.py` | ~200 | 硬编码管道阶段定义 | 管道阶段定义下沉到 wiring_rules.yaml 的 pipeline_stages 段 |

### 2.2 部分可降解（中优先级 — 6个文件）

| 文件 | 行数 | 可降解部分 | 不可降解原因 |
|------|------|----------|------------|
| `L4_0_engines/knowledge/system_router.py` | ~100 | 路由表 → 配置 | 运行时动态路由决策含启发式逻辑 |
| `L4_0_engines/evolution/variants/pipeline.py` | ~80 | 管道定义 → 配置 | 含条件分支 |
| `L4_0_engines/knowledge/graph/kg/verify/bridge.py` | ~100 | 桥接映射 → 配置 | 含融合逻辑 |
| `L2_0_tools/modeling/weights/integrations/bridge.py` | ~120 | 适配映射 → 配置 | 含版本兼容逻辑 |
| `L2_0_tools/path/registry.py` | ~100 | 路径注册表 → 配置 | 含自动发现逻辑 |
| `systems/tianshu/fusion.py` | ~150 | 融合权重 → 配置 | 含冲突检测算法 |

### 2.3 保留（低优先级 — 5个文件）

| 文件 | 保留原因 |
|------|---------|
| `L1_0_definitions/types/adaptive/loader_types.py` | 类型定义文件，本质是"声明"而非"接线" |
| `L5_1_system/core/communication/manager.py` | 消息调度含事件循环，运行时行为不可降解 |
| `L2_0_tools/training/e2e/pipeline/loader.py` | 已有部分配置驱动，剩余是加载器本身 |
| `L4_0_engines/evolution/ai/safety/constraint/orchestrator.py` | 约束编排含安全策略判断，逻辑无法提取 |
| `L4_0_engines/desktop/services/social/channel/adapter.py` | 适配器模式本身是接线，但含平台专有逻辑 |

## 3. 执行计划（本期降解 3 个高优先级）

```
阶段1: 高优先级降解
  ├── A1: evolution/integration.py → monkey-patch 配置化
  ├── A2: evolution/self/improvement/integration.py → handler 配置化
  └── A3: research/shannon/pipeline.py → 管道配置化

阶段2: 中优先级降解（后续迭代）
  ├── A4-A9: 6个部分可降解文件

阶段3: 保留文件确认（不降解）
  └── A10-A14: 5个保留文件标记为"不可降解"
```

## 4. A1 — evolution/integration.py monkey-patch 配置化

**当前模式**：文件运行时 monkey-patch 直接修改其他类的 `__init__` 或方法。

**方案**：
- 将 monkey-patch 的目标类、方法名、替换实现提取到 [wiring_integrations.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/wiring/wiring_integrations.yaml)
- 在 `_register_monkey_patches()` 静态块中读取配置表循环执行
- 原文件保留 import 兼容，但 patch 逻辑委托给配置驱动加载器

**修改文件**：
- `src/common/L4_0_engines/evolution/integration.py` — 重构为配置驱动
- `configs/wiring/wiring_integrations.yaml` — 新增 monkey_patches 段

## 5. A2 — self/improvement/integration.py handler 配置化

**当前模式**：文件硬编码 4 个 handler 回调函数列表，按顺序调用。

**方案**：
- handler 列表提取到 wiring_integrations 的 `improvement_handlers` 段
- 原文件改为从配置读取 handler 列表后遍历调用
- handler 注册时使用名册（name → callable），配置中引用名册名称

**修改文件**：
- `src/common/L4_0_engines/evolution/self/improvement/integration.py`
- `configs/wiring/wiring_integrations.yaml`

## 6. A3 — shannon/pipeline.py 管道配置化

**当前模式**：文件硬编码管道阶段名称和数据流转规则。

**方案**：
- 管道阶段定义下沉到 wiring_rules.yaml 的 `shannon_pipeline` 段
- 原文件保留 `ShannonPipeline` 的执行引擎，管道拓扑从配置加载

**修改文件**：
- `src/common/L2_0_tools/research/shannon/pipeline.py`
- `configs/wiring/wiring_rules.yaml`

## 7. 预期结果

- A1-A3 的硬编码接线全部下沉到 YAML 配置
- 原文件保留兼容接口，逻辑委托给配置驱动加载器
- 不影响任何现有运行时行为
- 集成验证 ALL CHECKS PASSED

## 8. 变更记录

| 版本 | 日期 | 变更内容 |
|------|------|---------|
| v1.0 | 2026-07-15 | 初始版本，14文件分类，3个高优先级降解方案 |
| v1.1 | 2026-07-16 | A1-A7全部完成：Shannon管道、Evolution集成、Self-Improvement意图、SystemRouter分类、KG验证桥接、权重注入、知识融合 |

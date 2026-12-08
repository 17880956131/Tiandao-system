# 统一注册编排中心构建专项计划

> **版本**: v1.0
> **日期**: 2026-07-15
> **状态**: ✅ 已完成（5/5 验证通过）
> **前置依赖**: P1 结构收尾（实例化率 93.9%）、P2 内核填充启动
> **验证脚本**: `scripts/test_central_registry.py`（5/5 通过）
> **衔接文档**: [CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md](../design/CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md) · [MASTER_REFACTORING_ROADMAP.md](../design/MASTER_REFACTORING_ROADMAP.md)

---

## 一、背景与衔接

### 1.1 P1/P2 完成后的状态

P1 结构收尾阶段已完成：
- `whole_brain` 骨架收口（BrainSoul 接口收口、8 种任务模式切换）
- 组件注册表实例化率 **26% → 93.9%**（77/82）
- 连接治理机制完备（A/B 双轨、配置化接线）
- 基础收口与编排启动专项已完成

但**注册中心仍然是分散的孤岛**：
- `whole_brain.assembler.registry` 管理 82 个认知组件（YAML 驱动）
- `common.L4_1_models.base.model_factory.ModelRegistry` 管理模型（硬编码）
- `common.L2_0_tools.agent.tool.registry` 管理工具（独立）
- `common.L3_0_base.base.registry.CentralRegistry` **已存在但未被使用**

### 1.2 与连接治理的衔接

连接治理文档 [CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md](../design/CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md) 提出了"配置驱动的接线编排"，但缺少**跨注册中心的统一视图**。本专项计划填补这一缺口：

```
连接治理（已有）          本专项（新增）
    │                         │
    ▼                         ▼
┌─────────────┐         ┌─────────────┐
│  wiring_    │   →     │  Central    │
│  groups.yaml│         │  Registry   │
│  (组件级)   │         │  (全局级)   │
└─────────────┘         └──────┬──────┘
                               │
              ┌────────────────┼────────────────┐
              ▼                ▼                ▼
        ┌──────────┐    ┌──────────┐    ┌──────────┐
        │ 组件注册表 │    │ 模型注册表 │    │ 工具注册表 │
        │ (82组件) │    │ (硬编码)  │    │ (独立)   │
        └──────────┘    └──────────┘    └──────────┘
```

---

## 二、目标

| 目标 | 验收标准 |
|------|---------|
| 统一视图 | `CentralRegistry.list_all()` 返回所有注册中心的内容 |
| 单点注册 | 新增组件只需在一个地方注册，自动同步到统一中心 |
| 依赖拓扑 | 支持跨类型依赖（服务依赖工具、组件依赖模型）和自动排序 |
| 配置驱动 | 支持从 YAML 配置统一加载所有注册项 |

---

## 三、实施计划

### Phase 1: 桥接现有注册中心到 CentralRegistry（最小侵入）

**原则**: 不改现有注册中心的内部逻辑，只在 `register()` 末尾追加同步到 `CentralRegistry`。

**修改文件**:
1. `src/whole_brain/assembler/registry.py` — `CognitiveComponentRegistry.register()` 追加同步
2. `src/common/L4_1_models/base/model_factory.py` — `ModelRegistry.register_model()` 追加同步
3. `src/common/L4_1_models/base/registry/model_registry.py` — `register_model()` 追加同步
4. `src/common/L2_0_tools/agent/tool/registry.py` — `register()` 追加同步

**验收**: `get_central_registry().list_all()` 返回非空的服务/工具/组件/模型列表。

### Phase 2: 构建 DependencyManager 依赖拓扑管理

**新增文件**: `src/common/L3_0_base/base/registry/dependency_manager.py`

**功能**:
- 支持声明式依赖：`depends_on = ["service:xxx", "tool:yyy", "component:zzz", "model:aaa"]`
- 拓扑排序（Kahn 算法）
- 循环依赖检测
- 与 `CentralRegistry` 联动获取依赖实例

**验收**: 给定一组带依赖的组件，能正确输出启动顺序；循环依赖能检测并告警。

### Phase 3: 构建配置驱动注册入口

**新增文件**: `src/common/L3_0_base/base/registry/config_loader.py`

**功能**:
- `register_from_config(config_path)` — 从 YAML/JSON 配置统一加载
- 支持 `cognitive_matrix_assembly.yaml` 作为数据源之一
- 复用现有 `load_from_yaml` 逻辑，将结果同步到 `CentralRegistry`

**验收**: 调用 `register_from_config()` 后，`CentralRegistry` 中包含配置中定义的所有组件。

### Phase 4: 验证统一注册中心全链路

**新增文件**: `scripts/test_central_registry.py`

**验证项**:
1. 各注册中心桥接正确性
2. 依赖拓扑排序正确性
3. 配置驱动加载正确性
4. 全链路集成（system_orchestrator 通过 CentralRegistry 启动）

---

## 四、文件清单

| 类型 | 文件路径 | 操作 |
|------|---------|------|
| 现有修改 | `src/whole_brain/assembler/registry.py` | 追加同步逻辑 |
| 现有修改 | `src/common/L4_1_models/base/model_factory.py` | 追加同步逻辑 |
| 现有修改 | `src/common/L4_1_models/base/registry/model_registry.py` | 追加同步逻辑 |
| 现有修改 | `src/common/L2_0_tools/agent/tool/registry.py` | 追加同步逻辑 |
| 新增 | `src/common/L3_0_base/base/registry/dependency_manager.py` | 依赖拓扑管理 |
| 新增 | `src/common/L3_0_base/base/registry/config_loader.py` | 配置驱动入口 |
| 新增 | `scripts/test_central_registry.py` | 验证脚本 |
| 文档 | `docs/tasks/CENTRAL_REGISTRY_UNIFICATION_PLAN.md` | 本文档 |

---

## 五、风险与回滚

| 风险 | 缓解措施 |
|------|---------|
| 桥接引入循环导入 | 使用延迟导入（函数内 import）|
| CentralRegistry 成为单点瓶颈 | 保持各注册中心独立运行能力，CentralRegistry 仅作聚合视图 |
| 配置格式不兼容 | 复用现有 `cognitive_matrix_assembly.yaml` 格式，不新建格式 |

**回滚**: 各注册中心的同步逻辑为独立行，可逐行删除回滚。

---

## 六、版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0 | 2026-07-15 | 初始计划，衔接 P1/P2 完成状态 |

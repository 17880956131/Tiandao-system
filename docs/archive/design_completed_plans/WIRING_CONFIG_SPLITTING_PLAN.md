> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 统一接线编排配置文件分片方案

> **版本**: v1.0
> **日期**: 2026-07-15
> **状态**: 设计稿 · 待实施
> **定位**: 解决 wiring_groups.yaml 大文件难修改问题，按金字塔层+功能域二级分片

---

## 目录

1. [问题背景](#一问题背景)
2. [目标与原则](#二目标与原则)
3. [参考模式分析](#三参考模式分析)
4. [分片方案设计](#四分片方案设计)
5. [实施步骤](#五实施步骤)
6. [迁移计划](#六迁移计划)
7. [风险与回滚](#七风险与回滚)
8. [验证标准](#八验证标准)

---

## 一、问题背景

### 1.1 当前状态

`configs/wiring/wiring_groups.yaml` 是接线编排系统的核心配置文件，当前包含：

| 配置段 | 内容 | 行数估计 |
|--------|------|:--------:|
| operator_map | 算子映射表（transform/fuse/invoke/invoke_chain/registry） | ~30 |
| functional_groups | 功能组（感知核心/认知核心/知识核心） | ~200 |
| service_groups | 服务组（知识服务/安全服务/执行服务） | ~150 |
| module_groups | 模块组（编码器/融合器/调用器） | ~100 |
| wiring_rules | 接线规则（感知→知识、认知→执行等） | ~300 |
| **总计** | | **~780** |

### 1.2 问题清单

| 问题 | 影响 | 严重程度 |
|------|------|:--------:|
| 文件过大，单文件修改易冲突 | Git 合并困难，团队协作受阻 | 🔴 高 |
| 所有配置混在一起 | 修改感知层接线时需浏览认知层内容 | 🟡 中 |
| 加载时全量解析 | 启动耗时增加，内存占用大 | 🟡 中 |
| 冲突检测效率低 | 每次检测需扫描全部规则 | 🟡 中 |

### 1.3 触发条件

项目专项文档 [MASTER_REFACTORING_ROADMAP.md](MASTER_REFACTORING_ROADMAP.md) 明确指出：
> 结构收尾阶段需确保配置文件可维护，为 P2 内核填充阶段打下基础。

---

## 二、目标与原则

### 2.1 核心目标

1. **可维护性**：单文件不超过 500 行，修改范围可控
2. **一致性**：与项目分层架构规范保持一致
3. **兼容性**：分片后加载结果与原文件完全一致
4. **可扩展性**：新增功能域时只需新增文件，不影响现有配置

### 2.2 设计原则

| 原则 | 说明 |
|------|------|
| **单向依赖** | 分片遵循金字塔层级依赖：L2 → L4 → L5 → L6 |
| **关注点分离** | 每个分片文件只包含一个层级/功能域的配置 |
| **索引驱动** | 总纲文件通过索引声明所有子文件，支持动态加载 |
| **渐进迁移** | 支持部分迁移，未迁移内容保留在原文件中 |

---

## 三、参考模式分析

### 3.1 模式一：分层配置（configs/layers/）

**成功实践**：项目已按金字塔层拆分为独立配置文件

```
configs/layers/
├── layers.yaml              # 总纲：层级定义 + 依赖关系
├── layer1_adapters.yaml     # L0 外部依赖封装
├── layer2_definitions.yaml  # L1 纯数据定义
├── layer3_toolkit.yaml      # L2 工具函数
├── layer4_foundation.yaml   # L3 基类定义
├── layer5_engines.yaml      # L4 模块层（进一步拆分为 8 个子文件）
└── layer6_runtime.yaml      # L5 应用层
```

**关键机制**：`layer5_engines.yaml` 通过 `sub_files` 声明子文件路径

```yaml
sub_files:
  - engines_agents.yaml
  - engines_cognitive.yaml
  - engines_data.yaml
  - engines_perception.yaml
  - engines_pipelines.yaml
  - engines_safety.yaml
  - engines_system.yaml
  - engines_tools.yaml
```

### 3.2 模式二：模块注册配置（module_registry.yaml）

**当前问题**：单一文件包含 233 个模块注册，文件过大

**优点**：按功能域分组（Core Packages、Feature Assembly、MemPalace、AnySearch、PE-Field 等），逻辑清晰

### 3.3 模式三：接线索引（wiring_index.yaml）

**现有机制**：已统计 333 个胶水文件，按类型和层分类

**可借鉴**：分类统计方法可用于分片后的文件索引

---

## 四、分片方案设计

### 4.1 分片策略

**二级分片架构**：按金字塔层 → 功能域

```
configs/wiring/
├── wiring_groups.yaml           # 总纲：算子映射表 + 分组索引
├── wiring_l2_tools.yaml         # L2 工具层：连接器/加载器/转换器
├── wiring_l4_functional.yaml    # L4 模块层：感知/认知/知识核心
├── wiring_l5_service.yaml       # L5 应用层：知识服务/安全服务/执行服务
└── wiring_l6_system.yaml        # L6 业务层：C4 系统接线
```

### 4.2 各分片内容定义

#### wiring_groups.yaml（总纲）

保留全局共享内容，作为加载入口：

```yaml
version: "1.4"
description: "接线组配置总纲 — 索引驱动多文件加载"
pyramid_alignment: true

# 全局算子映射表（所有分片共享）
operator_map:
  transform: ...
  fuse: ...
  invoke: ...
  invoke_chain: ...
  registry: ...

# 分组索引 — 声明所有分片文件
groups_index:
  - path: "wiring_l2_tools.yaml"
    pyramid_layer: 2
    description: "L2 工具层接线（连接器/加载器/转换器）"
  - path: "wiring_l4_functional.yaml"
    pyramid_layer: 4
    description: "L4 模块层接线（感知/认知/知识核心）"
  - path: "wiring_l5_service.yaml"
    pyramid_layer: 5
    description: "L5 应用层接线（知识服务/安全服务/执行服务）"
  - path: "wiring_l6_system.yaml"
    pyramid_layer: 6
    description: "L6 业务层接线（C4系统）"

# 加载规则
loading_rules:
  max_lines_per_file: 500
  merge_strategy: deep_merge
  validation_enabled: true
```

#### wiring_l2_tools.yaml（L2 工具层）

```yaml
version: "1.0"
pyramid_layer: 2
description: "L2 工具层接线 — 连接器/加载器/转换器"

tool_groups:
  connectors:
    name: 连接器组
    pyramid_layer: 2
    members:
      - common.L2_0_tools.connectors.encode_instances
      - common.L2_0_tools.connectors.fuse_mean
    default_operator: invoke

  loaders:
    name: 加载器组
    pyramid_layer: 2
    members:
      - common.L2_0_tools.resource_loader
      - common.L2_0_tools.module_loader
    default_operator: invoke

  transformers:
    name: 转换器组
    pyramid_layer: 2
    members:
      - common.L2_0_tools.encoding_manager
    default_operator: transform

wiring_rules:
  - id: loader_to_connector
    source: loaders
    target: connectors
    via: invoke
    priority: 10
    intent: "加载器完成后调用连接器"
    pyramid_direction: same
```

#### wiring_l4_functional.yaml（L4 模块层）

```yaml
version: "1.0"
pyramid_layer: 4
description: "L4 模块层接线 — 感知/认知/知识核心"

functional_groups:
  perception_core:
    name: 感知核心组
    pyramid_layer: 4
    domains: [vision, audio, perception, sensory]
    members:
      - common.L4_1_models.sensory
      - common.L4_1_models.snn
    default_operator: transform

  cognition_core:
    name: 认知核心组
    pyramid_layer: 4
    domains: [cognition, reasoning, decision]
    members:
      - common.L4_1_models.cognitive
    default_operator: invoke

  knowledge_core:
    name: 知识核心组
    pyramid_layer: 4
    domains: [knowledge, memory, kg]
    members:
      - common.L4_1_models.world_model
    default_operator: invoke

wiring_rules:
  - id: perception_to_cognition
    source: perception_core
    target: cognition_core
    via: transform
    priority: 20
    intent: "感知特征 → 认知处理入口"
    pyramid_direction: up

  - id: cognition_to_knowledge
    source: cognition_core
    target: knowledge_core
    via: invoke
    priority: 30
    intent: "认知结果 → 知识存储"
    pyramid_direction: down
```

#### wiring_l5_service.yaml（L5 应用层）

```yaml
version: "1.0"
pyramid_layer: 5
description: "L5 应用层接线 — 知识服务/安全服务/执行服务"

service_groups:
  knowledge_service:
    name: 知识服务组
    pyramid_layer: 5
    members:
      - common.L5_0_core.core.search_intent_router
      - common.L5_0_core.core.kg_loader
    default_operator: invoke

  security_service:
    name: 安全服务组
    pyramid_layer: 5
    members:
      - common.L5_0_core.core.permission_validator
    default_operator: invoke

  execution_service:
    name: 执行服务组
    pyramid_layer: 5
    members:
      - common.L5_0_core.core.action_executor
    default_operator: invoke_chain

wiring_rules:
  - id: knowledge_to_execution
    source: knowledge_service
    target: execution_service
    via: invoke
    priority: 40
    intent: "知识检索结果 → 执行器"
    pyramid_direction: down

  - id: security_gate
    source: security_service
    target: [knowledge_service, execution_service]
    via: invoke
    priority: 5
    intent: "安全校验前置"
    pyramid_direction: same
```

#### wiring_l6_system.yaml（L6 业务层）

```yaml
version: "1.0"
pyramid_layer: 6
description: "L6 业务层接线 — C4 系统"

system_groups:
  tianwang:
    name: 天网系统
    pyramid_layer: 6
    members:
      - systems.tianwang.neuro
    default_operator: invoke

  tianshu:
    name: 天书系统
    pyramid_layer: 6
    members:
      - systems.tianshu.fusion
      - systems.tianshu.storage
    default_operator: invoke

  tianbing:
    name: 天兵系统
    pyramid_layer: 6
    members:
      - systems.tianbing.army
    default_operator: invoke_chain

wiring_rules:
  - id: tianshu_to_tianwang
    source: tianshu
    target: tianwang
    via: transform
    priority: 50
    intent: "天书融合结果 → 天网神经处理"
    pyramid_direction: down
```

### 4.3 加载流程

```
WiringGroupLoader.load()
    │
    ├─ 1. 读取 wiring_groups.yaml 总纲
    │     ├─ 解析 operator_map（全局缓存）
    │     └─ 读取 groups_index
    │
    ├─ 2. 按 pyramid_layer 顺序加载子文件
    │     ├─ wiring_l2_tools.yaml
    │     ├─ wiring_l4_functional.yaml
    │     ├─ wiring_l5_service.yaml
    │     └─ wiring_l6_system.yaml
    │
    ├─ 3. 深度合并所有配置
    │     ├─ tool_groups → functional_groups → service_groups → system_groups
    │     └─ wiring_rules 按 priority 排序
    │
    └─ 4. 验证合并结果
          ├─ 循环依赖检测
          ├─ 算子映射验证
          └─ pyramid_direction 校验
```

### 4.4 依赖关系图

```
┌─────────────────────────────────────────────────────────────┐
│  wiring_groups.yaml（总纲）                                   │
│  ├── operator_map（全局共享）                                 │
│  └── groups_index（索引所有分片）                              │
└─────────────────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────────┐
│                    分片文件（按层加载）                        │
│                                                             │
│  L2 工具层     L4 模块层     L5 应用层     L6 业务层          │
│  ┌─────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐       │
│  │tool_groups│ │functional│ │service_  │ │system_   │       │
│  │          │ │_groups   │ │groups    │ │groups    │       │
│  │wiring_   │ │wiring_   │ │wiring_   │ │wiring_   │       │
│  │rules     │ │rules     │ │rules     │ │rules     │       │
│  └─────────┘  └──────────┘  └──────────┘  └──────────┘       │
│          │          │          │          │                   │
│          └──────────┼──────────┼──────────┘                   │
│                     ▼          ▼                             │
│                 L2→L4      L4→L5                            │
│                 L2→L5      L5→L6                            │
└─────────────────────────────────────────────────────────────┘
```

---

## 五、实施步骤

### 5.1 步骤一：创建分片脚本

编写脚本 `scripts/split_wiring_config.py`，自动将 `wiring_groups.yaml` 按层拆分

### 5.2 步骤二：更新加载器

修改 `common.L2_0_tools.connectors.group_loader.WiringGroupLoader`：
- 支持读取 `groups_index`
- 按顺序加载子文件
- 实现深度合并逻辑

### 5.3 步骤三：执行分片

运行脚本生成所有分片文件，保留原文件作为备份

### 5.4 步骤四：验证加载

运行 `verify_integration.py` 确认分片后加载结果与原文件一致

### 5.5 步骤五：更新检测工具

修改 `scripts/detect_wiring_conflicts.py` 支持按分片检测

---

## 六、迁移计划

### 6.1 渐进式迁移策略

| 阶段 | 时间 | 内容 |
|------|------|------|
| **P0** | Day 1 | 创建分片脚本 + 更新加载器 + 执行分片 |
| **P1** | Day 2 | 验证加载正确性 + 更新冲突检测工具 |
| **P2** | Day 3 | 清理原文件冗余内容 + 团队培训 |

### 6.2 回滚方案

保留 `wiring_groups.yaml.bak` 备份文件，如需回滚：
1. 删除所有分片文件
2. 将 `.bak` 文件恢复为 `wiring_groups.yaml`
3. 恢复加载器为原版本

---

## 七、风险与回滚

### 7.1 风险清单

| 风险 | 概率 | 影响 | 缓解措施 |
|------|:----:|:----:|----------|
| 加载合并逻辑错误 | 中 | 配置丢失或错误 | 编写单元测试验证合并结果 |
| Git 历史丢失 | 低 | 追溯困难 | 保留原文件作为历史参考 |
| 团队适应期 | 中 | 初期效率下降 | 提供分片规则文档 + 培训 |

### 7.2 回滚步骤

1. 停止所有系统进程
2. 恢复加载器代码到分片前版本
3. 删除所有分片文件
4. 恢复 `wiring_groups.yaml.bak` 为 `wiring_groups.yaml`
5. 重启系统验证

---

## 八、验证标准

### 8.1 功能验证

| 验证项 | 标准 |
|--------|------|
| 加载结果一致性 | 分片后加载的配置与原文件 MD5 相同 |
| 接线规则完整性 | 所有 wiring_rules 正确合并，数量不变 |
| 算子映射有效性 | 所有规则的 `via` 字段能正确匹配 operator_map |

### 8.2 性能验证

| 验证项 | 标准 |
|--------|------|
| 加载时间 | 分片后加载时间 ≤ 原加载时间的 110% |
| 内存占用 | 分片后内存占用 ≤ 原占用的 110% |

### 8.3 集成验证

| 验证项 | 标准 |
|--------|------|
| verify_integration | ALL CHECKS PASSED |
| detect_wiring_conflicts | 无新冲突 |
| 端到端测试 | 94 组件装配成功 |

---

## 附录

### A. 相关文件索引

| 文件 | 路径 | 角色 |
|------|------|------|
| 当前接线配置 | `configs/wiring/wiring_groups.yaml` | 待分片的源文件 |
| 分层配置总纲 | `configs/layers/layers.yaml` | 参考模式 |
| L5 引擎分层 | `configs/layers/layer5_engines.yaml` | sub_files 机制参考 |
| 模块注册 | `configs/module_registry.yaml` | 功能域分组参考 |
| 加载器 | `src/common/L2_0_tools/connectors/group_loader.py` | 需修改 |
| 冲突检测 | `scripts/detect_wiring_conflicts.py` | 需更新 |
| 集成验证 | `scripts/verify_integration.py` | 验证工具 |

### B. 术语表

| 术语 | 定义 |
|------|------|
| wiring_groups | 接线组配置文件，声明功能组、服务组、模块组和接线规则 |
| operator_map | 算子映射表，将连接类型映射到具体实现 |
| pyramid_layer | 金字塔层级标识（L2-L6） |
| groups_index | 分组索引，声明所有分片文件路径 |
| deep_merge | 深度合并，递归合并嵌套字典和列表 |

---

**文档结束**

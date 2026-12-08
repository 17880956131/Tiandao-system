> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 接线配置组件组织专项设计（组合组 + 下沉声明）

> 版本：v1.0  
> 日期：2026-07-11  
> 状态：✅ 已完成（2026-07-12）  
> 载体：`configs/wiring/wiring_groups.yaml`（在现有文件中扩展，不新建文件）  
> **关联文档**:
> - [WIRING_ORCHESTRATION_SYSTEM.md](WIRING_ORCHESTRATION_SYSTEM.md) — 接线编排系统规范
> - [WIRING_PYRAMID_ALIGNMENT.md](WIRING_PYRAMID_ALIGNMENT.md) — 接线配置与金字塔架构匹配
> - [NEW_MODULE_COMPONENT_GUIDELINES.md](NEW_MODULE_COMPONENT_GUIDELINES.md) — 新建模块/组件判断流程与检查清单

---

## 一、背景与目标

### 1.1 现状

当前 `wiring_groups.yaml` 已有 7 个分组维度：

| 维度 | 数量 | 说明 |
|------|:---:|------|
| functional_groups | 3 | 功能核心组（感知/认知/知识） |
| service_groups | 6 | 服务编排组（知识/安全/执行/感知/监控/基础设施） |
| module_groups | 5 | 算子模块组（编码器/融合器/调用器/流水线/注册表） |
| algorithm_groups | 3 | 算法组（注意力/融合/编码） |
| component_groups | 3 | 组件组（编码器/处理器/存储） |
| business_groups | 2 | 业务流水线组（感知/认知） |
| tool_integrations | 8 | 工具集成配置 |

**问题**：这些组是"扁平"的，缺少两个关键能力：

1. **组合能力**：无法把多个功能组/服务组/工具集打包成更大的"能力单元"，wiring_rules 只能引用单个组
2. **下沉可追溯**：通用部件下沉（Phase 3/4 已完成 200+ 文件）的成果散落在各批次记录中，没有统一的配置化清单，无法从接线配置直接看到哪些部件可下沉、已下沉、为什么跳过

### 1.2 目标

在 **不新建配置文件、不改变现有分组维度** 的前提下，在 `wiring_groups.yaml` 中新增两个段：

1. **`composition_groups`（组合组）** — 把已有组/集成组合成更大的能力单元，wiring_rules 可直接引用组合组
2. **`sinking_declarations`（下沉声明）** — 显式声明哪些模块的哪些部件可下沉，记录状态（已完成/待执行/跳过），配合扫描脚本辅助识别

### 1.3 设计原则

- **不新建文件**：全部在 `wiring_groups.yaml` 中扩展，单一真相源
- **不改变现有结构**：已有 7 个分组维度 + wiring_rules 完全保持不变
- **引用而非重复**：组合组引用已有组名，不重复声明成员
- **可追溯**：下沉声明记录每个部件的来源、目标、状态、理由
- **半自动**：扫描脚本识别候选，人工确认后写入配置

---

## 二、composition_groups（组合组）设计

### 2.1 数据结构

```yaml
composition_groups:

  <组合名>:
    name: <中文名>
    chinese: <中文简称>
    pyramid_layer: <1-6>          # 金字塔层级
    description: <描述>
    brain_analogy: <脑区类比>     # 可选
    combines:                     # 组合内容（顺序 = 激活顺序）
      - group: <functional_group 或 service_group 名>
      - integration: <tool_integration 名>
      - composition: <其他组合组名>  # 支持嵌套组合
    entry_point: <入口组名>       # 可选，对外暴露的入口
    exit_point: <出口组名>        # 可选，对外暴露的出口
    default_operator: <算子组名>  # 可选，默认算子
```

### 2.2 初始组合组清单

首批定义 5 个组合组，覆盖核心能力域：

| 组合组 | 包含内容 | 层级 | 定位 |
|--------|----------|:---:|------|
| cognitive_capability | perception_core + knowledge_core + cognition_core + shannon | L5 | 感知→知识→认知 完整认知链路 |
| execution_capability | execution_service + security_service + mano | L5 | 认知决策→安全约束→任务执行 |
| evolution_capability | evolution + introspect + self_improvement | L4 | 进化引擎+自省+自完善 |
| research_toolkit | shannon + meme + simulation + llama | L4 | 研究工具集（编排+模因+仿真+图计算） |
| infra_support | infra_service + micro + opencli + streaming | L2 | 基础设施支持组 |

### 2.3 与 wiring_rules 的集成

wiring_rules 的 source/target 可以直接引用组合组名：

```yaml
wiring_rules:
  - id: cognitive_to_execution_composite
    source: cognitive_capability       # ← 组合组
    target: execution_capability       # ← 组合组
    via: invoke_chain
    priority: 30
    intent: "认知能力包 → 执行能力包（端到端认知执行链路）"
    pyramid_direction: same
```

Loader 解析时自动展开组合组为其包含的所有组，按 priority 排序后执行。

### 2.4 Loader 扩展

现有 `WiringGroupLoader` 新增方法：

```python
class WiringGroupLoader:
    def load_composition_groups(self) -> Dict[str, CompositionGroup]:
        """解析 composition_groups 段"""

    def activate_composition(self, name: str) -> Dict[str, Any]:
        """激活组合组 = 按顺序激活其包含的所有组+集成"""

    def get_composition(self, name: str) -> Optional[CompositionGroup]:
        """获取组合组定义"""

    def expand_groups(self, group_names: List[str]) -> List[str]:
        """展开：如果组名是组合组，递归展开为原子组列表"""
```

### 2.5 与 ToolIntegrationLoader 的协作

组合组中 `integration:` 类型的成员，激活时委托给 `ToolIntegrationLoader.activate()`：

```python
def activate_composition(self, name: str):
    comp = self.get_composition(name)
    results = {}
    for item in comp.combines:
        if "group" in item:
            results[item["group"]] = self._activate_group(item["group"])
        elif "integration" in item:
            from .tool_integration import get_tool_integration_loader
            results[item["integration"]] = get_tool_integration_loader().activate(item["integration"])
    return results
```

---

## 三、sinking_declarations（下沉声明）设计

### 3.1 数据结构

```yaml
sinking_declarations:

  - module: <模块路径>               # 如 common.L4_0_engines.evolution.variants.pipeline
    source_file: <源文件相对路径>     # 可选，便于定位
    last_scanned: <YYYY-MM-DD>
    candidates:
      - type: dataclass | enum | pure_function | mixin_class
        names: [<类名/函数名>, ...]
        target_layer: L1 | L2 | L3   # 目标金字塔层级
        target_path: <目标模块路径>   # 如下沉到的 types 文件
        status: done | pending | skip
        reason: <理由>               # skip 状态必填
        migrated_at: <YYYY-MM-DD>    # done 状态建议填
```

### 3.2 状态定义

| 状态 | 含义 |
|------|------|
| `done` | 已完成下沉，目标文件已创建，源文件改 re-export 桥接 |
| `pending` | 候选已确认，待执行下沉 |
| `skip` | 跳过下沉，必须附理由（与业务耦合/含 __post_init__/价值低等） |

### 3.3 初始数据填充

首批填入 Phase 3 已完成的 54 个文件下沉记录（取代表性条目）+ 当前待办 + 已跳过的候选。

**已完成的代表性条目**（来自 Phase 3）：
- evolution_types → L1（MutationCategory/StrategyMode/EvolutionPhase + 3个dataclass）
- cognitive_mode → L1
- permission_levels → L1
- stc_task_types → L1
- decision_types → L1
- orchestrator_report → L1
- kg_open_types → L1
- output_types → L1
- vision shape/frame/attention 系列 → L1
- ... 等 54 个文件

**待执行条目**：
- coordinator.py 的 3 个 dataclass → L1
- aligner.py 的 dataclass → L1（如符合条件）

**跳过条目**：
- anysearch_adapter.py 的 dataclass（含业务逻辑）
- snapshot_manager.py 的 dataclass（与管理器耦合）
- ...

### 3.4 扫描脚本

新建 `scripts/scan_sinking_candidates.py`：

**功能**：
1. 扫描所有 L4/L5 .py 文件中的 dataclass/Enum/纯函数
2. 识别"纯类型"候选（无 `__post_init__`、无业务方法、无外部状态依赖）
3. 对比 `sinking_declarations` 已有条目
4. 输出新增候选清单（按模块分组，附带建议目标层）
5. 生成待确认的 sinking_declarations 补丁

**候选判定规则**：

| 类型 | 判定条件 | 建议目标层 |
|------|----------|:---:|
| dataclass | 仅含字段 + `__init__` + 自动生成方法，无自定义方法 | L1 |
| Enum | 纯枚举，无自定义方法 | L1 |
| pure_function | 无副作用、无全局状态引用、仅依赖输入参数 | L2 |
| mixin/interface | 仅声明接口，无实现 | L3 |

### 3.5 与金字塔治理的关系

下沉声明是 **配置化的金字塔治理记录**：
- Phase 1/2/3 的成果可回溯到 sinking_declarations
- 新增下沉候选通过扫描脚本识别
- 每个部件的下沉状态一目了然
- 与 `WIRING_PYRAMID_ALIGNMENT.md` 联动

---

## 四、与现有文档的联动

需要更新以下文档：

| 文档 | 更新内容 |
|------|----------|
| [PROJECT_DASHBOARD.md](../tasks/PROJECT_DASHBOARD.md) | 架构里程碑新增「接线配置组合化 + 下沉声明」条目 |
| [WIRING_AB_DUAL_TRACK_OPTIMIZATION.md](WIRING_AB_DUAL_TRACK_OPTIMIZATION.md) | 新增「组合组 + 下沉声明」章节，作为 AB 双轨降解的下一阶段 |
| [WIRING_DASHBOARD.md](../wiring_diagrams/WIRING_DASHBOARD.md) | 顶部更新组合组统计 + 下沉声明统计 |
| [WIRING_PYRAMID_ALIGNMENT.md](WIRING_PYRAMID_ALIGNMENT.md) | 新增「下沉声明配置化」章节，说明配置驱动的下沉机制 |
| [CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md](CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md) | 新增「组合组」章节，说明治理规则扩展 |

---

## 五、实施计划

### 阶段一：配置文件扩展（低风险）

1. `wiring_groups.yaml` 新增 `composition_groups` 段（5 个初始组合组）
2. `wiring_groups.yaml` 新增 `sinking_declarations` 段（填入 Phase 3 代表性条目 + 待办 + 跳过）
3. wiring_rules 新增 2-3 条组合组级别的规则作为示范

### 阶段二：Loader 扩展（中风险）

1. `WiringGroupLoader` 新增 `load_composition_groups()` 方法
2. 新增 `activate_composition()` 方法（含 ToolIntegrationLoader 协作）
3. 新增 `expand_groups()` 方法（组合组递归展开）

### 阶段三：扫描脚本（低风险）

1. 新建 `scripts/scan_sinking_candidates.py`
2. 实现 dataclass/Enum/纯函数识别
3. 实现与 sinking_declarations 的对比
4. 生成候选报告

### 阶段四：文档联动 + 验证

1. 更新 5 份相关文档
2. CI 验证（导入健康率 + 集成验证 + 反向依赖）
3. 组合组激活测试

---

## 六、风险与缓解

| 风险 | 概率 | 影响 | 缓解措施 |
|------|:---:|:---:|----------|
| 组合组递归展开导致循环 | 低 | 高 | Loader 增加循环检测，超过最大深度报错 |
| 下沉声明与实际代码不同步 | 中 | 中 | CI 中增加验证步骤，扫描 done 状态的条目并验证目标文件存在 |
| 组合组激活顺序混乱 | 中 | 中 | combines 列表顺序 = 激活顺序，priority 字段控制跨组顺序 |
| 扫描脚本误报率高 | 中 | 低 | 候选判定规则保守，宁可漏报不误报，人工确认后写入 |

---

## 七、成功标准

1. **配置完备**：wiring_groups.yaml 新增两个段，结构清晰，注释完善
2. **组合可用**：至少 3 个组合组可正常激活，覆盖 80% 以上的工具集成
3. **下沉可追溯**：Phase 3 的 54 个下沉文件中，代表性条目在 sinking_declarations 中有记录
4. **扫描有效**：扫描脚本能够识别至少 10 个新的下沉候选
5. **CI 通过**：导入健康率 ≥ 99%，反向依赖 0，集成验证通过

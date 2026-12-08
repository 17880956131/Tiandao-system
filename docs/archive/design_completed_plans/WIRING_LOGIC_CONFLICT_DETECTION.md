> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 接线逻辑进程冲突检测机制

> **版本**: v1.0.0
> **日期**: 2026-07-08
> **状态**: 🟢 检测引擎完成 + CRITICAL 冲突修复 + 优先级机制建立
> **关联文档**:
> - [CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md](CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md) — 连接治理总纲
> - [WIRING_AB_DUAL_TRACK_OPTIMIZATION.md](WIRING_AB_DUAL_TRACK_OPTIMIZATION.md) — A/B 双轨治理
> - 权威接线配置：`configs/wiring/wiring_groups.yaml`
> - 检测工具：`scripts/detect_wiring_conflicts.py`
> - 加载器：`src/common/L2_0_tools/connectors/group_loader.py`

---

## 零、核心问题：懒加载与动态激活的隐藏冲突

**问题背景**：

懒加载（Lazy Loading）本质是将资源的初始化/加载推迟到真正需要使用的那一刻，而不是在模块导入时立即执行。在 `wiring_groups.yaml` 配置驱动接线中，动态激活（按配置规则在运行时连接组件）同样具有延迟特性。

**关键洞察**：

> 配置驱动的接线图和懒加载机制，虽然减少了启动时间和硬编码，但**隐藏了逻辑进程冲突**——这些冲突不会在导入时报错，而是延迟到运行时才暴露。

**典型隐患**：

| 隐患类型 | 表现 | 何时暴露 |
|----------|------|----------|
| 循环依赖 | 接线规则形成有向环 | 运行时死锁 |
| 路径分叉 | 同一 source→target 多条路径 | 重复处理 |
| 资源竞争 | 共享组件并发访问 | 数据冲突 |
| 优先级冲突 | 多规则同时激活顺序不明 | 执行混乱 |
| 注册表冲突 | 多工具共用同一 registry_factory | 注册覆盖 |

---

## 一、检测框架设计

### 1.1 六大检测维度

| # | 检测维度 | 严重性 | 检测方法 |
|---|----------|--------|----------|
| 1 | **循环依赖检测** | CRITICAL | 有向图 DFS 深度遍历找环 |
| 2 | **路径分叉检测** | WARNING | 同一 source→target 计数 |
| 3 | **算子冲突检测** | INFO | 同算子不同 method_convention |
| 4 | **资源竞争检测** | INFO/WARNING | 共享组件计数 |
| 5 | **优先级冲突检测** | WARNING | 多规则指向同一目标 |
| 6 | **懒加载冲突检测** | INFO | `__getattr__` 模式计数 |

### 1.2 冲突严重性分级

| 级别 | 含义 | 处置要求 |
|------|------|----------|
| **CRITICAL** | 会导致运行时死锁或崩溃 | 必须立即修复 |
| **WARNING** | 会导致数据不一致或执行混乱 | 建议修复 |
| **INFO** | 设计观察点，非缺陷 | 评估是否需要优化 |

---

## 二、检测工具使用

### 2.1 运行检测

```bash
# 全量检测
python scripts/detect_wiring_conflicts.py

# CI 集成（CRITICAL > 0 则退出 1）
python scripts/detect_wiring_conflicts.py && echo "OK" || echo "FAIL"
```

### 2.2 输出报告示例

```
================================================================================
  进程逻辑冲突检测报告
================================================================================

[摘要]
  总冲突数: 4
  CRITICAL: 0
  WARNING:  1
  INFO:     3

[接线图]
  perception → cognition, knowledge
  knowledge → cognition
  cognition → execution, security
  security → execution
  monitoring → cognition, execution, knowledge, perception, security
  infra → cognition, execution, knowledge, monitoring, perception, security

[冲突详情]
  [1] [INFO] 算子歧义
     规则: knowledge_to_cognition,perception_to_cognition
     源:   operator_map
     目标: fuse
     详情: 算子组 'fuse' 用于多种意图
     建议: 评估是否需要拆分算子组
     ...
```

---

## 三、智能路由与七维分组体系

### 3.1 七维分组架构

配置驱动从二维（功能组 + 模块组）扩展为九维分组体系：

| 维度 | 分组类型 | 聚合维度 | 示例 |
|------|----------|----------|------|
| 1 | **functional_groups** | 业务能力 | perception、cognition、security |
| 2 | **module_groups** | 连接类型 | transform、fuse、invoke、registry |
| 3 | **algorithm_groups** | 算法范式 | attention、fusion、encoding |
| 4 | **component_groups** | 组件类型 | encoders、processors、storages |
| 5 | **business_groups** | 业务流程 | perception_pipeline、cognition_pipeline |
| 6 | **system_groups** | 系统边界 | tianwang_system、tianshu_system |
| 7 | **definition_groups** | 类型定义 | types、enums、constants |
| 8 | **tool_groups** | 工具类型 | connectors、loaders、converters |
| 9 | **class_groups** | 类层次 | base_classes、mixins、interfaces |

### 3.2 智能路由 API

```python
from common.L2_0_tools.connectors.group_loader import get_wiring_group_loader

loader = get_wiring_group_loader()

# 查询指定分组
algorithm = loader.get_group("algorithm_groups", "attention")

# 列出所有分组
all_groups = loader.list_groups()

# 反向查找：成员属于哪些分组
belongs = loader.find_group_by_member("common.L4_1_models.matrix")
# 返回: [("algorithm_groups", "fusion"), ("component_groups", "processors")]

# 智能路由：自动生成最优接线规则
rule = loader.smart_route(
    source="perception",
    target_group_type="algorithm_groups",
    target_group_name="attention",
    intent="感知特征 → 注意力处理"
)
# 返回: WiringRule(id="route_perception_to_attention", ...)
```

### 3.3 跨组共享检测

冲突检测工具新增 **跨组共享** 检测维度：

```
[WARNING] 跨组共享
  组件 'common.L4_1_models.matrix' 跨 2 种分组类型共享:
    ['algorithm_groups', 'component_groups']
  建议: 考虑按层级隔离（算法组→组件组→业务组→系统组）
```

**分层隔离原则**：
- 算法组（底层）→ 组件组 → 业务组 → 系统组（顶层）
- 同一组件应尽量少跨层共享
- 跨层共享时，上层通过 `smart_route` 向下层路由

---

## 四、已修复的冲突案例

### 3.1 循环依赖修复（CRITICAL）

**问题**：`security_coalition` 规则 source=security, target=security，形成自引用循环。

**修复**：
```yaml
# 修复前
- id: security_coalition
  source: security
  target: security
  via: invoke
  intent: "防御/攻击/规则/隔离/清洗 组内协同"

# 修复后
- id: security_coalition
  source: security
  target: execution
  via: invoke
  priority: 35
  intent: "安全约束 → 执行控制（组内协同通过内部路由）"
```

**原理**：组内协同通过 `invoke_component` 内部路由实现，不需要显式自引用。

### 3.2 优先级冲突修复（WARNING）

**问题**：多个目标（cognition、execution、security、knowledge）同时接收多条规则输入，执行顺序不明确。

**修复**：所有接线规则新增 `priority` 字段：

```yaml
wiring_rules:
  - id: infra_serve_all
    priority: 0      # 最先执行（基础设施）
  - id: perception_to_knowledge
    priority: 10     # 感知→知识
  - id: perception_to_cognition
    priority: 15     # 感知→认知（直接路径）
  - id: knowledge_to_cognition
    priority: 20     # 知识→认知
  - id: cognition_to_security
    priority: 25     # 认知→安全
  - id: cognition_to_execution
    priority: 30     # 认知→执行
  - id: security_coalition
    priority: 35     # 安全→执行
  - id: monitoring_observe_all
    priority: 100    # 最后执行（监控横切）
```

**优先级规则**：
- 数值越小越先执行
- 默认值 50（未声明时）
- 0 = 基础设施优先
- 100 = 监控/清理最后

---

## 四、剩余观察点（INFO 级）

### 4.1 注册表冲突

**现象**：5 个工具集成（shannon、micro、meme、llama、mano）共用同一 `get_default_registry`。

**评估**：这是**设计意图**，共享注册表允许工具之间互相发现。若需要隔离，可在工厂方法中返回独立实例。

**建议**：保持现状，或添加命名空间隔离（如 `get_shannon_registry`）。

### 4.2 算子歧义

**现象**：`fuse` 算子用于"知识向量融合"和"感知特征融合"两种意图；`invoke` 算子用于"安全检查"、"组内协同"、"监控横切"三种意图。

**评估**：这是**算子复用的设计优势**，同一算子可用于多种场景。

**建议**：保持现状，意图差异通过 `intent` 字段描述。

### 4.3 懒加载膨胀

**现象**：全仓发现 96 处 `__getattr__` 懒加载模式。

**评估**：这是**金字塔沉积架构的标准模式**，符合 PEP 562 规范。

**建议**：
- 保持现状，懒加载是架构设计的一部分
- 可建立统一懒加载框架（可选优化）

---

## 五、未来演进建议

### 5.1 定期检测集成

将 `detect_wiring_conflicts.py` 加入 CI 流程：

```yaml
# .github/workflows/architecture-check.yml
- name: Wiring Conflict Detection
  run: python scripts/detect_wiring_conflicts.py
```

### 5.2 优先级机制扩展

当前优先级是静态声明，未来可扩展为：

1. **动态优先级**：根据运行时状态调整执行顺序
2. **条件优先级**：添加 `condition` 字段，满足条件时才激活
3. **权重融合**：多输入时按权重比例融合

### 5.3 冲突自动修复

检测工具可扩展自动修复建议：

```python
# 未来扩展
def auto_fix_cycle(conflict: Conflict) -> str:
    """自动生成循环依赖修复建议"""
    return f"""
建议将 {conflict.source} → {conflict.target} 改为:
  source: {conflict.source}
  target: execution  # 或其他中介组件
  priority: {suggest_priority(conflict)}
"""
```

---

## 五、金字塔架构匹配检测

### 5.1 金字塔层级定义

接线配置必须与金字塔沉积架构对齐，所有分组必须声明 `pyramid_layer` 字段：

| 层级 | 名称 | 含义 | 分组类型 |
|------|------|------|----------|
| L0 | 外部依赖层 | 第三方库 | - |
| L1 | 定义层 | 接口/类型/常量 | definition_groups |
| L2 | 工具层 | 通用工具函数 | tool_groups |
| L3 | 基类层 | 基础框架类 | class_groups(base/interfaces) |
| L4 | 模块层 | 核心算法模型 | functional_groups/algorithm_groups/component_groups/business_groups |
| L5 | 应用层 | 服务编排 | service_groups |
| L6 | 业务层 | 系统入口 | system_groups |

### 5.2 四大金字塔冲突检测维度

| # | 检测维度 | 严重性 | 说明 |
|---|----------|--------|------|
| 1 | 未声明层级 | WARNING | 分组缺少 pyramid_layer 字段 |
| 2 | 成员越界 | WARNING/INFO | 超过分组层级>1层→WARNING；恰好1层→INFO（编排层承上启下） |
| 3 | 跨层分组 | WARNING/INFO | 成员层级跨度>3→WARNING；跨度2-3→INFO（多维度视图） |
| 4 | 纵向反向依赖 | CRITICAL | wiring_rules 中 source 层级 < target 层级 |

### 5.3 接线方向约束

wiring_rules 必须遵守单向依赖规则：

| 方向 | 允许 | 说明 |
|------|------|------|
| down（高层→低层） | ✅ | L5→L4、L4→L3 等，正常依赖 |
| same（同层） | ✅ | 同层级内协同 |
| up（低层→高层） | ❌ | 纵向反向依赖，禁止 |

### 5.4 检测命令

```bash
# 仅检测金字塔冲突
python scripts/detect_wiring_conflicts.py --type pyramid

# 全量检测（包含金字塔冲突）
python scripts/detect_wiring_conflicts.py

# 方向校验 API
python -c "
from common.L2_0_tools.connectors.group_loader import GroupLoader
loader = GroupLoader()
result = loader.validate_pyramid_direction()
print(f'方向校验: {result[\"ok\"]}')
if result['errors']:
    for e in result['errors']:
        print(f'  ❌ {e}')
"
```

---

## 六、规则更新

### 6.1 新增规则 M（接线逻辑冲突检测）

> 详见 `AGENT_RULES.md` 规则 M 章节

**核心约束**：

```
❌ 接线规则形成循环依赖（source→target 有环）
❌ 多规则指向同一目标未声明优先级
❌ 共享组件未评估并发访问风险
✅ 每次修改 wiring_groups.yaml 后运行 detect_wiring_conflicts.py
✅ CRITICAL 级冲突必须立即修复
✅ 新增规则必须声明 priority 字段
```

### 6.2 检测命令速查

```bash
# 🔴 每次修改接线配置后必跑
python scripts/detect_wiring_conflicts.py

# 🔴 CI 检查（CRITICAL > 0 则失败）
python scripts/detect_wiring_conflicts.py --strict

# 🟡 查看接线图拓扑
python scripts/detect_wiring_conflicts.py --graph

# 🟡 只检测循环依赖
python scripts/detect_wiring_conflicts.py --type cycle

# 🔴 金字塔架构匹配检测
python scripts/detect_wiring_conflicts.py --type pyramid
```

---

## 七、版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.1.0 | 2026-07-08 | 新增金字塔架构匹配检测：四大检测维度（未声明层级/成员越界/跨层分组/纵向反向依赖）；--type pyramid 过滤；group_loader.py 新增金字塔 API；修复3处成员越界冲突；0处纵向反向依赖 |
| v1.0.0 | 2026-07-08 | 初始版本：检测引擎完成 + CRITICAL 修复 + 优先级机制建立 |

---

**记住：配置驱动的接线图不是"写完就生效"，需要通过检测引擎验证隐藏冲突，确保运行时安全。**
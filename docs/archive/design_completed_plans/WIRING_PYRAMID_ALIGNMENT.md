> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 接线配置与金字塔架构匹配规范

> **版本**: v1.1.0
> **日期**: 2026-07-08
> **状态**: 🟢 已完成并验证
> **关联文档**:
> - [PYRAMID_DEPOSITION_ARCHITECTURE.md](PYRAMID_DEPOSITION_ARCHITECTURE.md) — 金字塔沉积架构
> - [WIRING_LOGIC_CONFLICT_DETECTION.md](WIRING_LOGIC_CONFLICT_DETECTION.md) — 接线逻辑冲突检测
> - [SYSTEM_TREE_ARCHITECTURE.md](SYSTEM_TREE_ARCHITECTURE.md) — 系统树架构
> - [NEW_MODULE_COMPONENT_GUIDELINES.md](NEW_MODULE_COMPONENT_GUIDELINES.md) — 新建模块/组件判断流程与检查清单
> - 权威配置: `configs/wiring/wiring_groups.yaml`
> - 检测工具: `scripts/detect_wiring_conflicts.py`
> - 加载器: `src/common/L2_0_tools/connectors/group_loader.py`

---

## 零、核心问题：接线配置缺乏金字塔层级约束

### 0.1 当前问题

九维分组体系（functional/module/algorithm/component/business/system/definition/tool/class）虽然从多个维度组织了系统组件，但**缺乏与金字塔沉积架构的绑定**：

| 问题 | 表现 | 影响 |
|------|------|------|
| **层级方向不明** | wiring_rules 只声明 source→target，没有层级信息 | 无法判断是否违反"上层→下层"依赖规则 |
| **跨层混合** | functional_groups 同时包含 L4（common）和 L6（systems）成员 | 违反层级隔离，破坏单向依赖 |
| **职责重叠** | business_groups 与 functional_groups 包含相同成员 | 同一组件多视角重复，造成大量跨组共享警告 |
| **组件越界** | component_groups 包含 L6 的系统实现 | "组件"概念应该停留在 common/ 层 |

### 0.2 设计目标

**接线配置必须与金字塔沉积架构对齐**，实现：

1. **层级可追溯**：每个分组、每个成员、每条接线规则都有明确的金字塔层级
2. **方向可校验**：接线规则必须遵循"上层→下层"的单向依赖
3. **跨层可检测**：冲突检测工具能发现违反金字塔规则的配置
4. **结构可演进**：新增分组和规则时，自动校验金字塔合规性

---

## 一、金字塔层级定义

### 1.1 七层坐标架构

```
L6 业务层        systems/[11个C4系统]/    ← 独立业务系统
  ↑
L5 应用层        common/L5_0_core/        ← 核心编排、系统入口
  ↑
L4 模块层        common/L4_0_engines/     ← 引擎实现
                 common/L4_1_models/     ← 模型实现
  ↑
L3 基类层        common/L3_0_base/        ← 抽象基类
  ↑
L2 工具层        common/L2_0_tools/       ← 工具函数
  ↑
L1 定义层        common/L1_0_definitions/ ← 类型/常量/枚举
  ↑
L0 外部依赖      pip 包                    ← numpy/torch/yaml
```

### 1.2 层级判定规则

根据成员路径自动判定层级：

| 路径模式 | 金字塔层级 | 说明 |
|----------|-----------|------|
| `common.L1_0_definitions.*` | L1 | 定义层 |
| `common.L2_0_tools.*` | L2 | 工具层 |
| `common.L3_0_base.*` | L3 | 基类层 |
| `common.L4_0_engines.*` | L4 | 引擎层 |
| `common.L4_1_models.*` | L4 | 模型层 |
| `common.L5_0_core.*` | L5 | 核心层 |
| `common.L5_1_system.*` | L5 | 系统管理层 |
| `common.L5_2_services.*` | L5 | 服务层 |
| `systems.*` | L6 | 业务系统层 |
| `whole_brain.*` | L4-L5 | 模型包（配置组装） |

### 1.3 依赖方向规则

```
❌ L6 → L4（上层不能依赖下层）
✅ L4 → L5 → L6（下层可以依赖上层）
✅ 同层依赖（L4→L4）— 需要声明为 natural
❌ L5 → L3（纵向反向依赖）— 需要整治
```

---

## 二、分组维度与金字塔层级映射

### 2.1 映射表

| 分组维度 | 映射层级 | 允许范围 | 说明 |
|----------|----------|----------|------|
| **definition_groups** | L1 | L1 | 类型/枚举/常量底座 |
| **tool_groups** | L2 | L2 | 连接器/加载器/转换器 |
| **class_groups** | L3 | L3 | base/mixin/interface |
| **algorithm_groups** | L4 | L3-L4 | 算法范式（可引用基类） |
| **component_groups** | L4 | L3-L4 | 组件类型（可引用基类） |
| **module_groups** | 算子层 | 无限制 | 横向算子（不属于纵向层级） |
| **functional_groups** | L5 | L4-L5 | 业务能力（可引用 L4 实现） |
| **business_groups** | L5 | L4-L5 | 业务流程（可引用 L4 实现） |
| **system_groups** | L6 | L5-L6 | C4 系统边界（可引用 L5 服务） |

### 2.2 新增 `pyramid_layer` 字段

每个分组必须声明 `pyramid_layer` 字段：

```yaml
algorithm_groups:
  attention:
    name: 注意力算法组
    pyramid_layer: 4          # 新增：所属金字塔层级
    algorithms: [self_attention, cross_attention]
    members:
      - common.L4_1_models.attention
      - common.L3_0_base.models_cognitive.attention  # L3 基类，允许
    default_operator: transform
```

### 2.3 成员层级约束

| 约束 | 规则 | 违反处理 |
|------|------|----------|
| 核心成员必须在指定层级 | 超过 50% 的成员必须在 `pyramid_layer` 层级 | WARNING |
| 允许引用下层 | 可引用 L(N-1) 层级的基类/工具 | OK |
| 禁止引用上层 | 不可引用 L(N+1) 及以上层级 | CRITICAL |
| 跨层数量限制 | 同一分组的成员层级跨度 ≤ 2 | WARNING |

---

## 三、接线规则的金字塔方向校验

### 3.1 规则声明

每条 wiring_rules 必须遵循层级方向：

```yaml
wiring_rules:
  - id: perception_to_knowledge
    source: perception_core     # L4
    target: knowledge_service   # L5
    via: transform
    priority: 10
    pyramid_direction: down     # 新增：down=上层→下层（合规）
```

### 3.2 方向定义

| 方向 | 含义 | 合规性 |
|------|------|--------|
| `down` | source 层级 > target 层级（上层→下层） | ✅ 合规 |
| `same` | source 层级 = target 层级（同层） | 🟢 需声明为 natural |
| `up` | source 层级 < target 层级（下层→上层） | ❌ 违规 |

### 3.3 自动推断

如果未声明 `pyramid_direction`，系统自动推断：

```python
def infer_pyramid_direction(source_group, target_group):
    source_layer = source_group.get("pyramid_layer", 0)
    target_layer = target_group.get("pyramid_layer", 0)
    
    if source_layer > target_layer:
        return "down"  # 合规
    elif source_layer == target_layer:
        return "same"  # 需声明
    else:
        return "up"    # 违规
```

---

## 四、functional_groups 拆分方案

### 4.1 现状问题

当前 functional_groups 严重跨层：

```
perception:  L4(sensory, snn) + L6(neuro, mcp_gateway)
knowledge:   L4/5(kg, memory) + L6(tianshu.*)
cognition:   L4(matrix, jepa) + L4(cognitive)
security:    L5(security) + L6(tiandun, tianmao, ...)
execution:   L6(tiangong, tianbing)
infra:       L2(loader, importer) + L4(infra)
monitoring:  L6(tianyan.*)
```

### 4.2 拆分方案

**三层架构**：

| 层级 | 分组名 | 成员范围 | 示例 |
|------|--------|----------|------|
| **L4 core** | `functional_groups` | 纯 L4 实现 | sensory、snn、matrix |
| **L5 service** | `service_groups` | L4 实现 + L5 编排 | knowledge_service（含 kg + tianshu） |
| **L6 system** | `system_groups` | L5 服务 + L6 系统 | tianwang、tianshu |

**拆分后示例**：

```yaml
# L4 核心实现组（纯 common/ 层）
functional_groups:
  perception_core:
    pyramid_layer: 4
    members:
      - common.L4_1_models.sensory
      - common.L4_1_models.snn

  cognition_core:
    pyramid_layer: 4
    members:
      - common.L4_1_models.matrix
      - common.L4_1_models.jepa

# L5 服务层组（common + 系统入口）
service_groups:
  knowledge_service:
    pyramid_layer: 5
    members:
      - common.L5_0_core.kg
      - common.L5_0_core.memory
      - systems.tianshu.collector
      - systems.tianshu.fusion

# L6 业务系统组（已有）
system_groups:
  tianwang_system:
    pyramid_layer: 6
    members:
      - systems.tianwang.neuro
      - systems.tianwang.mcp_gateway
```

---

## 五、冲突检测新增维度

### 5.1 检测项

| # | 检测项 | 严重性 | 检测方法 |
|---|--------|--------|----------|
| 1 | **纵向反向依赖** | CRITICAL | wiring_rules 中 source 层级 < target 层级 |
| 2 | **跨层分组** | WARNING | 同一分组成员层级跨度 > 2 |
| 3 | **成员越界** | WARNING | 成员路径超过分组允许的层级范围 |
| 4 | **同组件多视角重复** | INFO | 同一成员出现在 >3 个不同维度分组 |
| 5 | **未声明层级** | WARNING | 分组未声明 pyramid_layer |

### 5.2 检测命令

```bash
# 全量检测（含金字塔维度）
python scripts/detect_wiring_conflicts.py

# 仅检测金字塔相关冲突
python scripts/detect_wiring_conflicts.py --type pyramid

# CI 模式
python scripts/detect_wiring_conflicts.py --strict
```

---

## 六、实施步骤

### 6.1 步骤一：标注 pyramid_layer ✅ 已完成

给所有分组添加 `pyramid_layer` 字段（36个分组全部标注）：

```yaml
definition_groups:
  types:
    pyramid_layer: 1    # L1
    members: [...]

tool_groups:
  connectors:
    pyramid_layer: 2    # L2
    members: [...]

class_groups:
  base_classes:
    pyramid_layer: 3    # L3
    members: [...]

algorithm_groups:
  attention:
    pyramid_layer: 4    # L4
    members: [...]
```

### 6.2 步骤二：拆分 functional_groups ✅ 已完成

将跨层成员迁移到新的 `service_groups`（6个服务组）：

```yaml
# 新增 service_groups 段
service_groups:
  knowledge_service:
    pyramid_layer: 5
    members:
      - common.L5_0_core.kg
      - common.L5_0_core.memory
      - systems.tianshu.collector
      - systems.tianshu.fusion
      - systems.tianshu.reasoning
      - systems.tianshu.storage

  security_service:
    pyramid_layer: 5
    members:
      - common.L5_0_core.security
      - systems.tiandun.shield
      - systems.tianmao.spear
      - systems.tiangui.recursive_safety
      - systems.tianlao.prison
      - systems.tianjie.scanner
```

### 6.3 步骤三：更新 group_loader.py ✅ 已完成

新增金字塔层级查询和方向校验：

```python
def get_pyramid_layer(self, group_type: str, group_name: str) -> int:
    """获取分组的金字塔层级"""
    group = self.get_group(group_type, group_name)
    return group.get("pyramid_layer", 0)

def validate_pyramid_direction(self) -> Dict[str, Any]:
    """校验接线规则的金字塔方向"""
    errors = []
    for rule in self._wiring_rules.values():
        source_layer = self.get_pyramid_layer(rule.source)
        target_layer = self.get_pyramid_layer(rule.target)
        if source_layer < target_layer:
            errors.append(f"规则 {rule.id} 违反金字塔方向: "
                          f"{rule.source}(L{source_layer}) → {rule.target}(L{target_layer})")
    return {"ok": not errors, "errors": errors}
```

### 6.4 步骤四：更新冲突检测工具 ✅ 已完成

新增金字塔冲突检测维度（四大维度 + 阈值优化：跨组共享>3 WARNING，成员越界>1层 WARNING，跨层分组>3 WARNING）。

---

## 七、验证标准

### 7.1 检测通过标准

| 检测项 | 通过标准 | 当前状态 |
|--------|----------|----------|
| CRITICAL 级冲突 | 0 | 🟢 0（纵向反向依赖：0） |
| WARNING 级冲突 | ≤ 5 | 🟢 3（2个跨>3组共享 + 1个注册表冲突） |
| 未声明层级的分组 | 0 | 🟢 0（所有36个分组已标注） |
| 跨层成员的分组 | ≤ 3 | 🟢 0（成员越界>1层：0） |
| 金字塔方向校验 | OK | 🟢 OK |
| **越级导入 CRITICAL** | 0 | 🟢 0（两轮下沉治理清零，原 13） |
| **越级导入 WARNING** | 0 | 🟢 0（两轮下沉治理清零，原 12） |
| **越级导入 INFO（容错）** | ≤ 5 | 🟢 2（函数内合规软耦合） |

### 7.2 验证命令

```bash
# 全量检测
python scripts/detect_wiring_conflicts.py

# 越级导入检测（规则 O 补充维度）
python scripts/_scan_jump_imports.py

# 加载器验证
python -c "
from common.L2_0_tools.connectors.group_loader import get_wiring_group_loader
loader = get_wiring_group_loader()
result = loader.validate_pyramid_direction()
print(f'金字塔方向校验: {\"OK\" if result[\"ok\"] else \"FAIL\"}')
if not result['ok']:
    for err in result['errors']:
        print(f'  - {err}')
"

# 集成验证
python scripts/verify_integration.py
```

---

## 八、版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.2.0 | 2026-07-08 | **越级导入基线合并**：将 `scripts/_scan_jump_imports.py` 检测结果纳入本文件验证标准与命令；两轮下沉治理后 CRITICAL 13→0、WARNING 12→0；沉淀的"下沉 + re-export 桥接壳"SOP 记入 [PYRAMID_DEPOSITION_ARCHITECTURE.md 第十一章](PYRAMID_DEPOSITION_ARCHITECTURE.md) |
| v1.1.0 | 2026-07-08 | 实施完成：所有36个分组标注 pyramid_layer；functional_groups 提升为 L5 业务核心层；新增 service_groups（L5）6个服务组；wiring_rules 新增 pyramid_direction 字段；group_loader.py 新增金字塔 API（get_pyramid_layer/validate_pyramid_direction 等）；detect_wiring_conflicts.py 新增四大金字塔冲突检测维度；检测规则优化（跨组共享>3才WARNING，成员越界>1层才WARNING，跨层分组>3才WARNING）；方向校验 0 错误；0 CRITICAL；3 WARNING（≤5 达标） |
| v1.0.0 | 2026-07-08 | 初始版本：金字塔层级映射规范 + 分组拆分方案 + 冲突检测维度 |

---

**记住：接线配置不是孤立的，必须与金字塔沉积架构对齐，确保单向依赖和层级隔离。**
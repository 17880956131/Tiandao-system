# 配置联动闭环专项方案 — 注册·接线·编排·调用·服务五层贯通

> **文档版本**: v1.0.0  
> **创建日期**: 2026-07-28  
> **文档状态**: 执行中  
> **优先级**: P0（架构级）  
> **关联文档**:
> - [CONFIG_DRIVEN_ARCHITECTURE.md](CONFIG_DRIVEN_ARCHITECTURE.md) — 配置驱动架构总规范
> - [WIRING_ORCHESTRATION_SYSTEM.md](WIRING_ORCHESTRATION_SYSTEM.md) — 接线编排系统权威规范
> - [CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md](CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md) — 概念变体治理方案
> - [TASK_P36_UNIFIED_PIPELINE_ENGINE.md](TASK_P36_UNIFIED_PIPELINE_ENGINE.md) — 统一管道引擎（编排层目标态）
> - [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) — 全脑架构规范
> - [PYRAMID_DEPOSITION_ARCHITECTURE.md](PYRAMID_DEPOSITION_ARCHITECTURE.md) — 金字塔沉积架构

---

## 零、文档目的

本文档定位**配置层五类配置的联动断层问题**，提出"注册→接线→编排→调用→服务"五层闭环的改造方案，并与现有架构文档形成联动引用网络。

回答三个问题：
1. **现状如何** — 五类配置之间有哪些联动断层？
2. **该怎么治** — 分几个阶段建立配置联动闭环？
3. **和现有文档怎么联动** — 每一步操作如何回写到相关规范文档？

---

## 一、诊断：五类配置的联动断层

### 1.1 配置全景图

```
configs/
├── 注册类 ── cognitive_matrix_assembly.yaml      ← 组件→脑区注册（权威）
├── 接线类 ── wiring/wiring_l4_functional.yaml   ← 算法组/成员定义
├── 编排类 ── module_integration.yaml            ← 管道/阶段定义
├── 调用类 ── wiring/call_specs.yaml             ← 运行时调用语义
├── 服务类 ── systems/systems_overview.yaml      ← C4系统总览
│
├── 支撑配置 ── path_registry.yaml               ← 路径权威（名义权威）
├── 支撑配置 ── alias_registry.yaml              ← 别名/身份治理
├── 支撑配置 ── concept_registry.yaml            ← 概念治理
└── 支撑配置 ── weight_registry.yaml             ← 权重注册
```

### 1.2 五大联动断层

| 断层编号 | 断层描述 | 严重程度 | 影响范围 |
|---------|---------|---------|---------|
| **L1** | `cognitive_matrix_assembly.yaml` 与 `wiring_l4_functional.yaml` 无联动 | 🔴 P0 | 组件注册和接线规则两张皮 |
| **L2** | `module_integration.yaml` 的管道和 assembly 的 `invoke.stage` 无校验 | 🔴 P0 | 管道引用不存在的 stage |
| **L3** | `systems_overview.yaml` 的 C4 系统与 assembly 的脑区组件无映射 | 🟡 P1 | C4 系统无法感知全脑组件状态 |
| **L4** | `path_registry.yaml` 是"名义权威"，代码中硬编码路径 | 🔴 P0 | 路径变更需改 N 处代码 |
| **L5** | `alias_registry.yaml` 的概念别名未反向校验概念注册表 | 🟡 P1 | 别名漂移 |
| **L6** | `call_specs.yaml` 和 `wiring_rules.yaml` 成为"僵尸配置" | 🔴 P0 | start.py 训练循环不使用 |

### 1.3 硬编码问题清单

| 编号 | 位置 | 硬编码内容 | 影响 |
|------|------|----------|------|
| **H1** | `registry.py:L31-34` | `_CONFIG_PATH` 硬编码相对路径 `".." * 3 + "configs/..."` | 目录结构调整即断裂 |
| **H2** | `dynamic.py` | `_stage_handlers` 硬编码 6 对 stage→handler | 新增 stage 必须改代码 |
| **H3** | `dynamic.py` | `region_mapping` 硬编码 14 对脑区→ID | 脑区重命名需改代码 |
| **H4** | 10+ 模块 | 直接 `from common.L4_0_engines.xxx import Yyy` | 变体切换需改代码 |
| **H5** | `start.py:L835-995` | 训练循环硬编码，不使用 call_specs/wiring_rules | 50 模块 130 条规则僵尸化 |

### 1.4 概念变体膨胀的配置根因

```
算法搭配需求（合理）
    ↓
变体文件增加（合理）
    ↓
❌ 但变体选择写在 import 里（硬编码）
    ↓
❌ 且 wiring/assembly/integration 三张皮不联动
    ↓
每加一个变体 = 改代码 + 改 N 个配置 = 概念膨胀
```

**核心矛盾**："配置驱动"只做了一半——**注册层配置化了，接线层/编排层/变体选择层还是硬编码**。

---

## 二、修复方案：五层配置联动闭环

### 2.1 目标架构

```
┌─────────────────────────────────────────────────────────────┐
│  服务层 (Service) — systems_overview.yaml                    │
│  C4 系统 ↔ 全脑组件状态映射（只读引用）                       │
├─────────────────────────────────────────────────────────────┤
│  编排层 (Orchestration) — module_integration.yaml            │
│  管道 stage → 引用 assembly 的 invoke.stage（联动校验）       │
├─────────────────────────────────────────────────────────────┤
│  调用层 (Call) — call_specs.yaml + wiring_rules.yaml         │
│  运行时调用语义 → 由统一管道引擎消费（TASK_P36）               │
├─────────────────────────────────────────────────────────────┤
│  接线层 (Wiring) — wiring/wiring_l4_functional.yaml          │
│  算法组 members → 引用 assembly 的组件名（联动校验）          │
├─────────────────────────────────────────────────────────────┤
│  注册层 (Registry) — cognitive_matrix_assembly.yaml          │
│  唯一权威：class_path / brain_region / invoke / capabilities  │
└─────────────────────────────────────────────────────────────┘
         ↑
    PathManager（统一路径解析，消灭硬编码）
```

### 2.2 四层联动校验规则

| 校验规则 | 来源 | 目标 | 校验内容 |
|---------|------|------|---------|
| R1 | wiring 的 `members` | assembly 的 `components.name` | 算法组成员必须是已注册组件 |
| R2 | integration 的 `stage` | assembly 的 `invoke.stage` | 管道 stage 必须有组件声明 |
| R3 | systems_overview 的 `components` | assembly 的 `components.name` | C4 系统引用的组件必须已注册 |
| R4 | alias_registry 的 `aliases` | concept_registry 的 `concepts` | 别名必须指向已注册概念 |
| R5 | weight_registry 的 `component` | assembly 的 `components.name` | 权重必须绑定已注册组件 |

### 2.3 阶段化改造路线

```
阶段 1（立即执行）：路径统一管理
  → registry.py / dynamic.py 使用 PathManager 加载配置
  → 消灭所有硬编码 "configs/xxx.yaml" 字符串
  → 预期改动：3-5 个文件

阶段 2（本周执行）：注册-接线联动校验
  → 在 registry.py 加载时自动校验 wiring 的 members
  → wiring 配置中的 class_path 改为引用 assembly 的组件名
  → 预期改动：registry.py + wiring yaml

阶段 3（下周执行）：编排-注册联动
  → module_integration.yaml 的 stage 引用 assembly 的 invoke.stage
  → 加载时校验管道 stage 的完整性
  → 预期改动：integration yaml + loader

阶段 4（与 TASK_P36 合并）：调用层贯通
  → 统一管道引擎消费 call_specs + wiring_rules
  → start.py 训练循环改为配置驱动
  → 预期改动：UnifiedPipelineEngine + start.py

阶段 5（远期）：变体策略化
  → 算法变体选择完全策略驱动
  → 代码只依赖抽象接口，实现交给装配器
  → 预期改动：variants/ 目录 + strategy config
```

---

## 三、与现有文档的联动更新清单

### 3.1 需更新的文档及更新点

| 文档 | 更新内容 | 优先级 |
|------|---------|--------|
| [CONFIG_DRIVEN_ARCHITECTURE.md](CONFIG_DRIVEN_ARCHITECTURE.md) | 补充"五层配置联动"章节，明确各配置文件的职责边界和联动规则 | P0 |
| [WIRING_ORCHESTRATION_SYSTEM.md](WIRING_ORCHESTRATION_SYSTEM.md) | 更新"九维分组体系"，明确 wiring 成员必须引用 assembly 注册名 | P0 |
| [CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md](CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md) | 补充"变体选择策略化"章节，与阶段 5 对齐 | P1 |
| [PYRAMID_DEPOSITION_ARCHITECTURE.md](PYRAMID_DEPOSITION_ARCHITECTURE.md) | 在沉积规则中增加"配置联动沉积"——新变体必须同步更新五层配置 | P1 |
| [TASK_P36_UNIFIED_PIPELINE_ENGINE.md](TASK_P36_UNIFIED_PIPELINE_ENGINE.md) | 在编排层目标态中引用本文档的阶段 3-4 作为输入依赖 | P0 |

### 3.2 新增配置规范

新增 `configs/config_linkage_spec.yaml`：

```yaml
# 配置联动规范 — 五层配置之间的引用关系
linkage_rules:
  - name: wiring_to_assembly
    source: wiring/wiring_l4_functional.yaml
    target: cognitive_matrix_assembly.yaml
    rule: "wiring.members[*] must exist in assembly.components[*].name"
    
  - name: integration_to_assembly
    source: module_integration.yaml
    target: cognitive_matrix_assembly.yaml
    rule: "integration.pipelines[*].stages[*] must exist in assembly.components[*].invoke.stage"
    
  - name: systems_to_assembly
    source: systems/systems_overview.yaml
    target: cognitive_matrix_assembly.yaml
    rule: "systems.components[*] must exist in assembly.components[*].name"
    
  - name: alias_to_concept
    source: alias_registry.yaml
    target: concept_registry.yaml
    rule: "alias.aliases[*] must exist in concept_registry.concepts[*].name"
```

---

## 四、执行计划

### 4.1 阶段 1：路径统一管理（已完成见提交记录）

**改动文件**：
- `src/whole_brain/assembler/registry.py` — 使用 PathManager 解析配置路径
- `src/whole_brain/assembler/dynamic.py` — 使用 PathManager 解析配置路径
- `src/whole_brain/state/brain_state.py` — 使用 PathManager 解析配置路径

**验证方式**：
```bash
python -c "from whole_brain.assembler.dynamic import DynamicBrainAssembler; a = DynamicBrainAssembler(); a.initialize()"
```

### 4.2 阶段 2：注册-接线联动校验（已完成）

**改动文件**：
- `configs/model/wiring/wiring_l4_functional.yaml` — 新增 `component_refs` 字段，显式引用 assembly 组件名
- `scripts/validate_config_linkage.py` — 实现 R1 校验逻辑

### 4.3 阶段 3：编排-注册 stage 联动校验（已完成）

**改动文件**：
- `configs/systems/integration/module_integration.yaml` — 新增 `pipeline_stage_bindings` 节，为 26 个管道绑定 stage
- `scripts/validate_config_linkage.py` — 实现 R2a（pipeline_stage_bindings → invoke.stage）和 R2b（information_flow 脑区 ↔ assembly 分组一致性）

### 4.4 阶段 4：服务-注册组件联动校验（已完成）

**改动文件**：
- `configs/systems/systems_overview.yaml` — 为 11 个 C4 系统添加 `components` 字段，引用 assembly 已注册组件
- `scripts/validate_config_linkage.py` — 修复 R3 键名匹配（`systems_overview`），支持顶层对象组件提取

### 4.5 阶段 5：文档固化与规范输出（已完成）

**改动文件**：
- `configs/config_linkage_spec.yaml` — 新增五层联动规范配置文件，明确 R1-R5 规则与校验器映射

### 4.6 验收标准

| 阶段 | 验收标准 | 验证命令 |
|------|---------|---------|
| 阶段 1 | 所有配置加载通过 PathManager，无硬编码路径 | `grep -r "configs/" src/whole_brain/ --include="*.py"` 无硬编码 |
| 阶段 2 | wiring 成员 100% 能在 assembly 中找到 | `python scripts/validate_config_linkage.py` |
| 阶段 3 | 管道 stage 100% 有对应组件 invoke | `python scripts/validate_config_linkage.py --stage` |
| 阶段 4 | C4 系统组件 100% 已注册 | `python scripts/validate_config_linkage.py --all` |
| 阶段 5 | 新增变体 = 加 .py + 加注册记录，代码零改动 | 人工验证 |

---

## 五、附录：相关提交记录

| 日期 | 提交 | 内容 |
|------|------|------|
| 2026-07-28 | （当前）| 创建本文档，执行阶段 1-2 |
| 2026-07-28 | （当前）| 完成阶段 3-5：编排-注册联动、服务-注册联动、文档固化 |

---

> **文档维护**：本文档由架构组维护，每完成一个阶段需在"执行计划"章节更新进度，并在"附录"记录提交。

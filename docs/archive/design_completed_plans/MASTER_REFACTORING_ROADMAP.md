# 天道系统重构总体规划（Master Refactoring Roadmap）

> **版本**: v1.7（⑧沉积命名合规）
> **日期**: 2026-07-07
> **状态**: 🟢 总纲（P1 ②⑥③完结，⑦⑧审计推进，④⑤渐进）
> **定位**: 本文档是**整体视角的唯一总纲**。此前重构以"一个个局部小任务"推进，缺乏全局统筹。本文档建立整体认知、主线依赖关系、从整体到局部的推进顺序，作为后续所有推进的纲领。

> ## ⚠️ 历史命名声明（2026-07-25）
>
> 本文档中"主模型"（含"主模型真实训练"、"主模型/内核填充"、"主模型训练"等表述）沿用 v1.7 时期术语，实际指 `SelfAssemblingModel`（脑区13 language_system 的语言组件），**不是当前定义的主模型**。
> 当前权威定义：**主模型 = 全脑认知意识模型（WB-CCM）**，21脑区85组件，由 `DynamicBrainAssembler` 装配。
> 详见 [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md)。本文原文保留作历史记录参考。

---

## 一、为什么需要这份文档

**问题**：`docs/design/` 已有 35 份治理文档，每份都聚焦一个局部主线（连接治理、金字塔、概念变体…），但**没有一份统领全局**。导致推进方式是"拿着一个又一个小任务在做"——局部有成果，但缺乏：
1. 对整体现状的统一认知（项目到底重构到哪一步了）
2. 主线之间的依赖关系（哪些必须先做、哪些可以并行）
3. 从整体到局部的推进顺序（下一步该攻哪里、为什么）

**本文档解决的就是这三个整体性问题。**

---

## 二、整体现状全景（一张总图）

### 2.1 项目本质

天道系统是一个**认知 AI 系统**，目标是构建"感知→认知→决策→执行"的全链路智能体。它正在从早期"4389 类的单体泥球"重构为"分层清晰、依赖单向、连接可查、内核真实"的架构。

### 2.2 两个维度：骨架 vs 内核

整个重构必须分两个维度看，这是理解全局的**第一关键**：

| 维度 | 含义 | 完成度 | 状态 |
|------|------|:---:|------|
| **结构层（骨架）** | 分包、迁移、依赖、连接、命名、导入 | ≈85% | 🟢 收尾中 |
| **内核层（填充）** | 主模型真实训练、Agent 真实决策、工具真实执行 | ≈20% | 🔴 早期 |

**一句话**：骨架快搭完了，但里面大部分是空的（主模型是随机初始化玩具，Agent 决策硬编码，工具全是桩）。

### 2.3 九条治理主线总表

| # | 主线 | 对应文档 | 层 | 状态 | 完成度 |
|---|------|---------|:--:|------|:---:|
| 1 | 三才四层架构迁移 | TRINITY_ARCHITECTURE_MIGRATION_PLAN | 结构·地基 | 🟢 完成 | 100% |
| 2 | C4 子系统迁移 | SUBSYSTEM_RELOCATION_PLAN(completed) | 结构·地基 | 🟢 完成 | 100% |
| 3 | **L1→L3 反向依赖下沉** | CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN | 结构·收尾 | 🟢 完结 | **100%** |
| 4 | 连接治理与走线成图 | CONNECTION_GOVERNANCE_AND_WIRING_GRAPH | 结构·收尾 | 🟡 机制全/存量渐进 | 75% |
| 5 | 连接文件 A/B 双轨优化 | WIRING_AB_DUAL_TRACK_OPTIMIZATION | 结构·收尾 | 🟡 机制全/存量渐进 | 65% |
| 6 | 导入健康度治理 | IMPORT_HEALTH_REMEDIATION_PLAN | 结构·收尾 | 🟢 完结 | **100%** |
| 7 | 概念变体治理/基类提取 | CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN | 结构·收尾 | 🟡 P0/P1完成，P2+设计待推 | 75% |
| 8 | 金字塔沉积架构 | PYRAMID_DEPOSITION_ARCHITECTURE | 结构·收尾 | 🟡 规则落地/存量渐进 | 65% |
| 9 | **主模型/内核填充** | MAIN_MODEL_ARCHITECTURE_AND_REFACTORING | **内核** | 🔴 早期 | 20% |

### 2.4 实测健康指标（2026-07-08 更新）

| 指标 | 数值 | 评价 |
|------|:---:|------|
| 编译健康 | 0 错误 | 🟢 |
| 循环依赖 | 0 环 | 🟢 |
| 孤儿类 | 0（继承率 100%） | 🟢 |
| L4→L5 反向依赖 | 0 | 🟢 |
| **越级导入 CRITICAL** | **0**（两轮下沉治理清零，原 13） | 🟢 |
| **越级导入 WARNING** | **0**（两轮下沉治理清零，原 12） | 🟢 |
| **越级导入 INFO** | 0（历经 4 轮下沉/去重全面清零，原 2） | 🟢 |
| 空壳衍射率 | 1.0 | 🟢 |
| 旧路径 lost 覆盖 | 95%（753/786） | 🟢 |
| 迁移残留 import（②类） | 0（本轮清零，原 248） | 🟢 |
| verify_integration | ALL CHECKS PASSED（10/10 C4） | 🟢 |
| 导入健康度（运行时） | 59%（1769/2973，+148 三轮） | 🟡 剩余均环境依赖/扫描误报 |
| 主模型训练 | loss 恒 6.68（随机基线） | 🔴 内核空心 |

> **⑥导入健康度 — 完结（2026-07-07，三轮 9 批）**：
> - **②类迁移残留 248 处 → 0**（第 1 批批量修复 + 第 2-6 批符号级重定向 + 根节点修复）
> - **③类真实断链 207 个 → 0（100% 清零）**（第 7-9 批：相对导入残留 / 规则 L 双层目录 / 双词前缀 / 文件-目录命名冲突 / 懒加载递归 bug）
> - **导入健康 `ok` 1621 → 1769（+148）**，`verify_integration` 九批全程 **ALL CHECKS PASSED**
> - 剩余失败（~1200 模块）全为 `torch.nn`/`numpy.core` **环境依赖**和 11 个**零源引用扫描误报**，不属重构债

---

## 三、主线依赖关系（整体视角的核心）

这是此前碎片化推进时**最缺失的一张图**——主线之间不是平行的，有严格的依赖顺序：

```
【地基层】必须最先完成，其他一切的前提
  ①三才四层迁移 ──┬──> ②C4子系统迁移
                   │
                   └──> 提供了 common/whole_brain/systems 分层骨架
                              │
                              ▼
【结构收尾层】依赖地基完成，互相之间部分并行
  ③反向依赖治理 ──> 保证单向依赖（4/5/6/7/8 的健康前提）
  ④连接治理 ──┐
  ⑤A/B双轨 ──┼──> 都依赖"分层已定 + 依赖单向"，消除胶水/重复
  ⑥导入健康 ──┘     （⑥是⑦⑧的前提：路径不通无法谈合并）
  ⑦概念变体/基类 ──> 依赖⑥（import 得通才能提取基类）
  ⑧金字塔沉积 ──> 依赖⑦（基类到位才能安全合并同类）
                              │
                              ▼
【内核填充层】依赖结构稳定，最大战场
  ⑨主模型/Agent/工具真实化
     └─ 为什么最后：一边填内核一边改结构会互相干扰；
        结构不稳时训练出的权重、接的线，改结构就废了
```

**整体判断（最重要的一句）**：**必须先把结构收尾做完（骨架 85%→100%），再全力攻内核填充。** 否则内核和结构互相拖累。

---

## 四、从整体到局部的推进顺序

### 阶段划分

| 阶段 | 主线 | 目标 | 状态 |
|------|------|------|------|
| **P0 地基** | ①② | 分层骨架 + C4 系统就位 | 🟢 已完成 |
| **P1 结构收尾** | ③④⑤⑥⑦⑧ | 骨架 100% 干净（依赖单向/连接数据化/import通/基类齐/命名规范） | 🟡 **当前所在** |
| **P2 内核填充** | ⑨ | 主模型真训练/Agent真决策/工具真执行 | 🔴 未开始 |

### P1 内部的局部推进顺序（当前阶段的作战序列）

P1 的六条主线也有先后。按"依赖 + 收益 + 风险"排序：

1. **⑥导入健康度**（进行中，本轮已清零②类 248 处）— 最优先，因为它是⑦⑧的前提，import 不通无法谈基类提取和合并
   - 剩余：207 真断链（15 高置信/52 低置信/140 真消失）逐个处置
2. **③反向依赖收尾** — L1→L3 的 40 处继承下沉、L2→L4 系统性下沉
3. **④⑤连接治理存量** — 剩余 A 类工具集成降解（~153 个）、待落地算子（4 个）
4. **⑦概念变体/基类** — 待提炼基类（BaseEncoder 40+/BaseAttention 30+ 等）
5. **⑧金字塔命名合并** — 文件数压缩、多词命名整改（依赖⑦基类到位）
6. **⑨统一注册编排中心** — CentralRegistry + DependencyManager + ConfigLoader，衔接连接治理与组件实例化（已完成，5/5验证通过）

### P2 内核填充（下一大战场，此处仅列纲要）

详见 MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md。双轨：
- 验证轨：BaseReasoner → 真实工具 handler（17个桩）→ 推理决策 → 打通生产入口
- 研发轨：ALG-2 量化 / ALG-3 蒸馏 / Phase 4 真实数据集训练 → 热替换

---

## 五、当前位置与下一步

**我们在**：P1 结构收尾阶段，⑥导入健康度主线。

**已完成（近两轮）**：
- ②类迁移残留 import 248 处清零（130 文件指向 common 真身）
- 旧路径 lost 覆盖 95%、衍射率 1.0
- configs/ 全目录盘点归档（6 死配置归档 + 5 报告产物迁 _generated/）
- **（2026-07-07）11 类重构债断链清理**：`__init__` 重命名残留（audio/imu/touch perceptor）、
  孤儿子依赖 `__init__` 补齐（liquid/shannon/multimodal/research）、
  规则 L 双层目录整改（`round_table/round/table/` → `round_table/`）、
  matrix/reasoning/language 相对导入迁绝对路径、
  self_improvement 命名冲突整改（同名文件被目录遮蔽 → 合并入 `__init__`）、
  attention residual/hardware/fourhead 相对导入修复、genetics/param_manager 路径修复。
- **（2026-07-07 ③反向依赖下沉完结）**：L1→L3/L5 反向依赖 4 处全部整改 — shannon
  agent_registry/liquid _bridge 转 re-export 壳 → L4 真身；permission_validator 下沉 → L5_0_core.permissions.validator；
  L2 废壳清理 19 个文件；3 个有引用壳重建 + 4 引用者直连 L4；verify ALL PASSED。
  **P1 结构收尾 ⑥+③ 双主线完结。**

- **（2026-07-07 ④⑤存量降解）**：清理 3 个 dead stub（return None 空壳）、
  更新 ab_classification.json（total 332，A:152 / B:165 / ?:15）。
  ④⑤机制已完整（scan_connections / classify_wiring_ab / wiring_groups / connectors 算子骨架），
  存量降解设计为**渐进式**：新增连接直接走 wiring_rule 配置（不走新建 bridge 文件），
  现有 300+ 文件每轮迭代降解 3-5 个。
  新建模块/组件/系统前的判断流程与检查清单，详见 [NEW_MODULE_COMPONENT_GUIDELINES.md](NEW_MODULE_COMPONENT_GUIDELINES.md)。

**P1 结构收尾总结**：
- ✅ ②迁移残留 import — 3863→0（100%）
- ✅ ⑥导入健康度 — ok 1621→1769（重构债 100% 清零）
- ✅ ③反向依赖下沉 — L1/L2 反向依赖 4→0
- 🟡 ④⑤连接存量降解 — 机制完备，存量渐进（A:152 B:165 待逐一降解）
- 🟡 ⑦概念变体治理 — 工具全绿（orphan=0, dup_sig=0, dup_class需建工具），P0纯副本+P1 WorldModel基类已完成，P2+为设计工程（需明确后推进）

- **（2026-07-07 ⑧沉积命名合规）**：security DEPRECATED 壳删除(1)、claw_tool 双名→单名(2)、
  runtime dual-name→单名(3)、memory/memory/ 重复目录消除(1)。共计 7 文件更名/消除 + 12 引用重定向，verify ALL PASSED。
  ⑧完成度 50%→65%。

**P1 已清零指标**：编译错误 0、循环依赖 0、孤儿类 0、②迁移残留 0、③反向依赖 0

**下一步（P1 剩余，按序）**：
1. **④⑤ 连接存量降解** — 连接治理走线成图 + A/B 双轨优化
2. **whole_brain 骨架收尾** — CognitiveMatrixCore 迁入 whole_brain、SoulInterface 落地、编排器收口到接口（详见下方）
3. **基础收口与编排启动** — 专项文档 [FOUNDATION_CLOSURE_AND_ORCHESTRATION_BOOTSTRAP.md](../tasks/FOUNDATION_CLOSURE_AND_ORCHESTRATION_BOOTSTRAP.md)：修复 5 处 class_path 命名错误 + 动态激活模式切换验证 + 补完 invoke 契约 + 全链路验证

**whole_brain 骨架待办（2026-07-08 核实）**：
当前 whole_brain 为 7 文件：装配器(`registry.py` + `dynamic.py`) + 接口 + `BrainSoul` 实现类可运行（69 组件/8 模式）。设计上模型源代码（`CognitiveMatrixCore`）是共享的，**不物理移动到 whole_brain**——由 `BrainSoul.awaken()` 按配置加载并注入。骨架缺口：
- ✅ `SoulInterface` 已落地 — `BrainSoul` 实现 `awaken/think/learn/sleep/get_state/get_weights/shutdown`，包裹装配器+认知核心，编排器可通过接口调用替代散落的底层 API
- ✅ `CognitiveMatrixCore` 不在 whole_brain — 正确（模型源代码共享、装配时注入，非物理移动）
- ✅ 配置漂移 — 已消除
- ✅ 测试陈旧导入 — 已修正
- ✅ `information_flow` numpy bool bug — 已修复（`dynamic.py:519,539`，`BrainSoul.think()` 8阶段流水线完整跑通）
- 📋 遗留 FAIL（`modeling` 兼容层旧模块 2 FAIL）— 非阻塞性既有问题，根因与 whole_brain 无关（引用了前几轮已删除的模块）

**P1 完成判据**：导入健康度中"重构债"部分清零（环境依赖除外）、无反向依赖、连接存量降解过半、基类提取到位、命名合规。届时骨架达 100%，转入 P2。

---

## 六、执行纪律（前几轮沉淀，全局适用）

1. **不硬造映射**：旧路径只登记真正能解析的，指向坏源/空气的死映射不登记
2. **断源不纳入**：配置化前用实测（activate/import）作准入门槛
3. **分诊而非蛮干**：旧引用 = 可衍射（走 file_migration）+ 真消失（登记 report_lost_modules）
4. **每步验证**：每批改动后 `verify_integration.py` 必须 ALL PASSED
5. **可回滚**：所有改动经 git 跟踪，单文件可退
6. **机制优先于手工**：能用衍射/auto_rules 批量覆盖的，不逐个手工改

---

## 七、文档索引（本总纲统领的局部文档）

| 主线 | 局部文档 |
|------|---------|
| 地基 | [TRINITY_ARCHITECTURE_MIGRATION_PLAN.md](TRINITY_ARCHITECTURE_MIGRATION_PLAN.md) |
| 结构收尾 | [CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md](CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md) · [WIRING_AB_DUAL_TRACK_OPTIMIZATION.md](WIRING_AB_DUAL_TRACK_OPTIMIZATION.md) · [IMPORT_HEALTH_REMEDIATION_PLAN.md](IMPORT_HEALTH_REMEDIATION_PLAN.md) · [CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md](CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md) · [PYRAMID_DEPOSITION_ARCHITECTURE.md](PYRAMID_DEPOSITION_ARCHITECTURE.md) · [REVERSE_DEPENDENCY_EXTRACTION_AND_SINKING_PLAN.md](REVERSE_DEPENDENCY_EXTRACTION_AND_SINKING_PLAN.md) |
| 结构收尾·专项 | [CLOSED_LOOP_VISUAL_LEARN_DEDUP_PLAN.md](../tasks/CLOSED_LOOP_VISUAL_LEARN_DEDUP_PLAN.md)（规则 O 收尾：ClosedLoopVisualLearn 双拷贝去重归 L4） |
| 结构收尾·方法论 | [PATH_BRIDGING_ROOT_CAUSE_AND_MIGRATION_PLAYBOOK.md](PATH_BRIDGING_ROOT_CAUSE_AND_MIGRATION_PLAYBOOK.md)（复杂路径桥接成因分析 + 逐步替换 SOP） |
| 内核 | [MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md](MAIN_MODEL_ARCHITECTURE_AND_REFACTORING.md) |
| 全景架构 | [ARCHITECTURE.md](ARCHITECTURE.md) · [SYSTEM_TREE_ARCHITECTURE.md](SYSTEM_TREE_ARCHITECTURE.md) |
| 实时看板 | docs/tasks/PROJECT_DASHBOARD.md |

---

## 八、版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.9 | 2026-07-08 | **规则 O 越级导入治理第二轮完结**：stream 服务核心（Flask app / STATE / SSE / 单例）从 L5_2_services.api.stream.server_core 下沉至 L4_0_engines.cognitive.streaming.stream.server.core，L5 保留 re-export 桥接壳；三处 L4 使用者（handlers/misc/stream_integration）改为 L4 本地导入；SensoryMixin 从 L5 下沉至 L2_0_tools.training.learn.orchestrator.sensory，LearnerMixin 改为 L2 本地继承；**CRITICAL 3→0、WARNING 1→0**，越级导入基线全面清零；PYRAMID_DEPOSITION_ARCHITECTURE 新增第十一章"越级导入治理案例"沉淀 SOP |
| v1.8 | 2026-07-08 | **规则 O 越级导入治理第一轮**：权限系统 6 大模块（levels/organization/physical_key/user.identity/user.manager/validator）从 L5_0_core.permissions 下沉至 L4_0_engines.safety.permissions；L5 permissions 全部改为 re-export 桥接层；L1 permission_validator 改为直接引用 L4；L1 types/__init__.py 标记为类型统一入口桥接；_scan_jump_imports.py 新增 re-export 桥接壳跳过 + 函数内容错懒加载降级 INFO；CRITICAL 13→3、WARNING 12→1 |
| v1.7 | 2026-07-07 | **⑧沉积命名合规**：7 文件更名/消除（security DEPRECATED 壳 + claw_tool 双名 + runtime 双名 + memory 重复目录）+ 12 引用重定向，⑧ 50%→65% |
| v1.6 | 2026-07-07 | ⑦概念变体审计更新：工具全绿（orphan=0 dup_sig=0），P0/P1已完成，L3_0_base 188文件/495类 |
| v1.5 | 2026-07-07 | P1 结构收尾总结：④⑤存量降解 3 死壳 + 分类更新，P1 ②⑥③完结 ④⑤机制完备存量渐进 |
| v1.4 | 2026-07-07 | ③反向依赖下沉完结：L1/L2 反向依赖 4 处整改 + L2 废壳 19 文件清理 |
| v1.3 | 2026-07-07 | ⑥导入健康度主线完结：三轮 9 批，ok 1621→1769（+148） |
| v1.2 | 2026-07-07 | ⑥第2轮：L5 常量/健康断链 + `_LazySubmodule` 懒加载递归 bug |
| v1.1 | 2026-07-07 | ⑥主线推进：11 类重构债断链，ok 1675→1702 |
| v1.0 | 2026-07-06 | 初始总纲 |

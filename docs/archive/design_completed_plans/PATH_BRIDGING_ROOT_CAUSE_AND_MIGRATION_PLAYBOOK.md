> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 复杂路径桥接：成因分析与逐步替换手册

> 结构收尾主线 · 方法论沉淀
> 关联：[PYRAMID_DEPOSITION_ARCHITECTURE.md](PYRAMID_DEPOSITION_ARCHITECTURE.md) · [MASTER_REFACTORING_ROADMAP.md](MASTER_REFACTORING_ROADMAP.md) · [AGENT_RULES.md 规则 O](../../.trae/rules/AGENT_RULES.md)
> 用途：解释"为什么会不断冒出跨层拷贝 / 断裂导入 / 深层桥接"，并给出可复用的逐步替换 SOP

---

## 一、为什么会产生这类问题（根因分析）

天道系统的绝大多数"复杂路径桥接"问题，**不是新写代码写错的，而是历史迁移遗留的**。项目经历过两轮大规模迁移：

1. **三才四层架构迁移**（common / whole_brain / systems 分层）
2. **C4 子系统迁移**（业务系统重新归位）

迁移采用"**衍射（file_migration）**"机制——机械地把旧路径重定向到新位置。规模见 [name_migration_map.json](../../configs/wiring/name_migration_map.json)：

```
总 YAML 引用: 1281
  ok(直接可用):      115
  migratable(可迁移): 380（其中唯一 295 / 歧义 85）
  lost(真消失):       786
```

机械迁移在追求"不阻断运行"的同时，必然产生五类副作用。本 session 治理的每一个 case 都可归入其一：

| # | 副作用 | 本质 | 本 session 实证 |
|---|--------|------|----------------|
| 1 | **空壳桥接**（re-export shell） | 旧路径保留一个转发壳，指向新真身 | permissions / stream / sensory / refinery 的 L5 壳 |
| 2 | **孪生拷贝**（copy-not-move） | 迁移时"复制"而非"移动"，新旧两份并存 | `ClosedLoopVisualLearn` L4 死拷贝 + L5 存活拷贝（790 行 × 2） |
| 3 | **变体分叉**（variant divergence） | 同概念在不同层各留一份，各自演化，行数分道扬镳 | `YOLOVisionChain` L4 真身 661 行 vs L5 变体 274 行 |
| 4 | **断裂导入**（broken import） | 依赖被迁走，但引用仍指旧相对路径 | `MemoryRefinery` 的 `from .forgetting_config`（真身已移到 L1） |
| 5 | **深层嵌套**（rule L 违规） | 机械展开路径，父子目录概念重复 | `vision/core/visual/cognitive/closed/loop.py` |

**一句话总结成因**：*迁移用「衍射」保住了"能跑"，但把"归位、去重、断链"三件事推迟了；这些推迟项就是今天看到的桥接债。*

### 1.1 为什么"能跑"会掩盖问题

衍射机制的软失败设计（import 失败即回退默认值）是双刃剑：

- **好处**：迁移期系统不崩，可渐进推进。
- **代价**：**断裂导入、死拷贝、错层引用都被 try/except 静默吞掉**，表面"绿"，实则功能从未真正运行。
  - 铁证：`MemoryRefinery` 的记忆精炼从迁移起就因断裂导入**从未执行过**，但日志只打一行 warning，无人察觉。

> 教训：**"检测通过"≠"功能正确"。凡长期只走 fallback 的 try/except，都要怀疑它遮掩了一处迁移债。**

---

## 二、桥接健康度分类（先诊断，再动手）

不是所有"跨层引用/桥接"都是债，也不是所有债都用同一种方法修。动手前必须先归类：

| 类型 | 特征 | 健康度 | 处置 |
|------|------|:---:|------|
| **健康 re-export 壳** | docstring 含「re-export/桥接/向后兼容」；只转发符号、无逻辑；真身在正确层 | 🟢 | 保留（过渡期），检测器自动跳过 |
| **空壳/死拷贝** | 0 引用；或与真身重复；或是孤儿类 | 🔴 | 删除 |
| **变体分叉** | 同概念多份且已各自演化（行数/实现不同） | 🟡 | 走规则 J 合并（择优归并） |
| **断裂导入** | import 目标不存在 / 长期只走 fallback | 🔴 | 修复指向真身，或整体删除 |
| **错层真身** | 实现被放错层（依赖全在更下层） | 🟠 | 下沉到正确层 + 原位转桥接壳 |

### 2.1 分类判据（决策树）

```
遇到一处跨层引用 / 可疑文件：

Q1 目标文件/符号真的存在吗？
   否 → 断裂导入。改指真身；若真身也没了 → 删引用。
   是 ↓
Q2 它有几份实现拷贝？
   多份且内容一致 → 孪生拷贝。留一份（择优），其余转壳或删。
   多份且已分叉   → 变体分叉。走规则 J 合并。
   一份 ↓
Q3 这份实现的依赖主要在哪一层？
   都在更下层 → 错层真身。下沉 + 原位转桥接壳。
   在本层/上层 → 位置正确。看 Q4。
Q4 当前文件是纯转发壳吗？
   是且真身在正确层 → 健康桥接，保留。
   是但 0 引用      → 死壳，删除。
```

---

## 三、逐步替换 SOP（复杂路径的安全迁移）

核心口诀：**先立后破，穿透校验，双保验证，单步可回滚。** 顺序绝不能乱——任何"先删旧、再建新"的顺序都会制造空窗期。

### 3.1 五步法（已在 4 轮治理中验证）

```
Step 1  立新（在正确层建真身）
        - 以"质量最高的那份拷贝"为基准（如继承了 BaseModule 的一份）
        - 修正其内部 import，指向本层/下层的规范依赖
        - python -m py_compile 单文件校验

Step 2  转壳（旧位置改 re-export 桥接壳）
        - 全文替换为 from <新真身> import (...)
        - docstring 必须含「re-export/桥接/向后兼容」关键词（检测器识别信号）
        - 保留全部对外符号，一个不漏

Step 3  改引用（消费方改指新真身）
        - 直接消费者逐个改为新路径的本地导入
        - 就近注释说明依赖方向（如"L4→L4 本地依赖"）

Step 4  破旧（删死拷贝 / 空目录）
        - 删除前二次 grep 确认 0 引用
        - 空目录链一并清理（规则 L）

Step 5  双保验证
        - 穿透校验：新真身 is 旧壳导出 == True（黄金判据）
        - python scripts/_scan_jump_imports.py     # 越级归零
        - python scripts/verify_integration.py      # orphan/dup/集成全绿
```

### 3.2 "穿透校验"为什么是黄金判据

桥接壳最大的风险是：改完后"旧路径还能 import，但拿到的是另一个类对象"，导致 `isinstance` 判断、单例、注册表全部错乱。一行代码即可根除该风险：

```python
from common.L4_0_engines.<新真身> import X as A
from common.L5_0_core.<旧壳>     import X as B
assert A is B   # 必须为 True：证明旧引用穿过壳拿到的就是同一个类
```

`A is B == True` 意味着**所有历史引用零改动、且语义完全一致**。这比逐个测 import 路径可靠得多。

### 3.3 处理"复杂路径"的两个专门技巧

**技巧 A：多文件拆分体，逐文件定位真身层**
当一个概念被拆成多个文件（如 stream server 拆成 core/handlers/routes/dashboard 6 个文件），不要整体搬。**逐文件问"这一片的依赖在哪层"**，只把错层的那片下沉（stream 只有 `server_core` 需下沉，其余本就在 L4）。

**技巧 B：深层嵌套先拉平再桥接**
遇到 `a/b/c/d/e/loop.py` 这种机械展开的深路径（规则 L 违规），**先判断它是不是死拷贝**——深嵌路径往往正是迁移随手丢弃的副本。本 session 的 `vision/core/visual/cognitive/closed/loop.py` 就是 0 引用死拷贝，直接删整条空目录链，无需为它建桥接。

### 3.4 分批推进原则（大规模迁移残留）

面对成百上千条迁移残留（如 786 条 lost），不逐个手工改：

1. **分诊而非蛮干**：旧引用 = 可衍射（登记 file_migration 重定向）+ 真消失（登记 report_lost_modules）。
2. **机制优先于手工**：能用 name_migration_map / auto_rules 批量覆盖的，绝不逐个手改。
3. **每批必验证**：每批改动后 `verify_integration.py` 必须 ALL PASSED，再进下一批。
4. **可回滚**：所有改动经 git 跟踪，单文件可退。

---

## 四、当前已知的桥接债台账

规则 O（越级导入）已 4 轮清零（CRITICAL/WARNING/INFO 全 0）。剩余属**规则 J（概念变体）域**的分叉，不触发规则 O，另行治理：

| 概念 | 真身（层/行数） | 变体（层/行数） | 类型 | 状态 |
|------|----------------|----------------|------|------|
| `YOLOVisionChain` | L4 `vision/yolo/vision/chain.py`（661，单体自包含） | L5 `vision/yolo/{chain_pipeline,chain_detector,types}.py`（模块化集群） | 变体分叉 | ✅ 已归并：L5 三文件全转 re-export 桥接壳→L4 |
| `VisualToCognitiveBridge` | L4 `cognitive/integrations/variants/visual.py`（468，含真身+4子组件） | L5 `vision/cognitive/bridge_pipeline.py`（80，重装同名类） | 变体分叉/重装 | ✅ 已归并：L5 转 re-export 桥接壳→L4 |

> 归属：[CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md](CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md)。
> 执行结论（2026-07-08）：核实发现两对 L5 变体**零真实外部消费者**（仅被 L5 `__init__` 懒加载映射登记），L4 真身 `__all__` 为 L5 超集，故安全归并——L5 变体全部转 re-export 桥接壳，穿透校验 `L5.X is L4.X == True`（含包级懒加载路径）。越级导入保持 0/0/0，verify_integration ALL PASSED。
>
> 附带发现（另立待办，未在本轮处理）：`L5_0_core/camera/eye/processor.py` 从 `common.L5_0_core.yolo_vision_chain` 导入 `YOLODetectorBackend`，该模块**不存在**（迁移断裂导入），属独立的断链债。

---

## 五、检查清单（动手前逐项确认）

- [ ] 已用第二章决策树对目标完成分类（壳/拷贝/分叉/断链/错层）？
- [ ] 若是"错层真身"：确认其依赖确实都在更下层（石蕊测试）？
- [ ] 是否"先立后破"（先建新真身并验证，再转壳、再删旧）？
- [ ] 桥接壳 docstring 是否含识别关键词？是否只转发、无逻辑？
- [ ] 是否做了 `A is B` 穿透校验？
- [ ] 删除死拷贝前是否二次 grep 确认 0 引用？空目录是否一并清理？
- [ ] 是否跑了 `_scan_jump_imports.py` + `verify_integration.py` 双保？

---

## 六、版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.1 | 2026-07-08 | **执行 §4 台账两对变体归并**：核实两对 L5 变体零真实消费者、L4 真身 `__all__` 为超集后，将 L5 `vision/cognitive/bridge_pipeline.py` 与 `vision/yolo/{chain_pipeline,chain_detector,types}.py` 共 4 文件全部转 re-export 桥接壳→L4；穿透校验 `L5.X is L4.X == True`（含包级懒加载）；越级导入 0/0/0，verify_integration ALL PASSED；附带记录 `camera/eye/processor.py` 的 `yolo_vision_chain` 断裂导入为独立待办 |
| v1.0 | 2026-07-08 | 初版：基于本轮规则 O 4 轮治理与迁移证据（name_migration_map.json / 5 类副作用实证），沉淀「成因分析 + 桥接健康度分类 + 逐步替换五步法 + 穿透校验黄金判据 + 复杂路径两技巧」；登记 YOLOVisionChain / VisualToCognitiveBridge 两对变体分叉为规则 J 待办 |

# 天道系统 docs 导航文档

> **文档溯源（规则 U）**
> - 作者：天道系统 AI 治理智能体（AI 代理生成，模型版本不标注）
> - 生成日期：2026-10-28
> - 工具来源：AI 多智能体协作
> - 规则真源：根目录 `PROJECT_RULES.md`（先读真源，再按本导航放置文档）

本文件是 `docs/` 库（约 1404 篇 md）的检索入口与新文档放置规范。根目录白名单、P 编号闸门、规则 G 行数、规则 U 溯源、规则 S 提交责任等以 `PROJECT_RULES.md` 为准；本导航只做索引与指引。

---

## 一、一级目录用途（17 个）

| 目录 | 直属/递归 md | 用途与现状 |
|------|------|------|
| `validation/` | 783/783 | P 系列专项验证、事故记录、治理方案主库，平铺无子目录；新专项文档先查 P 编号索引 |
| `design/` | 386/389（子目录 `training/`） | 设计方案、模块规范、架构决策；`training/` 存训练相关设计 |
| `archive/` | 1/94 | 已归档历史材料：审计报告、已完成计划、旧问题集、旧规则、已完成任务、旧接线图 |
| `completed/` | 39/39 | 已结项任务/专项的归档记录 |
| `tasks/` | 38/38 | 在途/进行中任务说明 |
| `problems/` | 8/16（子目录 `1_model_side`、`2_system_side`、`3_model_system_side`） | 问题台账，按模型侧/系统侧/交叉侧分桶；**目录内无独立索引文件** |
| `logic_catalog/` | 7/7 | 逻辑/机制目录化登记 |
| `research/` | 8/8 | 调研、文献与外部参考摘要 |
| `audit/` | 3/3 | 架构审计与合规检查记录 |
| `math_validation/` | 3/3 | 数学公式/数值正确性验证记录 |
| `services/` | 0/5（子目录 `architectures`、`best_practices`、`case_studies`、`patterns`） | 服务层架构与最佳实践，md 全在子目录 |
| `superpowers/` | 0/8（子目录 `plans`、`specs`） | 能力/方案规划书，md 全在子目录 |
| `wiring_diagrams/` | 1/1 | 组件接线图（现行） |
| `rules/` | 1/1 | 现行规则说明（规则真源仍在根目录 `PROJECT_RULES.md`） |
| `optimization/` | 1/1 | 性能/优化专项记录 |
| `deprecated/` | 1/1 | 已弃用但保留备查的文档（仅 1 篇） |
| `invalid/` | 0/0 | 判定为无效/作废文档的目录，**当前为空** |

---

## 二、检索入口清单

| 路径 | 说明 |
|------|------|
| `docs/validation/_P系列专项文档统一索引.md` | P 编号登记与冲突登记表的**权威入口**；新建 P 专项前必查 |
| `docs/validation/_数字人具身主题聚合.md` | 数字人/具身智能主题聚合索引 |
| `docs/design/文档总索引.md` | design 文档总索引（**在途，只读不改**） |
| `docs/design/P编号补全索引.md` | P 编号补全索引（**在途，只读不改**） |
| `docs/design/全文档联动索引.md` | 全库联动索引，跨目录检索首选 |
| `docs/_分桶索引.md` | validation+design 分桶蓝图（本线同步产出，交叉引用） |

> `problems/` 目录无独立索引：需检索问题台账时走 `docs/design/全文档联动索引.md` 或 `docs/_分桶索引.md`。

---

## 三、新文档放置规范

| 文档类型 | 放置位置 | 关键要求 |
|------|------|------|
| P 系列专项/事故/治理验证 | `docs/validation/` | **先查 `_P系列专项文档统一索引.md` 分配编号**，禁止复用历史编号；平铺，不建子目录 |
| 设计方案/模块规范/架构决策 | `docs/design/`（训练相关入 `design/training/`） | 新组件先查 `configs/model/module_registry/quick_reference.yaml`，避免重复造组件 |
| 问题台账 | `docs/problems/1_model_side` 或 `2_system_side` 或 `3_model_system_side` | 按所属侧分桶，不建第 4 个子目录 |
| 任务说明 | `docs/tasks/`（进行中）/ `completed/`（结项后） | 结项即从 tasks 归档到 completed |
| 数学/数值验证 | `docs/math_validation/` | 附可复算依据 |
| 服务架构/最佳实践 | `docs/services/` 对应子目录 | 入既有子目录，不新增层级 |
| 调研摘要 | `docs/research/` | 标注来源日期 |
| 规则说明 | 根目录 `PROJECT_RULES.md` 为真源；`docs/rules/` 仅放说明性文档 | 改规则只改根目录真源，再跑 `python scripts/check_rule_sync.py --fix` |
| 已归档/旧版材料 | `docs/archive/` | 只进不出，不回写现行目录 |
| 作废文档 | `docs/invalid/` | 确属无效才移入，勿直接删除 |

**强制检查（放置前）：**
1. 新文档先查 `docs/validation/_P系列专项文档统一索引.md`（P 编号）与 `configs/model/module_registry/quick_reference.yaml`（是否已有同类组件/文档）；
2. 单文件行数遵守规则 G 硬约束；Mixin/长文件按 P168 拆分，不在 docs 根堆大文件；
3. 根目录白名单外不新建目录；新文档直接落到上表对应目录；
4. 提交遵守规则 S：多执行线提交须标注责任人与责任边界。

---

## 四、docs 根现有文件（仅供了解，勿擅改）

`习概备考理解手册.md`、`习概通俗理解版.md`、`专项文档_聊天记录整理.md`、`alignment_strategy.md`、`DOCUMENT_STATUS.md`、`NZT脑域开发与生物编程光控基因编辑专项研讨总结.md`、`TASKS.md`（另含 `path_health_report_20260713.json`、`project_status_roadmap.html` 两个非 md 文件）。新文档一律按下表进子目录，**不要堆在 docs 根**。

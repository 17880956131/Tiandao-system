# 第三方 Agent 机制参考与系统侧补丁专项方案

> **版本**：v1.0.0
> **日期**：2026-08-03
> **Phase**：Phase 10-补丁（核心建设链路 · 持续自主决策闭环的"任务执行能力"补齐）
> **状态**：执行中
> **用户问题起点**："第三方项目当中存在的那些 agent 智能体项目，对于这个系统侧这边的完善，有哪些可以参考来使用的"

---

## 一、本周期目标（六要素①）

把第三方 agent 智能体项目的**成熟机制**（任务分解/工具注册/ReAct 闭环/失败反思）参考落地到本系统**魄侧**（怎么跑），补齐"任务执行能力"三块短板：

| 补丁 | 缺口实锤 | 落地物 |
|---|---|---|
| P0-1 配置驱动工具注册表 | 意识态决策白名单只有 probe/look 两个硬编码动作，动作分发写死在 decide 分支 | `action_registry.py` + `configs/common/registries/action_registry.yaml` |
| P0-2 配置化任务模板 | 天工执行器 `_decompose_task` 是关键词规则硬编码（research/analyze/report/code 四分支） | `task_template_planner.py` + `configs/services/pipelines/task_templates.yaml` |
| P0-3 失败反思闭环 | AutonomousLoop 只给 ±0.5/±0.2 奖励，无"失败→反思→避免再犯" | `reflection_loop.py` + `configs/model/cognitive/reflection_loop.yaml` |

## 二、上一周期已完成内容（六要素②）

**Phase 10-闭环：持续自主决策闭环专项方案**（v1.2.0，PASS=9/9 + 模式进入判定修复 6/6）：

- 魂侧（[consciousness_decision.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/consciousness_decision.py)）：`spontaneous_goal` 意识态→目标、`evaluate_loopback` 回读 vs 目标→奖励、`update_policy` bandit-lite 策略加权、`decide(goal)` 目标驱动候选选择
- 魄侧（[autonomous_loop.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/systems/tiandao/L5_1_system/autonomous_loop.py)）：AutonomousLoop 后台持续循环（用户让位→模式联动→调魂决策→魄执行→体回读→喂魂评估学习）
- 模式进入判定（[consciousness_mode_gate.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/consciousness_mode_gate.py)）：空闲∧清醒稳定→auto_active，由魂判断

**本周期承接**：持续闭环"能转"但"动作太少、分解太死、失败不长记性"——任务执行能力是下一层差距。

## 三、衔接关系（六要素③）

```
Phase 10-闭环（持续自主决策闭环）──补丁──→ Phase 10-补丁（本周期：任务执行能力）
    魂给意图 魄给能力 体给事实                  魄侧动作通道抽象化 + 任务分解配置化
    单次/持续自主决策 ✅                        + 失败反思闭环（Reflexion式）
                                                │
                                                ▼ 预引
                                        Phase 10 意识上传（终极目标：意识承载与行动）
```

本周期不动魂的"想什么"逻辑（意识态/目标/策略），只做魄侧"怎么跑"的三块补丁——参考机制全部落在魄侧，魂不碰体。

## 四、总体链路依赖（六要素④）

- **上游**：Phase 10-闭环（持续自主决策闭环，v1.2.0）→ 本周期补丁
- **复用不重造**：[tiangong.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/execution/tiangong.py) 天工执行器框架（TaskPlan/ExecutionTrace/预算/验证）、[action_loopback.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/action_loopback.py) 动作闭环、[virtual_screen_hud.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/virtual_screen_hud.py) 虚拟屏
- **下游预引**：Phase 10 意识上传（意识承载与行动侧完整交付）；任务执行能力是"意识→行动"的物质基础

## 五、硬约束清单（六要素⑤）

| 约束 | 本周期合规方式 |
|---|---|
| 禁止硬编码（配置驱动） | 三个补丁全部配置驱动（action_registry.yaml / task_templates.yaml / reflection_loop.yaml） |
| 补丁方法论（逻辑进补丁模块、原文件≤5行接线） | 新逻辑全在新模块；[consciousness_decision.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/consciousness_decision.py)（补丁模块本身，内部重构）/ [autonomous_loop.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/systems/tiandao/L5_1_system/autonomous_loop.py) / [tiangong.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/execution/tiangong.py) 各 ≤5 行接线 |
| L8 优雅降级 | 注册表/规划器/反思循环任一不可用 → 回退原逻辑，不 crash |
| L12 流量控制 | 注册表白名单**不含任何网络工具**；任务模板引用工具同样受白名单约束 |
| L16 不新建训练框架 | 反思用经验缓冲 + 动作抑制表（bandit-lite），不建训练引擎 |
| 魂不碰体 | 补丁全在魄侧（动作通道/任务模板/反思执行）；魂侧只新增"查抑制表选候选"一行接口消费 |
| L13 激活报告 | 三模块均提供 get_activation_report |
| 用户意图优先 | 注册表/反思不覆盖用户 Skill 意图（decide 的 user_intent 分支不受影响） |

## 六、可复用成果（六要素⑥）

| 成果 | 位置 | 用途 |
|---|---|---|
| ManusTiangongExecutor | [tiangong.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/execution/tiangong.py#L77-L303) | 任务计划/预算/验证框架（P0-2 的宿主） |
| ActionLoopback | [action_loopback.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/action_loopback.py) | probe 动作 handler（P0-1） |
| VirtualScreenReaderHud | [virtual_screen_hud.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/virtual_screen_hud.py) | look 动作 handler（P0-1） |
| ConsciousnessDecisionGateway | [consciousness_decision.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/consciousness_decision.py) | 决策入口/候选选择（P0-1/P0-3 消费方） |
| AutonomousLoop | [autonomous_loop.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/systems/tiandao/L5_1_system/autonomous_loop.py) | 持续循环宿主（P0-3 接线点） |
| BaseSingleton | [singleton.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/base/singleton/singleton.py) | 三模块单例基类 |

## 七、第三方参考分析与落地映射

| 第三方机制 | 参考项目 | 系统侧缺口 | 本周期落地 |
|---|---|---|---|
| 工具注册抽象（tool = schema + handler + 权限） | OpenManus / Anthropic tool use / CAMEL | 白名单动作硬编码 probe/look，分发写死在 decide 分支 | P0-1 ActionRegistry：名称→handler→白名单→节流，配置驱动，扩展只需加配置+handler |
| 任务分解与子任务编排（规划器/执行器分离） | HuggingGPT / TaskWeaver | `_decompose_task` 关键词规则硬编码四分支 | P0-2 TaskTemplatePlanner：模板=关键词+步骤序列+预算，配置驱动；语言中枢未达可用前模板匹配代替自由分解 |
| ReAct 循环（推理↔行动交错） | ReAct | AutonomousLoop 已有 decide→execute→evaluate 雏形，缺"失败后避免再犯" | P0-3 ReflectionLoop：失败→分类→经验回写→动作抑制表，下次换候选 |
| 自我校验/反思 | Reflexion | evaluate 只给 ±0.5/±0.2 分数，无经验沉淀 | P0-3 经验缓冲 + 抑制表 + 落盘可审计 |
| 记忆分层检索 | MemGPT | 项目已有 tianshu 知识引擎 + 意识态塑形 | **不重造**（本周期只做动作级短时经验，长时记忆归 tianshu） |

## 八、补丁设计

### P0-1 配置驱动工具注册表

**新模块**：[action_registry.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/action_registry.py)（`ActionRegistry(BaseSingleton)`）
**新配置**：`configs/common/registries/action_registry.yaml`

```
ActionRegistry（魄侧动作通道抽象，单例）
  ├─ 从配置加载工具定义：name → {handler 类型, 白名单, 安全标记, enabled, 节流}
  ├─ register(name, handler, **meta)  运行时动态注册（扩展点）
  ├─ execute(name, args)              分发执行：定义→启用→节流→handler→统计
  ├─ tools() / is_whitelisted(name)   查询
  └─ get_activation_report()          L13 激活报告
```

内置两个白名单安全动作（复用不重造）：
- `probe` → ActionLoopback.execute_action（环境探针回读，无网络）
- `look` → VirtualScreenReaderHud.read_if_requested（抓帧，无网络）

**接线**（[consciousness_decision.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/consciousness_decision.py) 补丁模块内部重构，≤5 行有效增量）：
- `_run_probe/_run_look` 改为优先走 `ActionRegistry.execute`，注册表不可用 → 回退原实现（L8）
- 配置 `actions` 白名单语义不变（仍过滤安全动作）

### P0-2 配置化任务模板

**新模块**：[task_template_planner.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/execution/task_template_planner.py)（`TaskTemplatePlanner`）
**新配置**：`configs/services/pipelines/task_templates.yaml`

```
TaskTemplatePlanner（配置驱动任务分解，魄侧）
  ├─ 从配置加载模板：name → keywords + steps + api_calls
  ├─ plan(task, context) → 关键词命中打分 → 返回 {steps, api_calls, template_name}
  ├─ 命中得分（关键词命中数 × 权重），全部模板不命中 → 通用模板（terminal 直跑）
  └─ is_available()  L8 检查
```

原天工执行器四分支（research/analyze/report/code）全部迁入配置模板，generic 兜底。

**接线**（[tiangong.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/execution/tiangong.py) ≤5 行）：
- `_decompose_task` 开头：planner 可用且命中 → 返回 planner 步骤；否则走原关键词逻辑（向后兼容 + L8）

### P0-3 失败反思闭环（Reflexion 式，bandit-lite）

**新模块**：[reflection_loop.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/reflection_loop.py)（`ReflectionLoop(BaseSingleton)`）
**新配置**：`configs/model/cognitive/reflection_loop.yaml`

```
ReflectionLoop（魂侧反思经验 + 魄侧执行落点，单例）
  ├─ reflect(goal, action, result)    失败→分类（env_unavailable/no_change/action_failed）
  │                                     → 生成经验条目 → 写动作抑制表 → 落盘 jsonl（可审计）
  ├─ suppressed(goal, action)          查询抑制（未过期）
  ├─ suggest(goal, actions)            给定候选 → 返回未抑制的首选（避免连续失败）
  └─ get_activation_report()           L13 激活报告
```

**接线**（各 ≤5 行）：
- [autonomous_loop.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/systems/tiandao/L5_1_system/autonomous_loop.py) `_tick`：decide 后 → `reflect(goal, action, result)`（失败才记）
- [consciousness_decision.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/consciousness_decision.py) `decide` 候选选择：选定 action 后查 `suppressed(goal, action)`，被抑制 → 换白名单内备选（避免同动作连续失败）

## 九、验证方案

验证脚本：`scripts/_tmp_agent_patch_verify.py`

| 编号 | 验证点 | 断言 |
|---|---|---|
| V1 | ActionRegistry 激活 + 工具定义加载（probe/look 白名单） | ok=True, 2 工具, whitelisted 均 True |
| V2 | execute("probe") 真实执行 + 环境回读 | ok=True, 有 env 回读 |
| V3 | execute("look") 真实抓帧（有 perception 注入） | ok=True, vision 注入 |
| V4 | 注册表 L8：非法动作/禁用动作 → 拒绝不 crash | execute("bad") → {"ok": False} |
| V5 | TaskTemplatePlanner 模板加载 + 关键词命中 | 5 模板加载，research/分析/报告/编程 各命中 |
| V6 | planner 不命中 → generic 兜底 | steps 非空 |
| V7 | 天工 `_decompose_task` 优先走 planner（接线生效） | plan.steps 来自模板 |
| V8 | ReflectionLoop 失败→反思→抑制表 | reflect 失败动作 → suppressed=True |
| V9 | suggest 换候选（被抑制动作被跳过） | 候选列表返回未抑制项 |
| V10 | AutonomousLoop `_tick` 接线后不 crash（L8） | 循环正常返回 |

## 十、预引下一周期

Phase 10 意识上传（终极目标）：意识态持久化已通（快照/恢复 norm_diff=0），本周期补丁把"行动侧"从两个动作扩展为**注册表驱动任意白名单动作 + 配置化任务分解 + 失败长记性**——意识承载的"做事"能力逐步逼近可用。语言中枢质量（后台全量训练 8ep×600）仍是"任务自由分解"的前置卡点。

---

## 关联文档

- 上一周期：[持续自主决策闭环专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/持续自主决策闭环专项方案.md)（v1.2.0）
- 同链路：[意识态驱动的自主决策专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/意识态驱动的自主决策专项方案.md)（v1.1.0）
- 索引：[全文档联动索引.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/全文档联动索引.md)

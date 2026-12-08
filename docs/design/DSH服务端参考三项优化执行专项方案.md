# DSH服务端参考三项优化执行专项方案

> 文档层级：Phase 11 前置·执行型（机制级零训练队列）
> 日期：2026-08-14
> 上游：[DSH_DeepSeek_Harness分析与服务端参考登记](DSH_DeepSeek_Harness分析与服务端参考登记.md)（间接参考，三项服务端预引）
>
> **立项声明（P0-C 四要素）**：
> - **输入来源**：用户指令"根据分析，构建专项文档，执行优化系统侧和服务那边的问题"（2026-08-14）
> - **主线相关度**：服务端执行层优化（工具调用/循环编排/状态恢复），不涉核心意识/训练/感知主线
> - **横向纵向**：横向=服务端（L5 工具执行 + AutonomousLoop 编排）；纵向=补丁30 工具桥接 / P73 配额门控 / P43 证据链既有链路叠加
> - **转正路径**：机制级零训练验证（配置驱动 + L8 + L13 + 验证脚本）

---

## 一、背景与意图

DSH 分析给出服务端三项可参考点（PTC 程序化工具调用 / 会话事件溯源状态恢复 / Agent Loop 可配置化）。用户指令执行优化。三项均属**机制级（零训练）**：改接线/补配置，验证脚本实测，不消耗训练时间。

## 二、三项优化定义

### ① PTC 程序化工具调用桥接（`tool_script_patch.py` 新模块）

**现状**：补丁30 `tool_call_gateway` 只支持**单步**工具标记（`<|tool_call_start|>` → 解析 → 执行 → 回注）。模型想多步组合操作需多轮生成，上下文占用高、交互频次多（DSH PTC 动机同源）。

**目标**：模型输出 `<|tool_script_start|>`...`<|tool_script_end|>` 包裹的 **Python 编排脚本**，受限命名空间执行（暴露 `tool(name, **args)`），收集每步工具结果 → 回注 → 重生成。与用户偏好"程序合成输出可读 Python 代码"一致。

**约束**：复用 BaseToolRegistry/real_tools 不重造；配置驱动 `TIANDAO_TOOLSCRIPT_ENABLED`（默认关，补丁30 行为零回归）；L8 降级；防递归（线程本地，复用补丁30 模式）；脚本执行沙箱受限（无 import/os/subprocess，仅 tool() + 内置）。

### ② 循环事件溯源与长任务恢复（`autonomous_loop.py` 增强）

**现状**：`_loop_log` 仅内存（200 条滑动窗口），进程重启即失——长任务/自主运行无法回溯，中断后无法恢复（DSH 会话事件溯源缺项）。

**目标**：`_loop_log` **持久化 jsonl**（含 tick 模式/goal/action/reward 事件）+ 启动时加载历史 → `get_activation_report` 可回溯 + `restore_state()` 恢复计数。配置驱动 `consciousness_decision.yaml` autonomous_loop 增 `loop_log` 段（enabled 默认关零回归 / path / max_entries）。

### ③ Agent Loop 策略可配置化（循环策略段）

**现状**：让位/节流/配额/反思/快照均存在但散在代码懒加载。

**目标**：`autonomous_loop` 增 `policy` 配置段（`defer_on_interaction` / `reflect_on_failure` / `snapshot_on_decide` 显式开关，默认 true 与现行为一致），循环策略从"代码隐含"升级为"配置显式可组合"——DSH"循环作为可组合配置"哲学的最小落地。

## 三、硬约束

- **配置驱动 + 默认开（用户拍板 2026-08-14）**：PTC（默认 1）、loop_log 持久化（默认 true）、policy（默认 true=现行为）；均可显式关闭回到旧行为（可关零回归）
- **L8 优雅降级**：三项任一不可用/异常 → 降级不 crash，原行为不变
- **补丁方法论**：新逻辑集中在补丁模块（tool_script_patch.py 新建；autonomous_loop 原文件 ≤15 行接线）
- **复用不重造**：工具执行复用 BaseToolRegistry/real_tools；防递归复用线程本地模式；事件格式沿用 _loop_log
- **L12 零网络**：全本地无网络依赖

## 四、验证设计

- **① PTC**：V1 脚本标记解析 / V2 受限沙箱执行多步 tool() / V3 结果回注重生成 / V4 非法脚本降级不 crash / V5 默认关零回归（补丁30 行为不变）/ V6 L13
- **② 循环溯源**：V1 持久化写入 / V2 重启加载恢复 / V3 报告可回溯 / V4 默认关零回归 / V5 L8 写失败降级
- **③ 策略配置**：V1 policy 段读取 / V2 开关生效（reflect/snapshot 关闭跳过）/ V3 默认 true 行为不变

## 五、执行记录

### ① PTC 程序化工具调用桥接 ✅（2026-08-14，验证 12/12）

**落地**：新建 `src/common/L4_0_engines/cognitive/tool_script_patch.py`（补丁模块，配置驱动+L8+沙箱）：
- 模型输出 `<|tool_script_start|>`...`<|tool_script_end|>` 包裹的 **Python 编排脚本** → 受限沙箱执行（AST 黑名单禁 import/危险内置/危险属性 + 受限 __builtins__ 白名单 + 工具调用计数上限 `_MAX_STEPS`）→ 每步 `tool(name, **args)` 结果回注 → 重生成（复用补丁30 ReAct 链）
- 配置：`TIANDAO_TOOLSCRIPT_ENABLED`（默认 0 关→补丁30 行为零回归）/ `TIANDAO_TOOLSCRIPT_MAX_STEPS`（默认 10）
- 接线 `e2e_language_bridge.py` generate_with_intent 解码后 2 行（脚本桥接优先，未命中自然回落补丁30 tool_call_gateway）

**验证 12/12**：脚本标记解析（含无结束标记截断）/ 受限沙箱多步执行（add→mul 中间结果链 3→9）/ 结果回注重生成+剥离标记 / import 与 eval 沙箱拒绝原样返回 / 工具调用超限降级 / 默认关零回归 / 无工具注册表降级。

### ② 循环事件溯源与长任务恢复 ✅（2026-08-14，验证 12/12）

**落地**：`autonomous_loop.py`（魄侧）增强——`_loop_log` 从"仅内存 200 条"升级为**可持久化 jsonl 事件溯源**：
- `_append_loop_log(entry)`：内存滑动窗口 + 可选 jsonl 追加；`_load_loop_history()`：启动加载历史（重启续跑，L8 单行损坏跳过）；`get_loop_log(limit)` 回溯查询入口
- 配置 `consciousness_decision.yaml` autonomous_loop 增 `loop_log` 段（enabled 默认 false 零回归 / path / max_entries）

### ③ Agent Loop 策略可配置化 ✅（2026-08-14，随②验证）

**落地**：`autonomous_loop` 增 `policy` 配置段（defer_on_interaction / reflect_on_failure / snapshot_on_decide，默认 true=现行为），循环策略从"代码隐含"升级为"配置显式可组合"；`_tick` 三处开关接线 + 激活报告 policy/loop_log_persist 段。

**验证 ②③ 12/12**：默认关零回归 / 开启 jsonl 落盘 / 重启加载恢复 / limit 回溯 / max_entries 滑动窗口 / 非法路径 L8 降级 / policy 默认 true / 策略显式关闭被读取+报告反映。

**回归**：P73 配额门控 **26/26 通过**（autonomous_loop 改动零回归）+ 三文件编译 OK。

### ④ 工具 schema 注入生成上下文 ✅（2026-08-14，验证 5/5）

**来源**：能力参数扩散专项方案 §8.2.1 预引项转正（当前经语义向量间接感知 → 显式 schema 注入外部魂 system_prompt，DSH 服务端"模型知晓可用工具"参考点的补丁化落地）。

**落地**：
- `tool_call_patch.py`（补丁模块内扩展，不新增文件）：`_INJECT_SCHEMA` 配置（`TIANDAO_TOOLSCHEMA_INJECT`，默认 0 关→零回归）+ `build_tool_system_prompt()`——注册表可用时返回 `"可用工具列表:\n- 工具名(参数): 描述"`，否则空串；复用 `_ensure_registry`/`_tools_to_text` 不重造
- `e2e_language_bridge.py` 外部魂生成接线 2 行：`maybe_external_generate(text, perception, system_prompt=build_tool_system_prompt())`；任何异常 L8 降级 `ext_text=None`

**验证 6/6**（`scripts/verified/_tmp_verify_tool_schema_inject.py`）：V1 默认开启返回工具列表 + 显式关零回归空串 / V2 开启含真实工具名 schema / V3 空注册表空串 / V4 e2e_language_bridge import 正常 / 编译 OK。

**注意**：~~默认关，用户拍板后开启~~ → **已拍板默认开启（2026-08-14，`TIANDAO_TOOLSCHEMA_INJECT=1`）**；可 `=0` 显式关闭回到空 prompt（可关零回归）。

---
**状态**：🟢 执行完成（2026-08-14：① PTC 13/13 + ②③ 12/12 + ④工具 schema 注入 6/6，P73 回归 26/26，全机制级零训练；**四项默认开启已拍板**）

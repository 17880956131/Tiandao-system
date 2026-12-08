# DSH源码精读对照优化专项方案

> 文档层级：Phase 11 前置·执行型（机制级零训练队列·DSH 轮第 2 轮）
> 日期：2026-08-14
> 上游：[DSH服务端参考三项优化执行专项方案](DSH服务端参考三项优化执行专项方案.md)（轮 1，三项优化 + 工具 schema 注入已转正）
> 依据：用户指令"分析参考 `services/third_party/deepseek-harness-master` 源代码，优化实现细节"（2026-08-14）
>
> **立项声明（P0-C 四要素）**：
> - **输入来源**：用户指令（2026-08-14）+ DSH 完整源码在本地（services/third_party/deepseek-harness-master）
> - **主线相关度**：服务端执行层细节加固（PTC 沙箱/工具循环/事件溯源/schema 文本化），不涉核心意识/训练/感知主线
> - **横向纵向**：横向=服务端（L4_0_engines cognitive 工具桥接 + L5_1 autonomous_loop）；纵向=轮1 补丁30/DSH①/②/③ 既有链路叠加
> - **转正路径**：机制级零训练验证（配置驱动 + L8 + L13 + 验证脚本）

---

## 一、背景与意图

轮1（DSH 三项优化 + 工具 schema 注入）基于视频间接分析。用户本次提供 **DSH 完整源码**（`services/third_party/deepseek-harness-master`），要求精读源码、对照优化实现细节。三路并行调研精读 60+ 源文件（packages/core、packages/sandbox、packages/session、packages/goal、packages/guard、packages/interaction、docs/subsystems/*、docs/defensive-patterns.md 等），对照现有 Python 实现逐点比对，筛出 **4 项确定性差距**——DSH 源码明确存在而本项目缺失/薄弱、且机制级零训练可验证的实现细节。全部配置驱动默认合理、L8 降级、补丁方法 ≤5 行接线。

## 二、源码精读对照分析（三路调研汇总）

### 2.1 循环/事件溯源域（对照 autonomous_loop）

| DSH 机制 | 源位置 | 本项目现状 | 差距判定 |
|---|---|---|---|
| append-only 事件日志唯一真相 + 派生历史 | packages/core/session/src/types.ts | `_loop_log` 内存窗口+可选 jsonl | 弱对齐（事件粒度够） |
| seq 连续契约 + SESSION_FORMAT_VERSION 拒绝未知 | session-persistence-jsonl/src/format.ts | 无 seq/版本字段 | **缺** |
| 崩溃恢复=截撕裂尾 + 合成关闭孤儿 turn | packages/core/session/src/repair.ts | 坏行 `continue` 跳过，撕裂尾滞留文件累积脏数据 | **缺撕裂尾截断** |
| write-behind 批量窗口 + flush 显式耐久屏障 | session-persistence/src/write-behind.ts | 同步逐条写（量小可接受） | 可保持 |
| idle/maintenance/running 三相 + 让位 | core/agent-loop/src/agent.ts | defer_on_interaction 策略已落地 | 已对齐 |
| 语义检查点（request 前/工具前/下一步前 flush） | session-checkpoint-policy | snapshot_on_decide 已落地 | 已对齐 |

### 2.2 工具调用域（对照 tool_call_patch / tool_script_patch）

| DSH 机制 | 源位置 | 本项目现状 | 差距判定 |
|---|---|---|---|
| ToolSchema 白名单投影 + 深拷贝 | core/tools/src/index.ts:1256 | 仅取 name/parameters/description | 已对齐 |
| 确定性排序（lexicographic） | core/system-prompt/src/index.ts:164 | 按注册顺序 | **缺** |
| 参数必填/类型/默认标注 | core/tools/src/py-types.ts | 仅参数名 | **弱** |
| 工具结果同构 tool-result block（toolCallId+isError） | llm/src/message.ts:231 | format_tool_response 已含 name/response | 已对齐 |
| 单工具失败结构化 isError 不中断回合 | tools.md:353-404 | `_safe_execute` 返回 `{"error": ...}` | 已对齐 |
| repeat-tool-reminder 循环卫生（参数规范化+连续计数+阈值+用户插话重置） | guard/repeat-tool-reminder | 无连续同参检测 | **缺** |

### 2.3 沙箱域（对照 tool_script_patch._exec_script）

| DSH 机制 | 源位置 | 本项目现状 | 差距判定 |
|---|---|---|---|
| 双重时间预算（CPU 忙碌 + 墙钟） | code-runtime-worker-thread | 仅 `_MAX_STEPS` 计数，`while True` 死循环可卡死生成线程 | **缺** |
| 输出字节上限显式失败 | code-runtime/bootstrap.ts | 结果列表无上限 | **缺** |
| 失败分类正交（exception/timeout/abort/output-limit） | code-runtime.md:151 | 单一降级路径无分类 | **缺** |
| 绑定函数唯一 IO 通道 + 受限 builtins | code-mode.ts | tool() + 受限 __builtins__ | 已对齐 |
| AST 黑名单 + 受限命名空间 | code-mode.ts | 已实现（补充防线） | 已对齐 |

### 2.4 沙箱/权限域（对照安全原则）

| DSH 机制 | 源位置 | 本项目现状 | 差距判定 |
|---|---|---|---|
| RunnerFailureRule 三重证据分类（退出码+informational+签名） | sandbox/src/index.ts:81 | AST 拒绝直接 ValueError→L8 降级 | 弱（本项目沙箱是脚本静态检查，非子进程 runner，证据分类需求低） | 
| 环境变量 scrubbing（KEY/SECRET/TOKEN） | subprocess-local/spawn.ts:37 | 无子进程执行（execute_code 工具内部有 sandbox） | 不在本轮范围 |
| Enforcement full/partial 诚实报告 | sandbox/src/index.ts:59 | L8 报告失败原因 | 弱对齐 |
| 进程树终止（SIGTERM→SIGKILL + job） | subprocess-local/spawn.ts:439 | execute_code 有 timeout_ms | 不在本轮范围 |

## 三、四项优化定义

### ① PTC 脚本沙箱防御补强（tool_script_patch.py）

**现状**：`_exec_script` 仅有 AST 黑名单 + `_MAX_STEPS` 工具调用计数。模型生成的脚本若含 `while True: pass`（无工具调用），沙箱无时间预算 → **卡死生成线程**；工具结果无字节上限 → 超大结果撑爆回注上下文。

**目标**（对齐 DSH code-runtime 三重预算）：
- **墙钟超时**：`TIANDAO_TOOLSCRIPT_MAX_WALL_MS`（默认 5000ms）——脚本执行超时 → 分类为 `timeout` 降级返回原文，不卡死
- **结果字节上限**：`TIANDAO_TOOLSCRIPT_MAX_RESULT_CHARS`（默认 4000）——每步工具结果超限截断 + 尾标
- **失败分类正交**：`_exec_script` 返回/抛出时携带分类（`sandbox`静态拒绝 / `timeout` 墙钟超时 / `limit` 输出超限 / `script` 脚本异常），L13 报告可区分

**约束**：默认值足够宽（5s/4000 字符），正常脚本零影响；未启用（默认关）零回归。

### ② 循环卫生：连续同参工具调用检测（tool_call_patch.py）

**现状**：`tool_call_gateway` ReAct 多轮循环中，模型可能反复输出同一工具同一参数（如连续 5 次 `read_file(path=同一文件)`），每轮都重生成 → 空耗 token 与时间。

**目标**（对齐 DSH guard/repeat-tool-reminder）：
- 跨轮规范化统计调用 key = `(tool_name, 参数深排序序列化)`；**连续**相同 ≥ `TIANDAO_TOOLCALL_REPEAT_LIMIT`（默认 3，0=关闭）→ 停止重生成，返回当前文本 + 日志警告（观察-提示，不拦截单次）
- 用户新输入天然重置（gateway 每次调用是新会话入口，内部历史只在当次调用内统计——与 DSH"用户插话重置"语义一致）

**约束**：只在"连续同参 ≥ 阈值"触发，正常多轮工具链零影响；默认开启（补丁30 默认开）。

### ③ 循环溯源韧性：撕裂尾截断 + seq 事件契约（autonomous_loop.py）

**现状**：`_load_loop_history` 对 JSON 坏行 `continue` 跳过；若坏行是**进程崩溃时的撕裂尾**（写一半），会滞留文件末尾，下次 append 追加到坏行之后 → 脏数据累积。

**目标**（对齐 DSH repair.ts 截撕裂尾）：
- 加载时**末尾撕裂行截断**（记为 `tail_truncated` 计数），中间坏行仍跳过（L8）
- entry 自动附加 `seq`（单调连续，加载后续号）+ `version: 1`——事件契约可审计（对齐 seq 连续契约）；旧日志无 seq 条目兼容保留
- L13 激活报告含 `tail_truncated` / `last_seq`

**约束**：loop_log 默认关零回归；开启后行为仅更健壮。

### ④ 工具 schema 文本化统一（tool_call_patch._tools_to_text + tool_script_patch 复用）

**现状**：`- 工具名(参数): 描述` 按注册顺序、仅参数名；tool_script_patch 有同逻辑重复实现。

**目标**（对齐 DSH 确定性排序 + 必填标注 + DRY）：
- **确定性排序**：`sorted(metas, key=m.name)` lexicographic——同一工具集产生稳定 prompt（跨机器/跨注册序复现）
- **必填/可选标注**：`参数名:类型(必填/可选)`——`required=True` 标必填，有 default 标可选
- **DRY**：tool_script_patch 改 import 复用 tool_call_patch 的 `_tools_to_text`（删重复实现，1 行接线）

**约束**：输出文本顺序/格式变化仅影响提示词可读性，语义不变；默认关（注入）零回归，补丁30 tool_hint 文本变化不影响执行。

## 四、硬约束

- **L8 优雅降级**：四项任一异常/不可用 → 降级不 crash，原行为不变
- **配置驱动 + 默认开启（用户拍板 2026-08-14）**：①PTC 默认开（`TIANDAO_TOOLSCRIPT_ENABLED=1`）+ 超时/上限默认宽、②阈值默认 3 可关（`TIANDAO_TOOLCALL_REPEAT_LIMIT`）、③loop_log 默认开（yaml enabled: true）、④排序确定性（无开关）；所有开关可显式关闭回到旧行为（可关零回归，验证脚本覆盖）
- **补丁方法论**：修改集中在原补丁模块内（tool_call_patch / tool_script_patch / autonomous_loop），无新增文件接线
- **复用不重造**：④ 的 DRY 复用补丁30 `_tools_to_text`；② 检测复用 `_MAX_ROUNDS` 已有循环
- **L12 零网络**：全本地无网络依赖

## 五、验证设计

- **① 沙箱补强**：V1 死循环脚本墙钟超时降级不卡死 / V2 超大结果截断 / V3 失败分类（sandbox/timeout/limit 可区分）/ V4 正常脚本多步执行不受影响 / V5 默认关零回归
- **② 循环卫生**：V1 连续同参 3 次停止并留文本 / V2 不同参数不触发 / V3 阈值可配置 / V4 零回归（正常多轮工具链）
- **③ 溯源韧性**：V1 撕裂尾截断 / V2 seq 连续 / V3 旧日志兼容 / V4 L13 报告含 tail_truncated
- **④ schema 统一**：V1 确定性排序 / V2 必填可选标注 / V3 tool_script_patch 复用 import OK

## 六、执行记录

### ① PTC 脚本沙箱防御补强 ✅（2026-08-14，验证 6/6）

**落地**（`tool_script_patch.py`，补丁模块内扩展）：
- 新增 `ScriptExecError(kind, msg)` 分类异常——失败分类正交：`sandbox`（AST 静态拒绝）/ `timeout`（墙钟超时）/ `limit`（工具调用超限或结果超限）/ `script`（脚本自身异常）
- **墙钟超时**：`TIANDAO_TOOLSCRIPT_MAX_WALL_MS`（默认 5000ms）——`sys.settrace` 行级护栏，**纯 Python 死循环 `while True` 也能中断**（单线程内唯一可靠方案）
- **结果字节上限**：`TIANDAO_TOOLSCRIPT_MAX_RESULT_CHARS`（默认 4000）——单步结果超限截断 + `truncated` 标记
- gateway 捕获分类日志（`kind=...`），L13 可观测

**验证 6/6**：死循环超时 kind=timeout 不卡死 / 超大结果截断 / sandbox+script+limit 三分类可区分 / 正常多步脚本不受影响 / 默认关零回归。

### ② 循环卫生：连续同参工具调用检测 ✅（2026-08-14，验证 3/3）

**落地**（`tool_call_patch.py` tool_call_gateway 内，≤10 行）：
- `TIANDAO_TOOLCALL_REPEAT_LIMIT`（默认 3，0=关闭）——跨轮规范化 key = `(工具名, 参数深排序序列化)`；**连续**同参 ≥ 阈值 → 停止重生成防空耗 token + 日志警告（观察-提示不拦截单次，对齐 DSH repeat-tool-reminder 语义）
- 用户新输入天然重置（gateway 每次调用为独立会话入口）

**验证 3/3**：连续同参 3 次停止（bridge 仅重生成 2 次）/ 不同参数不触发跑满 / REPEAT_LIMIT=0 关闭。

### ③ 循环溯源韧性：撕裂尾截断 + seq 事件契约 ✅（2026-08-14，验证 4/4）

**落地**（`autonomous_loop.py`，补丁模块内增强）：
- **撕裂尾截断**（对齐 DSH repair.ts）：`_load_loop_history` 检测**末尾撕裂行**（进程崩溃写一半）→ 截断重写文件 + `tail_truncated` 计数；中间损坏行仍跳过（L8）
- **seq 事件契约**：`_append_loop_log` 自动附加 `seq`（单调连续，加载后从最大续号）+ `version=1`——事件可审计可重放；旧日志无 seq 条目兼容
- L13 报告 `loop_log_persist` 增 `last_seq` / `tail_truncated`

**验证 4/4**：撕裂尾被清除且计数=1 / seq 1,2,3 连续 + version=1 / 旧日志兼容新 seq 从 1 续 / 报告含 last_seq/tail_truncated。

### ④ 工具 schema 文本化统一 ✅（2026-08-14，验证 3/3）

**落地**（`tool_call_patch.py` `_tools_to_text` + `tool_script_patch.py` 复用）：
- **确定性排序**：工具按名称 lexicographic（跨机器/跨注册序稳定复现，对齐 DSH system-prompt `orderTools`）
- **必填/可选标注**：`参数名:类型(必填/可选)`——`required=True` 必填，有 default 可选
- **DRY**：tool_script_patch 删除本地重复实现，`import` 复用补丁30 `_tools_to_text`（同一对象）

**验证 3/3**：乱序注册输出按名排序 / 必填可选标注正确 / DRY 复用同一对象。

### 回归 ✅（2026-08-14）

- 综合验证脚本 `scripts/verified/_tmp_verify_dsh_source_read.py`：**25/25**（含默认开断言）
- PTC 脚本回归 13/13 + 循环溯源回归 12/12 + 工具 schema 注入回归 6/6（默认开断言 + 可关零回归）
- P73 配额门控 **26/26**（autonomous_loop 改动零回归）
- 三补丁模块 import + 编译 OK

### 用户拍板默认开启 ✅（2026-08-14）

四项优化按用户指令**默认开启**（`TIANDAO_TOOLSCRIPT_ENABLED=1` / `TIANDAO_TOOLSCHEMA_INJECT=1` / yaml `loop_log.enabled: true`；② `REPEAT_LIMIT=3` 本就默认开）。所有开关支持显式关闭回到旧行为（可关零回归，验证脚本覆盖断言）。

---
**状态**：🟢 执行完成（2026-08-14：① 6/6 + ② 3/3 + ③ 4/4 + ④ 3/3 = 综合 25/25，回归 13/13+12/12+6/6+P73 26/26，全机制级零训练；四项默认开启已拍板）

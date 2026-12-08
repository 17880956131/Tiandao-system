# P835 MCPHub 运行时管理接口与用户管理控制台专项

> **专项性质**：MCPHub 工具生态的模型管理接口（A）+ 用户可视化控制台（B），P168 Mixin 扩展范式，全配置化。
> **任务来源**：用户问「MCPHub 这些工具生态的管理界面/模型管理接口有没有做出来」→ 上轮核查结论：没有（MCPHub 仅 invoke/maybe_invoke/get_activation_report 三个公共方法，无任何运行时管理接口；工具注册是启动时一次性装配，改 yaml + 重启生效）→ 用户拍板「执行」已承诺方案。
> **编号冲突记录**：`allocate_p_number.py --next` 首次返回 834；写文档前按规则M 实查统一索引发现 **P834 已被并发线（性格-语气-音色机制核查与设计，索引 line 279 + 文件 P834_性格语气音色机制核查与设计.md 双在）占用** → 按闸门改取下一号，重跑脚本返回 835，索引 P835 零命中，采用 P835。
> **溯源（规则U）**：作者=本线执行智能体（AI 代理，组织者 + 子智能体「MCPHub管理接口Mixin」执行 A 部分、「用户管理界面HTML控制台」执行 B 部分）；生成日期=2026-10-20；工具来源=豆包（模型版本不可见，如实标注不编造模型名）；复核状态=集成阶段独立复验通过。

---

## 〇、背景与结论

MCPHub（`src/common/L4_0_engines/cognitive/mcp_hub.py`）此前只有调用面、无管理面。本线交付两件事：

- **A. 模型管理接口**：MCPHub 新增运行时管理能力（工具清单/启停/节流/外部 server 重连/审计查询），并自举注册为内部工具 `mcp_admin`——模型可经 `invoke("mcp_admin", {action:...})` 自主管理工具生态（用户原话强调「模型用来管理这些的接口」）。
- **B. 用户管理界面**：单文件 HTML 控制台 + tiny HTTP 取数服务（只读展示），用户浏览器打开即可见工具清单/启停状态/外部 server 状态/节流/调用统计/审计日志。

验收对照：①模型能经 `invoke("mcp_admin", {action:...})` 完成 list/status/audit 三个操作——✅ 探针实测 ok=True；②用户能打开 HTML 看到工具清单与状态——✅ `/api/status`、`/api/tools` live 连通返回真实数据；③架构审查零新增——✅ CRITICAL=0 / ERROR=2 他线预存 / WARNING=8 全预存 CODE-LEN；④文档如实记录限制——见「诚实边界」。

## 一、设计

### A. 管理接口（Mixin 扩展，非独立模块）

| 能力 | 方法 | 要点 |
|------|------|------|
| 工具清单 | `list_tools()` | name/type(internal\|external)/server_key/enabled/calls/ok/fail/last_ok/last_error/description/required 摘要 + 全局与 per-tool 节流 + 保护名单 + 外部 server 状态 + generated_at |
| 单工具详情 | `tool_status(name)` | 完整 schema、生效节流、enabled、protected、stats、来源 |
| 运行时启停 | `enable_tool(name)` / `disable_tool(name)` | `_tool_enabled` 布尔集；disable 后 invoke 返回「工具已禁用（mcp_admin）」；**保护名单内拒绝 disable（防模型自我锁死）**；未注册名拒绝；不改变 `_tool_handlers` 成员资格（白名单语义不变） |
| 外部重连 | `refresh_external(server_key)` | 复用 `_spawn_client/_rpc`；全成功才替换并 terminate 旧 proc（防孤儿 P491）；失败保留旧连接不崩；**撞名跳过**（与核心 `_connect_external_servers` 同语义：内部/既有工具优先，外部同名不覆盖——保护白名单/保护名单不被外部 server 劫持） |
| 节流调节 | `set_rate_limit(name, seconds)` | `*`/`global` 改全局，否则 per-tool（invoke 优先 per-tool、缺省回退全局）；`0 < seconds <= 300`（上下限配置化），非法不落盘 |
| 审计查询 | `query_audit(limit=20, tool=None, ok=None)` | `_tail_lines` 从尾反向读块（≤1MB，防大文件全读）；tool/ok 过滤；坏行计 skipped；文件缺失给 note 不崩 |
| 自举工具 | `_tool_mcp_admin(args)` | action 枚举 list/status/enable/disable/refresh/set_rate_limit/audit；返回 JSON 字符串；未知 action 抛 ValueError（invoke 统一包装 ok=False，与 governance mixin 同语义） |

**配置化（P363）**：全部管理参数进 `configs/model/cognitive/mcp_tools.yaml` 的 `mcp.admin` 段——`protected_tools`（默认 `[mcp_admin, web_query, memory_query]`，注释注明防自我锁死语义）/ `rate_limit_min: 0.1` / `rate_limit_max: 300.0` / `audit_max_lines: 200`。`mcp_admin` 工具条目（action 必填枚举 + tool/server_key/seconds/limit/ok 可选属性）追加进 `tools` 列表，走既有 internal 注册机制（`_register_internal_tools` 按 `getattr(self, "_tool_<name>")` 反射挂接，零新增机制）。

**审计复用**：管理动作经 `_admin_audit()` 写同一 JSONL 通道（路径派生与 maybe_invoke 一致：5×dirname 本文件 → 项目根/logs/mcp_tools.jsonl），行格式 `{ts, tool:"mcp_admin", ok, result_head, error}` + 附加 `action/target`；makedirs+append，异常静默。

**invoke 改动（最小化，2 处）**：①白名单检查后加禁用检查（`getattr(self, "_tool_enabled", {}).get(...)` 兜底——`_tool_enabled` 未初始化时行为不变）；②节流改 per-tool 优先、全局回退。未碰 `maybe_invoke` 审计内联与 `_connect_external_servers` 核心。

### B. 用户管理界面（只读控制台）

- **取数路径**：`tmp/mcp_admin_server.py`（纯标准库 http.server + ThreadingHTTPServer）仅绑 `127.0.0.1:0` 随机端口，路由全 GET 只读：`/`（托管控制台 HTML）、`/api/tools`、`/api/tool?name=`、`/api/audit?limit=&tool=&ok=`、`/api/status`（get_activation_report）。无 POST、无写端点、不开 CORS（页面与 API 同源由同一服务提供）。
- **控制台**：`tmp/mcp_admin_console.html` 单文件自包含（CSS/JS 全内联、原生 JS、无 emoji、SVG 状态圆点），区块：连接状态条 / 工具清单表 / 外部 server 状态 / 节流与调用统计 / 审计日志查询 / 只读操作引导（启停/节流/重连实际操作引导走 `invoke("mcp_admin", ...)` 或命令行，界面不做可写控件）。信息密度优先、反对消费级花哨 UI。
- **L8 降级**：MCPHub 初始化失败时服务仍启动、API 返回 hub 状态与错误信息。

## 二、实现（改动清单）

| 文件 | 状态 | 行数 | 说明 |
|------|------|------|------|
| `src/common/L4_0_engines/cognitive/mcp_hub_admin_mixin.py` | 新建 | 470（最长行 76 字符） | `MCPHubAdminMixin`，方法见设计表 + `_admin_post_init(cfg)`（从 mcp.admin 段初始化管理态）/`_tail_lines`/`_admin_audit_path`/`_admin_audit`/`_set_tool_enabled`；头部含规则U 溯源署名 |
| `src/common/L4_0_engines/cognitive/mcp_hub.py` | 修改 | 414（原 405） | import + 继承 `(MCPHubAdminMixin, MCPHubGovernanceMixin, BaseSingleton)` + `_on_init` 内 `_connect_external_servers()` 后一行 `self._admin_post_init(cfg)` + invoke 两处最小改动（禁用检查、per-tool 节流）；顺手把原 109 字符节流行拆为 `elapsed` 临时变量（行为不变） |
| `configs/model/cognitive/mcp_tools.yaml` | 修改 | — | `mcp.admin` 段（protected_tools/rate_limit_min/rate_limit_max/audit_max_lines + 防自我锁死注释）+ `tools` 追加 `mcp_admin` internal 条目 |
| `tmp/p834_admin_probe.py` | 探针 | 196 | P297 隔离不提交；无绝对路径；断言 38 项 |
| `tmp/mcp_admin_server.py` | 控制台服务 | 218 | 交付物（暂存 tmp/，见待办①） |
| `tmp/mcp_admin_console.html` | 控制台 | 417 | 交付物（暂存 tmp/，见待办①） |
| `docs/validation/P835_MCPHub运行时管理接口与用户管理控制台专项.md` | 新建 | 本文件 | — |

## 三、验证（全部实跑，非声称）

### 1. 探针 `tmp/p834_admin_probe.py`（集成阶段独立复跑 2 次）

**PASS=38 / FAIL=0，PROBE_OK**（python 退出码 0）。覆盖：
- py_compile × 3 文件 + yaml 解析 admin 段；
- `_admin_post_init` 挂载（hub.ok=True、6 工具含 mcp_admin 全启用、保护名单就位）；
- `list_tools` 顶层与每项字段齐全；`tool_status` 含 schema/节流/enabled/stats；未注册名拒绝；
- disable 正常路径 → invoke 返回「已禁用」→ enable 恢复 → invoke 不再报禁用（落到 schema 校验而非禁用拦截）；
- 保护名单拒绝 × 2（web_query/memory_query）；未注册 enable/disable 拒绝 × 2；
- refresh 不存在 server_key → ok=False 不崩、`_external_servers` 不变；
- set_rate_limit 边界：0 / -1 / 301 / 'abc' 拒绝，5 合法落盘，`*`/`global` 全局生效，未注册拒绝；
- query_audit：文件不存在 note、tool/ok 过滤、limit 截断、坏行 skipped；
- **invoke("mcp_admin") 自举实测 × 4**：action=list / status(web_query) / audit(limit=5) 全 ok=True；未知 action → ok=False。

### 2. 架构审查（`scripts/architecture_audit.py`）

**CRITICAL=0 / ERROR=2 / WARNING=8**。ERROR=2 = `adb_sensor_bridge` + `xpu_worker_client` REG-001（他线预存，与 P801–P833 基线一致）；WARNING=8 全为预存 CODE-LEN（generic/training_engine/whole_brain_component_mixin/consciousness_space/training_step_mixin/dashboard/system_orchestrator/serve_train_coordinator 均他线或既有文件）。**新文件 mcp_hub_admin_mixin.py 470 行、修改后 mcp_hub.py 414 行均未入列，零新增类别。**

### 3. 控制台 live 连通（集成阶段实测）

`tmp/mcp_admin_server.py` 起 `http://127.0.0.1:50078/`：
- `/api/status` → hub_ok=True，get_activation_report 真实数据（tool_count=5 + mcp_admin 计入 tools）；
- `/api/tools` → 6 工具全量（consciousness_metrics / mcp_admin / memory_query / mobile_governance / token_meter_report / web_query），enabled=True、rate_limit=5.0、protected_tools=[mcp_admin, web_query, memory_query]、external_servers.tianwang_mcp ok=false；
- `/api/tool?name=mcp_admin` → enabled=True、protected=True、type=internal；
- `/api/audit?limit=5` → ok=True、total=5（探针写入条目）；
- `/` → 200 text/html，正确托管控制台（doctype + viewport 合规）。

### 4. HTML 自检（html skill `scripts/shot.py`）

两轮：剩余 6 条 consoleErrors 全部为 `file://` 直开页面 fetch 同源 API 的预期失败（=未连接态，只能由 server 消除，非代码缺陷）；移动端输入框字号 <16px 问题已修复；桌面截图人工核对布局/空态/表单/引导区正常。

### 5. 审计日志清理

探针与管理测试共写入 84 行审计条目（文件此前不存在）。**已删除 `logs/mcp_tools.jsonl` 恢复「懒创建」原始态**——当前无真实工具调用，控制台空态「暂无日志」是真实状态。

## 四、诚实边界（如实记录限制，规则Q）

1. **refresh_external 成功路径未实机验证**：外部 server `tianwang_mcp` 在本环境启动失败（`_spawn_client` Popen 阶段 `OSError: [Errno 22] Invalid argument`，与既有 `_connect_external_servers` 行为一致，非本线引入）。失败路径（ok=False、`old_connection_kept:true`、半成品 proc 已 kill、注册表不变）为必过断言且已 PASS；成功路径逻辑按核心同范式实现，待真实环境实测（见待办）。
2. **控制台只读**：无鉴权写端点；启停/节流/重连实际操作经 `invoke("mcp_admin", ...)` 或命令行完成。若日后要做 UI 可写，需服务端校验来源（本线未做）。
3. **控制台文件暂存 tmp/**（P297 隔离不提交）：长期使用建议迁 `build/` 或自选目录，**两个文件必须保持同目录**（server 从自身目录读取 HTML）。
4. **改动落盘 ≠ 生产热生效**：生产进程在跑（pid 29708 等），本线全程只读不杀不强占，管理接口下次 boot 由看门狗重启进程加载后生效。
5. **探针独立进程验证机制 ≠ 生产运行态**：探针不 attach 生产内存、不写 data/。
6. **per-tool 节流**：per-tool 覆盖 + 全局回退；`set_rate_limit` 上下限 0.1~300 配置化，非法拒绝不落盘。
7. **list_tools description**：内部工具读配置 description；外部工具（tianwang_mcp 未接入成功）当前无 description 来源时显示空，待增强（见待办）。
8. **审计日志当前不存在**（懒创建），管理动作与 maybe_invoke 共用同一通道与格式，首条真实调用即建。

## 五、待办

1. 外部 MCP server 真实环境 refresh_external 成功路径实测（tianwang_mcp 本环境无法启动）。
2. 控制台永久落位决策（build/ 或自选目录，两文件同目录）与「UI 可写端点」的鉴权设计（如需）。
3. 外部工具 description 增强（注册时记录或从 server `tools/list` 的 description 字段采集，当前显示空）。
4. 生产 boot 后 mcp_admin 实际可用性复验（看门狗重启进程加载新代码后，`invoke("mcp_admin", {action:"list"})` 走一遍）。
5. refresh_external 不清理旧 server 已下线工具名（与核心 `_connect_external_servers` 从不清理语义一致，有意保留；如需清理另行设计）。

## 六、问题修正记录（规则Q 诚实）

1. **编号冲突（最重要修正）**：初查文件名最大 P833 → 跑脚本返回 834 → 集成写文档前实查统一索引发现 P834 已被并发线（性格-语气-音色）占用（索引 line 279 + 文件双在）→ 按规则M 改取 **P835**。教训：编号判定以统一索引登记为准，文件名扫描有时点差。
2. **集成审查发现 refresh_external 无条件覆盖同名 handler**：外部 server 可经 refresh 劫持内部/保护工具（如 `mcp_admin`）→ 修复为撞名跳过、与核心 `_connect_external_servers` 语义对齐，复跑探针 38/0 PASS。
3. 探针首跑 3 FAIL：`_tail_lines` 误删首行（仅当真从中间截断才该丢首行）/ 探针变量 `_yaml` 撞车 / 连续第 4 次 invoke 落在节流窗口内缺 sleep → 修复后 38/0。
4. 探针与管理测试写入审计日志 84 行 → 已清理恢复「无文件」原始态（见验证 §5）。
5. PowerShell stderr 配置扫描提示被当 NativeCommandError exit1，实 stdout 全 PASS 打印 PROBE_OK（同 P815–P833 记录，非失败）。

## 七、合规与提交纪律

- **P145**：无独立模块/独立训练器/独立验证脚本/补丁脚本——管理能力走 Mixin 继承扩展，控制台为独立交付物文件。
- **P168**：Mixin ≤500 行（470 ✓）、每行 ≤100 字符（76 ✓）。
- **P326**：先查 `quick_reference.yaml`（cognitive.mcp 子域仅 mobile_governance，无现成管理接口，新建无重复）。
- **P363**：全配置化（保护名单/节流上下限/audit_max_lines/mcp_admin 条目全在 yaml，代码零硬编码）。
- **P382**：探针/控制台路径用 `Path(__file__).resolve().parents[N]` 推导，无裸数据路径。
- **规则T**：探针放 tmp/ 不提交、不写绝对路径；不建 tests/ 文件（项目无 mcp 断言联动）。
- **规则S**：git 仅显式 add 本线文件，未 add -A；**共享文件归属边界**：`mcp_hub.py` 与 `mcp_tools.yaml` 工作树含 P830 他线未提交改动（governance mixin 挂接 / mobile_governance 条目），本线一并暂存提交，归属在此登记。
- **锁纪律**：生产进程（pid 29708 等）全程只读观察，未 kill/Stop-Process，改动落盘下次 boot 生效。
- 第三方依赖零新增（纯标准库 + 既有 yaml）。

## 八、验收对照

| 验收项 | 结果 |
|--------|------|
| 模型经 invoke("mcp_admin", {action:...}) 完成 list/status/audit | ✅ 探针实测 ok=True |
| 用户打开 HTML 看到工具清单与状态 | ✅ live 连通（/api/tools 6 工具全量 + 外部 server 状态） |
| 架构审查零新增 | ✅ CRITICAL=0 / ERROR=2 预存 / WARNING=8 预存 |
| 文档如实记录限制 | ✅ 见「诚实边界」§四 |

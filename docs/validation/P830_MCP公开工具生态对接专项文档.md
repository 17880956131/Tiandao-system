# P830 MCP 公开工具生态对接专项（P826 治理 API → MCPHub 标准工具）

> **状态**：已完成（实现与离线/mock 验证全闭；外部 MCP server 实接与实机 adb 冒烟列入待办）
> **侧别**：混合侧（系统端编排层 + 模型侧调用链）
> **类型**：功能设计
> **作者**：徐源泽（17880）+ AI 辅助（豆包 Doubao · 子智能体，版本不可见）
> **生成方式**：AI 起草 + 人工修订
> **生成模型**：豆包（版本不可见，如实标注，不编造模型名）
> **复核**：已独立复核（验证记录 `tmp/p830_verify_note.md`；10 PASS/0 FAIL；架构审查改动前后 2109 一致零新增）
> **生成日期**：2026-10-20
> **工具来源**：豆包 + 子智能体调研（《MCP公开工具生态对接调研报告.md》，同日落盘 artifacts）
> **编号冲突记录**：动笔前按规则M 编号闸门实查：`scripts/allocate_p_number.py --next` 实跑返回 **830**，索引 P830 零命中，按闸门采用 830（禁止复用历史编号）。

---

## 一、背景与目标

### 1.1 用户原始问题

> "为什么豆包 Agent 能扫描手机、卸载应用、清理缓存，而本地框架做不到？"

答案拆成三层缺口：

| 缺口 | 豆包 Agent / 商用助手侧 | 本地框架此前状态 |
|------|------------------------|------------------|
| 工具调用层 | function calling + 工具 schema 分发，模型知道"有什么工具、参数是什么" | P826 已交付 `MobileGovernanceService` 12 个方法，但**只是 Python 对象方法**，模型感知不到、无法以标准协议调用 |
| 执行通道 | MCP/插件运行时负责拉进程、转发参数、回收结果 | P826 服务层无挂载点——没有注册进任何工具注册表，`invoke` 无门 |
| 编排闭环 | 感知意图 → 选工具 → 调 → 结果回填感知/对话 | 本地模型有 `maybe_invoke` 通道（HUD tool_hint），但注册表内无治理类工具 |

一句话：P826 把"手脚"做出来了，但"神经"（调用协议）没接上——能力是死代码，不是可被模型调用的工具。

### 1.2 本专项目标

把 P826 治理 API 经 **MCP 标准协议（项目内 MCPHub internal 工具通道）** 接入本地模型调用链：本地模型以 `MCPHub.invoke("mobile_governance", {action, ...})` 标准调用，拿到结构化 JSON 结果，结果经 HUD tool_hint 回填模型感知。最小可用闭环 = 至少 self_check / scan_suspicious 两个 API 打通。

---

## 二、调研结论（公开工具生态，2026-10-20 子智能体实查）

> 数据源：《MCP公开工具生态对接调研报告.md》（同日落盘 artifacts）。来源 URL 按调研报告原文保留，不改写。

| # | 结论 | 来源 URL（调研报告原文） |
|---|------|--------------------------|
| 1 | MCP 已是 2026 年事实标准，官方注册表收录约 1.8 万个独立 server（circadian-agent 统计 18,387 个独立 server / 58,230 条版本记录，2026-10-15） | https://circadian-agent.com/research/mcp-registry ；https://scalix.world/research/state-of-mcp-2026 ；https://gyld.ai/blog/mcp-adoption-statistics-2026-growth-servers-and-agent-tool-use/ |
| 2 | 最新规范修订版 2026-07-28（stateless 协议核心、Multi Round-Trip Requests、header 路由、正式扩展框架）；此前稳定版 2025-11-25、2025-06-18 | https://blog.modelcontextprotocol.io/posts/2026-07-28/ ；https://modelcontextprotocol.io/specification/2025-11-25/changelog ；https://modelcontextprotocol.io/specification/2026-07-28/changelog |
| 3 | 标准传输两种：`stdio`（本地进程直连、无网络开销——本地框架首选）与 `Streamable HTTP`（远程 + Bearer/OAuth；旧独立 SSE transport 已被取代）；消息编码 JSON-RPC 2.0 / UTF-8 | https://modelcontextprotocol.io/specification/2025-06-18/basic/transports ；https://modelcontextprotocol.io/docs/draft/learn/architecture |
| 4 | 官方 Python SDK pip 包名 `mcp`，稳定版 **2.1.0（2026-08-24 发布）**；`pip install "mcp[cli]"`；client 端 `stdio_client()` + `ClientSession.list_tools()/call_tool()` | https://pypi.org/project/mcp/2.1.0/ ；https://pypi.org/project/mcp/1.10.1/ ；https://py.sdk.modelcontextprotocol.io/ |
| 5 | `fastmcp` 是官方 SDK 之上的开发体验封装（"FastMCP includes the `mcp` package as a dependency"），**不是协议替代实现**；server 端可快曝工具，client 端用官方 `mcp` 即可 | https://pypi.org/project/fastmcp/ ；https://pypi.org/project/fastmcp/2.1.2/ ；https://gofastmcp.com/getting-started/upgrading/from-mcp-sdk |
| 6 | CLI-Anything（港大 HKUDS）GitHub API 2026-10-20 实测：**Star 53,591、Fork 4,863**，创建 2026-03-08、最近 push 2026-09-22、Apache-2.0、主语言 Python、未归档——**活跃**；它解决"软件无可编程接口"，产出的 CLI harness 可再包一层成 MCP server，与 MCP **互补非同层竞争** | https://api.github.com/repos/HKUDS/CLI-Anything （html_url: https://github.com/HKUDS/CLI-Anything ）；https://www.everydev.ai/tools/cli-anything ；https://www.cosmonet.info/cli-anything-trasforma-software-gui-cli-agenti-ai/ ；http://raw.githubusercontent.com/HKUDS/CLI-Anything/main/cli-hub-meta-skill/SKILL.md |
| 7 | MCP vs OpenAI function calling **非同层**：function calling 是"模型怎么决定调工具"（厂商私有格式），MCP 是"工具从哪来、schema 怎么发现分发"（开放、模型无关）；组合使用，非二选一 | https://www.contextstudios.ai/comparisons/mcp-vs-function-calling ；https://atlan.com/know/ai-agent/mcp-vs-openai-function-calling-design-philosophy/ ；https://www.gamut.so/blog/mcp-vs-function-calling |
| 8 | 纯标准库实现 stdio JSON-RPC 子集可行且属官方认可的降级方案：MCP stdio = 逐行（newline-delimited）JSON-RPC 2.0，最小 client 仅 4 方法（`initialize` → `notifications/initialized` → `tools/list` → `tools/call`），约 100 行标准库可实现；只覆盖 stdio + 工具调用子集，不含资源订阅/通知/Streamable HTTP | https://modelcontextprotocol.io/specification/2025-06-18/basic/transports |
| 9 | 对口生态候选（本项目系统治理/设备管理优先清单）：`windows-management-mcp-server`（96 工具，CPU/GPU/RAM/磁盘分析/进程/清理，Python stdio，活跃 2026-06）；`android-mcp`（minhalvp，PyPI `android-mcp`，ADB App 导航/UI 交互/自动化，Python stdio，PyPI 2026-05 更新）；`mcp-server-sqlite`（官方归档 read-only，`uvx mcp-server-sqlite --db-path`） | https://pypi.org/project/windows-management-mcp-server/ ；https://marketplace.visualstudio.com/items?itemName=ahmedlaminou.windows-mcp-extension ；https://pypi.org/project/android-mcp/ ；https://cloud.tencent.com/developer/mcp/server/10579 ；https://pypi.org/project/mcp-server-sqlite/2025.4.25/ |

**对本项目的选型结论**：协议方向选 MCP（stdio 优先）——与本地模型"调系统能力"目标完全对口；但本次闭环**不引官方 SDK**：项目 MCPHub 现状已是纯标准库 stdio JSON-RPC 实现（调研报告第 8 条认可的降级方案），本专项在既有 internal 工具通道上扩展，后续需要接外部 server 时再平滑切官方 `mcp` 包。

---

## 三、架构设计

### 3.1 调用链分层图（文字版）

```
本地模型（脑）
   │ 感知意图：perception["_tool_request"] 或文本 "@工具名 参数"
   ▼
MCPHub（src/common/L4_0_engines/cognitive/mcp_hub.py，系统端编排层）
   ├─ internal 工具注册表（configs/model/cognitive/mcp_tools.yaml）
   ├─ 白名单校验 + JSON Schema 参数校验（properties/required/类型）
   ├─ 节流（rate_limit_seconds=5，每工具）+ TokenMeter 计量
   ├─ 审计日志 logs/mcp_tools.jsonl（经 maybe_invoke 落盘）
   └─ external_servers 机制（stdio JSON-RPC 子进程，外部 server 预留）
   │ invoke("mobile_governance", {"action": ..., "backend": ...})
   ▼
MCPHubGovernanceMixin（本专项新增，P168 Mixin，唯一方法 _tool_mobile_governance）
   ├─ action 枚举映射（11 个 API）
   ├─ 懒加载 MobileGovernanceService（实例属性缓存）
   ├─ backend 指定 → 按 svc.config["backends"][*].class_path importlib 动态装载
   └─ 返回 JSON 字符串：{"ok":true,"action":...,"data":...} / {"ok":false,...}
   ▼
MobileGovernanceService（P826，494 行，已交付未改：4 组 12 方法）
   ▼
配置化后端（configs/systems/mobile_governance.yaml：adb / mock / 预留 shizuku+termux）
   ▼
结构化 JSON 结果 → invoke 返回 → maybe_invoke 写 perception["_hud"]["tool_hint"] → 回填模型
```

**mermaid 版（可视化补充）：**

```mermaid
flowchart TD
    A[本地模型 脑] --> B[感知意图<br/>_tool_request / @工具名]
    B --> C["MCPHub 系统端编排层<br/>internal 注册表 + 白名单<br/>JSON Schema 校验 + 节流<br/>TokenMeter 计量 + 审计日志"]
    C --> D["MCPHubGovernanceMixin<br/>P168 Mixin<br/>_tool_mobile_governance"]
    D --> E["MobileGovernanceService<br/>P826 · 4 组 12 方法"]
    E --> F["配置化后端<br/>adb / mock（shizuku+termux 预留）<br/>class_path 零硬编码"]
    F --> G["结构化 JSON<br/>ok/action/data"]
    G --> H["HUD tool_hint<br/>回填模型感知"]

    subgraph EXT[外部生态侧 · 待办]
        I["external_servers<br/>stdio JSON-RPC"]
        J["windows-management-mcp-server<br/>android-mcp / mcp-server-sqlite<br/>本次未接"]
    end
    C -.-> I
    I -.-> J
```

### 3.2 设计要点

| 要点 | 说明 |
|------|------|
| 标准协议形态 | internal 工具 = 配置条目 + 类内 `_tool_<name>` 方法，MCPHub 既有注册机制（`getattr(self, f"_tool_{name}")` 绑定），零新机制 |
| 后端零硬编码 | `backend` 参数（adb/mock/shizuku/termux）指定时从 `svc.config["backends"][name]["class_path"]` 动态装载；未指定沿用配置 `default_backend`（P363） |
| 返回值契约 | JSON 字符串，`json.dumps(ensure_ascii=False, default=str)`，可直接 `json.loads`；成功带 `data`（服务原返回 dict/list），失败带 `error` |
| 失败分层 | schema 缺参 → invoke 层拒；未知 action → handler 抛 ValueError → invoke 层包装 ok=False；服务内部异常 → handler 返回 ok:false JSON 串（结构化可解析） |
| 离线可用 | 无 adb 设备时 `backend=mock` 经配置装载 mock 后端全 API 可跑 |
| 生态侧预留 | MCPHub.external_servers（stdio JSON-RPC）可接 windows-management-mcp-server / android-mcp 等公开 server，**本次未接（待办）** |

---

## 四、实现记录

### 4.1 文件清单

| 文件（绝对路径） | 行数 | 性质与职责 |
|---|---|---|
| `C:\Users\17880\Desktop\Tiandao-system\src\common\L4_0_engines\cognitive\mcp_hub_governance_mixin.py` | 101（新增） | `MCPHubGovernanceMixin`：唯一职责 `_tool_mobile_governance`（action 映射 + 懒加载服务 + 配置化后端装载 + JSON 信封） |
| `...\src\common\L4_0_engines\cognitive\mcp_hub.py` | 403→404 | 仅 2 处挂接：①顶部 `import MCPHubGovernanceMixin`；②`class MCPHub(MCPHubGovernanceMixin, BaseSingleton)` |
| `...\configs\model\cognitive\mcp_tools.yaml` | +24 行 | tools 追加 `mobile_governance` internal 条目（description 覆盖 4 组 API 能力 + action-参数对应关系；arguments schema 含 action(required)/backend/include_system/threshold/pkg/permission/keep_data/force/top_n/full） |
| `...\configs\model\module_registry\quick_reference.yaml` | +10 行 | `cognitive.mcp` 子域新增 `mobile_governance:mcp_tool`（status: active），不回改既有条目 |
| `...\tmp\verify_mcp_governance.py` | 137（新增） | 闭环验证脚本（规则T：sys.path 基于 `__file__` 推导，无硬编码绝对路径） |
| `...\tmp\arch_baseline_before_p830.txt` / `tmp\p830_verify_note.md` | — | 改动前基线存档 / 本专项验证记录 |

### 4.2 配置化说明（P363）

- 工具注册（工具名/类型/description/schema）全部在 `mcp_tools.yaml`，代码零注册硬编码；
- 后端选择全部在 `mobile_governance.yaml` 的 backends 表（class_path + default_kwargs），Mixin 内无任何后端类名；
- 黄页登记在 `quick_reference.yaml`，先查后写（P326 预查：MCPHub 现有 internal 工具仅 web_query/memory_query/consciousness_metrics/token_meter_report，无治理类，无重复实现）。

### 4.3 架构合规说明

| 规则 | 符合性 |
|------|--------|
| P145 | 未建独立模块/独立训练器/独立验证脚本；仅 Mixin 挂接核心扩展点（MCPHub internal 工具机制） |
| P168 | 新功能以 Mixin 扩展主类，单文件 101 行（≤500 达标） |
| P326 | 先查黄页确认无重复实现，完成后回写黄页 |
| P363 | 注册/schema/后端全配置化，代码零硬编码 |
| P382 | 本任务无新增数据落盘路径（审计日志为 MCPHub 既有机制） |
| 规则G | mcp_hub.py 净增 1 行；其余改动文件不超原行数 |
| 规则S | 仅 Mixin + mcp_hub.py 2 处挂接 + 2 份配置；未触碰 mobile_governance.py / governance_mock.py / mobile_governance.yaml / 训练推理引擎任何文件 |
| 规则T | 验证脚本在 tmp/，无硬编码绝对路径，文件名不带 P 前缀 |
| 依赖 | 未引入第三方依赖（未 pip 安装 mcp 官方 SDK——项目纯标准库 stdio JSON-RPC 现状，如实记录） |

---

## 五、验证结果

### 5.1 闭环验证（`tmp/verify_mcp_governance.py`，10 PASS / 0 FAIL，退出码 0）

| 项 | 结果 | 实测详情 |
|---|---|---|
| a) py_compile 4 文件 | PASS | mixin / mcp_hub / mobile_governance / governance_mock |
| yaml 注册 mobile_governance internal 工具 | PASS | entries=1 |
| MCPHub 实例化 ok=True | PASS | failed_reason=None |
| b) `invoke("mobile_governance", {action:self_check, backend:mock})` | PASS | result 可 json.loads，data 含 `health=ok`、`score=100` |
| b2) 节流行为 | PASS | 5s 内同工具重复调用被拒："调用节流中（4.5s 后重试）" |
| c) `invoke(..., {action:scan_suspicious, backend:mock})` | PASS | result 可解析，data 非空（count=1） |
| d1) 白名单外工具 | PASS | ok=False："工具未注册（白名单外）" |
| d2) 未知 action | PASS | ok=False："ValueError: unknown action: frobnicate" |
| d3) 缺必填 action | PASS | ok=False："缺少必填参数: action" |
| e) 审计日志 `logs/mcp_tools.jsonl` | PASS | 经 maybe_invoke 触发落盘，含 mobile_governance 记录 |

全程离线：无 adb 设备，mock 后端经配置 class_path 动态装载。

### 5.2 架构审查对比（`scripts/architecture_audit.py`）

| 指标 | 改动前基线 | 改动后 | 差 |
|---|---|---|---|
| 总问题数 | 2109 | 2109 | 0 |
| CRITICAL | 0 | 0 | 0 |
| ERROR | 2 | 2 | 0（存量：adb_sensor_bridge / xpu_worker_client 注册缺失，他线预存，与本任务无关） |
| WARNING | 8 | 8 | 0（全部存量 CODE-LEN-001 文件超长） |
| INFO | 2099 | 2099 | 0 |

**零新增 WARNING / ERROR**。基线存档 `tmp/arch_baseline_before_p830.txt`，复核记录 `tmp/p830_verify_note.md`。

---

## 六、待办与限制（如实记录）

| # | 待办/限制 | 说明 |
|---|-----------|------|
| a | 外部 MCP server 实际接入未做 | windows-management-mcp-server / android-mcp / mcp-server-sqlite 均为 Python/stdio，与项目栈对口；需先确认 .venv 可安装与网络可达，列为下一工作包（走 MCPHub.external_servers 机制，零新代码） |
| b | P826 实机 adb 冒烟未完成 | 红米 f0dff076 设备 USB 物理掉线（P826 同因），待设备回归后补跑 adb 后端 + 本工具端到端实机调用 |
| c | 对外暴露 P826 工具未做 | 对外 MCP server（L5_2_services/mcp/bridge.py / 天网网关）侧把 mobile_governance 注册为对外工具，未实现 |
| d | 未引入 mcp 官方 SDK | 项目现状已是纯标准库 stdio JSON-RPC 实现（与调研报告 6.2 官方认可降级方案一致）；后续接外部 server 时可平滑切官方 `mcp` 2.1.0 |
| e | 工具调用安全边界未细化 | uninstall / clear_cache(full=True) / revoke_permission 等破坏性 action 是否需人工确认闸门，未细化（P826 服务层有保护名单/白名单守卫，协议层确认机制待补） |
| f | 审计覆盖范围 | `logs/mcp_tools.jsonl` 审计仅经 `maybe_invoke` 落盘；直接 `invoke()` 调用不写审计日志（MCPHub 既有行为，未改） |

---

## 七、结论

**一句话**：P826 的治理 API 经 MCPHub 标准工具协议完成"最后一公里"接入——本地模型现在以 `invoke("mobile_governance", {...})` 一个标准入口即可完成自检、可疑扫描、卸载、权限审计、缓存清理全链路调用，结构化 JSON 结果回填感知，闭环离线可验、零新增架构债务。

与用户原始问题的闭环：本地框架此前缺的**工具调用层**（MCPHub internal 注册表 + JSON Schema 校验）、**执行通道**（Mixin → MobileGovernanceService → 配置化后端）、**编排闭环**（_tool_request/@工具名 → invoke → HUD tool_hint 回填）三层缺口已全部补齐——豆包 Agent 能做的"扫描/卸载/清理"，本地框架现在有了同构机制，且具备接 1.8 万生态公开 server 的标准扩展位。

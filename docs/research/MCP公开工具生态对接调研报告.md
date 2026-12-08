# 公开工具生态对接调研报告：本地 AI 智能体框架接入 MCP 选型

> 调研日期：2026-10-20 ｜ 范围：仅调研，不做落地实现
> 目标：让本地模型通过标准开放协议调用系统能力 API（工具）

---

## 一、结论速览（TL;DR）

1. **主推荐路线：MCP（Model Context Protocol）**。它已是 2026 年事实标准，官方注册表收录约 1.8 万个独立 server，传输方式（stdio）对本地进程零网络开销，Python 官方 SDK 成熟。来源：https://circadian-agent.com/research/mcp-registry ；https://scalix.world/research/state-of-mcp-2026
2. **OpenAI function calling 不是"路线"，而是"被消费的机制"**：它是模型侧工具调用格式（厂商私有），MCP 是工具的发现与分发层（开放、模型无关）。本地模型自己负责 function calling，MCP server 负责暴露工具——二者组合使用，而非二选一。来源：https://www.contextstudios.ai/comparisons/mcp-vs-function-calling ；https://atlan.com/know/ai-agent/mcp-vs-openai-function-calling-design-philosophy/
3. **CLI-Anything 是互补思路，不是 MCP 的竞争者**：它解决"把已有软件变成 agent 可调用的 CLI"，产出物可以再包装成 MCP server。来源：https://github.com/HKUDS/CLI-Anything
4. **Python SDK 选型：官方 `mcp` 包（pip `mcp`，当前稳定 2.1.0）**；追求开发体验可加独立的 `fastmcp` 包（其内部仍依赖官方 `mcp`）。来源：https://pypi.org/project/mcp/2.1.0/ ；https://gofastmcp.com/getting-started/upgrading/from-mcp-sdk
5. **网络/受限时降级：纯标准库实现 stdio JSON-RPC 子集可行**——MCP stdio 就是换行分隔的 JSON-RPC 2.0，握手仅需 `initialize` → `notifications/initialized` → `tools/list` → `tools/call` 四个方法。来源：https://modelcontextprotocol.io/specification/2025-06-18/basic/transports

---

## 二、MCP 协议现状（2026 年）

### 2.1 规范版本与传输方式

- **最新规范修订版：2026-07-28**（2026-07-28 正式发布，stateless 协议核心、Multi Round-Trip Requests、header 路由、正式扩展框架）。此前稳定版为 2025-11-25（任务式工作流、简化授权），再前为 2025-06-18。来源：https://blog.modelcontextprotocol.io/posts/2026-07-28/ ；https://modelcontextprotocol.io/specification/2025-11-25/changelog ；https://modelcontextprotocol.io/specification/2026-07-28/changelog
- **消息编码：JSON-RPC 2.0，UTF-8**。
- **标准传输两种**：
  - `stdio`：服务端从 stdin 读、往 stdout 写 JSON-RPC 消息，本地进程直连、无网络开销——本地框架首选。
  - `Streamable HTTP`：HTTP POST 客户端→服务端消息 + 可选 SSE 流式，支持远程服务与 Bearer/OAuth 认证。旧的独立 SSE transport 已被 Streamable HTTP 取代。
  来源：https://modelcontextprotocol.io/specification/2025-06-18/basic/transports ；https://modelcontextprotocol.io/docs/draft/learn/architecture

### 2.2 官方 Python SDK（pip 包名 `mcp`）

- **pip 包名：`mcp`**，安装方式 `pip install "mcp[cli]"`（`[cli]` extra 提供 `mcp` 命令行开发工具）。来源：https://pypi.org/project/mcp/1.10.1/ ；https://py.sdk.modelcontextprotocol.io/
- **版本核实（PyPI 页面实测）**：
  - 最新稳定版 **`mcp 2.1.0`，发布于 2026-08-24**。来源：https://pypi.org/project/mcp/2.1.0/
  - 2.0.0b1（2026-06-30）为大版本 beta。来源：https://pypi.org/project/mcp/2.0.0b1/
  - 1.x 线：1.11.0（2025-07-10）、1.10.1（2025-06-27）。
  - 依赖清单（pydantic/anyio 等具体版本）：PyPI 详情页有反爬未取到，**待核实**，安装时以 `pip show mcp` 为准。
- **基本用法**：
  - Server 端：装饰器式定义工具/资源——`@mcp.tool()` 定义工具、`@mcp.resource(...)` 定义资源、`@mcp.prompt()` 定义提示词，类型注解自动生成 JSON Schema。来源：https://py.sdk.modelcontextprotocol.io/v1/
  - Client 端：`stdio_client()` 拉起子进程 + `ClientSession`，调用 `list_tools()` / `call_tool(name, args)` 完成工具发现与执行。来源：https://py.sdk.modelcontextprotocol.io/

### 2.3 更轻量的第三方封装：FastMCP

- **独立 pip 包名：`fastmcp`**（当前约 2.1.x，PyPI 最新页 2026-10-08 更新）。来源：https://pypi.org/project/fastmcp/ ；https://pypi.org/project/fastmcp/2.1.2/
- 历史脉络：FastMCP 最初是第三方高封装框架，后并入官方 `mcp` SDK 的 v1.x；此后又拆分为独立项目 **2.0**，但"FastMCP includes the `mcp` package as a dependency"——即它是官方 SDK 之上的开发体验层，不是协议替代实现。来源：https://gofastmcp.com/getting-started/upgrading/from-mcp-sdk
- 结论：**server 端要快速暴露工具可直接用 `fastmcp`；client 端接现成 server 用官方 `mcp` 即可**，两者依赖兼容。

---

## 三、现成 MCP Server 生态盘点

> 生态规模基准：官方 MCP Registry 收录独立 server 约 **18,000+**（circadian-agent 统计 18,387 个独立 server / 58,230 条版本记录，2026-10-15）；Anthropic 对外口径 10,000+ 活跃公共 server。来源：https://circadian-agent.com/research/mcp-registry ；https://scalix.world/research/state-of-mcp-2026 ；https://gyld.ai/blog/mcp-adoption-statistics-2026-growth-servers-and-agent-tool-use/

### 3.1 可对接清单表

| 类别 | 名称 | 仓库 / 包名 | 主要能力 | 接入方式 | 维护状态 |
|---|---|---|---|---|---|
| 官方参考 | Filesystem | github.com/modelcontextprotocol/servers（src/filesystem）；npm `@modelcontextprotocol/server-filesystem` v2.0.0 | 安全文件读写/列目录，可配置访问白名单 | npx stdio | 活跃（官方）。来源：https://www.npmjs.com/package/@modelcontextprotocol/server-filesystem ；https://modelcontextprotocol.io/examples |
| 官方参考 | Fetch / Git / Memory / Sequential Thinking / Time | 同上仓库 main 分支 | 网页抓取、Git 读写、知识图谱记忆、思维链、时区 | npx stdio | 活跃（官方 reference server）。来源：https://modelcontextprotocol.io/examples |
| 手机/ADB | android-mcp（minhalvp） | GitHub `minhalvp/android-mcp-server`；PyPI `android-mcp` | 通过 ADB 做 App 导航、UI 交互、自动化测试，不依赖 CV 管线 | Python stdio | 活跃（PyPI 2026-05 更新）。来源：https://pypi.org/project/android-mcp/ ；https://cloud.tencent.com/developer/mcp/server/10579 |
| 手机/ADB | adb-mcp（srmorete） | GitHub `srmorete/adb-mcp`（TypeScript） | ADB 命令级设备控制 | npm 构建后 stdio | 社区项目，**热度待核实**。来源：https://mcpservers.org/servers/srmorete/adb-mcp |
| 手机/ADB | mcp-android-adb-server（hewei） | GitHub `github-hewei/mcp-android-adb-server`（Go） | ADB 控制，需环境变量指定设备 ID/分辨率 | Go 编译后 stdio | 社区项目。来源：https://lobehub.com/zh/mcp/github-hewei-mcp-android-adb-server |
| 手机/诊断 | @us-all/android-mcp | npm `@us-all/android-mcp` v1.14.4 | Android 崩溃/内存泄漏/耗电诊断与取证 | npm stdio | 活跃（2026-06）。来源：https://www.npmjs.com/package/@us-all/android-mcp |
| 数据库 | mcp-server-sqlite | PyPI `mcp-server-sqlite`（官方，代码已移至 servers-archived） | SQLite 查询与业务智能 | `uvx mcp-server-sqlite --db-path x.db` | 官方归档（read-only），包仍可用。来源：https://pypi.org/project/mcp-server-sqlite/2025.4.25/ ；https://webmcpguide.com/articles/mcp-server-for-sqlite-setup-guide |
| 数据库 | MCP-DB（phatngoit） | GitHub `phatngoit/MCP-DB` | Oracle/MSSQL/PostgreSQL/MySQL/SQLite/MongoDB/Qdrant 统一访问 | stdio | 已注册官方 Registry。来源：https://registry.modelcontextprotocol.io/v0/servers?search=io.github.phatngoit%2Fmcp-db-connect |
| 数据库 | postgres MCP（社区） | 官方 Registry 多篇 | 自然语言 SQL、schema 检查、CRUD | stdio | 社区活跃。来源：https://obot.ai/blog/top-15-mcp-servers/ ；https://developer.cloud.tencent.com/mcp/server/10166 |
| 系统治理 | windows-management-mcp-server | PyPI 同名 | **96 个工具**：CPU/GPU/RAM 实时占用、磁盘大文件/重复/缓存分析、进程 kill/suspend、端口网络、临时文件/回收站/日志清理 | stdio，Python | 活跃（2026-06）。来源：https://pypi.org/project/windows-management-mcp-server/ ；https://marketplace.visualstudio.com/items?itemName=ahmedlaminou.windows-mcp-extension |
| 系统治理 | Windows System MCP（guangxiangdebizi） | GitHub `guangxiangdebizi/windows-system-mcp` | 进程列表/启停/进程树、CPU/内存/磁盘/网卡硬件信息、环境变量、用户信息 | stdio | 活跃（2026-08）。来源：https://lobehub.com/ko/mcp/guangxiangdebizi-windows-system-mcp |
| 系统治理 | mcp-system-monitor（huhabla） | GitHub `huhabla/mcp-system-monitor`（FastMCP 构建） | 跨平台：Top 进程、OS/主机名/uptime、性能监控 | stdio | 社区。来源：https://mcpservers.org/th/servers/huhabla/mcp-system-monitor |
| 浏览器 | Playwright MCP | Microsoft 官方 | 浏览器自动化/UI 测试 | npx stdio | 活跃。来源：https://obot.ai/blog/top-15-mcp-servers/ |

### 3.2 对本项目（系统治理/设备管理）的优先建议

- **进程/系统信息/磁盘清理**：首选 `windows-management-mcp-server`（96 工具，与 Windows 本机环境直接对口）。
- **ADB/手机设备**：首选 `android-mcp`（Python 实现，与本项目技术栈一致，避免引入 Node/Go 工具链）。
- **本地台账数据库**：SQLite 走 `mcp-server-sqlite` 即可满足；多引擎需求再上 MCP-DB。

---

## 四、CLI-Anything 核实

- **官方仓库：github.com/HKUDS/CLI-Anything（港大数据科学组 HKU Data Science）**。GitHub API 2026-10-20 实测：**Star 53,591、Fork 4,863**（与"5.4 万 Star"说法吻合）；创建于 2026-03-08，最近 push 2026-09-22，Apache-2.0，主语言 Python，未归档——**活跃**。来源：https://api.github.com/repos/HKUDS/CLI-Anything （html_url: https://github.com/HKUDS/CLI-Anything ）
- **思路**：自动分析任意带代码库的软件，为其生成结构化 CLI harness（命令、参数、帮助文本），把软件变成"agent-native"工具；配套 `cli-hub` 社区注册中心（`pip` 式分发，每个 harness 是独立 pip 包），并提供 Claude Code / Codex 等插件。来源：https://www.everydev.ai/tools/cli-anything ；https://www.cosmonet.info/cli-anything-trasforma-software-gui-cli-agenti-ai/ ；http://raw.githubusercontent.com/HKUDS/CLI-Anything/main/cli-hub-meta-skill/SKILL.md
- **与 MCP 的关系**：互补，不冲突。CLI-Anything 产出的是"给 AI 直调的 CLI"；MCP server 本质上也常以 stdio 进程形态被调用——CLI-Anything 的 harness 可再包一层就是 MCP server。它解决的是"软件没有可编程接口"的存量问题，MCP 解决的是"工具如何被标准化发现和调用"的协议问题。

---

## 五、MCP vs OpenAI Function Calling vs CLI-Anything 对比

| 维度 | MCP | OpenAI Function Calling / Plugins | CLI-Anything |
|---|---|---|---|
| 性质 | 开放协议（JSON-RPC 2.0），工具的发现/分发/互操作层 | 模型侧工具调用格式，厂商私有 API | 软件→结构化 CLI 的自动化生成框架 |
| 开放程度 | 开放治理、模型无关（Claude/OpenAI/Gemini 均兼容，OpenAI 自家 Agents SDK/Responses API 已支持 MCP） | 绑定 OpenAI 栈 | 开源 Apache-2.0 |
| 生态规模 | 官方 Registry ~1.8 万独立 server | OpenAI 生态内 | 5.3 万 Star，cli-hub 注册中心早期阶段 |
| 接入成本（本项目） | Python SDK `mcp` 一行安装；本地 stdio 零网络 | 需走 OpenAI API，与本地模型路线冲突 | 需对每个目标软件跑生成流程，产出 CLI |
| 来源 | https://atlan.com/know/ai-agent/mcp-vs-openai-function-calling-design-philosophy/ ；https://www.gamut.so/blog/mcp-vs-function-calling | 同上 | https://github.com/HKUDS/CLI-Anything |

**关键认知纠偏**：MCP 与 function calling 不是同层竞品——function calling 是"模型怎么决定调工具"，MCP 是"工具从哪来、schema 怎么发现"。本地模型（脑）仍需要自己的 tool-use/function-calling 解码能力；MCP 解决的是"手脚"的标准化供给。来源：https://www.contextstudios.ai/comparisons/mcp-vs-function-calling

---

## 六、Python 侧接 MCP 的最简可行路径 & 降级方案

### 6.1 常规路径（推荐）

```
pip install "mcp"          # client/server 官方 SDK，稳定版 2.1.0
pip install "fastmcp"      # 可选：server 端更快暴露工具
```
- Client：`stdio_client(...)` 拉起目标 server 子进程 → `ClientSession` → `initialize` → `list_tools()` → `call_tool(name, args)`。
- Server：`FastMCP("name")` + `@mcp.tool()` 装饰函数即完成暴露。
- 来源：https://py.sdk.modelcontextprotocol.io/ ；https://pypi.org/project/mcp/2.1.0/

### 6.2 网络/依赖受限时的纯标准库降级方案

可行。依据协议规范：**MCP stdio = 子进程 stdout 上逐行（newline-delimited）输出的 JSON-RPC 2.0 消息，UTF-8**（来源：https://modelcontextprotocol.io/specification/2025-06-18/basic/transports ）。

最小 client 子集仅需 4 个方法（全部标准库可实现）：
1. 发送 `initialize`（协议版本、能力声明）→ 收握手响应；
2. 发送通知 `notifications/initialized`；
3. 调用 `tools/list` → 拿到工具名 + JSON Schema 参数表；
4. 调用 `tools/call`（`{"name": ..., "arguments": {...}}`）→ 读返回 content。

实现约 100 行：`subprocess.Popen` 拉起 server 命令，stdin 写 JSON 行，stdout 按行读 JSON-RPC 响应并按 `id` 配对。**注意**：此降级只覆盖 stdio + 工具调用子集，不含资源订阅、通知、Streamable HTTP 等；且 server 侧若要求特定协议版本号要能协商。适合本项目"先接几个关键系统工具、依赖最轻"的场景，后续再平滑切回官方 SDK。

---

## 七、推荐方案

1. **协议层选 MCP（stdio 优先）**——本地进程直连、零网络、生态最大，与"本地模型调用系统能力"的目标完全对口。
2. **SDK 选官方 `mcp` 包（2.1.0）**作为 client 底座；自研 server 若追求轻量可用 fastmcp，若追求零三方依赖按 6.2 手写 JSON-RPC 子集。
3. **第一批对接 server**：windows-management-mcp-server（系统治理）+ android-mcp（ADB 设备）+ mcp-server-sqlite（本地台账），均为 Python/stdio，与项目栈一致。
4. **CLI-Anything 列为后续参考项**：当遇到"软件有 GUI 无 API"时，用它生成 CLI 再包 MCP server，而不是现在就引入。
5. **OpenAI function calling**：不作为独立路线，仅作为本地模型侧的工具调用解码格式参考。

---

## 附：待核实项

- `mcp` 包 2.1.0 的精确三方依赖清单（PyPI 页面反爬）——安装时以 `pip show mcp` 为准。
- `srmorete/adb-mcp`、`huhabla/mcp-system-monitor` 等社区项目的具体 Star/最近提交数未逐一 API 核实。
- 官方参考 servers 主仓 Star 数（二手来源称约 89.6k，https://chatforest.com/reviews/sqlite-mcp-servers/ ）。

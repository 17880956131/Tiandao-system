# P1036 脑手双向解耦与对标 DeepSeek 智能体内核缺失清单专项

- **编号**：P1036（2026-11-14，经 `scripts/allocate_p_number.py --next` 实时分配，未复用历史编号）
- **前置**：[P76 系统侧真实手脚与任务执行闭环专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/P76_系统侧真实手脚与任务执行闭环专项方案.md)、[P223 DeepSeek-V4.1 非对称 Causal-Encoder 分析参考](file:///c:/Users/17880/Desktop/Tiandao-system/docs/validation/P223_DeepSeekV4_1非对称Causal-Encoder分析参考与语言区编码器优化专项.md)
- **状态**：📝 架构对标与缺失清单（设计指导，非已完成项）

## 一、背景与参照系澄清

用户拍板对比"天道智能体架构内核 vs DeepSeek 智能体系统内核"。先纠正一个易误判的前提：

- **DeepSeek 已不只是基础模型**，2026 年它是三层结构：① 强模型（V4/V4.1，MoE，思考融入工具调用）；② 开源 Harness（一切皆插件、无状态、脑手分离）；③ Super-agent（Router/Worker 双层、事件驱动、存算分离）。
- **天道是重分层全栈全脑系统**（L0–L5 + 2044 注册组件），本地单机、受 31.4GB 板载内存硬约束。
- 两者内核哲学相反：DeepSeek 把智能压进模型、外层做减法；天道用工程分层做加法、智能分散在模块与权重。

## 二、核心架构原则（用户定调）：脑手双向解耦

> **全脑模型（大脑）能对接市面上所有智能体系统；智能体系统（手脚/编排）也能对接市面上所有第三方模型。两者靠标准契约解耦，各自独立演进、独立替换。**

两个方向，一组契约：

1. **大脑 → 任意系统**：全脑模型通过标准服务接口（OpenAI 兼容 API / function calling / 结构化输出 / MCP Server）暴露，不绑定某一个 agent 框架，可被任意第三方智能体系统调用。
2. **系统 → 任意大脑**：编排/执行层只依赖"抽象模型接口"，通过模型适配器 + 配置切换接入任意模型（本地全脑、DeepSeek、Qwen、GLM、Kimi、GPT 等），不改业务代码。
3. **中间契约层**：模型能力接口（chat / 工具调用 / 多模态）+ 工具执行接口（工具注册表 / MCP / 沙箱）。依赖方向永远是"业务依赖抽象、不依赖具体模型或具体框架"。

这与 DeepSeek Harness、Anthropic "Decoupling the brain from the hands" 是同一工程思想：**大脑可换、手脚可换、契约稳定。**

## 三、分层对照（事实，基于代码核查）

| 层 | DeepSeek 现状 | 天道现状（已核查） |
|---|---|---|
| 模型/大脑 | V4-Pro 1.6万亿总参/49B激活，思考融入工具调用，RL 规划 | `cognitive/planning/` 为空目录，规划靠关键词+模板，本地模型受内存约束 |
| 编排调度 | Router/Worker 双层、事件驱动、上下文隔离 | 同步 `execute_task`，无事件驱动、无会话隔离调度 |
| 上下文 | 窗口当 Cache（Inline & Spill）、链式召回 | 有长期记忆模块（memory_recall/reflection），缺运行时上下文调度 |
| 执行后端 | Harness 插件化（shell/fs/lsp/web），脑手分离 | 真实后端已验证（文件/终端真实、越界拒绝），默认关闭 |
| 浏览器 | 文本抓取 + 可接渲染/编程环境 | 仅文本级 HTTP GET，无渲染、不能点/登录 |
| 安全门控 | 脑手分离、沙箱、提示词注入列为开放问题 | 危险命令黑名单、路径越界拒绝有效；无动作前人工审批 |
| 异步/持久 | 存算分离、Watchdog、异常自愈 | 无后台异步、无 session 级自愈（watchdog 为进程/设备级） |

## 四、缺失清单（本专项核心）

| # | 缺失项 | 对标物 | 性质 | 优先级 | 补齐方式 |
|---|---|---|---|---|---|
| 1 | **统一模型适配契约**：配置切换任意第三方模型，统一 function calling/结构化输出协议 | Harness `packages/llm` 适配器 | 解耦抓手 | 🔴 最高 | 抽象 ModelProvider 接口 + 配置化模型表（不改业务代码） |
| 2 | **对外标准服务接口**：全脑模型可被任意外部 agent 系统调用 | OpenAI 兼容 API / MCP Server | 解耦抓手 | 🔴 最高 | 暴露标准 API + MCP Server，复用现有网关 |
| 3 | **LLM 序列规划能力**：替代空规划目录与关键词规则 | V4 思考融入工具调用 + RL 规划 | 硬模型差距 | 🔴 高 | 先模板兜底，再经适配层接强模型；本地训练补规划 |
| 4 | **双层并发调度（Router/Worker）**：事件驱动、常驻路由、Worker 上下文隔离 | Super-agent 双层架构 | 系统工程 | 🟠 高 | 新增编排层，配置驱动，复用真实后端 |
| 5 | **运行时上下文调度**：窗口 Cache 化、Inline & Spill、链式召回 | Super-agent 上下文工程 | 系统工程 | 🟠 高 | 在现有长期记忆之上加运行时换入换出 |
| 6 | **后台异步/持久在线/自愈**：跨会话连续、异常自愈 | 存算分离 + Watchdog | 系统工程 | 🟡 中 | 任务队列 + session 级 watchdog（区别于进程级） |
| 7 | **真实浏览器渲染 + 动作审批门控**：可点击/登录、高危动作人工确认 | 渲染浏览器 / Sentinel | 硬工程差距 | 🟡 中 | 接渲染引擎（Playwright 类）+ 审批门控 |
| 8 | **凭据隔离与注入防护**：凭据不进模型上下文、防 prompt injection | Super-agent 安全开放问题 | 安全 | 🟡 中 | 凭据代理 + 出站审查，复用 safety 模块 |

## 五、补齐路径（结合已验证结论，按性价比排序）

1. **先立契约（对应缺失 1、2）**：定义稳定的 ModelProvider 抽象与标准 API/MCP 对外接口。这是双向解耦的地基，成本低、决定后续一切可替换性。
2. **跑通真实手脚（已部分完成，7/7 PASS）**：真实后端文件/终端已证真，待拍板是否落盘 `real_backend: true`；浏览器渲染与门控是短板，单独补齐。
3. **再补大脑（缺失 3）**：先用本地模型 + 配置模板验证规划，定位是规划还是执行问题；仅当确证规划不足且模板兜不住，才经适配层接国产强模型（当前网络仅可达国产 API，且为持续成本）。
4. **最后加并发与异步（缺失 4–6）**：在契约稳定、手脚真实之后再上 Router/Worker 与事件驱动，避免在不可靠地基上做调度。

## 六、边界与诚实声明（规则 Q）

- 本表 DeepSeek 侧能力来自公开资料与官方设计文章，其 Super-agent 仓库自我标注为"研究代码、非生产就绪"，部分压测 Worker 为 Mock；不将其架构图等同于已交付能力。
- 天道侧结论来自代码核查与确定性验证（真实后端 7/7 PASS）；"缺失"指当前运行链路不具备，不代表模块目录完全没有同名文件——判断以"是否被运行时真实调用"为准，警惕把 `_demo.py` 当能力。
- 标注"硬模型差距"的项（#3、#7）无法单靠加配置/分层填平；标注"系统工程/解耦抓手"的项可由工程改造落地。
- 本文件为设计指导，不代表上述缺失已补齐；落地需按规则 Z 先做 git 共识对齐。

## 七、参考来源（外部事实）

- DeepSeek Super-agent 架构解析：https://www.cnblogs.com/behavioursblogs/articles/23519755
- DeepSeek-V4 预览与 Agent 适配（官方）：https://api-docs.deepseek.com/zh-cn/news/news260424
- V4 模型参数（东方财富研报）：https://pdf.dfcfw.com/pdf/H3_AP202605141822321825_1.pdf
- V3.2 思考融入工具调用（官方）：https://api-docs.deepseek.com/zh-cn/news/news251201/
- DeepSeek Harness 开源（36氪）：https://m.36kr.com/p/3937964598590855

---

## 八、缺失 #1 落地状态（2026-11-14 更新）

> 范围仅 #1（统一模型适配契约）；#2 对外标准服务接口/MCP Server 本轮不做，避免范围蔓延。

### 8.1 已落地、真实可跑（确定性验证 30/30 PASS，零联网零 API）

新建包 `src/common/L3_0_base/base/model_provider/`（置于 L3 基础设施层 `base/` 下，与既有 `base/reasoner/` 同构，不触发"新增模块目录"告警、免组件注册报错）：

| 文件 | 职责 |
|---|---|
| `types.py` | ChatMessage / ToolSpec / ToolCall / ChatResponse / ModelCapabilities 与异常体系（OpenAI 形态，纯标准库） |
| `base.py` | ModelProvider 抽象：统一 `chat`（含 function calling）、`generate_structured`（JSON Schema 结构化输出）、capabilities、is_available |
| `mock_provider.py` | MockModelProvider：完全确定性、零网络、零权重；echo + 工具触发 + Schema 递归生成 |
| `openai_compatible_provider.py` | OpenAICompatibleProvider：urllib 标准库实现，配置化 base_url/model/api_key_env，默认 `allow_network: false` |
| `factory.py` | 配置驱动工厂 + fallback 链 + 单例；经 `load_yaml_config("model_providers")` 读取，类型映射惰性 import |
| 配置 `configs/model/model_providers.yaml` | 默认 `active: mock`，含本地回环与第三方模板（注释列出 DeepSeek/Qwen/GLM/Kimi 兼容地址），全部 `allow_network: false` |

### 8.2 真实链路 vs 骨架/待联网（诚实区分）

- **真实链路**：MockModelProvider 的 chat/function calling/结构化输出，工厂配置选择与 fallback，均经 `tmp/p1036_integrated_verify.py` 实测。
- **回环已验证（非国际互联网）**：OpenAICompatibleProvider 的请求构造与响应解析，在本机 `127.0.0.1` 模拟 OpenAI 服务器上实测通过——Bearer 鉴权头、tools 序列化、工具回包 ToolCall 解析、`response_format=json_schema` 结构化解析均正确。
- **骨架/待联网**：对接真实第三方厂商端点（DeepSeek/Qwen/GLM/Kimi）的链路**未经实测**——本机国际互联网不通，且默认 `allow_network: false`。需用户显式置 `allow_network: true`、配置可达 `base_url` 与 `api_key_env` 指向的环境变量后另行验证；`json_object` 回退路径同样待实测。
- **未接线声明**：当前没有任何业务/编排层代码调用 `get_provider()`，本层是先行地基；"接口已就绪"不等于"系统已切换到该接口"。

### 8.3 零回归与审计

- 默认装配行为不变：`model_providers.yaml` 仍 `active: mock`；`manus_vm.yaml` 仍 `real_backend: false`；未修改任何既有 `.py`，未加载模型权重，未执行 git commit。
- `scripts/architecture_audit.py` 结果与改动前完全一致：ERROR 7 / WARNING 20 / INFO 2150（总 2177），无新增问题。
- 验证脚本与报告：`tmp/p1036_integrated_verify.py`（30/30 PASS）、`tmp/p1036_verify_report.json`，并经异 cwd 子进程按绝对路径独立回读通过。

---

## 溯源署名（规则 U）

- 文档类型：P 系列专项（架构对标与缺失清单 / 设计指导）
- 创建日期：2026-11-14
- 执行/生成主体：AI 助手（豆包）；具体底层模型版本对助手不可见，无法如实标注，不编造模型名
- 证据来源：天道代码库分层核查、`tmp/real_backend_probe.py` 真实后端 7/7 PASS 实测、DeepSeek 官方文档与公开架构文章
- 编号：经 `scripts/allocate_p_number.py --next` 实时分配为 P1036，未复用历史编号

### 本轮 #1 落地补充署名（2026-11-14）

- 更新主体：AI 助手（豆包）；底层模型版本对助手不可见，不编造模型名
- 证据：`tmp/p1036_integrated_verify.py` 确定性 30/30 PASS（零联网零 API）、`scripts/architecture_audit.py` 无新增问题、回环 127.0.0.1 模拟 OpenAI 服务器实测
- 诚实标注：真实第三方厂商端点未实测（默认禁网），详见第八节

---

## 九、#1 接线落地：真实业务链路改走 get_provider()（2026-11-17）

> 本节是 §8.2「未接线声明」的后续闭环：契约层从"可用但没被使用"变为"业务链路真实消费"。

### 9.1 改造点（爆炸半径最小的真实链路）

| 项 | 内容 |
|---|---|
| 文件 | `src/common/L5_2_services/api/servers/chat_helpers.py`（唯一业务文件，541 → 596 行，+59/−4） |
| 链路 | 前端 POST `/api/stream/chat`、`/api/chat` → `chat.py:888/701` → `chat_helpers.py route_nl()` → 闲聊分支 + 兜底分支 |
| 活性证据 | `tmp/chat_route.log` 反复记录 `route_nl 进入 text='你好'` 且其后无"任务型"行（对比搜索类请求有完整 Agent 三行），证明闲聊分支被真实走到；三个下游（REST / SSE / 移动端 WS）均 `result.get("text")` 直传，无字符过滤 |
| 改动 | 新增 `_get_provider()`（与 `_get_reasoner()` 同构：模块级惰性单例 + L8 try/except → None）与 `_provider_complete(text, max_tokens)`；两处调用点改为"provider 优先、reasoner 兜底"，`max_tokens=80/120` 与两句兜底文案逐字保留 |
| 未触碰 | 训练链、`engine_router.py`、assembler、`model_providers.yaml`、任何他线在途文件（P145：未新建模块/目录/启动脚本） |

### 9.2 生产守卫（本轮新增，防止占位实现污染用户回复）

`active: mock` 是契约层的零联网自检态。若让 mock 直接接管闲聊，用户气泡会退化成 `"[mock] 你好"`——这是用户可见的功能回退。故 `_provider_complete()` 内加守卫：`provider_id in ("mock", "mock_fallback")` → 不接管，回落 reasoner 并落日志。切到真实 provider（`local_openai_compatible` / `third_party_template`）即自动生效。**守卫只拦"占位实现冒充生产输出"，不影响解耦链路本身。**

### 9.3 验证（探针 ALL OK / exit=0，进程内、零联网、零全量启动）

探针：`tmp/p1036_chat_provider_wiring_probe.py`（根目录由 `Path(__file__).resolve().parents[1]` 推导，零绝对路径，合规规则 T；按 P907 对 `whole_brain.*` 打 stub，不触发 1.5B 反量化加载；不启 Flask，`test_request_context` 内直调路由函数）

| 断言 | 结果 | 铁证 |
|---|---|---|
| py_compile + 规则G 行数 | PASS | 596 ≤ 1000 |
| `_get_provider()` 配置驱动 | PASS | `provider_id=mock`、二次调用同对象、`complete()` 返回 mock echo |
| **3A 守卫生效** | PASS | `route_nl("你好")` → `[reasoner-fallback mt=80] 你好`，不含 `[mock]`；日志落"契约层命中占位 provider(mock)，不接管生产回复，降级 reasoner" |
| **3B 真实 provider 接管** | PASS | 注入 `provider_id=local_openai_compatible` 替身 → 返回 `[provider-real] 收到:你好`；`chat()` 以 `max_tokens=80` 被调用；未触发 reasoner；日志落 `provider_id=local_openai_compatible model=probe-model-1 ok=True len=21` |
| **3C 兜底分支同接通** | PASS | `route_nl("今天天气怎么样啊")` → `[provider-real] ...`，`max_tokens=120` 原签名保留 |
| 4a–4f 三层降级 | PASS×6 | provider=None / `chat()` 抛异常 / content 空 → 均回落 reasoner；真实 `_get_reasoner()` 可构造（LocalModelReasoner） |
| 零触网 | PASS | 被验证链路三阶段（provider / route / fallback）触网命中均 `[]`；全阶段 3 次记录经归因全为改造前既有行为（导入期 AF_INET6 构造、`ModelEndpointRegistry` 自检 11434、真实 reasoner 链 OSAL 探活 223.5.5.5:53） |
| 内存 | PASS | P866 闸门可用 11.10GB；探针 RSS 394MB |

补充门禁：`ruff check` All checks passed（`.venv` 无 ruff，用 `C:\Users\17880\tools\analysis_env`）；`scripts/architecture_audit.py` 运行后工作区 UNCHANGED、输出无任何 chat_helpers 条目（exit=1 系存量 REG-001/CODE-LEN，均属其他文件）。

### 9.4 诚实标注（仍未达成 / 不在本轮范围）

- **真实第三方端点仍未实测**：`allow_network` 一律 false + 本机国际互联网不通，与 §8.2 结论一致。本轮用 `provider_id` 非 mock 的替身证明"业务链确实经 `get_provider()` 取模型并消费其输出"，**不等于**真实厂商端点可达。
- **自研全脑模型与框架仍未剥离**：全脑模型仍与天道同进程、同分层、直接 import（`chat_helpers.py:283 _try_internal_model` 分支由 `configs/services/server_ports.yaml:34 use_internal_model: false` 熔断）。ModelProvider 解耦的是"外部模型端点"的可插拔，**不能说全脑模型已与天道系统解耦**。
- ~~**#2 对外标准服务接口（OpenAI 兼容 / MCP Server）仍未落地**~~ → **本条同日（2026-11-17）被第十节部分推翻：OpenAI 兼容入站端点已落地；MCP Server 侧仍未落地（见 §10.5）**。原文事实仍成立：现有 `mcp_hub` 是反方向 client（主系统去连外部 MCP 工具）；`perception_gateway/mcp_gateway.py` 虽为 server 侧但只暴露 6 个感知/爬虫工具、无 completion 语义；`inter_system_communication/model_service_grpc.py` 的 servicer 已写但全仓零接线。
- `_teacher_correct()` 内两处 `reason_simple` 直调未改造：该函数仅在 `use_internal_model: true` 时生效，当前配置熔断且独立进程无 BrainSoul，分支实际不可达。
- **未调用真实 `reason_simple()`**：会拉起本地 GGUF 权重（内存/耗时风险），兜底路径由 4a/4c/4d 测试替身证明分支可达 + 4f 真实工厂可构造性断言。

### 本轮 #1 接线落地署名（2026-11-17，规则 U）

- 更新主体：AI 助手（千问工作助理，阿里巴巴）；底层模型版本对助手不可见，不编造模型名
- 执行方式：主智能体编排 + 三路只读调研子智能体（契约接口 / 改造点选型 / 对外服务合规路径）+ 一路实施子智能体；主智能体独立复核改动范围（`git diff --numstat` 确认仅 1 文件）、复跑探针确认可复现、补加生产守卫并同步探针断言
- 调研纠错：P1036 契约层文档在 `docs/design/` 而非 `docs/validation/`；`docs/validation/P1036_全脑形象参数实时读取链路与原生角色壳驱动专项.md` 为同号不同主题的存量撞号（规则M），与本契约层无关
- 证据：`tmp/p1036_chat_provider_wiring_probe.py`（ALL OK / exit=0，含 3A/3B/3C 三段铁证）、`tmp/chat_route.log`、`ruff check`、`scripts/architecture_audit.py`
- 提交纪律：本轮未执行 git add / commit——工作区有并发执行线在途（34 个 src + 10 个 configs 文件），按规则 S 由编排层统一收口

---

## 十、#2 接线落地：全脑模型对外标准服务（OpenAI 兼容入站端点）（2026-11-17）

> 本节是 §9.4「#2 对外标准服务接口仍未落地」的后续闭环：方向二「大脑 → 任意系统」由"基本没做"变为"OpenAI 兼容入站端点已落地、可被外部 agent 调用"。**MCP Server 侧本轮不做**（范围控制）。

### 10.1 落地内容

| 文件 | 行数 | 职责 |
|---|---|---|
| `src/common/L5_2_services/api/servers/openai_compat.py`（新增） | 153 | 路由注册层：`register_openai_compat_routes(app)`，与 `brain.py:330 register_brain_routes(app)` 同构；哨兵端点名幂等守卫；挂 `POST /v1/chat/completions`、`GET /v1/models`、`GET /health`（后者仅在目标 app 原本无此规则时才注册，不覆盖既有端点） |
| `src/common/L5_2_services/api/servers/brain_serving.py`（新增） | 489 | 业务逻辑层：OpenAI 规范请求校验与错误体、鉴权、`_extract_text` 多模态 content 解析、`estimate_tokens`、后端路由（`whole_brain` / `provider`）、`_is_placeholder` 占位守卫 |
| `configs/services/brain_serving.yaml`（新增） | — | 承载开关 / 后端映射 / 鉴权 / 生成默认值 / 端口段，代码零硬编码 |
| `configs/services/routes.yaml`（+1 行） | — | 注册配置名 `brain_serving`（未注册则 `load_yaml_config` 抛"未在路由表中注册"） |
| `configs/services/server_ports.yaml`（+段） | — | `openai_compat_server` 段，`mode: mounted_on_existing` |
| `src/common/L5_2_services/orchestrators/system_orchestrator.py`（+6 行） | 1296→1302 | 7860 app 装配调用点（与 `register_brain_routes` 同处） |
| `scripts/start.py`（+9 行） | 2657→2666 | `_start_flask` 装配调用点 |

**推理入口接线**：包装 `WholeBrainSystem.chat()`（`src/common/L5_1_system/whole_brain_system.py:874-879`，dict in / dict out，返回 `response_text`/`intent`/`model_used`/`token_count`/`latency_ms`），该入口已被 `configs/model/parameter_pass.yaml:399` 声明为 `primary_handler`。取实例走**只读**服务定位器 `system_registry.get_system()`——AST 取证确认**未调用任何构建入口**，不会因对外服务而触发全脑装配或权重加载。
**后端可切换**：`default_backend: whole_brain` / `fallback_backend: provider`。后者复用 §九 的契约层 `get_provider()`，外部调用方改配置即可切后端，代码零改动。

### 10.2 P145 与门禁合规（AST 取证，非口头声明）

| 铁律 | 取证结果 |
|---|---|
| 不新建 Flask 实例 | AST：新模块无 `Flask(...)` 调用（PASS 9a4）；`register_openai_compat_routes` 返回同一 app 对象（PASS 2a） |
| 不新建监听端口 | AST：无 `app.run` / `waitress`（PASS 9a5）；配置 `mode: mounted_on_existing`，`mount_targets: [chat_server, dashboard_server]`（PASS 3a4） |
| 不建独立启动脚本 | 装配走既有扩展点：`system_orchestrator.py`（7860 唯一装配点）+ `scripts/start.py:_start_flask`，比照 `register_brain_routes` 样板 |
| 不建训练孤岛 | AST：新模块无 optimizer / backward / train_step 调用（PASS 9a6） |
| 不触发全脑装配 | AST：未 import 全脑构建入口（PASS 9a7）；无单例时 `get_whole_brain_system()` 返回 None 而非构建（PASS 4a0） |
| 配置化优先 | AST：一律经 `load_yaml_config`，无裸 `open()` 读配置（PASS 3a7）、无硬编码 `open("configs/`（PASS 3a5）、无硬编码端口/host 赋值（PASS 3a6） |
| 装配点门禁 | `architecture_audit.py:417 _check_infrastructure_assembly` 同源判据：两处装配调用点均在位（PASS 9a1/9a2），既有 `register_brain_routes` 装配点未被破坏（PASS 9a3） |
| 规则G 行数 | 新文件 153/489 行，均 ≤500（PASS 1b）；两个既有文件新增 6/9 行 ≤15（PASS 1d）——二者改动前即 1296/2657 行 >1000，属**存量欠账**（已在 audit WARNING 基线内），非本轮引入 |
| 规则T | 探针根目录由 `Path(__file__).resolve().parents[1]` 推导，零硬编码绝对路径 |

### 10.3 验证（探针 ALL OK / exit=0，Flask test_client 进程内，零联网、零全量启动）

探针：`tmp/p1037_openai_compat_endpoint_probe.py`（798 行；按 P907 对 `whole_brain.*` 打 stub 防 1.5B 反量化加载；P866 内存闸门可用 9.25GB；探针 RSS 305MB）

| 组 | 断言 | 结果 |
|---|---|---|
| [1] | py_compile ×4（含 system_orchestrator.py / start.py）+ 规则G 行数 + 3 个 YAML 可解析 + 既有文件改动幅度 | 全 PASS |
| [2] | `register_openai_compat_routes` 注册与**幂等**：返回同一 app、3 条规则已注册、重复调用不抛异常且不新增规则（1→4、4→4）、哨兵端点在 `view_functions`、`/health` 已存在时保留既有端点不覆盖 | 全 PASS（2a–2i） |
| [3] | 配置化：`load_yaml_config("brain_serving")` 读到含 `openai_compat` 段、模型清单来自配置（`tiandao-whole-brain` / `tiandao-provider`）、生成默认值来自配置（temperature 0.7 / top_p 0.95 / max_tokens 512 / max_input_messages 32 / max_content_chars 8000）、无硬编码 | 全 PASS（3a1–3a7） |
| [4] | `POST /v1/chat/completions`（后端=whole_brain，全脑用 stub 替身）：HTTP 200、`id=chatcmpl-*`、`object=="chat.completion"`、`choices[0].message.content`、`usage`；取实例经服务定位器且为只读 | 全 PASS（4a0–4e…） |
| [5] | 错误路径：缺 `messages` / 非 list / role 非法 / 空数组 / 超长 / `stream` → 4xx + 结构化 error，**不 500 崩** | 全 PASS |
| [6] | `GET /v1/models` → 标准 `{"object":"list","data":[{"id":...,"object":"model"}]}` | 全 PASS |
| [7] | 契约层后端（provider）切换与占位守卫；`enabled` 开关、鉴权、未登记模型名 | 全 PASS（7x 组） |
| [8] | **零触网铁证**：import / config / register / route_whole_brain / route_errors / route_models / route_provider / route_switches / assembly 九阶段触网命中**均为 `[]`**；RSS 305MB < 1500MB | 全 PASS |
| [9] | 装配调用点核查（见 §10.2） | 全 PASS（9a1–9a9） |

**架构审计**：`scripts/architecture_audit.py` → ERROR 10 / WARNING 20 / INFO 2153。新增文件 `openai_compat.py`、`brain_serving.py` 在全部 ERROR/WARNING 中**命中 0 条**（`openai_compat|brain_serving` 检索计数 = 0）。ERROR 由基线 7 增至 10 的 **+3 全部为 `[REG-001] src\common\L5_2_services\avatar_shell\{avatar_window,param_mapper,vrm_loader}.py`**——来自并发线同日提交 `7dd4841d feat(avatar_shell): 原生角色壳…(P1036)`，**与本轮改动无关**（本轮未新建任何 avatar_shell 文件）。审计运行后工作区 UNCHANGED（150 项 = 改动前既有数）。

### 10.4 编号撞号事故登记（规则 M）

实施子智能体在**代码注释与配置 `_meta.p_ref` 中标注了 `[P1037]`**（`openai_compat.py:95,124,149`、`brain_serving.yaml:_meta.p_ref`），但 `docs/design/P1037_原生管理台活性链可视化与离线监控对接专项.md`（127 行，2026-11-14 创建）**已占用该编号**，主题为"原生 Win32 监控窗口"，与本主题无关。
- 根因：`scripts/allocate_p_number.py --next` 返回 **1037**（实测），说明该脚本的扫描范围存在盲区（未覆盖 `docs/design/` 下的既有占用），按脚本分配反而会撞号。
- 处置：本节按**规则 M「成果归位优先」**续写进本主题既有承载文档 P1036（方向二本就是 P1036 §六 缺失清单的 #2 项），**不新建 P1037 文档、不复用该编号**。代码内 `[P1037]` 是语义标签（AGENTS.md 明载"代码注释 `[Pxxx]` 是语义标签不受影响"），故不改代码；但**必须在此登记撞号**，并提示 `allocate_p_number.py` 的扫描范围需补 `docs/design/`。
- 遗留：若后续确需为方向二独立成文，应重新实时分配一个未占用编号，不得沿用 1037。

### 10.5 诚实标注（本轮未达成 / 未实测）

- ~~**未在真实后端进程中验证**~~ → **已于同日（2026-11-17 07:52）由第十一节完成真实进程实测**：后端经启动脚本拉起（PID 47964），`/health`、`/v1/models` 真实 HTTP 200，`/v1/chat/completions` 按设计返回 503 诚实降级。详见 §十一。
- **真实全脑推理未跑通**：`WholeBrainSystem.chat()` 在探针中由 stub 替身承接，只证明"路由 → 推理入口"接线正确与参数传递正确，**未证明全脑模型能产出有效 completion**。
- **SSE 流式未实现**：OpenAI `stream: true` 形态按配置返回明确的 not-supported 错误（沿用 `brain.py:43 BrainThinkRequest.stream` 既有"字段预留、当前不支持"口径），未做流式。
- **MCP Server 侧未做**：全脑模型仍未包装成 MCP server 供外部 agent 以 MCP 协议调用；`model_service_grpc.py:36` 的 servicer 原型仍零接线，本轮未激活。
- **鉴权仅骨架**：`check_auth` 走配置开关，密钥来源与生产强度未评估；**外部暴露到非回环地址的安全性未做评审**（`server_ports.yaml` 段中 host 为 `0.0.0.0`，若要真正对外需先补鉴权与网络边界评估）。
- **真实第三方端点仍未实测**：与 §8.2、§9.4 一致（`allow_network` 一律 false + 本机国际互联网不通）。

### 本轮 #2 接线落地署名（2026-11-17，规则 U）

- 更新主体：AI 助手（千问工作助理，阿里巴巴）；底层模型版本对助手不可见，不编造模型名
- 执行方式：主智能体编排。一路实施子智能体因触及轮次上限被中断（中断时正在拆分探针以符合规则G），**主智能体接手完成收尾**：核查其产出（发现新增 2 个服务端文件 + 1 个配置 + 2 处装配）、独立复跑探针确认 ALL OK / exit=0 可复现、独立跑架构审计并逐条归因 ERROR +3 的归属（确认属并发线 avatar_shell 而非本轮）、发现并登记 P1037 编号撞号事故、按规则 M 将成果归位至本文档而非新建
- 证据：`tmp/p1037_openai_compat_endpoint_probe.py`（ALL OK / exit=0，九阶段零触网）、`scripts/architecture_audit.py`（新文件命中 0 条告警）、AST 取证断言（PASS 3a5–3a7、9a4–9a8）
- 提交纪律：本轮未执行 git add / commit——工作区有并发执行线在途（34 个 src + 10 个 configs 文件被改，含 `training_engine.py`、`weight_registry.yaml` 等），按规则 S 由编排层统一收口

---

## 十一、真实进程实测：对外服务端点活性验证（2026-11-17 07:52–07:56）

> 本节闭环 §10.5 首条「未在真实后端进程中验证」。此前全部验证为 Flask `test_client` 进程内，只达"代码就绪 + 进程内可跑"；本节把后端真实拉起，从**进程外**经 HTTP 发真实请求，按活性链第七层"先验活，再验效"两级验收。

### 11.1 启动前核查（规则 W / 规则 S）

| 项 | 结果 |
|---|---|
| 内存水位 | 启动前空闲 11.4/31.4GB；C 盘空闲 330GB |
| 双实例风险 | 启动前无 python 大进程（仅 0.01GB 残留），无双实例 |
| 并发线在途代码可编译性 | **34 个在途 .py 全部 py_compile 通过（失败 0）**；在途 + 本轮 YAML 全部 `yaml.safe_load` 合法（失败 0）——避免加载半成品导致启动即崩 |
| 仓库状态 | HEAD = `51b48572`（本轮解耦提交），工作区 141 项在途 |

### 11.2 启动通道踩坑（诚实记录，供后续复用）

- **失败路径**：`Start-Process explorer.exe -ArgumentList <Startup\TiandaoBackend.lnk>` —— 45 秒后无 python 进程、`logs/service_stdout.log` 无新增（mtime 仍停 11-16 11:15），即 **bat 根本未执行**。lnk 与目标 bat 均存在且有效（Target/WorkDir 正确），故失败原因在 explorer 传参通道本身，非配置错误。**该路径在 11-12 曾成功，本次失效，不可依赖。**
- **成功路径**：`WScript.Shell.Run('cmd.exe /c "<bat 绝对路径>"', 1, $false)` —— 返回 0，40 秒后 python PID 47964（583MB 爬升）+ 常驻父进程 cmd 20336 出现，stdout 日志开始写入。
- **bat 关键机制**（`scripts/start_tiandao_service.bat`）：用**裸基础解释器**（读 `.venv/pyvenv.cfg` 的 `home`，实测 `C:\Users\17880\AppData\Local\Programs\Python\Python310`）而非 venv shim —— 原因是 venv 上下文下 `cv2 CAP_DSHOW` 恒 `isOpened=False`（实测 3 个 venv 全 False、2 个裸解释器全 True），且 uv shim 链退出时触发 `forrtl error(200) window-CLOSE`。`PYTHONPATH=src;.venv\Lib\site-packages` 补依赖。**后续重启必须走此 bat，不要自行拼解释器命令。**

### 11.3 验活结果（进程外真实 HTTP，全部命中）

后端 PID 47964，**监听端口实测只有 `0.0.0.0:7860`**（`Get-NetTCPConnection` 按 OwningProcess 过滤）。

| 请求 | 结果 | 证据 |
|---|---|---|
| `GET /health` | **HTTP 200** | 返回 `{"advertise":{"advertise_port":5050,"host":"0.0.0.0","mode":"mounted_on_existing"},"auth":false,"backends":{"provider":"config_driven(model_providers.yaml active)","whole_brain":"unavailable"},...}` |
| `GET /v1/models` | **HTTP 200** | 标准 OpenAI 形态：`{"data":[{"created":1794873310,"id":"tiandao-whole-brain","object":"model","owned_by":"tiandao"},{...id":"tiandao-provider"...}],"object":"list"}` |
| `POST /v1/chat/completions`（`model=tiandao-whole-brain`） | **HTTP 503**（设计内诚实降级） | `{"error":{"code":"whole_brain_unavailable","message":"全脑系统未启动或未装配 chat 推理入口（降级链均已尝试: whole_brain:whole_brain_unavailable, provider:placeholder_provider）","param":null,"type":"server_error"}}` |
| `POST /v1/chat/completions`（`model=tiandao-provider`） | **HTTP 503**（占位守卫生效） | `{"error":{"code":"placeholder_provider","message":"当前 active provider 为占位实现(mock)，不接管对外生产输出；请在 configs/model/model_providers.yaml 切换真实后端，或设 brain_serving.openai_compat.allow_placeholder_output=true",...}}` |
| `POST` 缺 `messages` | **HTTP 400** | `code=missing_required_parameter`、`param=messages`、`type=invalid_request_error` —— 不 500 崩 |
| `POST` `stream:true` | **HTTP 400** | `code=stream_not_supported` —— 不静默返回非流式响应体，符合 OpenAI 客户端协议预期 |

**进程稳定性**（3 次采样 07:55:57 / 07:56:08 / 07:56:18）：RSS 2.31 → 2.35 → 2.37GB（平稳，无泄漏式增长）；整机可用 4.7 → 4.9 → 4.9GB（**回升**，治理降级链生效，远低于 20.4GB 硬上限，规则 W 安全）。启动峰值曾达 3.22GB 后回落。

### 11.4 验效结果：未达成（诚实结论）

**服务端"活着"已证实，但"有效推理"未达成**——两条后端链路均无法产出真实 completion：

1. **whole_brain 后端不可用**：`/health` 明示 `whole_brain: unavailable`；`logs/tiandao.log` 的 tick 心跳为 **`gate_open=False buf_writes=0 steps=0`**，即全脑未装配、数据闸门关闭、零训练步。`get_whole_brain_system()` 走只读服务定位器取不到实例（设计上**不触发装配**，这是 P145/P907 合规的代价）。
2. **provider 后端为占位实现**：`model_providers.yaml` 的 `active: mock`，守卫按设计拒绝冒充生产输出。

**结论定性**：本轮达成的是「**对外服务层活着 + 协议正确 + 降级诚实**」，**不是**「全脑模型已可被外部有效调用」。按活性链第七层，**验效 FAIL**，不得以"HTTP 200"冒充"模型可用"。

### 11.5 本次实测新暴露的问题（登记待办）

1. **5050 chat app 未监听，只有 7860 起来**：本轮在两处装配点都加了 `register_openai_compat_routes(app)`（`system_orchestrator.py` 7860 + `scripts/start.py:_start_flask`），但实测只有 7860 生效。`logs/service_stdout.log` 显示 `Serving Flask app 'common.L4_0_engines.cognitive.streaming.stream.server.core'`（即 dashboard 侧 core app），而 5050 chat app 未 bind。**这正是 §10.5 预警的"三 app 分裂"风险的真实复现**——`advertise_port: 5050` 是配置声明值，与实际监听端口不一致，**存在配置与现实漂移**。待查：`chat_bridge` 是否被本次启动路径跳过。
2. **OpenVINO 推理后端 import 失败**（既有缺陷，非本轮引入）：`[openvino_engine] ⚠️ OpenVINO 初始化失败: cannot import name 'OpenVINOInferenceBackend' from 'common.L4_0_engines.infere…'`，推理器回退 `backend=local`。
3. **前端构建失败回退源码目录**（既有缺陷，非本轮引入）：`npm error npx canceled due to missing packages and no YES option: ["vite@8.3.8"]`，日志时间戳为 11-13，属存量。
4. **全脑装配缺口是"验效"的唯一阻塞**：要让对外端点真正可用，必须先让全脑在运行态被装配（`gate_open=True`），或把 `active` 切到真实 provider。二者都超出本轮"接线 + 验活"范围，需独立立项（涉及内存准入与训练态，规则 W）。

### 本轮真实进程实测署名（2026-11-17，规则 U）

- 执行主体：AI 助手（千问工作助理，阿里巴巴）；底层模型版本对助手不可见，不编造模型名
- 执行方式：主智能体直接执行（未派子智能体）。启动前核查内存/双实例/34 个在途 py 编译与 YAML 合法性 → 经 `WScript.Shell` 拉起 bat（explorer+lnk 路径失败已记录）→ 进程外真实 HTTP 六项请求 → 3 次采样确认进程稳定与内存回升 → 按"先验活再验效"给出验效 FAIL 的诚实结论
- 证据：`Get-NetTCPConnection`（仅 7860 监听）、六项 HTTP 请求的完整状态码与响应体（见 §11.3）、`logs/tiandao.log` tick 心跳 `gate_open=False steps=0`、`logs/service_stdout.log`、3 次内存采样
- 安全边界：全部请求仅打 `127.0.0.1` 回环地址，未向外网发送任何数据；未改任何配置以"制造通过"（`allow_placeholder_output` 保持 false、`active` 保持 mock）；未改写 git 历史
- 提交纪律：按规则 S，并发线在途的 34 src + 10 configs 未暂存未提交

---

## 十二、第二轮实测：装配完成后复验 + 502 根因精确定位（2026-11-17 08:48–09:00）

> 本节校正 §11.4 的一处**时序性误判**，并把"验效阻塞"从笼统的"全脑未装配"推进到**精确到行的根因**。

### 12.1 对 §11.4 的校正（诚实纠错）

§11.4 依据 07:55 的采样断言"全脑未装配、`gate_open=False`"。**该结论只对采样时刻成立，不是永久缺口**：
- 第一轮后端（PID 47964）在采样后继续运行，**07:57:42 完成装配**（`[P477] registry注册: system=WholeBrainSystem`、`get_system=WholeBrainSystem`），**07:57:44 `BrainSoul 觉醒: regions=168, core=CognitiveMatrixCore`**。
- 随后**真实训练推进到 08:46**：`gate_open=True`、`buf_writes` 502→632→752→866 单调递增、**训练成功 564 次**（`quality_gate_blocked` 166 次）、`run_id=R0008`、`step=2539`、`tick=3370`、意识涌现（`self=0.279 coh=4.1 concepts=16`）、摄像头检测框（`[P612] 检测 2 框 source=dshow0`）。
- **教训**：全脑装配耗时约 5–7 分钟，`/health` 的 `whole_brain` 字段在装配完成前为 `unavailable`。**过早采样会把"尚未就绪"误判为"永久缺口"**。后续验证必须等 `BrainSoul 觉醒` + `get_system=WholeBrainSystem` 两条日志出现后再判定。

### 12.2 第二轮实测（PID 40976，等到装配完成后才验）

启动前：内存空闲 14.7GB、无 python 进程（无双实例）。经 §11.2 已验证通道 `WScript.Shell.Run(cmd /c bat)` 拉起。
**等待 08:56:03 `BrainSoul 觉醒: regions=168` + 08:56:19 `get_system=WholeBrainSystem` 后才发请求。**

| 请求 | 第一轮（07:55，装配前） | 第二轮（08:57，装配后） |
|---|---|---|
| `GET /health` → `backends.whole_brain` | `unavailable` | **`ready`** ✅ |
| `POST /v1/chat/completions`（whole_brain） | **503** `whole_brain_unavailable` | **502** `inference_error`，message=「全脑模型魂未就绪（降级链均已尝试: whole_brain:inference_error, provider:placeholder_provider）」 |
| 复验（再打一次） | — | **502** `inference_error`（可复现，非偶发） |

**进展定性**：状态码从 503→502 是**真实推进一层**——503 表示"系统对象都取不到"，502 表示"系统对象已取到、`chat()` 已被真实调用、但其内部返回了 error"。即**路由 → 服务定位器 → WholeBrainSystem.chat() 这条接线已被真实进程证明走通**，失败点在全脑内部。

### 12.3 502 根因：精确到行（既有装配缺口，非本轮引入）

调用链与失败点：
1. `brain_serving.py:262 _backend_whole_brain()` → `get_whole_brain_system()` **取到实例**（否则会是 503）
2. → `WholeBrainSystem.chat()`（`src/common/L5_1_system/whole_brain_system.py:874`）
3. → `:883 soul = self._resolve_brain_soul()` **返回 None**
4. → `:884 return {"response_text": "", "error": "全脑模型魂未就绪", ...}`
5. → `brain_serving.py:281 if result.get("error")` → 502 `inference_error`

`_resolve_brain_soul()`（`whole_brain_system.py:772-784`）的**三条解析路径全部落空**：
- `self._ent_model`（P758 三实体持有者，需有 `think`）
- `self.brain_soul` / `self._brain_soul`
- `self.self_evol_orch._brain_soul`

**而魂确实存在，只是不在这些属性上**：日志 08:56:03 显示魂由 **`SystemOrchestrator` 经 `BrainSoulAdapter` → `SystemModelBridge` 持有**（`BrainSoulAdapter 初始化完成` / `SystemModelBridge 初始化完成` / `[Orchestrator] P142模型桥接: ready (active=brain)`）。
**关键反证**：本次运行**全程没有 `[P758] 三实体持有者已挂载` 日志**（该日志在 `whole_brain_system.py:513` 挂载成功时才打），说明 `_ent_model` 从未被赋值。

**结论**：这是 **P758 三实体挂载 与 P142 模型桥接 两条装配路径之间的缺口**——魂被 P142 桥接挂到了 orchestrator 侧，但 P758 的持有者挂载没执行，导致 `WholeBrainSystem.chat()` 这个"设计入口"（其 docstring 明写"设计入口 BrainSoul.think"）解析不到魂。
**归属核实**：`whole_brain_system.py` **本轮未改动**（`git status` 该文件为空），最近两次提交均为 2026-10-23（`ad8de80d` P875-2 / `1a6491a6` P875），**属既有缺陷，非本轮解耦改造引入**。

### 12.4 5050 未监听根因（§11.5 第 1 条的定案）

**不是缺陷，是启动路径差异**：
- `chat_bridge.main()`（`chat_bridge.py:121-194`）确实会在 `CHAT_PORT`(5050) 起 waitress（`:182 wserve(app_local, host=CHAT_HOST, port=CHAT_PORT, threads=16, channel_timeout=30, connection_limit=200)`），并有 `_bridge_stream_routes()` 把 stream 路由桥接进来（`:155`，注释"统一 5050 出口"）。
- 但它的**唯一调用点是 `chat.py:995`**（`from ...chat_bridge import main as _cb_main`，位于 `chat.py` 自己的 `main()` 内），属**独立服务入口**。
- 本次启动走 `main.py start` → `SystemOrchestrator`（7860 dashboard app），**从未触达 `chat.py:main()`**，故 5050 不监听属**预期行为**。
- **真正的问题**是配置漂移：`server_ports.yaml` 的 `openai_compat_server.advertise_port: 5050` 是**声明值**，与实际监听端口 7860 不一致。`/health` 如实回显了该声明值，外部调用方若照它连 5050 会连不上。**待办：让 advertise_port 反映实际装配端口，或按启动路径动态判定**（属配置口径修正，非新增功能）。

### 12.5 当前完成度定性（截至本轮）

| 项 | 状态 |
|---|---|
| 系统→大脑 契约定义 | ✅ 已完成（P1036 §八，30/30） |
| 该契约接入真实业务链路 | ✅ **已完成并实测**（§九；守卫 + 真实 provider 接管，探针 ALL OK） |
| 大脑→系统 对外标准接口 | ✅ **服务层已完成并真实进程验活**（§十/§十一/§十二：`/health` 200、`/v1/models` 200 标准形态、错误路径 400 规范、降级诚实） |
| 对外端点产出**有效全脑推理** | ❌ **未达成**——阻塞于 §12.3 的 P758/P142 装配缺口（既有缺陷，已精确到行） |
| 自研全脑模型与框架剥离 | ❌ 未做（同进程同分层直接 import，ModelProvider 只解耦外部端点可插拔） |
| MCP Server 侧 / SSE 流式 / gRPC 接线 | ❌ 未做（范围控制） |

**一句话**：接口就绪 → 业务已切换 → 对外服务已活着，**但"大脑对外有效可用"仍差最后一环：把魂挂到 `WholeBrainSystem` 的持有者上**（或让 `_resolve_brain_soul()` 兼容 P142 桥接路径）。这一环是既有装配缺口，需独立立项，且涉及并发线在途的训练态文件，按规则 S 不宜在本轮擅动。

### 本轮第二轮实测署名（2026-11-17，规则 U）

- 执行主体：AI 助手（千问工作助理，阿里巴巴）；底层模型版本对助手不可见，不编造模型名
- 执行方式：主智能体直接执行。先查第一轮后端退出与训练实况（发现真实训练 564 次成功、step=2539，据此**主动校正 §11.4 的时序性误判**）→ 重新拉起后端并**等到 BrainSoul 觉醒 + get_system 两条日志出现后**才发请求 → 取得 `whole_brain=ready` 与 502 → 逐层读代码定位到 `whole_brain_system.py:883/884` 与 `_resolve_brain_soul():772-784` 三条路径落空 → 用"无 P758 挂载日志"作反证 → 核实该文件本轮未改动、最近提交为 10-23，判定属既有缺陷 → 读 `chat_bridge.py:121-194` 与 `chat.py:995` 定案 5050 属启动路径差异
- 证据：`logs/tiandao.log`（BrainSoul 觉醒 08:56:03 / get_system 08:56:19 / P142 桥接 ready / 训练成功 564 次 / run_id=R0008 / tick=3370）、`/health` 的 `whole_brain=ready`、两次 502 响应体（可复现）、`git status` 与 `git log` 归属核实
- 安全边界：全部请求仅打 `127.0.0.1` 回环；未改任何配置或代码以"制造通过"（`allow_placeholder_output` 保持 false、`active` 保持 mock、未改 `whole_brain_system.py`）；未改写 git 历史
- 提交纪律：按规则 S，并发线在途文件未暂存未提交；本节仅追加文档

---

## 十三、装配缺口修复落地（P1038）：502 已消除，阻塞前移到语言链词表断层（2026-11-17 10:16–10:30）

> 本节闭环 §12.3 定位的 P758/P142 装配缺口。**修复已落地并双跑对照验证**；对外端点状态码由 **502「魂未就绪」→ 503 `empty_completion`**，即阻塞点从"取不到魂"前移到"魂产不出文本"。

### 13.1 修复内容（两处必须同改，只改一处会白改）

| 文件 | 改动 | 说明 |
|---|---|---|
| `src/common/L5_1_system/whole_brain_status_mixin.py:182-212` | **新增 `_resolve_brain_soul_readonly()`（+32 行）** | 只读兜底：① `CognitiveModelRegistry.get("brain")._brain_soul` ② `get_orchestrator()._brain_soul`；两路均带 `_awake` + `hasattr(think)` 双守卫；局部 import 防顶层环；L8 `except: pass` 降级绝不抛。**返回裸魂本体而非 adapter**（adapter.think 键表漏 `text_output`） |
| `src/common/L5_1_system/whole_brain_system.py:786` | `return None` → `return self._resolve_brain_soul_readonly()`（一行委托） | 原三条持有者路径优先级**完全未动**，兜底仅在其后 |
| `src/common/L5_1_system/whole_brain_system.py:901-903` | 取文本键表尾部追加 `"text_output"`, `"concept_text"` | **修复点 B**：裸魂 `think()` 实际返回这两个键（`information_flow_mixin.py:471/473`），原 6 键表不含 → 即便取到魂也返回空文本。原键序优先级不变（向后兼容） |

**为何放 mixin**：`whole_brain_system.py` 改前 **999 行、顶格规则G ≤1000 红线**，直接加代码必超。选 `whole_brain_status_mixin.py` 承载——已在主类 MRO 首位、纯只读语义（状态/健康组）、改前仅 180 行余量大、零重依赖，**无需动 MRO**。符合 P168 Mixin 扩展模式。
**行数实测**：主文件 999 → **1000**（净增 +1，守住红线）；mixin 180 → **212**（≤500）。

### 13.2 验证：改前/改后双跑对照（探针 ALL PASS / exit=0，主智能体独立复跑两次）

探针 `tmp/p1038_soul_resolve_chat_probe.py`（`--baseline` 跑改前对照，加载 `tmp/p1038_baseline_src/whole_brain_system_HEAD.py`）

| 断言 | 改前（BASELINE） | 改后 |
|---|---|---|
| 注册表有已觉醒魂 → 能否取到 | **BASE-OK：取不到（None）** 缺口复现 | **PASS：取到裸魂本体** |
| orchestrator 单例有魂 → 能否取到 | **BASE-OK：取不到（None）** | **PASS：取到裸魂本体** |
| 魂返回 `text_output` → chat 能否取文本 | **BASE-OK：空文本**（即便直接持有魂） | **PASS：取到"你好世界"** |
| 魂返回 `concept_text` | **BASE-OK：空文本** | **PASS：取到"概念流文本"** |
| 端到端 `POST /v1/chat/completions` | **BASE-OK：502「全脑模型魂未就绪」** | **PASS：HTTP 200**，content="你好，我是天道全脑模型"，`think_calls=1`（非 stub 短路） |
| `_awake=False` / 无 `think` | PASS：不返回 | PASS：不返回（守卫有效） |
| 原键序优先级 | PASS | PASS：`response_text` > `text_output`、`text` > `text_output` |

**P907 只读性铁证**：monkeypatch `BrainSoulAdapter.initialize` / `SystemModelBridge.initialize`·`get_instance` / `BrainSoul` 构造与 `awaken` 为"调用即记录+抛错"，**全程命中 `[]`**；AST 取证兜底方法调用集仅 `{get, get_orchestrator, getattr, hasattr}`，**无 awaken/initialize/get_instance/BrainSoul**。
**其他**：零触网命中 `[]`；探针 RSS 302MB（未加载权重）；P866 内存闸门通过；`ruff check` 全过；`architecture_audit.py` **ERROR 10 / WARNING 20 = 基线持平**，两个改动文件在报告中 **0 条命中**。

### 13.3 真实进程复验：502 已消除，新阻塞 = 词表断层（诚实结论）

复验对象：并发线拉起的生产后端 **PID 17460**（09:48 启动，7860 监听，10.82GB），**已加载本轮修复**（mixin 改动时间 10:16，其后端在 10:24 仍在装配语言链）。

| 项 | §12.2（修复前） | 本节（修复后） |
|---|---|---|
| `/health` → `backends.whole_brain` | `ready` | `ready` |
| `POST /v1/chat/completions` | **502** `inference_error`「全脑模型魂未就绪」 | **503** `empty_completion`「全脑模型未产出回复（训练中或权重未就绪）」 |

**502→503 是真实前进一层**：502 表示"魂取不到"，503 `empty_completion`（`openai_compat.py:109`，文本为空时的诚实降级）表示**魂已取到、`think()` 已被真实调用、但产出空文本**。即 §12.3 的装配缺口**已被消除**。

**新阻塞根因（日志实证，既有缺陷非本轮引入）**：
```
10:24:30 [WARNING] FreqProbConceptStreamDecoder:
  lm_head.weight vocab不匹配: 期望2107, 实际2048
```
文本生成链：`BrainSoul.think` → `information_flow_mixin.py:454 _generate_text_output` → `stage_processing_mixin.py:369` 委托 → `component_io_router.py:388`。该函数 `:419-422` 优先取 `language_latent_text`、`:429` 次取 `concept_text`（需 `len>=2`），**两者皆空则落手工模板/空**。而概念流解码器因 **`lm_head.weight` 词表 2048 与期望 2107 不匹配**而产不出文本。
另有 vocab 口径分裂佐证：`09:55:46 语言权重流式加载完成 vocab=2048`、`09:55:57 FourHeadLanguageModel vocab=2048 d_model=256`，而 `10:24:43/48 FourHeadLanguageModel vocab=250000 d_model=896` —— **同一进程内并存 2048 / 2107 / 250000 三种词表口径**。
**归属**：属 **P496 词表增长门控与语言区隔离**系列正在治理的既有问题（`docs/validation/P496_词表增长门控与语言区隔离专项.md`，11-15 仍在更新；并发线近期提交 `b9744f8e P496 词表断层复核：vocab 双口径留痕`、`e8435472 P496 9.8 世代变化率实测`），**非本轮解耦改造引入**。

### 13.4 完成度更新（截至本节）

| 项 | 状态 |
|---|---|
| 系统→大脑 契约定义 | ✅ |
| 契约接入真实业务链路 | ✅ 已实测（§九） |
| 大脑→系统 对外标准服务层 | ✅ 真实进程验活（§十一/§十二） |
| **取魂装配缺口（P758/P142）** | ✅ **本节已修复**，502 消除，双跑对照 + 真实进程复验 |
| 对外端点产出**有效文本** | ❌ 阻塞前移至**语言链词表断层**（`lm_head.weight` 2048 vs 2107，P496 系列在治） |
| 自研全脑模型与框架剥离 | ❌ 未做 |
| MCP Server / SSE / gRPC | ❌ 未做（范围控制） |

**一句话**：解耦的"接口 → 业务 → 对外服务 → 取魂"四环已全部打通并验证；**最后一环卡在模型自身的语言产出能力**（词表口径分裂），那已不是解耦问题，而是 P496 词表治理与训练收敛问题。

### 13.5 遗留与风险

- **主文件已顶格 1000 行**：后续任何对 `whole_brain_system.py` 的新增都必须走 mixin 或先瘦身，否则立即违反规则G。这是**存量欠账的临界状态**，建议独立立项瘦身。
  - **已缓解（2026-11-17 P1039）**：按 P168 把初始化执行组（`_group_by_depth/_exec_step/_phase1_elapsed/_log_startup_health`，166 行逐字搬迁）迁出到新 `whole_brain_startup_exec_mixin.py`（217 行），主文件 **1000→836 行**；MRO 去掉新 mixin 后与改前逐位相等；`tmp/p1039_slim_regression_probe.py` 46 项 ALL PASS（含改前/改后行为对照）、P1038 探针回归 ALL PASS、架构审计基线持平。零行为变化。
- **真实文本产出未验证**：探针用假魂证明"接线与键表正确"，真实魂产文本需先解决词表断层。**不得以 HTTP 200（假魂）冒充"全脑已能对话"**。
- **`_ent_model` 仍未挂载**：本轮是加只读兜底绕过，**P758 挂载为何不执行**（`_auto_wire_runtime_checks():508-519` 整块 try 吞异常、仅 debug 日志；且 `model_architecture=None` 时 `:513` 回调 `_resolve_brain_soul()` 形成鸡生蛋）**未根治**，属治标。治本需查 post_init 链异常，涉及并发线在途训练态文件，按规则 S 本轮不擅动。
- **audit 工具副作用**：`architecture_audit.py` 每次运行会自动重写 O3 基线文件（工具既有行为）；子智能体报告中提到中途一次 WARNING 21 系根目录瞬时出现 torchinductor 空目录（P360-DIR），终跑已消失，非代码引入。

### 本轮 P1038 修复署名（2026-11-17，规则 U）

- 执行主体：AI 助手（千问工作助理，阿里巴巴）；底层模型版本对助手不可见，不编造模型名
- 执行方式：主智能体编排 + 一路只读调研子智能体（摸清 P142 取魂 API、think 契约同构性、规则G 顶格风险）+ 一路实施子智能体（落地修复与双跑探针）；**主智能体独立复核**：改动范围（`git diff --numstat` 确认仅 2 文件）、行数实测（1000/212）、`model_providers.yaml` 的 M 为假状态（diff=0、`active` 仍 mock，未被篡改）、独立复跑改后探针（ALL PASS）与改前基线（BASE-OK 缺口复现）、独立跑架构审计（基线持平、改动文件 0 命中）、真实进程复验取得 503 并逐层读代码定位到词表断层
- 关键调研贡献：子智能体发现**两处必须同改**（只修取魂仍会因键表漏 `text_output` 而返回空）、**主文件顶格 1000 行须走 mixin**、**adapter.think 键表同样漏键故应返回裸魂**——这三点若不查明，修复会白做
- 证据：`tmp/p1038_soul_resolve_chat_probe.py`（改后 ALL PASS / 改前 BASE-OK）、`tmp/p1038_audit_{before,after,final,detail}.txt`、`logs/tiandao.log`（`lm_head.weight vocab不匹配: 期望2107, 实际2048`）、真实端点 503 `empty_completion` 响应体
- 安全边界：请求仅打 `127.0.0.1`；未改配置制造通过（`allow_placeholder_output` false、`active` mock）；兜底严格只读（P907 铁证）；未改写 git 历史
- 提交纪律：按规则 S，仅本轮 2 个代码文件 + 本文档；并发线在途文件未暂存未提交




## 十四、独立复核：契约层成立，但真实后端在线产出未达成（2026-11-18）

> 本轮性质：**只读复核 + 进程内验证**，不新开发、不联网、不启动全量后端。任务起点是用户要求按 P1036 补齐路径从"缺失 #1 统一模型适配契约"执行；核查后确认该契约已被前序执行线落地，本轮做独立验证并诚实校正其完成度。

### 14.1 契约现状（代码核查，非印象）

- **契约模块完整存在**：`src/common/L3_0_base/base/model_provider/` 下 `base.py`（抽象基类，继承 BaseModule）、`types.py`（ChatMessage/ChatResponse/ToolCall/ToolSpec/ModelCapabilities + 异常体系，纯标准库零依赖）、`factory.py`（配置驱动 + fallback 链 + 单例）、`mock_provider.py`、`openai_compatible_provider.py`（仅用 urllib，禁 openai/requests）。
- **业务侧已三处接线**：`api/servers/chat_helpers.py:171-217`（`_get_provider`/`_provider_complete`，provider 优先、reasoner 兜底）、`api/servers/brain_serving.py:396-415`（统一契约层后端）、`api/stream/server/model_provider_console.py`（active 切换/保存的 HTTP 控制台，已注册进 console_routes）。
- **版本状态**：上述文件均已提交，`git status` 对该路径零输出，工作区干净。

### 14.2 真实可用性验证（进程内，6/6 PASS）

探针 `tmp/test_model_provider_contract.py`（PYTHONPATH=src，venv python，零联网）：

| # | 验证项 | 结果 |
|---|---|---|
| 1 | 导入契约包 | PASS |
| 2 | 工厂按配置创建活跃 provider | PASS（active=ollama_local → OpenAICompatibleProvider） |
| 3 | 契约接口完整（chat/generate_structured/capabilities） | PASS（function calling + structured 均 True） |
| 4 | Mock 端到端 chat | PASS（返回 `[mock] 你好`） |
| 5 | 禁网 fail-closed 守卫 | PASS（allow_network=False 抛 ProviderNetworkDisabledError） |
| 6 | 单例 reset/热切换 | PASS（reset 后按配置重建） |

### 14.3 诚实校正：契约地基成立 ≠ 真实后端已产出

- **本地 Ollama 当前离线**：ollama 进程数 0、11434 端口无监听、`OLLAMA_API_KEY` 未设置，`/api/tags` 连接被拒。**真实本地推理链路未做端到端验证**，本轮只验证了契约层与 Mock。
- **当前真实聊天的实际走向**：active 指向 ollama_local 但后端不可用 → 工厂经 fallback 链回落 mock；而 `chat_helpers.py:202` 生产守卫明确拦截 mock/mock_fallback 接管用户回复 → 真实可见回复仍走 reasoner 兜底。即"解耦链路已接通，但真实 provider 尚未在线产出"。
- 闭环前置条件（缺一不可）：① `ollama serve` 拉起并监听 11434；② 进程环境注入 `OLLAMA_API_KEY` 非空占位；③ 已拉取 `qwen2.5:1.5b-instruct`（配置指定模型）。满足后再跑一次真实 chat 探针方可宣称端到端闭环。

### 14.4 结论

- 缺失 #1 的**抽象契约与配置化切换能力已成立且可独立验证**（解耦地基达成）；
- 缺失 #2（对外标准服务）前序章节已落地；
- **未达成项**：真实后端在线产出与端到端推理闭环，受 Ollama 离线阻塞，登记为下一最小动作；
- 本轮未启动 Ollama、未改配置、未提交代码（避免在未确认模型就绪时制造"伪通过"）。

### 本轮独立复核署名（2026-11-18，规则 U）

- 执行主体：AI 助手（豆包，MainAgent）；底层模型版本对助手不可见，不编造模型名
- 执行方式：纯只读代码核查 + 进程内探针，主智能体独立复核；未使用子智能体、未联网、未启动全量后端
- 证据：`tmp/test_model_provider_contract.py`（6/6 PASS）、Ollama 进程/端口/环境变量实测、`git status` 干净基线
- 安全边界：仅访问 127.0.0.1 与本地文件；未改 active、未改 allow_network、未以 mock 冒充真实后端产出；未改写 git 历史

### 14.5 真实端到端闭环验证（2026-11-18 晚，4/4 PASS）

> 按 §14.3 列的闭环前置条件逐项满足后，跑真实探针，把"契约成立"升级为"端到端真实闭环"。

**前置条件全部满足：**
- `ollama list` 已拉起服务，11434 端口监听、`/api/tags` 可达（8 个本地模型）；
- 目标模型 `qwen2.5:1.5b-instruct`（986 MB，6 周前拉取）在位；
- 进程环境注入 `OLLAMA_API_KEY` 非空占位（Ollama 不校验但 provider 必带 Authorization）。

**探针 `tmp/test_ollama_e2e.py`（PYTHONPATH=src，venv python，回环非公网）：**

| # | 验证项 | 实测结果 |
|---|---|---|
| 1 | 创建真实 provider | provider_id=ollama_local，OpenAICompatibleProvider，available=True（非 mock） |
| 2 | 契约层真实 chat | model=qwen2.5:1.5b-instruct，finish=stop，usage 真实（prompt 35/completion 26/total 61），返回"你好，我是阿里云的 Qwen，一个语言模型……" |
| 3 | 业务链路 `_provider_complete` | 生产守卫正确放行真实 provider，返回"我能够回答各种问题和提供帮助。"（len=15） |
| 4 | 结构化输出 | 严格 json_schema 模式成功，返回 `{'answer': 'ok'}`（未触发兼容降级） |

**结论：**
- 缺失 #1 从"抽象契约成立"升级为**端到端真实闭环**：业务链路 → ModelProvider 契约 → 本地 Ollama 真实模型 → 真实自然语言/结构化产出，全程回环、零公网、零外部 API 成本；
- 生产守卫（拦截 mock、放行真实 provider）经真实链路验证有效；
- 这是配置驱动切换后端的铁证：业务代码零改动，仅靠 `model_providers.yaml` 的 active 即完成真实后端接入。

**进程状态（如实告知）：** Ollama 服务经本次操作在后台运行（11434 监听、模型已加载）。是否常驻由用户决定；如需释放，停止 ollama 进程即可，不影响已落地的契约代码。

### 本轮真实闭环署名（2026-11-18，规则 U）

- 执行主体：AI 助手（豆包，MainAgent）；底层模型版本对助手不可见，不编造模型名
- 执行方式：本地 Ollama 回环真实调用 + 进程内探针，主智能体独立复核；未访问公网、未产生外部 API 费用
- 证据：`tmp/test_ollama_e2e.py`（4/4 PASS）、11434 监听实测、真实模型返回内容与 usage
- 安全边界：仅访问 127.0.0.1；未改 active/allow_network；API key 仅存进程环境、未写盘未入日志；未改写 git 历史



## 十五、任务 #11 落地：真实后端接入主界面对话，两个真实 bug 修复（2026-11-19）

> 本轮性质：**真实后端代码修复 + 重启 + HTTP 端到端验证**。目标是把数字人主界面（`/api/chat`）的真实对话跑通、可读，覆盖纯闲聊、长句（agent 路径）、工具调用三类。修复前先以独立探针验证内部引擎真实能力，不把未验证的链路当作可用。

### 15.1 前置事实：配置已天然规避 think() 原生崩溃

- `route_nl`（`chat_helpers.py:490`）第一步 `_try_internal_model` 调全脑 `assembler.run_information_flow`，其原生 access violation 无法被 Python 线程超时/try 拦截。
- 但 `_get_use_internal_model()`（`chat_helpers.py:80`）读 `server_ports.yaml` 的 `chat_server.use_internal_model`，实测为 **false**（2026-10-12 用户决策关闭自研全脑语言输出），且 `adaptive_device.yaml` 的 cpu_ops 不含 inference。故 route_nl 第一步即返回 None，**当前配置不会触发 think() 崩溃，无需硬刚崩溃**，这是 #11 可行前提。

### 15.2 Bug 1（已修）：chat.py 漏导入 cognitive 导致 /api/chat 必 500

- 现象：注册/登录拿到 token 后，`/api/chat` 一律 HTTP 500。
- 铁证：`chat.py:699` 执行 `cognitive.update(cs)` → `NameError: name 'cognitive' is not defined`。
- 根因：P168 重构把辅助函数提取到 `chat_helpers` 时，`chat.py:189-203` 的 re-import 列表漏了 `cognitive`（它实际定义在 `chat_helpers.py:293` 的全局共享 dict）。
- 修复：在导入列表末尾补 `cognitive`，py_compile 通过，重启后端生效。

### 15.3 Bug 2（已修）：长句走 Agent 路径返回乱码，可用 llama_cpp 被绕过

- 现象：短闲聊（"你好"）HTTP 200 连贯；长句（"请用一句话介绍贵州的天气"）type=agent，返回无意义汉字堆砌（"行辽辽閣队沦沦…"）。
- 链路：长句 → `run_agent_task` → `AgentRuntime.run`（`runtime/manager.py:283`）→ `_reason_step`（:395）带 tools 调 `reasoner.reason()`。`reasoner.yaml` 当前 **backend="local"，fallback=["ollama","stub"]**。
- 根因（旧逻辑）：`LocalModelReasoner.reason()` 仅在 `if not request.tools` 时才走 `_internal_engine_think`（engine_router→llama_cpp）；ReAct 带 tools 时该分支被跳过 → `_select_tool_with_keywords` 对该句未命中工具关键词 → 回退 `_generate_text` 走**长训未达标的 SelfAssemblingModel，产出乱码**。AgentRuntime 拿到乱码文本、无 tool_calls（manager.py:338-340），即当最终答案返回。
- 关键反证：独立探针 `tmp/test_llama_cpp.py` 直接调 `get_engine_router().think()`，确认 `active_inference=llama_cpp`、worker 子进程加载 `Qwen_Qwen3.5-0.8B-Q3_K_M.gguf`（ctx=1536），输出**高质量连贯中文**（贵州天气、身份锚定均正确，未自称 ChatGPT）。问题纯粹在 reason() 的分支路由，不在引擎本身。

### 15.4 修复内容（已落地，py_compile 通过）

1. **重写 `LocalModelReasoner.reason()`（`reasoners/local/model/reasoner.py`）路由顺序**：① 有 tools 先做确定性关键词工具选择，命中返回 tool_call（保留 ReAct 工具调用）；② 文本生成统一优先 `_internal_engine_think`（llama_cpp），不再仅限无 tools 场景；③ 内部引擎不可用才回退 `_generate_text`（SelfAssemblingModel，原行为保留不删除）。
2. **附带修复 `llama_cpp_engine.py:295` 日志格式 bug**：原日志 5 个占位符（pid/shim/ready/model_loaded/main_pid）只传 4 个参数，每次 `_ensure_worker` 抛 logging TypeError；补 `self._worker_ready` 对应 ready 位。

### 15.5 端到端验证（重启后真实 HTTP，三类全过）

| 场景 | 输入 | 结果 |
|---|---|---|
| 纯闲聊 | "你好" | HTTP 200，"你好！很高兴见到你。" |
| 长句（修复前乱码） | "请用一句话介绍贵州的天气" | HTTP 200，走 llama_cpp 返回连贯中文（"贵州是'云开雾里'的天下，四季如春……"） |
| 工具调用 | "请列出当前目录的文件" | HTTP 200，命中 list_files 真实执行，返回目录文件清单 |
| 工具参数校验 | "帮我读取一个文件" | HTTP 200，命中 read_file，正确报"参数 'path' 是必需的" |

结论：**任务 #11 核心目标达成**——真实后端主界面对话连贯可读，且 ReAct 工具调用能力未被破坏。

### 15.6 诚实边界（规则 Q）

- 本轮改动**尚未提交**：涉及 `chat.py`、`reasoners/local/model/reasoner.py`、`llama_cpp_engine.py`。工作区另有大量他线未提交脏文件（`client/desktop/*`、`unified_optimizer_mixin.py`、`training_engine.py` 等），提交前须按规则 S/Z 做跨执行线共识对齐，禁止混入本次。
- 对话由本地 llama_cpp（Qwen3.5-0.8B Q3 量化 GGUF）驱动，**非自研全脑语言输出**；自研全脑仍靠 `use_internal_model=false` 规避 think() 崩溃，根因（任务 #8）未除。
- 后端启动方式：`start_tiandao_service.bat` 经 Start-Process 本轮拉起失败，改用 base python 直接跑 `main.py start --no-browser`（PYTHONPATH=src，注入 OLLAMA_API_KEY 占位）成功。

### 本轮署名（2026-11-19，规则 U）

- 执行主体：AI 助手（豆包，MainAgent）；底层模型版本对助手不可见，不编造模型名
- 执行方式：真实代码修复 + 后端重启 + 本地 HTTP 回环验证，主智能体独立执行；未访问公网、零外部 API 费用
- 证据：`tmp/test_http_chat.py`（端到端 PASS）、`tmp/test_llama_cpp.py`、`tmp/test_tool_chat.py`，及各 file:line 报错与修复点
- 安全边界：仅访问 127.0.0.1 与本地文件；未改 use_internal_model/active 等配置；未 git commit、未改写 git 历史

## 十六、Tailscale 内网穿透故障修复：根因是 GUI 启动项被禁用，非网络/代理（2026-11-19）

### 16.1 故障现象

Tailscale 长期卡在 `NoState`，守护进程无法完成登录、拿不到稳定 `100.x` 地址，内网穿透/远程接入不可用。守护日志反复出现三类记录：`client connected/disconnected`、`Switching ipn ... (WantRunning=false)`、`GetProxyForURL(...): timeout` 与 `TryLogin: fetch control key ... context canceled`。

### 16.2 决定性实验：60 秒安静期（证伪"外部进程/服务自振荡"）

15:53:14 起完全不运行任何命令，仅 `Start-Sleep 60`，再提权读取该时段日志。结果：安静期内**零 client connected/disconnected、零 `Switching ipn` 状态切换，仅 3 条 DERP 健康检查（no-derp-connection 在 error/ok 间变化）**。

结论：此前日志里疯狂的客户端连接与状态翻转，全部是排查过程中运行 `tailscale` 命令产生的——每次 CLI 调用建立一条 IPC 连接，命令退出即断开。不存在神秘外部进程、计划任务或服务自持续故障。

### 16.3 根因（Windows 客户端驱动模型 + 启动项被禁用）

- Windows 上 `tailscaled` 是系统服务（会话 0），用户态客户端（GUI/CLI）经命名管道连接。服务启动后默认停止态（WantRunning=false）；客户端连接时读取持久 prefs（want=true）触发 Start，**客户端断开时 ipnserver 把 WantRunning 打回 false 并 Shutdown**。
- CLI 是短连接、退出即断，无法维持引擎；只有常驻 GUI（`tailscale-ipn.exe`）保持长连接，引擎才持续 Running。
- 取证 `HKLM\...\StartupApproved\StartupFolder`：`Tailscale.lnk` 批准值首字节 **0x03 = 禁用**（原值 `03 00 00 00 AF 24 E0 5E 3F 53 DD 01`），故开机时 GUI 未拉起，引擎长期 NoState。

### 16.4 已验证失败的路径（避免重复试错）

- 机器级 `NO_PROXY=*` + 重启服务：该版本 tshttpproxy 的 Windows 代理发现（`proxyFromWinHTTPOrCache`）绕过环境变量，仍调用 WinHTTP `GetProxyForURL`，方案无效。
- 停止 `WinHttpAutoProxySvc`（WPAD）：提权仍报 `Cannot open WinHttpAutoProxySvc service`，服务受保护（疑 360 主动防御 ZhuDongFangYu 锁定或 PPL 保护），无法停止。
- `tailscale down/up`：up 瞬间短暂拿到地址，命令退出即掉回 NoState，无法根治。
- 非管理员 `netsh winhttp reset proxy`：报 (5) Access denied。

### 16.5 修复与验证

1. 手动 `Start-Process tailscale-ipn.exe`（PID 37608 常驻），引擎立即 `BackendState=Running`、`Self Online=True`，拿到 `100.127.216.105` + IPv6 `fd7a:115c:a1e0::422e:d86a`，Health 无错误。
2. 提权将 `Tailscale.lnk` 启动批准值改为启用（首字节 **0x02**，12 字节 `02 00 00 00 00...`），固化开机自启。
3. 提权删除机器级残留 `NO_PROXY`（失败修复残留，非必要）。
4. 复验：GUI 常驻、启动项 0x02、ping 100.127.216.105 三发三收 0% 丢包、安静 20 秒后仍稳定 Running。

### 16.6 诚实边界（规则 Q）

- 开机自启的"重启后真实生效"未在本轮实际重启验证；仅从注册表批准状态（0x02）与 GUI 手动拉起行为推断，下次重启需复核 GUI 是否自动常驻。
- DERP 香港中继健康检查仍在 error/ok 间波动（真实带宽 8–17 Mbps 蜂窝 CGNAT 出口），但不影响登录与当前 Running；若后续 Tailscale 仍不稳，可改用已在运行的 `cpolar.exe` 作为替代内网穿透。
- 本轮仅改注册表启动批准状态与机器级环境变量，未改任何项目代码、未 git commit。

### 本轮署名（2026-11-19，规则 U）

- 执行主体：AI 助手（豆包，MainAgent）；底层模型版本对助手不可见，不编造模型名
- 执行方式：PowerShell 只读诊断 + 提权注册表/环境变量修复（UAC 由用户确认），未访问公网、零外部 API 费用
- 证据：`tmp/ts_logs/`（守护日志，含 60 秒安静期证据）、`tmp/fix_tailscale.ps1`、`fix2_tailscale.ps1`、`fix3_tailscale.ps1` 及对应 `ts_fix*_result.txt`
- 安全边界：仅操作 Tailscale 自身启动项与一条残留环境变量；未停用安全软件、未触碰其他启动项、未重启系统

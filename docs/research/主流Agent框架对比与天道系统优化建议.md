# 天道系统 vs 主流 Agent 框架：整体流程对比与优化建议

> 生成日期：2026-10-09　|　性质：对比研究 + 差距清单 + 落地建议（非 P 专项文档）
> 项目数字全部来自 2026-10-09 重跑 `tmp/six_layer_audit.py` 实测（产物 `data/audit/`），非估计；
> 框架能力全部来自各官方文档（URL 见附录证据索引），官方未明确处标注 ⚠️推测。
> 原则：只提取对本项目真实有用的机制设计，不抄框架功能；第三方源码只参考不集成（P211）。

---

## 〇、一句话结论

**天道系统的病不在实现层，在"声明→执行"之间的六层活性链断点上：1173/1215（96.5%）组件注册后从未进入编排。主流框架（LangGraph/MetaGPT/Coze 等）靠三件事根治同类问题——注册即验证（import 时完成装配）、接线即硬绑定（compile/_watch/连线）、运行即有 trace（span 调用树）。这三件事天道都能用现有机制低成本落地，且不引入任何第三方。训练-推理闭环（cmd_train 世代注入）是七家框架都没有的独有护城河，但要先解决 loss 7+ 未收敛与 21.6GB 未训这两个训练侧断点，框架对比给不了参考——诚实边界见 §5。**

---

## 一、对比总览矩阵（8 维度 × 7 框架 + 天道）

| 维度 | LangGraph | OpenAI Agents SDK | AutoGen | CrewAI | Dify | Coze/扣子 | MetaGPT | **天道系统** |
|---|---|---|---|---|---|---|---|---|
| **a 架构范式** | StateGraph 图式编排（State+Node+Edge） | Agent 自主循环 + Manager/Handoffs 拓扑 | pub/sub 事件流多 agent 对话 | Crew 角色协作 + Flow 事件流 | DAG 画布工作流 + Chatflow | 低代码图式工作流（节点最全） | 代码 SOP + `_watch()` 订阅拓扑 | **11 阶段串行信息流链 + 自研全脑 Transformer** |
| **b 编排执行** | **compile 闸门** + checkpointer 中断恢复 | Runner turn 循环 + retry + RunState | 工厂注册 + 订阅 topic + termination | kickoff + checkpoint/replay | DAG 调度 + **节点异常三策略** | **节点级超时 180s** + 断点 resume | `_observe→_think→_act→publish` 循环 | serial_stages 配置驱动（information_flow.yaml） |
| **c 注册装配** | add_node 代码即装配，无中心注册表 | 构造注入，`@tool` 签名自动 schema | register 工厂 + TypeSubscription | YAML + 装饰器自动收集 | 插件市场 + **review 闸门** | 五路插件注册，插件节点即装配 | **`@register_tool` import 即注册 + 自动 YAML schema** | **module_registry 1215 条无验证闸门（96.5% 卡 L1）** |
| **d 记忆状态** | Checkpointer(短) + Store(长) + Postgres | context 注入 + session | Memory 协议（ChromaDB/Redis/Mem0） | 统一 Memory 类 LanceDB + scope 树 | TokenBuffer + 变量 + KV + RAG | 变量 + 数据库 + 长期记忆 | buffer + workspace/ 文件即长期记忆 | cognitive_matrix 概念流；记忆类 111 个声明未接 |
| **e 工具模型** | LangChain Tool + ChatModel 数百集成 | 5 类工具 + MultiProvider | FunctionTool + ChatCompletionClient | BaseTool + litellm | ModelProvider + Marketplace | 内置集成（豆包/DeepSeek）+ MCP | `@register_tool` + 自动 schema | **ModelEndpointRegistry 3 端点**（whole_brain/local_qwen/deepseek） |
| **f 多模态** | 图像 block 为主 | local_image + Realtime 音频 | MessageContent 含 Image | 文本为主（⚠️） | 开始节点原生文档/图/音/视频 | 图像/视频节点族最全 | 文本/代码为主 | **P571 上传管线已通**（txt/wav/png 分流），21.6GB 数据未训 |
| **g 训练闭环** | **不支持** | **不支持** | **不支持** | prompt 蒸馏存 .pkl，**不改权重** | **不支持** | **不支持** | **不支持**（论文列为未来） | **cmd_train --resume 世代注入 + 显式 push（七家独有）** |
| **h 可观测** | LangSmith trace | **内置 tracing 默认开**（Trace/Span，30+ 后端） | 原生 OpenTelemetry | callback + 日志文件 | 对接 LangSmith/Langfuse/OTel | **扣子罗盘 Trace 调用树** | logging + 文件产物 | ping 硬编码 + alive_manifest 冒烟，**无调用树** |

---

## 二、差距清单（按活性链六层归类）

> 每条 = 现状证据（项目内路径可复核）→ 框架做法（官方证据）→ 差距 → 落地建议（符合项目约束：配置驱动/复用现有机制/禁独立模块/禁补丁脚本）

### L1 注册层：96.5% 组件注册后从未进入编排

- **现状证据**：`tmp/six_layer_audit.py` 2026-10-09 实测——module_registry yaml `id:` 去重 **1215 条**，其中最深落点 L1 的 **1173 条（96.5%）** 无编排入口（`data/audit/six_layer_funnel.txt`）；P561 记录 5 个 dead + 1 个注册失真（`brain_region_autoscale` 的 id/class 错位，`docs/validation/P561_组件活性分级审计专项.md:37`）。
- **框架做法**：MetaGPT `@register_tool` 装饰器在 **import 时**就把工具注册进 registry 并自动生成 YAML schema，MLEngineer 启动时全量扫描装配——注册与装配同一步完成（官方 `docs.deepwisdom.ai/main/en/guide/use_cases/agent/ml_engineer.html`）；Dify 插件上架前有 marketplace 人工 review 闸门（官方 `legacy-docs.dify.ai/zh-hans/plugins/...`）。
- **差距**：注册 = 配置条目，无"能 import、class 存在、id/class 一致"的验证闸门；失真条目只能靠人工审计发现。
- **落地建议**（复用 `scripts/check_module_id_registration.py` + six_layer_audit 的 class 索引）：
  - 把注册验证固化为 **module_registry 加载钩子**：每条 id 做 (1) import class (2) 校验 id/class 映射 (3) 失败条目进 `data/audit/registry_quarantine.csv`（复用现有 quarantine_candidate 概念）并拒绝进 registry；
  - 启动日志输出"注册 1215 / 通过 X / 隔离 Y"，隔离名单配置化（`configs/model/module_registry/quarantine.yaml`）。

### L2 编排层：信息流链无启动结构校验

- **现状证据**：11 阶段信息流链已真实装配并执行（`src/whole_brain/assembler/_stage_handlers.py` 11 个阶段 + `dynamic.py:361-384` 注册钩子）；编排清单仅 42 条进入 `configs/services/training/trainable/trainable_components.yaml`；历史坑：`dynamic.py:356-360` 曾因配置解析错（`yaml.safe_load` 不展开 `_includes`）导致 `serial_stages=[]`，**11 阶段链从未执行**（P521 已修复）。
- **框架做法**：LangGraph 声明后**必须 `.compile()` 才能 `invoke()`**，compile 时做结构检查（孤立节点、边合法性）（官方 `docs.langchain.com/oss/python/langgraph/graph-api`）；Dify/Coze 画布连线即拓扑声明，可静态审查。
- **差距**：信息流链启动无"阶段 handler 是否存在、组件是否可加载"的编译期结构校验——配置错时链会空转或静默跳过，而不是启动失败。
- **落地建议**：
  - UnifiedPipelineEngine 加载 `configs/model/cognitive/assembly/information_flow.yaml` 后追加**静态结构校验**：每个 serial_stage 必须有 `@register_stage_handler` 对应，每个 stage 的 invoke 组件必须在 registry 可加载；校验失败按配置 `validation.strict`（默认 true）拒绝启动；
  - 校验报告写 `data/audit/information_flow_report.json`（复用 wire_report 同款机制）；配置改动仅加 `validation:` 段，符合 P363。

### L3 接线层：192 条概念规则 vs 5 条真实声明 vs 1 条真实消费

- **现状证据**：`configs/model/wiring/wiring_rules.yaml` **192 条**概念规则（声明层）；P558 消费扫描 `logs/output/wire_report.json`（2026-10-09 14:03）`total_declared=5`：仅 1 个已真实消费（multimodal_temporal_synchronizer），3 个已登记 0 消费，1 个声明失真——**声明层与运行层严重脱节**，loader 崩溃遗留无人清理。
- **框架做法**：MetaGPT `self._watch([UpstreamAction])` 代码级订阅硬绑定——import 即接线，不存在"声明了没接"（官方 `docs.deepwisdom.ai/enus/guide/tutorials/multi_agent_101.html`）；LangGraph `add_edge` 显式边 + compile 检查。
- **差距**：接线声明 = 概念规则 yaml，与运行时消费方无自动双向校验；192 条孤儿规则静默保留。
- **落地建议**：
  - 把 P558 wire_report 固化为**接线双向校验闸门**：启动时对 wiring_rules.yaml 每条规则查 consumer_refs（运行时 invoke 点），0 消费规则标记 `orphan` 进清理队列（改 `status: deprecated`，符合 P371 变体管理），**不在启动时静默跳过**；
  - 复用 `scripts/consumer_wiring_scan.py`；目标：192 → 真实接线数（当前约 5），孤儿规则逐批 deprecated。

### L4 装配层：装配成功 ≠ 能 forward

- **现状证据**：`configs/common/registries/component_registry.yaml:454-821` system_core 17 + system_singletons 46 = **63 条白名单**；`post_init_mixin.py:21-75` 配置驱动装配（priority 排序/enabled 过滤/失败单组件降级）成功；P561 收口装配密度 63/1221 = 5.2%。
- **框架做法**：MetaGPT MLEngineer 启动时全量扫描 `tools/libs/` 自动装配；Dify 安装插件即"能跑"验证。
- **差距**：装配 = 启动时一次性反射调用；"装上了"≠"能 forward"——无装配后冒烟，空壳组件（如 P561 发现的 HardwareAwareEncoder 4 行 `pass` 空壳）可静默通过装配。
- **落地建议**：
  - post_init_mixin 装配后追加**装配冒烟**：已装配组件逐一 forward（复用 P561 实测过的 `assembly_alive` 方法），结果写 `data/audit/alive_manifest.csv`（已存在）；冒烟失败组件标记 `assembly_failed` 进隔离名单，启动日志明示；
  - 配置：component_registry.yaml 每条追加 `smoke_test: true/false` 字段（配置化，不写死代码）。

### L5 消费层：消费无结构化结果、无异常兜底、无超时

- **现状证据**：`unified_pipeline_engine.py:524-539` auto_consumed 运行时兜底（注释"此前 190/207 闲置"）；XPU 实测一次 run_information_flow auto_consumed=71（`configs/services/server_ports.yaml:25`）；但消费结果只写 `stage_output["auto_consumed"]`，**无 per-component 成功/耗时/错误记录**。
- **框架做法**：Dify 节点异常处理三策略（无/默认值/异常分支）+ `error_type`/`error_message` 异常变量自动注入下游（官方 `legacy-docs.dify.ai/zh-hans/guides/workflow/error-handling`）；Coze 节点级超时 180s（可调 0.1–600s）+ 重试 + `isSuccess`/`errorBody` 透传（官方 `docs.coze.cn/guides/plugin_node`）。
- **差距**：组件 invoke 失败直接崩主链或静默吞掉；无默认值/异常分支兜底；无节点级超时——一次卡死的组件可以挂住整条 11 阶段链。
- **落地建议**：
  - 扩展 auto_consumed 为 per-component 消费记录：`{component_id, stage, success, latency_ms, error_type, error_message}`，写 `stage_output["consumption_log"]`，可选落 `logs/trace/`；
  - 学 Dify 三策略：component_registry 每条加 `on_error: {strategy: ignore|default|branch, fallback: ...}`——失败按策略兜底不崩主链；
  - 组件 invoke 加 timeout（配置驱动，默认 30s），超时按 on_error 处理——**一次卡死组件不再挂起整条链**。

### L6 活着层：无调用树，ping 不反映真状态

- **现状证据**：`/api/system/ping` model_ready 硬编码 False（`src/common/L5_2_services/api/servers/chat.py:798`，注释明示 chat-only 进程不加载全脑模型——**是设计不是故障**）；真判断在 `dashboard_extended.py:287`（`brain_ready and vs is not None`）；alive_manifest 42 冒烟 vs 真对话链 ~3 组件；**全系统无 trace/span 调用树**。
- **框架做法**：OpenAI Agents SDK 内置 tracing **默认开启**（trace/span，30+ OTel 后端）（官方 `openai.github.io/openai-agents-python/tracing/`）；Coze 扣子罗盘 Trace/Span/调用树 + 节点级输入输出 JSON（官方 `docs.coze.cn/cozeloop/what-is-trace`）；LangGraph/CrewAI checkpoint 中断恢复 = "活着"的硬证据。
- **差距**："系统活着"的证明 = 日志文字 + 启动冒烟，无运行时可点击的调用树；ping 对外语义误导（False 被误读为故障）。
- **落地建议**：
  - **mini-trace（不引入 OTel，符合 P145 复用现有机制）**：run_information_flow 入口生成 trace_id，每阶段/每组件记 span `{trace_id, stage, component_id, latency_ms, success}`，写 `logs/trace/{trace_id}.jsonl`——复用 P514 日志树 + 统一管线已有 stage_output；
  - model_ready 诚实化：把 `dashboard_extended.py:287` 的真判断下沉为共享健康模块，`/api/system/ping` 返回真实装配态并附 `chat_only: true` 标记（或保持设计但响应字段明确区分，二者选一，成本最低）；
  - checkpoint：cmd_train 已显式 push + checkpoint（`src/systems/tiandao/__main__.py:114-116`），推理侧补 run 级状态落盘（会话级即可，不做 LangGraph 式 super-step 级）。

---

## 三、优先级排序

> 结合现实约束：model_ready=false 是设计非故障；真正断点是训练未收敛（loss 7+）与 21.6GB 未训。

| 优先级 | 项 | 层 | 收益 | 成本 | 依据 |
|---|---|---|---|---|---|
| **P0-1** | 注册验证闸门（import 冒烟 + 隔离名单） | L1 | 高：直接堵住 96.5% 注册泡沫的入口 | 低：复用 check_module_id_registration.py + quarantine 机制 | §2-L1 |
| **P0-2** | 接线双向校验固化（192→真实数，孤儿 deprecated） | L3 | 高：声明层与运行层对齐，消灭"声明≠执行" | 低：wire_report 机制已存在，固化为启动闸门 | §2-L3 |
| **P0-3** | mini-trace 起步（trace_id + 阶段 span JSONL） | L6 | 高："活着"首次有可点击证据 | 低：复用 stage_output + P514 日志树 | §2-L6 |
| **P0-4** | model_ready 诚实化（共享健康模块下沉） | L6 | 中：消除对外语义误导 | 极低：移植 dashboard_extended.py:287 判断 | §2-L6 |
| **P1-1** | 消费结果结构化 + 异常三策略 + 超时 | L5 | 高：单组件卡死不再挂起整条链 | 中：unified_pipeline_engine 扩展 + 配置字段 | §2-L5 |
| **P1-2** | 信息流链启动结构校验（compile 闸门） | L2 | 中：配置错 → 启动失败而非链空转 | 中：加载器加校验 + validation 配置段 | §2-L2 |
| **P1-3** | 装配冒烟固化（alive_manifest 纳入启动检查） | L4 | 中：空壳组件装配后即暴露 | 低：post_init_mixin 追加 forward 冒烟 | §2-L4 |
| **P2-1** | 21.6GB 多模态数据接入训练（corpus_path 扩展 + VLFeedback） | 训练主线 | 高（模型质量）：多模态理解从 0 到 1 | 高：训练侧大工程，独立排期 | §5 |
| **P2-2** | loss 收敛（词表 2048 char→语义 tokenizer / 训练策略） | 训练主线 | 高（文本质量）：乱码根治 | 高：独立主线，框架对比给不了参考 | §5 |
| 不做 | 集成 OTel/LangGraph/任何第三方 trace 框架 | — | — | — | P211 只参考不集成 |
| 不做 | 可视化画布编辑器（学 Dify/Coze） | — | 本地壳场景不划算，声明层先归一 | — | §4 |
| 不做 | CrewAI 式 prompt 蒸馏训练（crewai train） | — | 与天道权重闭环冲突，官方明言不改权重 | — | §4 |

---

## 四、落地改动点清单（文件 / 配置 / 流程级，可直接执行）

> 全部符合项目硬约束：配置驱动禁硬编码（config_router/path_canon）、复用现有机制、禁独立模块/独立训练器/补丁脚本、第三方只参考不集成。

1. **L1 注册闸门**
   - 文件：module_registry 加载器（config_router 加载路径）；复用 `scripts/check_module_id_registration.py` 逻辑迁为加载钩子；
   - 配置：新建 `configs/model/module_registry/quarantine.yaml`（隔离名单）；
   - 流程：registry load → 逐条 import+映射校验 → 失败进隔离名单 → 启动日志输出"注册 1215 / 通过 X / 隔离 Y"。
2. **L3 接线校验**
   - 文件：`configs/model/wiring/wiring_rules.yaml`（192 条逐条加 consumer_refs 核对）；复用 `scripts/consumer_wiring_scan.py`；
   - 配置：规则加 `status: active|deprecated`（0 消费 → deprecated，符合 P371 变体管理）；
   - 流程：启动时 wire_report 为强校验（0 消费规则不静默跳过）。
3. **L6 mini-trace**
   - 文件：`src/common/L4_0_engines/pipelines/unified_pipeline_engine.py`（stage_output 扩展 span 记录）；新增 `logs/trace/` 目录；
   - 流程：run_information_flow 入口生成 trace_id → 每阶段/组件记 span → JSONL 落盘；Electron 壳后续可选展示。
4. **L5 消费三策略 + 超时**
   - 文件：`unified_pipeline_engine.py:524-539`（auto_consumed 扩展 error/latency 字段 + on_error 分支）；
   - 配置：component_registry.yaml 每条加 `on_error: {strategy, fallback}` + `timeout: 30`；
   - 流程：失败/超时按策略兜底，不崩主链。
5. **L2 结构校验**
   - 文件：UnifiedPipelineEngine 加载 information_flow.yaml 后加校验（复用 `_stage_handlers.py` 注册表）；
   - 配置：`configs/model/cognitive/assembly/information_flow.yaml` 加 `validation: {strict: true}`。
6. **L4 装配冒烟**
   - 文件：`src/common/L5_1_system/post_init_mixin.py:21-75` 装配循环后追加 forward 冒烟；
   - 配置：component_registry.yaml 每条加 `smoke_test: true`；
   - 产物：`data/audit/alive_manifest.csv`（已存在，纳入启动检查）。
7. **L6 model_ready 诚实化**
   - 文件：把 `dashboard_extended.py:287` 真判断下沉为共享健康模块，chat.py ping 引用之；
   - 或最小改动：ping 响应加 `"chat_only": true` 字段明确语义。

---

## 五、诚实边界（哪些是官方能力、哪些是推测、哪些是设计）

1. **框架能力**：本报告框架侧结论全部来自官方文档（URL 见两份调研交付物附录：LangGraph/OpenAI SDK/AutoGen/CrewAI 证据清单在 `agent_frameworks_mechanism_review.md`，Dify/Coze/MetaGPT 证据清单在 `agent_platform_mechanisms_research.md`）；官方未明确的处标注 ⚠️推测（如 CrewAI 多模态管线、MetaGPT 向量库、OpenAI SDK 长期记忆）。**未做任何运行时实测**——框架结论是文档级证据，不是跑过证据。
2. **本项目数字**：2026-10-09 重跑 `tmp/six_layer_audit.py` 实测，非估计；口径差异见证据包 §一（注册 1215 vs 2231、装配 63 vs 206、消费 71 vs 42、活着 42 vs 3，均为口径不同）。
3. **三个"断点"的定性修正**（与背景基线不同，以实测为准）：
   - `model_ready=false` **是设计**：chat-only 进程（chat.py:798 注释明示），真判断在 dashboard_extended.py:287，P526 已解封服务路径（use_internal_model=true）；
   - `matrix_state None` **已修复**：两个根因（配置解析错 + parallel 分支绕过 handler）均已落地，2026-10-09 实测非 None；
   - `wiring 0 真实接线` **已部分修复**：治理后时间同步器已穿透（wire_report 1/5 真实消费），但 192 条声明层冗余仍待清理。
4. **真正未解决的断点**：训练未收敛（loss 7.97–8.05 单步，三代 18.94→13.84→11.57 方向对但绝对值高）+ 21.6GB 多模态未训（corpus_path 仅 text/corpus_zh*.txt）——这两条是训练侧独立主线，主流框架全部不支持自训练，**无外部参考，只能自己扛正确性**（这是独有能力的代价）。
5. **不抄清单**（明确不做）：不集成 OTel/LangGraph/任何第三方（P211）；不做可视化画布（本地壳不划算）；不学 CrewAI prompt 蒸馏（官方明言不改权重，与天道权重闭环本质冲突）；不引入向量库 RAG 作为记忆标配（本地 16GB GPU 自训场景，先让 3 个活组件稳定，记忆类 111 个组件按 P561"待逐域评估"顺序推进）。

---

## 附录：证据索引

**项目内证据（全部 2026-10-09 实测/已读）**
- 六层审计重跑：`tmp/six_layer_audit.py` → `data/audit/six_layer_funnel.txt`、`data/audit/component_activity_v2.csv`、`data/audit/alive_manifest.csv`
- 活性链证据包：`docs/validation/P561_组件活性分级审计专项.md`、`P558_统一消费接线机制与装配断点治理专项.md`、`P523_长文件拆分执行记录.md`、`P571_多模态文件夹上传与批量消费专项.md`、`P520_训练推理循环引擎专项.md`
- 关键代码：`src/whole_brain/assembler/dynamic.py:356-384`、`_stage_handlers.py`；`src/common/L5_1_system/post_init_mixin.py:21-75`；`src/common/L4_0_engines/pipelines/unified_pipeline_engine.py:517-539`；`src/systems/tiandao/__main__.py:39-165`；`src/common/L5_2_services/api/servers/chat.py:783-799`、`file_routes.py:121-208`；`src/common/L4_0_engines/cognitive/model_access.py:1-80`；`dashboard_extended.py:287`
- 配置：`configs/common/registries/component_registry.yaml:454-821`、`configs/model/wiring/wiring_rules.yaml`（192 条）、`configs/model/cognitive/assembly/information_flow.yaml`、`configs/model/model_endpoints.yaml`、`configs/services/training/realtime_training_data.yaml:23`、`configs/services/server_ports.yaml:25-30`、`configs/services/training/unified/unified_training.yaml`
- 训练态：`docs/design/训练体系统一装配专项方案.md:113,191`（loss 8.0451/7.97）、`docs/TASKS.md:43`（三代 18.94→13.84→11.57）、`data/cache/generations/`（gen_001~gen_010）、`data/datasets/`（21.09GB/1225 文件）

**框架官方证据（完整 URL 清单见两份调研交付物，此处列入口）**
- LangGraph：docs.langchain.com/oss/python/langgraph/graph-api（compile/checkpoint）、persistence、human-in-the-loop
- OpenAI Agents SDK：openai.github.io/openai-agents-python/agents/、tools/、tracing/、realtime/guide/
- AutoGen：microsoft.github.io/autogen（core user-guide group-chat、memory、tracing）
- CrewAI：docs.crewai.com/concepts/crews、flows、memory、training
- Dify：legacy-docs.dify.ai/zh-hans/guides/workflow/error-handling、plugins/、docs.dify.ai
- Coze：docs.coze.cn/guides_agent_workflow、guides/plugin_node、cozeloop/what-is-trace、developer_guides/workflow_resume
- MetaGPT：docs.deepwisdom.ai（multi_agent_101、agent_101、ml_engineer、create_and_use_tools）

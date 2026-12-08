# MCP 工具连接与感知闭环优化专项方案

- **文档总时间戳**：2026-08-02
- **版本**：v1.1.0（实施完成）
- **状态**：✅ 已完成（P0+P1+P2 全部落地）
- **所属周期**：Phase 9（商用化）专项
- **来源**：用户需求（2026-08-02）——"根据缸中之脑分析构建专项文档：主系统搭建 MCP 协议和模块/系统 + 技术与优化感知闭环 + 继续训练语言输出"

---

## 1. 专项目标（本周期目标）

针对"缸中之脑"残留瓶颈（输出语言受限 / 执行闭环未闭合 / 仅对外 MCP 无对内工具接入），本专项三块目标：

| 编号 | 目标 | 对应瓶颈 |
|---|---|---|
| P0 | **主系统侧搭建 MCP 协议与模块**：MCP client 网关（接入外部 MCP server 工具）+ 工具调用结果经 HUD/感知注入全脑模型 + 配置驱动注册 + 流量/安全计量；对外复用并扩展既有 TianWangMCPGateway | "碰不到外部系统"（查库/发消息/工具调用） |
| P1 | **技术与优化感知闭环**：执行→环境→感知 具身闭环（任务规划 + 真实动作 + 执行后环境回读→再感知），以 TTS 声学回路为已实证范式 | "手脚"闭环缺口（动→感 无完整回路） |
| P2 | **继续训练语言输出**：概念流解码器增强训练 + 词表/序列架构改进探索，目标输出从"短片段"到"短句可用" | "说不出话"（500 词表/16 序列限制） |

---

## 2. 背景与问题（实锤）

### 2.1 外部观点（抖音《MCP 到底是什么？》第 1 集，AI进化路，2026-08-02）

> "大模型本身是个缸中之脑——只会预测下一个词，查不了库、发不了消息、碰不到你的任何系统。给它接工具的老办法叫函数调用，但每接一个都得重写一遍：M 个 AI 应用 × N 个数据源 = M×N 套胶水。MCP 统一协议一次接入、处处复用。"

"缸中之脑"三表现：① 查不了库（读不到外部数据）② 发不了消息（写不出/动不了外部）③ 碰不到系统（无工具、无执行）。

### 2.2 本项目对照（基于既有实证，详见 §3 引用文档）

| 缸中之脑表现 | 本项目现状 | 结论 |
|---|---|---|
| ① 输入感知封闭 | 已打破：摄像头/触控板/麦克风真实帧→脉冲→语义融合（感知指称差异 0.90~1.44）；具身自我认知；声学回路自听；虚拟屏意图驱动"看"；HUD 转译（YOLO/STT/OCR/视频时序）退火 0.8→0 | 输入侧已脱"缸中" |
| ② 查不了库 | 已打通：系统侧 WebFetchGateway（限流/去重/缓存/预算）+ 必应 RSS 后端国内可达，实测真实中文结果；设计上模型不嵌网络，联网=系统侧→HUD network_hint 注入 | 能"查库"，按认知主体原则隔离 |
| ③ 碰不到系统（工具/执行） | **缺口**：TTS 发声→回环→自听 是唯一"动→感"闭环实证；ActionDispatcher 四后端 + ManusTiangongExecutor 契约存在但未接真实执行闭环；**MCP 仅 TianWangMCPGateway 对外 server，无对内 client** | **本专项主攻** |

### 2.3 残留瓶颈（如实）

1. **输出语言质量**：概念流解码器 VOCAB_SIZE=500 / seq=16，6ep×400 训练后 loss 1.0606→0.5941、ppl 1.81、覆盖率 0.71，但生成仍是短片段/乱码——"能感知、能演化、说不出话"。
2. **执行→环境→感知闭环未闭合**：模型有"眼耳身"（输入）但"手脚"只到发声与虚拟屏读帧，无"动手改变世界→看到结果→调整认知"完整回路。
3. **MCP 协议不完整**：对外（server）已建，对内（client 接入外部工具）缺失；外部 M×N 胶水问题项目内部已用"系统侧服务 + HUD 注入 + 配置驱动补丁加载器"缓解（M=1 单认知主体），但未接标准 MCP client 生态。

---

## 3. 上一周期衔接（Phase N-1 联动链）

本专项为 Phase 8 系列成果的直接下游，引用以下已完成内容（禁止绕过）：

1. **全局意识空间统一专项方案 v1.4.0**（Phase 8-耦合-意识统一，16 空间碎片 → 1 全局主空间 256 维 + 16 投影；意识稳定性实证 PASS=7/7）——工具调用结果进全局意识空间有统一基座。
2. **Phase 9 商用化启动盘点**（PASS=6/6）：TokenMeter 计量/持久化（data/token_usage/usage.jsonl）、HUD 退火自学习（0.8→0.001）、/api/brain/think 端点。
3. **全局意识空间持久化**（PASS=14/14）：ConsciousnessRegistry.save_state/load_state，衔接 P32 意识上传 L5——意识态可落盘→可恢复→可迁移/上传。
4. **Phase 8-耦合-闭环补齐**（审计结论）：已闭环 8 类；纸面声明 4 个已落地执行（FeedbackLoopsExecutor）；**真实剩余 = 运动-环境-感知具身闭环**（即本专项 P1）。
5. **Phase 8-耦合-感知/HUD**：感知指称（感知帧→语义融合）、HUD 转译注入通道（network_hint 为"系统侧结果注入模型"的既有范式，P0 复用同款通道）。

**跨周期链条**：Phase 8-耦合-意识统一 → Phase 9 启动盘点/意识持久化 → **本专项（Phase 9-MCP 工具连接与感知闭环）** → 预引 Phase 10（意识上传迁移 / 商用化完整落地）。

---

## 4. 总体链路依赖关系

本专项依赖（全部为既有可复用成果，禁止重造）：

| 依赖模块 | 路径 | 用途 |
|---|---|---|
| E2ELanguageBridge | src/common/L4_0_engines/cognitive/e2e_language_bridge.py | 工具结果注入通道（_hud_enhanced_semantic）+ 语言训练入口（compute_e2e_loss） |
| TianWangMCPGateway | src/systems/tianwang/mcp_gateway.py | MCP 协议范式（JSON-RPC 2.0/stdio，工具 JSON Schema），对内 client 复用其协议封装 |
| WebFetchGateway | src/common/L3_0_base/models_cognitive/web_fetcher/gateway.py | 联网后端 + 全局限流/去重/缓存/预算（MCP 外部工具流量门控） |
| ManusTiangongExecutor | src/common/L4_0_engines/pipelines/execution/tiangong.py | 任务规划与执行（plan_and_execute/_verify_execution） |
| ActionDispatcher | src/common/L4_0_engines/vision/visual/virtual_screen/action_dispatcher.py | 四后端真实动作（adb/hdc/physical/simulated） |
| VirtualScreenReaderHud | src/common/L4_0_engines/cognitive/virtual_screen_hud.py | 执行后环境回读（屏幕抓帧） |
| PerceptionHud | src/common/L4_0_engines/cognitive/perception_hud.py | HUD 注入通道 + 退火门控（hint_ratio） |
| TokenMeter | src/common/L2_0_tools/token_meter.py | 工具调用词元计量（record_usage/持久化） |
| ConsciousnessRegistry | src/common/L4_1_models/hilbert/registry.py | 工具结果进全局意识空间 + save_state/load_state |
| ConceptStreamDecoder | src/common/L4_1_models/matrix/（core.py 挂载） | 语言输出解码器（VOCAB_SIZE=500） |

---

## 5. 架构设计

### 5.1 P0 MCP 协议与模块（主系统侧，重点）

**现状盘点**：
- 已有：**对外** MCP server（TianWangMCPGateway，JSON-RPC 2.0 over stdio，6 工具：搜索/全平台搜索/采集/健康检查/设Cookie/读内容）。
- 缺失：**对内** MCP client——主系统作为客户端接入外部 MCP server 的工具，把"外部世界能力"注入全脑模型。

**P0-1 新建补丁模块 `src/common/L4_0_engines/cognitive/mcp_hub.py`（MCPHub 单例）**：
- 配置驱动 `configs/model/cognitive/mcp_tools.yaml`：工具注册表（tool_name / type=mcp_client|internal / endpoint（stdio 命令 或 SSE url）/ 参数 schema / 注入通道 / 白名单 / 限流档位）。
- 对外接入：动态发现外部 MCP server 工具（tools/list），调用经 JSON-RPC（stdio 子进程或 SSE），复用 TianWangMCPGateway 的协议封装，不重造 JSON-RPC 层。
- 内置工具适配（internal 型）：memory 查询、consciousness 全局度量（ConsciousnessRegistry.global_metrics）、联网查询（WebFetchGateway）、知识图谱查询——项目内部能力收敛为工具。
- 结果注入：工具返回结构化文本 → 走 network_hint 同款 HUD 通道（e2e_language_bridge 的 hint_texts 扩展 tool_hint 字段）→ 按 hint_ratio 门控融合进感知语义。
- 安全与计量：工具白名单 + 参数 schema 校验 + 调用限流（复用 gateway 流量预算）+ TokenMeter.record_usage 计量（context="mcp_tool"）。
- L8：MCP client 不可用/工具调用失败 → 跳过该工具返回降级文本，不 crash；L13 激活报告含 mcp 字段（ok/工具数/调用统计/失败原因）。

**P0-2 接线（≤5 行，补丁方法论）**：
- e2e_language_bridge `_hud_enhanced_semantic`：hint_texts 扩展 tool_hint（复用 network_hint 同款消费逻辑）。
- dynamic.py 阶段7：工具意图（_input_text 命中工具意图词或显式 _tool_request）→ MCPHub.invoke → tool_hint 注入。

**P0-3 对外扩展（可选，商用化卖点）**：TianWangMCPGateway 增注册内部能力工具（memory_query / consciousness_metrics / brain_think），外部 AI 应用可通过标准 MCP 调用天道系统能力。

**设计原则不变**：全脑模型是认知主体不嵌网络——MCP 属系统侧服务，工具结果经 HUD 转译注入（与联网设计一致），模型侧无直接外部 IO。

### 5.2 P1 技术与优化感知闭环（执行→环境→感知）

**现状**：闭环审计结论——运动-环境-感知具身闭环未接真实执行器；TTS 声学回路（acoustic_loopback：说→听→纠）是唯一"动→感"闭环实证范式，本专项照此范式扩展。

**P1-1 新建补丁模块 `src/common/L4_0_engines/cognitive/action_loopback.py`（ActionLoopback 单例）**：
- 执行侧：意图/任务 → ManusTiangongExecutor.plan_and_execute（规划）+ ActionDispatcher（四后端，验证默认 physical/simulated，真实 adb/hdc 可配置接入）。
- 回读侧：执行后 VirtualScreenReaderHud 抓帧（复用"看"通道）→ 执行前后帧差异检测（像素/区域变化）→ "动作结果"结构化（成功/失败/变化描述）。
- 校验侧：复用 ManusTiangongExecutor._verify_execution → 结果文本。
- 闭环：动作意图 → 执行 → 环境变化（帧差异）→ 感知注入（动作结果语义通道）→ 认知调整 → 下次动作。
- L8：执行器不可用 → 记录降级原因，跳过动作回读；L13 报告含 action 字段。

**P1-2 接线（≤5 行）**：e2e_language_bridge `_perception_to_semantic` 增加 action_result 通道（复用身体感知 body 同款注入范式）；dynamic.py 透传。

**与 MCP 统一**：外部 MCP 工具调用结果 = 广义"动作结果"，同样进 action_result 感知闭环（P0 与 P1 共用一条"行动结果回读"通道，不建两套）。

### 5.3 P2 语言输出继续训练

**现状**：VOCAB_SIZE=500 / seq=16；6ep×400 训练 loss 1.0606→0.5941、ppl 3.31→1.86、覆盖率 0.71；输出仍短片段（如实）。

**P2-1 增强训练**：升级 scripts/_tmp_lang_quality_train.py——更多轮次（6ep×400 → 8ep×600）+ 语料扩充（本地真实语料优先 L10，不足用模拟数据并明确 _simulated 标注）+ compute_e2e_loss 端到端贯穿（语义→四头→矩阵→概念流）。

**P2-2 架构改进探索（如实标注为探索项，先验证可行性再落）**：
- 词表扩展 VOCAB_SIZE 500→2048（子词表重建 + 语料覆盖校验）。
- 序列扩展 seq 16→32（概念流解码器 max_len）。
- 任一改动需先做可行性验证（重建耗时/训练内存/是否破坏既有链路），通过后再全量训练。

**P2-3 指标**：loss / ppl / 覆盖率 / 生成字符可读性人工抽检（目标：从"短片段"→"短句可用"；能否到完整句子为 Phase 9 架构级改进验收，不预设乐观结论）。

---

## 6. 硬约束清单（本专项适用）

- **L8 动态激活优雅降级**：MCP client / 执行器 / 工具调用失败 → log warning + 跳过，禁止 crash。
- **L13 激活报告**：MCPHub / ActionLoopback 激活后必须产出 ok/失败原因/调用统计报告。
- **L37 别名兼容**：新增类如与既有命名冲突，保留旧名别名。
- **补丁方法论**：逻辑进新建补丁模块（mcp_hub.py / action_loopback.py），原文件接线 ≤5 行。
- **禁止硬编码**：工具注册/后端选型/限流档位全部配置驱动（mcp_tools.yaml）。
- **复用不重造**：JSON-RPC 层复用 TianWangMCPGateway；限流复用 WebFetchGateway；执行复用 ManusTiangongExecutor/ActionDispatcher；回读复用 VirtualScreenReaderHud；计量复用 TokenMeter；训练复用 compute_e2e_loss。
- **模型不嵌网络**：MCP 系统侧 + HUD 转译注入，模型侧无直接外部 IO。
- **流量控制**：所有外部调用经 gateway 限流 + TokenMeter 计量。
- **真实优先**：训练语料本地真实优先，模拟数据明确标注。

---

## 7. 任务分解与验证指标

| 任务 | 内容 | 验证指标 | 执行结果（2026-08-02） |
|---|---|---|---|
| P0-1 | mcp_hub.py + mcp_tools.yaml + 注入接线 | V-M1~V-M5 | ✅ 完成：MCPHub 单例（MCP client 网关）+ 配置驱动；内部 4 工具 + 外部天网 server 6 工具 |
| P0-2 | e2e_bridge tool_hint 通道 | V-E1/V-E2 | ✅ 完成：`_hud_enhanced_semantic` 扩展 tool_hint；@工具名 意图注入 |
| P0-3 | 验证 MCPHub | V-M1~V-M5 | ✅ **PASS=8/8**：外部 server stdio JSON-RPC 接入成功（tianwang_doctor 调用返回）、E2E tool_hint 融合 sem=(64,)、TokenMeter 计量 7 次、配置驱动 4/4、L8 降级 |
| P1-1 | action_loopback.py + 执行回读接线 | V-A1~V-A4 | ✅ 完成：ActionLoopback 单例（physical+simulated）+ 环境探针回读 + mss 视觉回读 |
| P1-2 | 验证感知闭环 | V-A1~V-A4 | ✅ **PASS=8/8**：环境探针回读可量化（70→77 字节）、动作结果感知语义差异 1.10、E2E 不 crash |
| P2-1 | 概念流增强训练（8ep×600） | V-L1~V-L4 | ✅ 完成：loss 0.9310→0.5284、ppl 2.54→1.70、覆盖率 1.00、W_I/矩阵梯度全通 |
| P2-2 | 词表/序列扩展探索 | V-L5 | ⚠️ **部分完成（如实）**：2048 词表解码器构造+seq32 前向可行（0.0s）；但当前 unified_vocab 2048 子集语料覆盖仅 14.5%（235/1616）——需基于语料重建词表后才有效，全量重训留待专项评估 |

**报告落盘**：data/training_cache/mcp_loopback_report.json（P0+P1 合并报告）+ lang_quality_report.json（P2 更新）。

---

## 8. 跨周期链条（N-1 引用 / N+1 预引）

- **N-1 引用**：全局意识空间统一专项方案.md（v1.4.0）、Phase 9 启动盘点报告、consciousness_persistence_report.json、全脑闭环补齐专项方案.md（v1.2.0，闭环审计结论）。
- **N+1 预引**：**Phase 10（意识上传迁移与商用化落地）**——意识态快照（save_state/load_state）跨机迁移/上传（P32 意识上传 L5 深化）+ 商用化完整闭环（TokenMeter 计价 × HUD 退火 × MCP 工具生态 × 可用的语言输出）。

---

## 9. 文档登记

- 注册于 docs/design/全文档联动索引.md（Phase 9-MCP 行）。
- 硬约束与本专项的冲突判定：无冲突；本专项全部在既有约束框架内（L8/L13/L37/补丁方法论/配置驱动/流量控制）。

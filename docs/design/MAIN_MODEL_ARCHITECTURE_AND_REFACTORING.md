# 天道系统 — 主模型与核心执行能力 现状诊断与重构架构书

> ⚠️ **文档状态：历史诊断文档，架构理念已更新**
>
> 本文档为 2026-07-13 的现状诊断记录，其中关于"主模型"的定位和认知已过时。
>
> **最新权威架构规范**请参阅：
> - 📄 [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) — 全脑认知意识模型架构规范
>
> **核心认知更新**：
> - ❌ 旧认知：SelfAssemblingModel / CognitiveMatrixCore 是"主模型"
> - ✅ 新认知：**全脑认知意识模型（Whole Brain Model）** 才是唯一主模型，上述两者都是全脑的组成组件
> - ❌ 旧认知：各组件分开训练，各有各的权重
> - ✅ 新认知：**全脑统一训练，单一权重文件**，所有组件协同进化
>
> 本文档保留作为历史诊断记录，其事实描述部分仍有参考价值，但架构理念请以新规范为准。

---

> **文档定位（历史）**：本文是当时整个系统重构的**根本依据**。它如实记录主模型与 agent 执行链路的真实现状（基于源码、配置、运行时产物的交叉验证），剖析根因，并给出分阶段重构方案。
>
> **文档原则**：只陈述可验证的事实，每一条结论附源码位置。不美化、不回避。
>
> **版本**：v1.8 · 2026-07-13 · 对应系统版本 8.11.0
>
> **v1.8 修订要点**：路径核对（基于 2026-07-13 实测）：
> - 主模型类实际位于 `src/common/L4_0_engines/modeling/self/assembling/model.py`（v1.7 简写路径不准确，按 AGENT_RULES 规则 8 完整目录层级）；
> - `main_model_singleton.py` 在本仓库未独立成文件，功能并入 `src/common/L2_0_tools/modeling/weights/`（详见 v1.7 描述的"权重持久化"）；
> - `self_evolving_orchestrator_bootstrap.py` 实际位于 `src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py`；
> - `CognitiveMatrixCore` 位于 `src/common/L4_1_models/matrix/core.py`（v1.7 正确）；
> - SNN 三件套位于 `src/common/L4_1_models/snn/`（v1.7 正确）；
> - AgentRuntimeManager 位于 `src/common/L4_0_engines/agents/runtime/`（v1.7 正确）；
> - 胼胝体机制位于 `src/common/L4_0_engines/modeling/corpus_callosum/`（v1.7 正确）；
> - 圆桌协议位于 `src/common/L5_2_services/round_table/`（v1.7 正确）；
> - 同步追加 P0 修正：whole_brain/core 薄壳已落地（详见 [WHOLE_BRAIN_ALIGNMENT_TASKS.md](../tasks/WHOLE_BRAIN_ALIGNMENT_TASKS.md)）。
>
> **v1.7 修订要点**：三才四层迁移全线完成——主模型 `SelfAssemblingModel` 现驻 `common/L4_0_engines/modeling/`，认知矩阵核 `CognitiveMatrixCore` 驻 `common/L4_1_models/matrix/`，SNN 三件套（Processor / Trainer / 数据集）驻 `common/L4_1_models/snn/`，AgentRuntimeManager 驻 `common/L4_0_engines/agents/runtime/`，胼胝体机制驻 `common/L4_0_engines/modeling/corpus_callosum/`，圆桌协议驻 `common/L5_2_services/round_table/`。旧 `tiandao.L4_*` / `tiandao.L5_0_core` 全部薄壳兼容或已删除。同步完成过期硬编码接线文件回归工作——5 个孤儿文件（含 HardwareRegistry / RationalTimestep / AgentRegistry / LiquidNeuralBridge / ChineseMultimodalAligner）配套 4 个子依赖回归主代码库，注册到 `configs/systems/integration/modules/fixed_modules.yaml`（新增 9 个模块），10/10 C4 系统集成验证通过。附录 A 关键文件索引全量按新路径更新。
>
> **v1.6 修订要点**：新增概念变体治理联动——全项目扫描发现200+概念变体、13个零外用基类、14个基类缺位领域、309个重复函数签名。制定6步基类提取合并方案（P0删副本→P1统一WorldModel→P2提炼5大基类→P3 SNN算法基类→P4激活零外用基类→P5函数签名统一）。详见 [CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md](./CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md)。新增胼胝体机制（模型间通讯）设计。
>
> **v1.5 修订要点**：ALG-1（SNN内核真实训练）完成——修复SNNProcessor路径依赖（从foundation迁移至L4_1_models/snn/，保持向后兼容），创建SNNTrainer训练框架 + SimpleClassificationDataset窄任务数据集，验证Generic LIF层和Temporal SpikingRNN均实现loss下降（LIF层：loss 1.61→1.25，准确率23%→60%，5分类任务），权重safetensors格式保存/加载通过StorageLayer集成。SNN从"死代码"变为"可训练、可保存、可加载"的真实内核组件。
>
> **v1.4 修订要点**：Phase WT（权重持久化）全部完成并验证通过——StorageLayer 统一入口 + safetensors 格式 + sha256 hash 校验 + 自动分片（>500MB 走 WeightSharder）+ 权重叠加管道（EMA 策略，每10步清洗+合并+历史积累）+ 两套分片系统合并（ShardedWeightStore 废弃为 shim，WeightSharder 唯一保留）。ALG-4 变体收敛完成——8 个稀疏注意力文件合并到 3 个核心实现 + 1 个 foundation 共享基类（BaseSparseAttention），消除 6 类重复逻辑。
>
> **v1.2 修订要点**（依据用户定调）：确立**双轨热替换策略**——(1) **验证轨**：用外部 Ollama 作可插拔脚手架，先把整条 agent 执行链跑通、验证执行力；(2) **研发轨**：主模型并行研发优化（权重持久化+算法优化+真实训练）；(3) **热替换**：主模型达标后经 `reasoner.yaml` 一行配置切换，主系统真正用主模型工作，终局零外部依赖。配合两条不变原则：笔记本高性能靠**底层算法本质优化**（SNN/量化/MoE/稀疏/蒸馏）；**权重必须真实持久化**，落实"权重/参数/数据/源码四分离"。含第八部分(算法优化)、第九部分(权重持久化)。
>
> **v1.1**：初次确立自研内核方向、新增算法优化与权重持久化章节。

---

## 第一部分：执行摘要

### 一句话结论

天道系统拥有一套**结构完整、设计精致的架构骨架**（六层分层、配置治理、agent 循环外壳、类脑组件、DAG 调度），但其**智能内核是空心的**：

1. **主模型**是玩具规模、随机初始化、从未在真实语料上训练、且生产中几乎不被调用的小型 Transformer 骨架；
2. **Agent 执行循环**没有 LLM 驱动决策，所有"大脑"节点是硬编码状态机 / 静态字典 / 固定模板；
3. 系统表现出的**语言能力实际来自外挂的 Ollama**，而非主模型。

### 用一个比喻

> 我们建成了一座结构完美的发电站——管道、阀门、控制室、安全系统一应俱全——但**反应堆芯里装的是随机数发生器**，真正的电是从隔壁（Ollama）接过来的。

### 重构的核心命题

不是"继续完善架构"，而是**填充智能内核**：让循环里有真实推理、让主模型有真实职责、让执行链末端真实生效。

---

## 第二部分：现状诊断

### 2.1 主模型现状

#### 2.1.1 主模型的真实身份

| 项 | 事实 |
|----|------|
| 权威类 | `SelfAssemblingModel`（自组装模型） |
| 类型 | 硬件自适应的小型 Transformer 语言模型骨架 |
| 规格 | d_model=128, vocab≈821（本机档位，由硬件探测决定） |
| 参数量 | < 100 万（玩具级，非 LLM 量级） |
| forward | token_ids → embedding → 注意力编码 → lm_head → logits（标准自回归 LM 前向） |

符号收敛关系：
```
TiandaoCoreModel (兼容壳, 已淘汰)
   └─__getattr__重定向→ SelfAssemblingModel (真正的主模型)
                          └─由 SelfEvolvingOrchestrator 编排
                             └─通过 main_model_singleton.get_model() 暴露
```

关键文件（v1.8 路径核对后新路径，2026-07-13 实测）：
- 主模型类：`src/common/L4_0_engines/modeling/self/assembling/model.py`（v1.7 简写为 `self_assembling_model.py` 不准确；旧路径 `tiandao.L4_0_engines.evolution.self_evolving.self_evolving_model` 保留薄壳兼容）
- 单例入口：未独立成文件，功能并入 `src/common/L2_0_tools/modeling/weights/`
- 编排/初始化：`src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py`（v1.7 简写为 `L5_0_core/self_evolving_orchestrator_bootstrap.py` 不准确）

#### 2.1.2 硬件自适应装配

`SelfAssemblingModel.__init__` 按硬件档位动态装配：

| 硬件档位 | d_model | n_heads | 备注 |
|---------|:-------:|:-------:|------|
| GPU >2G | 256 | 4 | 最高档 |
| RAM >8G | 128 | 2 | **本机实际档位** |
| 低配 | 64 | 1 | LSTM 退化路径 |

层构成（`layers` ModuleDict）：`embedding` → `core_encoder`(FourHeadAttention+LN+FFN) → 可选`vision_encoder`/`audio_encoder`/`moe` → `lm_head`，外加 `sensory_encoder/decoder` 与可选 `SNNProcessor`。

#### 2.1.3 训练状态：有真实反向传播，但在做"复读机"任务

**真实存在的训练代码**（`self_evolving_orchestrator_trainer.py`）：
```python
logits, hidden = self.model.lm_forward(x, return_hidden=True)   # L146
loss = F.cross_entropy(...)                                       # L147
loss_total.backward()                                            # L942
opt.step()                                                       # L947
```
反向传播、梯度裁剪、AdamW、CosineAnnealingWarmRestarts 调度器、checkpoint 保存——**结构都是真的**。

**但训练数据是假的**（L140-L147）：
```python
if text_input_tokens is None:
    x = torch.randint(0, min(self.model.vocab_size, 500), (1, 32))
target = x.clone()   # 目标 = 输入自己
```

**铁证**（`data/self_evolving/training_log.jsonl`）：
- loss 恒在 **6.68~6.75**，而 `ln(821)=6.71` → 正是随机基线，**loss 从未下降**
- `n_concepts: 0`、`text: "训练文本0/1/2..."` → 占位文本
- 训练来自手动脚本 `--train`，不是生产学习

#### 2.1.4 权重状态：无任何真实权重

```
全仓库 .pt / .pth / .safetensors 文件数 = 0
CHECKPOINT_PATH = data/weights/tiandao_main.pt → 不存在
```
`load_state_dict` 逻辑存在但因无文件永远走**冷启动随机初始化**。所谓"权重"靠 `seed=9999` + 日志回放"重建"，而非保存的张量。

#### 2.1.5 推理调用：生产中基本不用于生成

```python
# tiandao_system.py L430-L451
self.self_evol_orch.bootstrap(...)   # 只 bootstrap 一次
# 全仓库对 self_evol_orch 的引用只有 bootstrap + 读属性打印日志
# 从未调用 train_step 或 respond
```

聊天回答的真实来源（`stream_server_handlers.py`）：
- `_latent_to_response()` (L227-L240) → 返回**硬编码模板**（"你好！有什么可以帮你的？"）
- `_call_teacher_correction()` (L243-L269) → 调用**外部 Ollama granite4.1:8b**

**主模型的 logits 不用于生成回答。**

### 2.2 Agent 执行链现状

#### 2.2.1 六维度完整度评估

| 维度 | 状态 | 真相 |
|------|:----:|------|
| ReAct 循环 | ❌ | `AgentRuntime.run()` 有 while 循环，但 `_detect_and_execute` 盲目调用 `tools[:3]`，参数统一填 `{"query": last_user}`，无"观察→决策"反馈 |
| 工具调用 | ⚠️ | 注册表/权限/钩子**真实**；但 17 个核心工具 handler **全是桩**（`execute_code` 不跑代码、`write_file` 不写盘、`read_file` 返回空） |
| 上下文管理 | ✅ | `ContextCompressor`/`IterationBudget` 逻辑真实合理（**唯一接近可用**），短板是用统计摘要替代 LLM 摘要 |
| 错误恢复 | ⚠️ | `ProviderFallbackChain`/`DoomLoopDetector` 真实；但无"失败→replan/retry" |
| 规划能力 | ❌ | `GoalDecomposer.decompose()` 是固定 4 阶段模板，无视目标语义 |
| LLM 集成 | ❌❌❌ | 整个 `agents/` 目录 `.generate()`/`api_call`/`openai` **零真实调用** |

#### 2.2.2 各"大脑"节点的真面目

```python
# autoglm _think() —— 本该是 LLM 推理
step<3→tap, step<5→swipe, else→finish     # 死状态机

# oma decompose() —— 本该是任务分解
return [研究, 设计, 执行A, 执行B]           # 固定模板

# claw 工具选择 —— 本该是 LLM function-calling
_intent_to_tool = {固定字典}               # 静态映射

# auto_agent DecisionEngine —— 本该是自主决策
cycle1开计算器, cycle2点击...              # 硬编码脚本
```

#### 2.2.3 thin_modules 真伪判断

参考系统（thor/autoglm/oma/odysseus/claw）的移植性质：

| 模块 | 判定 | 依据 |
|------|------|------|
| claw | 骨架真、内核桩 | 注册表真实；17 工具 handler 全假 |
| autoglm | 骨架真、脑手皆桩 | 循环结构真实；`_think` 死状态机、动作不执行 |
| oma | 数据结构真、执行桩 | 调度器/拓扑排序扎实；decompose 模板、run_goal 是"模拟执行" |
| odysseus | 真（非 agent 逻辑） | 原子写入/限流/DI 是真基础设施 |
| thor | 桩包装 | 只注册暴露 stats 的薄工具 |
| agent_integration | **残缺/损坏** | 桥接函数体为空——本该连接 AgentRuntime 与系统，什么都没做 |

桩标记统计：`简化/占位/deterministic/模拟/NotImplementedError` 在 22 个 thin_module 文件中出现 **63 次**。

**共性**：这些是"设计模式移植"而非"逻辑移植"——受 `AGENT_RULES.md`"禁止复制第三方代码、只学设计思想"约束的必然结果。

### 2.3 真实数据流（vs 设想）

```
【设想的数据流】
  用户输入 → 主模型推理 → 智能回答

【实际的数据流】
  用户输入
    → chat_server.py route_nl (if-else 域路由)
    → 主模型 embedding (仅作特征编码器, 且多数时候不调用)
    → Hilbert 概念空间 (真正"活跃"的部分, 但只是状态演化/可视化)
    → 模板拼接 或 外部 Ollama
    → 回答
```

**关键脱节**：`chat_server.py` 完全不 import `AgentRuntime`/`AgentOrchestrator`/`AgentThor`。整套 agent 框架相对于生产路径**是死代码**。

---

## 第三部分：根因分析

### 3.1 根因排序（按重要性）

```
根因1 [决定性]  循环里没有 LLM 推理内核
                 原版 agent 的全部能力来自 LLM 推理，
                 天道把每个"大脑"节点换成了硬编码逻辑。
                 没有推理内核，再完美的循环外壳也只是空转。

根因2          工具 handler 是空壳
                 即使选对工具，工具本身不做真实工作，
                 执行链末端是断的。

根因3          主模型未训练 + 生产不调用
                 随机初始化、loss 不降、无权重、bootstrap 后晾着。

根因4          Agent 框架未接入真实入口
                 chat_server 走 if-else + 模板，
                 负责接线的 agent_integration 又是残缺的。

根因5          缺少"观测→推理"反馈
                 循环迭代但下一步动作不以上一步结果为条件，
                 "闭环"退化为"计数器驱动的开环"。

根因6 [方法论]  移植方法论产出脚手架而非智能
                 用结构相似性冒充了能力等价性。
```

### 3.2 为什么会演变成这样（无指责，只陈述机制）

1. **规则约束**：`AGENT_RULES.md` 禁止复制第三方代码、要求"只学设计思想，独立实现"→ 移植时智能节点被有意做成占位符。
2. **硬件约束**：目标是笔记本运行 → 主模型只能玩具规模 → 难以承载真实语言能力。
3. **缺训练闭环**：无真实语料 pipeline → 训练退化成随机自拷贝。
4. **架构优先的惯性**：持续在"分层、配置、结构"上投入（这些确实做得好），但回避了"内核空心"这一核心问题。

### 3.3 必须澄清的认知偏差

| 认知 | 现实 |
|------|------|
| "主模型是训练出的认知内核" | 随机初始化的玩具，loss 没降过 |
| "移植了 agent 的智能" | 只有循环外壳，决策硬编码 |
| "系统能自主执行任务" | 执行链末端是桩，且框架未接入 |
| "语言能力来自主模型" | 来自外挂 Ollama + 模板 |
| "认知来自模型学习" | 来自 Hilbert 空间的状态可视化 |

---

## 第四部分：目标架构

### 4.1 重构的核心原则（v1.1 修订）

1. **诚实定位**：区分"真实能力"与"骨架/桩/外挂"，不再用结构冒充能力。
2. **自主内核为终局，外部模型仅作验证脚手架**：Ollama 等外部模型**可用于验证阶段**——通过可插拔的 `BaseReasoner` 接入，先把整条 agent 执行链（工具/决策/入口）跑通并验证执行力，作为"临时推理后端 + 蒸馏教师"。但它**不是终局**：主模型持续研发优化，成熟后**热替换**掉外部模型，最终生产运行由自研本地主模型驱动、零外部依赖。**判据**：外部模型证明"链路能跑通"，主模型达标后"接管跑得好"。
3. **算法优先，非规模优先**：笔记本做不出高性能模型的根因**不是硬件天花板，而是算法未优化 + 资产未训练**。重构必须从底层算法本质优化入手（见第八部分），而非简单堆参数或外包给大模型。
4. **权重必须真实保存且与源码/数据分离**：抛弃"seed+日志回放重建"这一失效机制，建立真正的权重持久化（见第九部分），落实项目既定的"权重/参数/数据/源码四分离"原则。
5. **依赖优先（自底向上）**：先有可训练内核 + 真实权重，再有工具，再有决策，最后打通入口。

### 4.2 目标数据流（v1.1 修订：自主内核）

```
用户输入
  → 统一入口 (chat_server 接入 agent 框架)
  → AgentRuntime 主循环
      ├─ Reasoner (推理内核, 可插拔) ← 决策来自这里
      │     验证期: OllamaReasoner (临时脚手架, 验证链路能跑通)
      │     终局:   LocalModelReasoner (自研主模型, 达标后热替换)
      ├─ 工具选择 (Reasoner function-calling / 意图分类头)
      ├─ 工具执行 (真实 handler: 代码/文件/检索真生效)
      ├─ 观测回填 → 再推理 (真实闭环)
      └─ 上下文管理 (已可用) + 熔断/预算 (已可用)
  → 主模型 (可训练本地内核: SNN/量化Transformer + 认知状态维护)
  → Hilbert 认知空间 (状态演化)
  → 输出

  可插拔切换: reasoner.yaml 一行配置即可在 ollama↔local 间热切换，
             无需改动 agent 执行链——这正是先验证后替换的技术基础。
```

### 4.3 主模型的重新定位（v1.1 修订：自研内核，而非退役）

主模型不再假装是"通用语言生成器"，也**不退役、不外包**，而是通过**底层算法优化**成为一个笔记本可承载的、真实可用的**自主认知内核**。定位组合：

| 定位 | 说明 | 可行性 |
|------|------|:------:|
| A. 认知特征编码器 | 为 Hilbert 认知空间提供 embedding/hidden 特征 | ✅ 高（已在做，正名+训练） |
| B. 窄任务决策头 | 意图分类/工具选择等窄任务上真实训练 | ✅ 高（笔记本可承载，数据量小） |
| C. SNN 高效推理核 | 用脉冲神经网络做低功耗序列处理（已有 LIF/STDP/Numba/NPU 资产） | ✅ 中高（本项目最成熟的效率资产） |
| D. 量化+MoE 语言核 | 量化 Transformer + MoE 稀疏激活，做受限语言生成 | ⚠️ 中（需真实语料+训练闭环） |

**修订后推荐**：A+B+C 为主线（笔记本确定可行），D 为进阶目标。核心是让主模型**真的被训练（loss 下降）、真的保存权重、真的被生产调用**——通过算法优化而非外部依赖达成。

#### 4.3.1 全脑架构整合（v1.2 新增）

根据全脑认知意识架构文档（`COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md`），SelfAssemblingModel 在全脑架构中的正确定位是：

**语言系统核心编码器**（对应人脑布洛卡区+韦尼克区+角回）：

| 脑区 | 功能 | SelfAssemblingModel 角色 |
|------|------|-------------------------|
| 韦尼克区 | 语言理解 | embedding + hidden 特征编码 |
| 布洛卡区 | 语言生成 | lm_forward 文本生成 |
| 角回 | 语义整合 | attention 多模态对齐 |

**架构关系**：

```
┌─────────────────────────────────────────────────────┐
│                全脑认知意识架构                       │
│  CognitiveMatrixCore（中央枢纽，4D状态张量）            │
│         │                                           │
│         ├── 编码器: SelfAssemblingModel（语言）       │
│         ├── 编码器: VisionEncoder（视觉）             │
│         ├── 编码器: AudioEncoder（听觉）              │
│         ├── 解码器: CognitiveLanguageGenerator        │
│         └── 其他组件（SNN/液态/记忆/决策等）          │
└─────────────────────────────────────────────────────┘
```

**整合要点**：
- SelfAssemblingModel 注册到 `cognitive_matrix_assembly.yaml` 的 `language_system`
- CognitiveMatrixCore 通过 `load_components_from_registry()` 加载所有编解码器
- BrainSoul 觉醒时自动加载 SelfAssemblingModel 及其已训练权重
- 权重按组件分离存储：`data/weights/separated/<component_name>/`

**四分离原则落地**：
- 状态（动态数据）: CognitiveMatrixCore.state 4D张量
- 权重（静态参数）: 各组件的 torch.nn.Module 权重（分离存储）
- 配置: cognitive_matrix_assembly.yaml
- 元数据: 训练记录（metadata.json）

### 4.4 主模型内部通讯：胼胝体机制（v1.5 新增）

> **设计理念**：主模型不是"一个大模型什么都做"，而是"多个专长模型通过胼胝体协同"——每个子模型有自己的偏侧化分工，通过胼胝体传递信息、互补短板、整合输出。

**与系统间通讯的区别**：

| 维度 | 圆桌协议（系统间） | 胼胝体机制（模型间） |
|------|:-----------------:|:-------------------:|
| 主体 | 11个C4独立系统 | 主模型内部的子模型/组件 |
| 粒度 | 粗：完整任务/事件 | 细：张量/激活/梯度 |
| 实时性 | 异步，秒~分钟级 | 同步，毫秒~秒级 |
| 可靠性 | 强一致，共识机制 | 弱一致，容错性高 |
| 位置 | `runtime/round_table/` | `engines/modeling/corpus_callosum/` |

**主模型内的偏侧化分工示例**：

```
左半球（认知通路）          胼胝体           右半球（感知通路）
───────────────       ─────────────       ───────────────
· 语言理解             ← 语义纤维束 →       · 视觉编码器
· 逻辑推理             ← 推理纤维束 →       · 音频编码器
· 世界模型             ← 状态纤维束 →       · SNN脉冲处理
· 知识图谱             ← 记忆纤维束 →       · 多模态融合
· 决策规划             ← 运动纤维束 →       · 特征提取
       │                       │                       │
       └─────────── 联合区（信息整合） ───────────────┘
                           │
                     整合后的认知输出
```

**8条纤维束**：

| 纤维束 | 传递内容 | 方向 |
|-------|---------|:----:|
| 视觉纤维束 | 视觉特征、图像表征 | 感知→认知 |
| 听觉纤维束 | 声学特征、语音表征 | 感知→认知 |
| 语义纤维束 | 语义向量、概念激活 | 双向 |
| 运动纤维束 | 动作指令、运动规划 | 认知→执行 |
| 注意纤维束 | 注意力权重、聚焦位置 | 双向 |
| 记忆纤维束 | 记忆检索结果、编码状态 | 双向 |
| 情感纤维束 | 价值评估、情绪状态 | 双向 |
| 元认知纤维束 | 置信度、自我监控信号 | 双向 |

**三层门控机制**（不是所有信息都传）：
1. **输入门控**：这条信息对侧需要吗？
2. **强度门控**：传多少过去？全部/摘要/仅关键特征？
3. **时序门控**：什么时候传？现在/延迟/批量？

详细设计见 [SYSTEM_TREE_ARCHITECTURE.md 第三章](SYSTEM_TREE_ARCHITECTURE.md#三通讯协议树--系统间与模型间的两层通讯架构)。

---

## 第五部分：分阶段重构方案

> 严格遵循**依赖优先（自底向上）**，每阶段独立可验证，不破坏现有 99 tests + verify。

### Phase 0：诚实化与地基（低风险，先做）

| 任务 | 产出 | 验证 |
|------|------|------|
| 0.1 定义 `BaseReasoner` 抽象接口 (L3) | 统一推理入口，可插拔 ollama/local/stub | py_compile + 单测 |
| 0.2 实现 `OllamaReasoner`（验证脚手架） | 接外部模型验证执行链能跑通，也作蒸馏教师 | 单测 mock |
| 0.3 实现 `LocalModelReasoner`（自研主模型） | 把主模型包装为推理内核，达标后接管 | 单测 |
| 0.4 实现 `StubReasoner`（确定性，测试/兜底） | 统一现有硬编码逻辑到一个明确的 stub | 单测 |
| 0.5 配置化推理后端 (reasoner.yaml) | **一行配置在 ollama↔local 间热切换** | validate_config |

**关键**：`BaseReasoner` 是整个策略的技术枢纽——正因为推理内核可插拔，才能"先用 Ollama 验证链路、再无缝换成主模型"。验证期 `reasoner.backend: ollama`，终局切 `local`，agent 执行链一行不改。

### Phase 1：真实工具执行（补执行链末端）

| 任务 | 产出 |
|------|------|
| 1.1 `execute_code` handler 接入已存在的 `SandboxRunner` | 代码真执行 |
| 1.2 `write_file`/`read_file` 真实落盘/读盘（走 path_canon） | 文件操作真生效 |
| 1.3 `search_knowledge` 接入真实 KG/向量检索 | 检索真命中 |
| 1.4 工具执行加入 circuit_breaker（已有配置） | 容错真生效 |

### Phase 2：推理驱动决策（换掉硬编码大脑）

| 任务 | 把什么换成 Reasoner 调用 |
|------|------------------------|
| 2.1 `AgentRuntime._detect_and_execute` | 盲调 tools[:3] → LLM function-calling 选工具 |
| 2.2 autoglm `_think` | 死状态机 → Reasoner 推理 |
| 2.3 oma `GoalDecomposer.decompose` | 固定模板 → Reasoner 任务分解 |
| 2.4 claw 工具选择 | 静态字典 → Reasoner 决策 |

### Phase 3：打通生产入口（让框架可达）

| 任务 | 产出 |
|------|------|
| 3.1 修复 `agent_integration.py`（残缺的桥接函数） | AgentRuntime 真正接入系统 |
| 3.2 `chat_server.py` route_nl 增加 agent 分支 | 复杂任务走 agent，简单查询走原模板 |
| 3.3 端到端冒烟测试 | 用户输入→agent循环→真实工具→回答 |

### Phase 4：主模型内核化（核心，非可选）

> 这是自研路线的核心：让主模型真正成为可训练、有权重、被调用的内核。依赖第八部分(算法优化 ALG)与第九部分(权重持久化 WT)。

| 任务 | 产出 | 依赖 |
|------|------|------|
| 4.1 主模型定位落地：特征编码器 + 窄任务决策头 + SNN 高效核 | 明确职责，消除认知偏差 | — |
| 4.2 权重持久化重构 (Phase WT-1~7) | 真实权重保存、四分离落地 | 第九部分 |
| 4.3 算法优化落地 (Phase ALG-1~4) | SNN 训练 + 量化 + 蒸馏 | 第八部分 |
| 4.4 为窄任务准备真实小数据集 | 意图分类/工具选择可训练 | — |
| 4.5 真实训练直到 loss 下降 + safetensors 保存 | **至少一处真实学习**（loss 脱离 ln(vocab) 随机基线） | 4.2+4.3 |
| 4.6 生产加载训练权重，接入 LocalModelReasoner | 主模型真被用上，替代 Ollama | 4.5 |

### 5.1 阶段依赖图（v1.1：双轨并行 + 热替换）

策略核心：**验证轨用 Ollama 先跑通执行链（快速见效），研发轨并行打磨主模型（慢工出细活），主模型达标后热替换**。

```
              Phase 0 (BaseReasoner 可插拔地基)
                          │
        ┌─────────────────┴─────────────────┐
        ▼                                     ▼
 ═══ 验证轨 (Ollama 脚手架) ═══        ═══ 研发轨 (主模型, 并行) ═══
 Phase 1 (真实工具执行)               Phase WT (权重持久化)
        ↓                                     ↓
 Phase 2 (推理决策: OllamaReasoner)   Phase ALG (算法优化: SNN/量化/蒸馏)
        ↓                                     ↓
 Phase 3 (打通生产入口)               Phase 4 (主模型内核化: 训练→loss下降→保权重)
        ↓                                     ↓
 【验证达成: 执行链能跑通】            【研发达成: 主模型达标】
        └─────────────────┬─────────────────┘
                          ▼
              Phase 5 (热替换: reasoner.yaml ollama→local)
                          ▼
              终局: 主系统真正用主模型工作，零外部依赖
```

**两轨的价值分工**：
- **验证轨**先跑通，快速回答"整套 agent 执行链设计对不对、工具/决策/入口是否真的能协同"——用 Ollama 把"形"验证成"能动"。
- **研发轨**并行推进主模型（权重持久化+算法优化+真实训练），慢慢把"神"补上。
- **热替换**：因为 `BaseReasoner` 可插拔，切换只改 `reasoner.yaml` 一行，执行链零改动。

### 5.2 热替换的切换判据（Phase 5）

主模型达到以下标准即可从 Ollama 切换到 local：

| 维度 | 达标线 |
|------|--------|
| 训练有效性 | loss 真实下降，脱离 ln(vocab) 随机基线 |
| 权重持久化 | 走 StorageLayer 真实保存 safetensors + hash 校验通过 |
| 窄任务准确率 | 意图分类/工具选择准确率 ≥ Ollama 基线的约定比例 |
| 推理延迟 | 笔记本端单次推理延迟在可接受阈值内（算法优化后） |
| 端到端 | 用 local 后端跑通验证轨的全部冒烟测试 |

**渐进切换**：支持按任务分流——简单窄任务先切 local，复杂推理暂留 Ollama，逐步扩大 local 覆盖，直至完全替换。

---

## 第六部分：关键决策点（需要拍板）

| # | 决策 | 选项 | **已定方向 (v1.1)** |
|---|------|------|------|
| D1 | 推理内核走向 | (a) 外挂 Ollama / (b) 自研本地模型 / (c) 先 Ollama 验证→主模型替换 | **(c) 双轨热替换**——Ollama 作验证脚手架+蒸馏教师跑通链路，主模型成熟后热替换，终局零外部依赖 |
| D2 | 主模型命运 | (a) 特征编码器 / (b) 窄任务模型 / (c) SNN 高效核 / (d) 退役 | **(a)+(b)+(c)**——不退役，通过算法优化成为自主内核 |
| D3 | 重构节奏 | (a) 一次性 / (b) 分阶段渐进 | **(b) 分阶段渐进** |
| D4 | 兼容策略 | 是否保留现有模板路径作为 fallback | **保留**——StubReasoner 兜底，模板作最终降级 |
| D5 | 权重机制 | (a) 保留 seed+回放 / (b) 真实权重持久化 | **(b) 真实持久化**——回放降级为审计校验，不再作恢复手段 |

**已定方向说明**：用户明确要求——(1) **不依赖外部 Ollama**（网络不可控、非本地）；(2) 笔记本高性能模型要靠**底层算法本质优化**而非放弃；(3) **权重必须真实保存**，落实"权重/参数/数据/源码分离"，现有日志回放机制太落后。本文 v1.1 据此锁定 D1(b)/D2(a+b+c)/D5(b)。

---

## 第七部分：风险与红线

### 7.1 风险

| 风险 | 缓解 |
|------|------|
| 本地模型推理慢（笔记本） | 算法优化(第八部分 SNN/量化)是正解；rate_limit+circuit_breaker 兜底 |
| 真实工具引入安全风险（execute_code 真跑代码） | SandboxRunner 隔离 + 审批引擎（已有 ApprovalEngine） |
| 重构破坏现有 99 tests | 每阶段独立验证，保留 fallback 路径 |
| 本地模型训练不出效果（数据/算力不足） | 窄任务专精 + 离线蒸馏注入知识；StubReasoner 兜底，绝不回退外部依赖 |
| 权重迁移丢失（路径统一时） | 先备份 data/，WT 分阶段迁移，metadata hash 校验 |

### 7.2 红线（重构中不可违反）

1. 每个阶段结束，`python -m tiandao verify` 必须 ALL PASSED。
2. 测试数不得减少（当前 99）。
3. 不得引入模块级重型 import（保持 0 导入副作用）。
4. 不得破坏六层分层（BaseReasoner 属 L3，实现属 L4）。
5. 诚实标注：桩实现必须显式命名为 Stub，不得再用结构冒充能力。

---

## 第八部分：笔记本端高性能模型的算法优化路径

> 回应核心质疑：**"笔记本为什么做不出高性能模型？"** 答案是——**不是硬件天花板，是算法没优化到位 + 已有的高效资产没被训练和接入**。做笔记本端模型的全部意义，正在于用算法本质优化换取"小硬件跑出可用智能"。

### 8.1 认知纠正：笔记本模型的性能不由参数量决定

```
错误认知:  笔记本 RAM 小 → 只能玩具模型 → 效果差 (被动接受)
正确认知:  笔记本约束 → 逼迫算法优化 → 用效率换性能 (主动设计)
```

大模型的"大"是**云端算力过剩下的偷懒**。笔记本端的正确路线是**算法密度**而非**参数密度**——同样的 FLOPs 预算下，通过稀疏激活、脉冲计算、低比特、知识蒸馏，把每一份算力用在刀刃上。

### 8.2 本项目已有的高效算法资产（真实存在，只是没被训练/接入）

调查确认这些**不是要从零造，代码已在仓库里**，问题是没被训练、没保存权重、没接入主循环：

| 算法路径 | 已有资产 | 真实性 | 优化本质 |
|---------|---------|:------:|---------|
| **SNN 脉冲计算** | `L4_1_models/snn/` 24 文件：LIF 动力学、STDP、Numba/NPU/numpy 三档加速 | ✅ 成熟 | 事件驱动、稀疏发放，功耗比稠密矩阵低 1-2 数量级 |
| **量化** | `laptop_optimizer.py`：FP16/INT8/INT4/MIXED，`quantize_dynamic`+bitsandbytes | ✅ 真 | 权重从 4byte→0.5byte，内存降 8× |
| **MoE 稀疏激活** | 主模型内联 MoE（gate softmax+加权），4 专家 | ✅ 真 | 只激活部分专家，等效大模型算力小成本 |
| **Flash/稀疏注意力** | `flash_attention_mixin`(SDPA)、`sparse_attention`、`msa_block_sparse` | ✅ 真 | 注意力从 O(n²)→O(n·√n)/O(n) |
| **低秩/KV 压缩** | `LoRALikeAdapter`、`LowRankKVCompression` | ✅ 真 | 参数/缓存低秩分解，显存降 |
| **知识蒸馏** | `distill_trainer`(KL+MSE+CE) | ✅ 结构真 | 大模型教师→小模型学生，离线蒸馏（教师可离线用外部模型，产物是本地权重） |

> **关键结论**：项目**不缺算法资产，缺的是把这些资产训练出真实权重并接入主循环**。SNN 是本项目最成熟、最契合笔记本低功耗的路径，应作为算法优化的第一主线。

### 8.3 算法优化的组合拳（目标配方）

```
笔记本高性能内核 = 
    SNN 事件驱动计算 (低功耗骨干)
  + 量化 INT8/INT4 (内存压缩 8×)
  + MoE 稀疏激活 (算力按需分配)
  + 稀疏/Flash 注意力 (序列处理降复杂度)
  + 知识蒸馏 (离线用大模型教师注入知识 → 本地权重)
  + 窄任务专精 (不做通用大模型，做认知/工具决策专用小模型)
```

**核心设计哲学**：不追求"一个模型什么都会"，而是"**每个窄任务一个被真实训练的高效小模型**"——这与前面"单类单文件、下层导出原子"的分层哲学一脉相承：**能力由组合专精小模型体现，而非堆一个大模型**。

### 8.4 算法优化的落地阶段（并入重构 Phase）

| 阶段 | 任务 | 依赖 | 状态 |
|------|------|------|:------:|
| ALG-1 | SNN 内核真实训练：给 LIF 网络接真实窄任务数据，让 loss 下降 | 需真实数据集 + 权重持久化(第九部分) | ✅ **已完成** |
| ALG-2 | 量化落地：主模型运行时自动调用 `laptop_optimizer.quantize_model` | laptop_optimizer 已就绪 | ⏳ 待做 |
| ALG-3 | 蒸馏管道：离线用外部大模型作教师，蒸馏到本地 SNN/小 Transformer | distill_trainer + 一次性教师 | ⏳ 待做 |
| ALG-4 | 变体收敛：稀疏注意力散在 8 个文件，按规则 J 合并 | 重构现有资产 | ✅ **已完成** |

#### 8.4.1 ALG-1 SNN 内核真实训练详情（v8.10.0 完成）

**修复前问题**：
1. SNNProcessor 放错位置（在 L3_0_foundation/models_snn/ 下），且相对导入路径错误，导致无法导入
2. 主模型 self_evolving_model.py 中 SNN 不可用（try/except 静默失败）
3. SNN 仅作为特征提取器，通过 `.detach().numpy()` 切断梯度，不参与训练
4. 无训练框架、无数据集、无权重持久化能力

**修复后状态**：

| 项 | 状态 |
|----|:----:|
| SNNProcessor 位置 | ✅ 迁移至 `L4_1_models/snn/snn_processor.py`，foundation 保留向后兼容 |
| 主模型接入 | ✅ SelfAssemblingModel 初始化时成功加载 SNN |
| 训练框架（SNNTrainer） | ✅ 支持 generic/temporal/vision 三种模式，含分类头、训练循环、评估 |
| 窄任务数据集 | ✅ SimpleClassificationDataset（5分类，向量输入，每类60样本） |
| Generic LIF 层训练 | ✅ loss 1.61→1.25，准确率 23%→60%（5分类随机基线 20%） |
| Temporal RNN 训练 | ✅ loss 下降（较慢，适合序列任务） |
| 权重保存/加载 | ✅ safetensors 格式，StorageLayer 集成 |
| 梯度流验证 | ✅ loss 持续下降，证明反向传播正常 |

**关键文件（v1.7 迁移后新路径）**：
- SNNProcessor：`src/common/L4_1_models/snn/processor.py`（原 `tiandao.L4_1_models.snn.snn_processor`）
- SNNTrainer：`src/common/L4_1_models/snn/learning/trainer.py`
- 主模型接入：`src/common/L4_0_engines/modeling/self/assembling/model.py`
- 向后兼容：`src/systems/tiandao/L3_0_foundation/models_snn/__init__.py`（延迟导入 + 废弃警告）

**验证脚本**：`scripts/validate_alg1_snn.py`（6项检查全部通过）

#### 8.4.2 ALG-4 变体收敛详情（v2.6.0 完成）

**合并前**：8 个文件包含稀疏注意力实现，6 类重复逻辑：

| 重复点 | 出现位置 | 严重度 |
|--------|---------|:------:|
| 滑动窗口掩码循环 | sparse_attention.py / runtime_accelerator.py / cognitive_attention/sparse_attention.py | 🔴 3处 |
| Cosine 评分 | msa_sparse_attention_indexer.py / msa_block_sparse_attention.py inline | 🔴 2处 |
| Top-k 块选择 | 3 个文件各自 argsort | 🟡 3处 |
| 加速比估算 | 3 个文件各自实现 | 🟡 3处 |

**合并后**：

| 文件 | 处置 | 动作 |
|------|------|------|
| `transformer/sparse_attention.py` | ✅ 保留 | 掩码生成委托 `BaseSparseAttention` |
| `msa_block_sparse_attention.py` | ✅ 保留 | inline cosine+topk 改为委托 indexer + `BaseSparseAttention.topk_select` |
| `msa_sparse_attention_indexer.py` | ✅ 保留 | 作为 MSA 索引基类 |
| `runtime_accelerator.py` | ✅ 保留 | `sparse_attention_mask` 委托 `BaseSparseAttention` |
| `foundation/base_sparse_attention.py` | ✅ 新增 | 统一掩码生成 + Top-k + 加速比估算 |
| `research/msa/msa_adapter.py` | ❌ 废弃 | 零引用、未注册，标记废弃 |
| `integration_manager.py` | ✅ 不动 | 注册中心，非注意力实现 |
| `trainer_core.py` | ✅ 不动 | 委托注册，非注意力实现 |

**剩余 `cognitive/cognitive_attention/sparse_attention.py`**（752行，4概念混杂）：待后续拆分为量化/部署/注意力三个独立文件。当前已标记为概念违规待处理。

---

## 第九部分：权重持久化机制重构

> 回应核心质疑：**"权重保存机制太落后、不完善"**。现有"seed+日志回放重建"在数学上无法复现权重，必须重建为真正的权重持久化，并落实"权重/参数/数据/源码分离"原则。

### 9.1 现有机制为什么失效（三重硬伤）

```
硬伤1: 回放用随机数据，不是原始训练数据
   _replay_weights_from_log() 里 x = torch.randint(...); target = x.clone()
   日志只存 loss/checksum，从不存真实训练输入
   → 回放跑的是"另一段随机训练"，得到的权重与原始必然不同
   → verify_integrity 的 checksum 校验注定失败

硬伤2: 保存路径两套冲突且都为空
   单例:      data/weights/tiandao_main.pt
   bootstrap: data/self_evolving/tiandao_main.pt
   → 两个路径的 .pt 文件都不存在 → 永远冷启动

硬伤3: 逻辑重复实现
   save_checkpoint / _replay_weights_from_log 在两个文件里逐字重复
   (trainer core_modules 与 core/checkpoint) → 违反规则 J
```

### 9.2 好消息：分离设计已经存在，只是"框架就绪、内容为空"

项目**已有完整的四分离设计**（配置+代码+文档三位一体），不需要从零设计：

| 层 | 已有资产 | 内容 |
|----|---------|------|
| 配置 | `configs/common/weights/weight_registry.yaml` (v3.0) | `weights_root/params_root/data_root/checkpoints_root` 四根分离，按模态分组 |
| 代码 | `engines/infra/storage/storage_layer.py` | `StorageLayer` 四目录：weights/params/data/snapshots，各带 hash+metadata |
| 文档 | `PROJECT_CORE_ARCHITECTURE.md`/`DIRECTORY_DESIGN.md`/`BACKUP_SYSTEM_GUIDE.md` | 明确原则"权重参数数据源代码分离" |

**问题不在设计，在于主模型的保存/加载没走这套 StorageLayer，而是走了失效的 seed+回放。**

### 9.3 目标权重持久化架构

```
                  ┌─────────────────────────────────────┐
                  │   StorageLayer (已有, 统一入口)        │
                  │   configs/weight_registry.yaml 驱动   │
                  └──────────────┬──────────────────────┘
      ┌──────────────┬───────────┼───────────┬──────────────┐
      ▼              ▼           ▼           ▼              ▼
  data/weights/  data/params/  data/data/  data/checkpoints/  data/snapshots/
  纯权重张量      超参/配置     训练数据    训练检查点          恢复快照
  .safetensors   .yaml/.json  .jsonl      .pt(含optimizer)   .pt
      │
      └─ 与 src/ 源码完全分离；权重可独立备份/分发/加载
```

### 9.4 权重机制重构任务（Phase WT）— ✅ 全部完成

| 任务 | 内容 | 落实原则 | 状态 |
|------|------|---------|:------:|
| WT-1 | **统一保存路径**：主模型保存/加载改走 `StorageLayer` + `weight_registry.yaml`，废弃两套冲突路径 | 消除路径冲突 | ✅ |
| WT-2 | **真实权重保存**：训练后 `safetensors.save_file` 真实落盘到 `data/weights/`，附 metadata(step/loss/hash/arch) | 权重与源码分离 | ✅ |
| WT-3 | **回放降级为审计**：`training_log.jsonl` 保留但**只作训练审计/可视化**，不再作为权重恢复手段 | 明确职责 | ✅ |
| WT-4 | **格式升级**：`.pt` → `.safetensors`（更安全、跨框架、mmap 快速加载） | 机制现代化 | ✅ |
| WT-5 | **分片与备份**：大权重按 ≤500MB 自动分片（WeightSharder），两套分片系统已合并 | 完善持久化 | ✅ |
| WT-6 | **消除重复**：两套分片系统合并（ShardedWeightStore→WeightSharder）；trainer 保存静默失败已修复 | 规则 J | ✅ |
| WT-7 | **校验机制**：加载时用 metadata 的 weight_hash 校验完整性（sha256，替代失效的回放 checksum） | fail-fast | ✅ |

#### 9.4.1 权重叠加迭代加载机制（v2.6.0 新增）

**WeightStackPipeline 修复完成**：
- `clean_and_merge` 从未被调用 → 每10步训练后自动接入
- 强制 `.half()` 量化导致精度损失 → 改为 float 全程保持
- 无历史积累 → 新增 `_history_weights` 滚动窗口（最多5份快照）
- EMA 策略（alpha=0.7）：`0.7×当前 + 0.3×历史平均`
- 剪枝小权重（<0.001 置零）+ NaN/Inf 过滤 + shape/format 校验 + 回写模型

**验证结果**：25步训练，3次叠加，loss 4.44→1.01 持续下降无退化，0验证错误。

#### 9.4.2 分片系统合并（v2.6.0 完成）

两套分片系统合并为 WeightSharder 唯一实现：
- `ShardedWeightStore`（numpy .npy，无 hash）→ 废弃 shim
- `WeightSharder`（.nshard，sha256 校验，按需加载）→ 唯一保留
- StorageLayer `save_model_weights` 自动检测 >500MB 走分片路径
- 修复 WeightSharder 参数名丢失 bug（新增 name_len + name_bytes 字段）

### 9.5 权重与"模型源代码分离"的意义（呼应核心设计）

```
模型源代码 (src/):   定义"模型长什么样"——结构、算法、前向逻辑    → git 版本管理
权重参数  (data/weights/): 定义"模型学到了什么"——训练出的张量   → 独立备份/分发，不进 git
超参配置  (data/params/):  定义"怎么训练/推理的"——学习率/维度   → 配置驱动
训练数据  (data/data/):    定义"从什么学的"——语料/样本          → 数据管理
```

**这四者分离后**：源码可重构而不丢权重；权重可替换而不改源码；同一套源码可加载不同权重（不同专精小模型）；权重可独立分发部署。这正是"下层导出原子、上层组合"哲学在数据层的延伸——**权重是可插拔的能力单元**。

---

## 第十部分：第三方项目参考分析

> **约束**（参见 AGENT_RULES.md 规则 F）：本节仅提炼"设计思想"，**禁止复制第三方可执行代码**。所有参考均为"学设计思想，独立实现"层面，不引入法律风险，不破坏架构分层。

### 10.1 第三方项目调研总览

`services/third_party/` 目录下约 40 个项目，按可优化目标分为三大类：

| 目标 | 项目数 | 重点参考 |
|------|:------:|----------|
| 主模型优化 | 10 | MiniCPM、microGPT、Sana、llama.cpp、DeepSpec |
| 子系统优化 | 16 | A2A、GenericAgent、Open-AutoGLM、tesseract、warp |
| 主系统优化 | 6 | MetaPact、odysseus、opencli、claw-code |

### 10.2 对主模型优化的参考价值

#### 10.2.1 轻量级高性能模型架构

> **核心借鉴点**：笔记本端高性能的关键是"算法密度而非参数密度"，通过 SNN/量化/MoE/稀疏注意力/蒸馏等组合拳实现。这与第八部分的目标配方一致。

| 项目 | 定位 | 可借鉴设计思想 | 对应模块 |
|------|------|----------------|----------|
| **MiniCPM** | 轻量级高性能模型 | 1. MoE 稀疏激活（效率与性能平衡）<br>2. INT8/INT4 量化压缩（推理延迟降低）<br>3. 稀疏注意力（计算复杂度下降） | 主模型架构（第八部分 SNN+量化+MoE 组合拳） |
| **microGPT** | 小参数高性能 | 1. 小模型蒸馏优化（教师→学生效率迁移）<br>2. 注意力压缩（稀疏性降低计算）<br>3. 简化结构在少参数下实现精度 | 主模型蒸馏管道（ALG-3） |
| **Sana** | 轻量级架构 | 1. 模型压缩策略（量化+剪枝+蒸馏组合）<br>2. 轻量级网络结构（减少参数数量）<br>3. 稀疏注意力推理加速 | 主模型量化落地（ALG-2） |
| **TRELLIS.2** | 低资源部署 | 1. 模块化轻量级结构<br>2. 稀疏性加速推理<br>3. 资源受限设备部署优化 | 主模型推理延迟优化（D4 判据） |

#### 10.2.2 训练流程/数据管道

> **核心借鉴点**：窄任务需要真实小数据集 + 自动 checkpoint 管理，配合权重持久化（第九部分）。

| 项目 | 定位 | 可借鉴设计思想 | 对应模块 |
|------|------|----------------|----------|
| **DeepSpec** | 训练管道 | 1. 数据流优化（提升训练效率）<br>2. 标准化数据格式与处理接口<br>3. checkpoint 自动保存恢复 | 主模型窄任务数据集（Phase 4.4） + WT-3 |
| **HRM-Text** | 训练流程 | 1. 模块化训练流程拆分<br>2. 预处理 pipeline 技术<br>3. 自动 checkpoint 管理 | 主模型训练闭环（Phase 4.5） |
| **MOSS-TTS** | 分布式训练 | 1. 分布式训练支持<br>2. 数据批处理提升效率<br>3. 检查点中断恢复 | 主模型训练（未来扩展多 GPU） |

#### 10.2.3 权重持久化/模型管理

> **核心借鉴点**：权重必须真实保存（第九部分 WT-2），格式升级 safetensors（WT-4），统一加载接口（WT-1）。

| 项目 | 定位 | 可借鉴设计思想 | 对应模块 |
|------|------|----------------|----------|
| **llama.cpp** | 权重管理 | 1. 统一模型格式（跨推理环境兼容）<br>2. 灵活加载机制（多种加载方式）<br>3. 版本控制支持 | 权重持久化 WT-4（格式升级 safetensors） |
| **VoxCPM** | 权重加载 | 1. 异步加载提升效率<br>2. 多模型格式兼容<br>3. 简化部署流程 | 权重持久化 WT-1（StorageLayer 统一入口） |
| **Mano-P** | 模型管理 | 1. 模型序列化/反序列化<br>2. 按需动态权重加载<br>3. 统一模型管理接口 | 权重持久化 WT-5（分片与备份） |

### 10.3 对子系统优化的参考价值

#### 10.3.1 Agent 执行链/决策引擎

> **核心借鉴点**：推理驱动决策（Phase 2），BaseReasoner 可插拔（Phase 0），循环结构 + 工具集成。

| 项目 | 定位 | 可借鉴设计思想 | 对应模块 |
|------|------|----------------|----------|
| **A2A** | Agent 执行链 | 1. 可扩展 Agent 执行链设计<br>2. 规则引擎任务决策<br>3. 统一接口工具集成 | AgentRuntime 主循环（Phase 2.1） + BaseReasoner |
| **GenericAgent** | Agent 决策 | 1. 模块化 Agent 结构（灵活性）<br>2. 决策逻辑与执行分离<br>3. 多任务调度机制 | Reasoner 推理决策（Phase 2.2/2.3/2.4） |
| **hermes-agent** | 循环执行 | 1. Agent 循环执行机制<br>2. 条件判断流程控制<br>3. 动态任务分配 | Agent 循环结构（真实闭环） |
| **shannon** | 工作流 | 1. Agent 工作流设计<br>2. 多线程并行执行<br>3. 事件驱动控制流程 | AgentRuntime 熔断/预算（Phase 1.4） |

#### 10.3.2 工具系统/CLI

> **核心借鉴点**：真实工具执行（Phase 1），工具注册 + 调用 + 错误恢复。

| 项目 | 定位 | 可借鉴设计思想 | 对应模块 |
|------|------|----------------|----------|
| **opencli** | CLI 工具系统 | 1. 动态注册加载工具<br>2. 统一 CLI 接口设计<br>3. 完善错误恢复机制 | 工具执行（Phase 1.1/1.2） + circuit_breaker |
| **claw-code** | 工具模块化 | 1. 工具模块化组合性<br>2. 统一接口封装<br>3. 优雅异常处理 | 工具系统 registry（Phase 1.3） |
| **exo** | 远程工具 | 1. 统一工具接口抽象<br>2. 代理层工具调用<br>3. 远程工具调用支持 | 工具执行 SandboxRunner（Phase 1.1） |

#### 10.3.3 特定子系统参考

| 子系统 | 参考项目 | 可借鉴设计思想 |
|--------|----------|----------------|
| **天网（感知）** | tesseract、Sana | 1. 高效图像处理算法<br>2. 模块化处理流程拆分<br>3. 并行处理提升效率 |
| **天书（知识）** | DeepSpec、BaiLongma | 1. 结构化知识库构建<br>2. 语义检索机制<br>3. 动态知识更新机制 |
| **天工（执行）** | Open-AutoGLM、odysseus | 1. 任务调度器机制<br>2. 异步执行任务<br>3. 执行状态实时监控 |
| **天眼（监控）** | warp | 1. 行为轨迹日志记录<br>2. 数据加密安全传输<br>3. 细粒度访问控制 |

### 10.4 对主系统优化的参考价值

#### 10.4.1 入口/路由/配置管理

> **核心借鉴点**：path_registry.yaml 顶层路径权威（已实现），配置热替换（Phase 5 reasoner.yaml 切换），统一启动流程。

| 项目 | 定位 | 可借鉴设计思想 | 对应模块 |
|------|------|----------------|----------|
| **MetaPact** | 配置管理 | 1. 模块化启动流程<br>2. 集中式配置中心<br>3. 无停机热替换配置 | reasoner.yaml 热切换（Phase 5） + path_registry.yaml |
| **odysseus** | 启动流程 | 1. 启动流程模块化设计<br>2. 动态加载配置机制<br>3. 状态更新热机制 | 主系统入口（Phase 3） |
| **another** | 路由机制 | 1. 灵活路由设计<br>2. 系统启动优化<br>3. 动态配置更新 | chat_server route_nl（Phase 3.2） |

### 10.5 参考落地优先级（与重构 Phase 对齐）

| 优先级 | 参考类别 | 关键借鉴 | 对应重构阶段 |
|:------:|----------|----------|--------------|
| 🔴 高 | Agent 执行链 | A2A 循环结构 + 工具集成 | Phase 0-2 |
| 🔴 高 | 权重持久化 | llama.cpp 格式统一 + 版本管理 | Phase WT-1~4 |
| 🔴 高 | 轻量级模型 | MiniCPM MoE + 量化组合拳 | Phase ALG-1~2 |
| 🟡 中 | 训练管道 | DeepSpec checkpoint + 数据流 | Phase 4.4-4.5 |
| 🟡 中 | 工具系统 | opencli 注册 + 错误恢复 | Phase 1.1-1.4 |
| 🟢 低 | 配置管理 | MetaPact 热替换机制 | Phase 5 |

> **落地原则**：每个借鉴点必须通过独立实现落地，遵守"禁止复制第三方可执行代码"约束。参考价值在于"设计思想启发"，而非"代码搬运"。

---

## 附录 A：关键文件索引（v1.7 三才四层迁移后新路径）

| 类别 | 文件 |
|------|------|
| 主模型类 | `src/common/L4_0_engines/modeling/self/assembling/model.py` |
| 认知矩阵核 | `src/common/L4_1_models/matrix/core.py` |
| 单例入口 | `src/common/L3_0_base/models_base/model_factory.py` |
| 编排/初始化 | `src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py` |
| 训练 | `src/common/L2_0_tools/training/self/evolving/orchestrator/trainer.py` |
| 推理响应 | `src/common/L5_2_services/orchestrators/self/evolving/orchestrator/response.py` |
| 生产接入 | `src/systems/tiandao/L5_1_system/tiandao_system.py` |
| 聊天模板 | `src\common\L4_0_engines\api\core_modules\stream_server_handlers.py` |
| Agent 主循环 | `src/common/L4_0_engines/agents/runtime/manager.py` |
| Agent 接线(残缺) | `src/common/L4_0_engines/agents/agent_integration.py` <!-- 历史路径 2026-08-17 死路径治理核查：无对应实现 --> |
| 参考系统 | `src/common/L4_0_engines/research/{thor,autoglm,oma,odysseus,claw}/` |
| SNN Processor | `src/common/L4_1_models/snn/processor.py` |
| SNN Trainer | `src/common/L4_1_models/snn/learning/trainer.py` |
| 训练证据 | `data/self_evolving/training_log.jsonl`、`seed.json` |
| 胼胝体机制 | `src/common/L4_0_engines/modeling/corpus_callosum/`（base / hemisphere / gating / tract） |
| 圆桌协议 | `src/common/L5_2_services/round_table/` |
| 中央接线注册 | `configs/systems/integration/modules/fixed_modules.yaml`（含 19 个模块，v1.7 新增 9 个孤儿回归模块） |
| 空壳衍射 | `configs/common/infra/shell_resolution.yaml` + `configs/systems/integration/modules/shell_resolution_modules.yaml` |
| 参数传递 | `configs/model/parameter_pass.yaml` |
| **概念变体治理** | **`docs/design/CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md`** |
| **系统树架构** | **`docs/design/SYSTEM_TREE_ARCHITECTURE.md`** |
| **连接治理与接线图** | **`docs/design/CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md`（v2.7）** |

## 附录 B：现状真实性总表

| 组件 | 真实性 | 一句话 |
|------|:------:|------|
| 主模型网络结构 | ✅ 真 | 可跑的 PyTorch 计算图 |
| 主模型训练 | ⚠️ 半真 | 有 backward，但随机自拷贝，loss 不降 |
| 主模型权重 | ❌ 假 | 随机初始化，无权重文件 |
| 主模型生产调用 | ❌ 假 | bootstrap 后晾着 |
| Agent 循环外壳 | ✅ 真 | while + 预算 + 熔断 |
| Agent 决策 | ❌ 假 | 硬编码状态机 |
| 工具注册表 | ✅ 真 | 注册/权限/钩子完整 |
| 工具 handler | ❌ 假 | 17 个全是桩 |
| 上下文管理 | ✅ 真 | 唯一接近可用 |
| 规划分解 | ❌ 假 | 固定模板 |
| 语言能力 | ⚠️ 外挂 | 来自 Ollama + 模板 |
| 认知空间 | ✅ 真(状态) | Hilbert 空间演化，但只是状态非生成 |

---

*本文档为重构决策基线。任何后续重构 PR 应引用本文对应章节，标注它填充了哪一处"空心内核"。*

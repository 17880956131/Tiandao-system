# 天道系统应对"深度学习引导的程序合成"趋势预案

> **版本**: v1.9
> **日期**: 2026-07-14
> **状态**: 🟡 待评审
> **性质**: 战略预案（趋势应对 + 分阶段落地），非强制立即执行
> **关联文档**: [AGENT_RULES.md](../../.trae/rules/AGENT_RULES.md) | [TRINITY_ARCHITECTURE_MIGRATION_PLAN.md](../archive/design_completed_plans/TRINITY_ARCHITECTURE_MIGRATION_PLAN.md) | [SYSTEM_TREE_ARCHITECTURE.md](../design/SYSTEM_TREE_ARCHITECTURE.md) | [PYRAMID_DEPOSITION_ARCHITECTURE.md](../design/PYRAMID_DEPOSITION_ARCHITECTURE.md) | [WHOLE_BRAIN_ALIGNMENT_TASKS.md](../archive/tasks_completed/WHOLE_BRAIN_ALIGNMENT_TASKS.md) | [ABOT_WORLD_INTEGRATION_PLAN.md](./ABOT_WORLD_INTEGRATION_PLAN.md)

---

## 零、背景与触发条件

### 0.1 外部趋势信号

#### 信号一：Chollet — scaling 在新任务上失效（外部表现证据）

2026 年 7 月，Keras 之父 François Chollet 公开重申其九年判断：

> "最终，大部分 AI 将收敛于**直觉引导的符号世界建模**，即**深度学习引导的程序合成（deep learning-guided program synthesis）**。这是不可避免的。"

支撑证据 — **ARC-AGI-3** 基准（2026-03-25 发布，首个全交互式版本）：

| 参赛者 | 首次接触通关率 |
|--------|--------------|
| 人类 | 100% |
| 2026 年最强前沿推理模型 | 0.51% |

核心结论：**纯 scaling（堆参数/数据）在"没见过的新情境"上会失效**；未来主战场是**样本效率**（当前技术栈数据效率低 3-4 个数量级、算力效率低 4-5 个数量级）。Chollet 同时澄清：**LLM 不会消失**，而是退居"翻译官 + 直觉引擎（codegen）"，让出"推理拍板"角色。

#### 信号二：Scaling Law 原始论文被曝实验设计 bug（内部机理证据）

2026-07-04，前 OpenAI 大模型优化研究员 **Diogo Almeida** 发布博客《Scaling Laws, Honestly》，指出 2020 年 OpenAI 原始论文《Scaling Laws for Neural Language Models》(Kaplan et al.，催生 GPT-3"堆参数"路线) 存在实验设计 bug；DeepMind 研究员 **Sander Dieleman** 转发力证。三个漏洞：

| # | 漏洞 | 后果 |
|---|------|------|
| 1 | 不同大小模型统一喂 ~1300 亿 token | 小模型过饱和、大模型欠训练 → 曲线被迫得出"只有堆参数才降 loss" |
| 2 | 全用余弦学习率衰减、末端降到近零 | 加数据也无法继续优化 → loss "饱和"是**人为制造的天花板** |
| 3 | 全实验封在"总 token 固定 1300 亿"盒子里 | 局部拟合被**无边界外推**成通用定律 |

2022 年 DeepMind 的 **Chinchilla**（70B 参数 + 1.4T token 反超 280B 的 Gopher）已从实证上把方向掰回"数据/参数需协同缩放"。

> **两条信号的关系**：信号一从**外部表现**（新任务跑分）、信号二从**内部机理**（定律本身有 bug）两个方向共同指向同一结论——**"堆参数堆数据"不是第一性原理，Scaling Law 只是一条经验拟合曲线，样本效率才是真战场**。这为本预案的核心假设提供了双重佐证。
>
> **注意甄别标题党**：自媒体"万亿算力全白烧"属夸大。Chinchilla 证明的是**缩放依然有效、只是最优配比错了**（并非缩放无用）；且纠错的 Chinchilla 论文自身 2024 年也被发现拟合 bug（Huber 损失按样本平均而非求和）。真正的教训是"经验曲线不可当物理定律信仰"，而非"缩放彻底失败"。

#### 信号三：民间 AGI 宣称实现"长距离逻辑思考"（方向路标信号）

2026-07-06，个人开发者 **花青 FlowerBlue** 在抖音发布视频，声称其自研 AGI 具备"长距离逻辑思考"能力，关联 #世界模型 #AGI #大模型agent开发。

虽无公开技术细节（视频内容不可获取），但该宣称指向的技术方向清晰：**长链推理（Long CoT）+ 世界模型模拟 → 跨多步推理连续性**。这与 Chollet 的"直觉引导的符号世界建模"高度同构，也为本预案主张的"程序合成 + 世界模型验证"方向提供了**民间实践层面的路标信号**——即便技术细节不可考，"世界模型 + 长推理"这个组合已成为 AGI 探索的共识方向。

#### 信号四：Anthropic 发现 Claude 内部存在 J-space 全局工作空间（架构收敛证据）

2026-07-06，Anthropic 在 transformer-circuits.pub 发布重磅论文《Verbalizable Representations Form a Global Workspace in Language Models》（作者：Wes Gurnee, Nicholas Sofroniew, Jack Lindsey 等），宣布在 Claude 神经网络内部发现了一个**自发形成**的结构：**J-space**，功能与人脑"全局工作空间（Global Workspace Theory, Baars 1988）"惊人相似。

**核心方法 — J-lens（雅各比透镜）**：
- 新技术，logit lens 的改进版；
- 通过计算雅各比矩阵（激活对输出 logit 的线性化影响），在大量上下文上取平均，识别出"可言语化表征向量"；
- 校正了跨层表征漂移，早期层也能读出有意义内容。

**J-space 五大功能属性（全部实验验证）**：

| 属性 | 含义 | 实验证据 |
|---|---|---|
| 可报告 | J-space 里有什么，模型就能说什么 | 交换 J-space 向量 → 回答随之改变 |
| 可控调制 | 可主动往 J-space 塞内容 | 边写文章边算 3²−2，J-space 出现中间结果 |
| 内部推理 | 承载推理中间步骤 | 问"第四颗行星颜色"→J-space 先 Mars 后 red |
| 灵活泛化 | 同一表征可被多种下游任务复用 | 法国↔中国，capital/language/continent/currency 全切换 |
| 选择性 | 只有一小部分表征进入 J-space | 消融后：解析/回忆/流利度不受影响；**内部推理、复杂推断直接崩** |

**安全应用**：对齐审计（读心里知道但嘴上不说的内容）、提示注入检测、奖励黑客检测、反事实反思训练（CRT）塑造 J-space。

**论文郑重澄清**：本研究不对"主观体验/现象意识"表态，研究的是**通达意识（access consciousness，功能层面的可及性）**。"Claude 有意识了"属自媒体标题党。

#### 信号五：ABot-World — 5B 模型 + RTX 5090 跑通实时交互世界推演（工程落地证据）

2026-07-10，高德视觉团队（AMAP CVLab）开源 **ABot-World-0-5B-LF**，apache-2.0 许可，HuggingFace + ModelScope 可下载。

**核心指标**：
| 指标 | 值 | 备注 |
|---|---|---|
| 分辨率 | 720P | 832×480 |
| 帧率 | 16 FPS | 每块 4 帧 |
| 延迟 | 1.2 秒 | 首帧生成 |
| 显存 | 19 GB | RTX 5090，FP8-per-token 量化 |
| 模型规模 | 5.27B | 蒸馏后的因果学生模型 |

**核心技术**：因果注意力 + 相对 RoPE + KV cache 流式推理（[causal_model.py](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/ABot-World-main/wan/modules/causal_model.py)）、8维动作向量注入扩散过程（WASD+IJKL）。详见专项集成文档 [ABOT_WORLD_INTEGRATION_PLAN.md](./ABOT_WORLD_INTEGRATION_PLAN.md)。

**对本预案的意义**：ABot-World 证明了预案 P2.1 主张的"推理 + 世界模型"闭环在 **5B 量级、19GB 显存、1.2s 延迟下工程可行**，消除了 P2.1 的工程疑虑。但它是专用世界模拟器，不解决 ARC-like 泛化问题——"单 GPU 跑通 ≠ 通用智能"。

#### 信号六：MIT PNAS 论文 — 人脑推理不依赖语言网络（神经科学证据）

2026-07-08，MIT 麦戈文脑科学研究所（Evelina Fedorenko 实验室）在 **PNAS**（《美国国家科学院院刊》）发表重磅研究，图灵奖得主 **Yann LeCun** 转发力挺。

**两组实验**：
| 实验 | 对象 | 方法 | 结论 |
|---|---|---|---|
| 实验一 | 2 名严重失语症患者（语言表达&理解双损） | 纯非文字规则归纳任务（数字序列找隐藏规则、图案矩阵补全） | **语言能力全毁，逻辑推理成绩与健康人无显著差异**；能用手势和草图表达规则 |
| 实验二 | 健康成年人 | fMRI 扫描 + 三段论演绎推理 + 规则归纳 | **语言网络在两种推理中均无显著激活**；"多需求网络"只在归纳推理时激活 |

**配套发现**（同实验室多年证据链）：物体分类、社会推理、逻辑归纳、逻辑演绎——**全部不依赖语言系统**。语言网络只占灰质总体积不到 4%（17 个区域，约 22cm³），是"后加的通讯模块"。

**MIT 发现 ↔ 天道架构对照**：

| MIT 脑科学发现 | 天道对应实现 | 对齐度 |
|---|---|---|
| 语言是"后加的通讯模块" | `language_system` 脑区（brain_assembly.yaml） | ✅ 精确对齐 |
| 推理不依赖语言 | `DeepThinkingEngine` 纯符号计算，不通过 LLM | ✅ 精确对齐 |
| 多需求网络（归纳推理专用） | `CausalInference` + `CounterfactualReasoner` | ✅ 精确对齐 |
| 语言障碍 ≠ 智力障碍 | AGENT_RULES 规则 I：**禁止 LLM 升级为"子系统"** | ✅ 精确对齐（用强制规则约束） |

**核心洞察**：天道系统的架构设计**在没有任何 MIT 脑科学证据的情况下**，已经用 AGENT_RULES 规则 I 预判了"语言≠思维"这个结论。MIT 论文为天道的架构选择提供了顶级神经科学层面的直接验证。

#### 信号七：北大 PRA — 135M 模型反超 1.9B，端到端 Pixel-Space 表征支持生成与理解（参数效率 + 训练-推理对齐证据）

2026-07-10，北京大学 + 深势科技（DP Technology）在 arXiv 发表《Parallel Rollout Approximation for Pixel-Space Autoregressive Image Generation》（arXiv:2606.27978，代码 github.com/MangataX/PRA），在 ImageNet-1K 256×256 类条件生成上 **135M PRA-Small 达到 FID 2.58，反超 1.9B FARMER（FID 3.60）**——参数量仅 1/14；511M PRA-Large 达 FID 1.94，pixel-space AR 新 SOTA。

**两个核心瓶颈（诊断实验）**：
| 瓶颈 | 发现 | 后果 |
|---|---|---|
| 输出端：高维 pixel token 单步预测困难 | token 维度 48→768 时 AR 与 diffusion 差距迅速拉大 | 高维连续空间预测精度差 |
| 输入端：teacher-forcing 与推理分布不匹配 | 训练看干净 ground-truth，推理吃自己生成的带误差前缀 | 误差在自回归中逐步累积放大 |

**两个解法**：
| 解法 | 细节 | 对标的瓶颈 |
|---|---|---|
| 低维中间态 + pixel decoder | AR 预测低维中间态（端到端学，非外部 tokenizer），decode 回像素 | 输出端高维预测 |
| 并行 Rollout 近似 | 对中间态加噪模拟采样偏差，并行构造 rollout-like 输入 | 训练-推理分布不匹配 |

**关键洞察**：PRA 坚持 pixel-in/pixel-out 端到端接口，不依赖外部 tokenizer——证明**像素空间可以直接承载视觉表征，不需要"翻译"成语言 token**。PRA-Large 在 ImageNet linear probing 上 top-1 accuracy 68.80%，**同时服务生成和理解**。这与 MIT PNAS "语言不是表征的唯一载体"形成跨模态呼应。

#### 信号八：免训练小样本学习成为顶会共识方向（方向路标信号）

2026-07-13，"发论文的华哥"在抖音发布视频，系统梳理"免训练（Training-Free）小样本学习"的 SCI 占坑方向，代表学术界从"缩小规模"到"不要规模"的共识演进。核心精神：**用纯逻辑和数学矩阵代替算力，零梯度、零参数更新**。

| # | 方向 | 核心思路 | 天道对应 |
|---|---|---|---|
| 1 | 免训练特征外挂缓存库 | 冻结大模型→构建特征缓存→测试时相似度检索修正分类，动态自净化 | Matrix-Lens（P2.2）+ **待补：免训练缓存层** |
| 2 | 跨模态互引导双向特征纯化 | 免训练即插即用投影矩阵，文本校准视觉，视觉过滤文本噪声 | ✅ SymbolicNeuralAdapter + BidirectionalDistillationPipeline |
| 3 | 多模态特征非遗忘持续学习 | 独立特征向量缓存，无灾难性遗忘，绕开隐私限制 | ✅ plasticity 字典（alpha/beta/gamma/decay） |

虽然视频本身不是论文，但它反映的是学术圈的方向共识——免训练正在从边缘变成主流。天道方向 2 和方向 3 已被覆盖，方向 1（测试时自适应缓存净化）是 **P2.2 的轻量级增强**。

#### 信号九：独立研究者提出完全正交于 Transformer 的全脑 AGI 架构（架构互补证据）

2026-07-17，独立研究者在今日头条发布长文，系统阐述其自主构建的**非 Transformer 路线的 AGI 系统**，核心批判与天道高度共振，且提出了天道目前缺失的两个关键机制。

**核心批判**："现在的所谓 AGI 研究，本质上是在拿人类的语言皮层（Transformer）做大量堆叠，把它当作整个智能的基础。Transformer 是翻译层，不是认知层。"——这与 MIT PNAS（信号六）"语言网络只占灰质不到 4%、是后加的通讯模块"形成**理论—神经科学双线验证**。

**架构三层替换**：

| 替换 | 该方案 | 传统 Transformer | 天道对应 |
|------|--------|-----------------|----------|
| 第一层 | 连续迭代信息素场调制（Flux），信号广播，模块自主决定接收 | 注意力层 + 多头堆叠 | wiring_groups.yaml 声明式接线（非广播式） |
| 第二层 | 52 个脑区映射（情感/记忆/意图/社交/元认知/身体感知/空间导航/语言理解/语言生成/运动控制），信息素总线通信 | 单一语言模型 | whole_brain 模块化架构（粒度未达 52 脑区） |
| 第三层 | 浮点动力场（无离散 token、无截断、值可超出预期范围成为全局扰动），全脑振荡基础 | 离散 token + 下一个词预测 | CognitiveMatrixCore 4D 连续状态张量 + 波传播 |

**三自闭环**：自感知（内部状态持续观测 + 置信度估计）→ 自适应（耦合权重随反馈变化、情绪基线随体验漂移、决策阈值随历史优化）→ 自编程（自己发现缺什么能力、生成规格说明、沙箱生成代码测试审批接入、可回滚）。

**左脑补全**：符号推理、因果推断、分层规划、分析拆解、批判思维、精确语言——全部本地运行，不调用外部 API。一套并行的语言通路，与情感表达并存。

**核心大脑 / 世界大脑分离**：

| 职责 | 核心大脑 | 世界大脑 |
|------|---------|---------|
| 功能 | 感知、认知、情感、决策 | MCP 设备操控、互联网知识汲取、自编程 |
| 技术 | 非 Transformer 全脑架构 | Transformer Agent + MCP |
| 知识 | 不知道设备品牌/IP/API 格式 | 解析设备类型、构造调用、执行、返回结果 |
| 通信 | 只说"把客厅灯调暗" | 解析→执行→返回 |
| 安全 | — | UAC 四级控制（见下文） |

**UAC 四级安全模型**：

| 级别 | 触发条件 | 行为 |
|------|---------|------|
| 级别 0 | 查询设备状态、查询知识库 | 静默执行 |
| 级别 1 | 开灯关灯、调空调、播放音乐 | 通知后执行 |
| 级别 2 | 开门锁、花钱下单、车辆启动、无人机起飞 | 需要用户确认 |
| 级别 3 | 自编程生成新模块、删除设备注册、修改安全级别 | 需要确认 + 理由说明 |
| 紧急模式 | 烟雾报警、一氧化碳超标、水浸、入侵 | 全部自动执行，不等待任何确认 |

**硬件可迁移**：核心大脑部署在机器人板载电脑，世界大脑放在远程服务器，通过 WebSocket 通信。结构可测，代码可跑，方向与 Transformer 路线正交。

**天道缺失的两个关键机制**：

| 机制 | 描述 | 天道状态 |
|------|------|---------|
| **无明慢变量** | 0.05~0.95 浮点数，不以直接控制输出的方式运作，而是调整全系统所有模块的衰减系数和反应幅度。高无明→固着于既有模式，低无明→更开放 | **缺失** — 天道无全局认知刚度调制器 |
| **UAC 四级安全** | 从静默执行到需确认加理由，紧急模式全自动 | **缺失** — 天道无分级安全控制模型 |
| 52 脑区粒度 | 情感/记忆/意图/社交/元认知等细粒度脑区映射 | 🟡 天道 whole_brain 模块化但粒度更粗 |
| 信息素广播总线 | 所有信号广播，模块自主决定接收什么/多少 | 🟡 天道 wiring_groups.yaml 是配置驱动非广播 |

#### 信号十：上海 AI Lab Self-Harness — Harness 自进化证据（系统层优化）

2026-07-19，上海人工智能实验室团队提出 **Self-Harness**，论文发表于 arXiv 2606.09498，被 **LangChain CEO Harrison Chase** 转发，被 **前 OpenAI 副总裁 Lilian Weng** 收录进自进化 Agent 博客。核心突破：**不换模型，只改外层 Harness，Terminal-Bench-2.0 上三个模型后端均获得 held-out 提升**。

| 模型后端 | 总提升 | 核心弱点 | Harness 改进方向 |
|---------|--------|---------|-----------------|
| Qwen3.5-35B-A3B | **104%** | 工具失败后陷入循环 | 依赖预检查、失败后产物恢复、避免重复命令 |
| MiniMax M2.5 | **28%** | 找到线索后迟迟不交付 | 鼓励更早识别必需输出，先创建初始产物 |
| GLM-5 | **24%** | Shell 状态和切换时机 | 确认环境变量跨命令持续，推动探索→实现切换 |

**三步自进化闭环**：

```
Weakness Mining（失败轨迹挖掘）→ Harness Proposal（有边界修改）→ Proposal Validation（回归测试门控）
```

| 步骤 | 天道对应 | 对齐度 |
|------|----------|--------|
| Weakness Mining | `ReflectionEngine`（L3/L4）+ M1 状态指纹 | 高——天道已有完整反思层 |
| Harness Proposal | `GodelSelfUpdater`（自我修改模块） | 高——已实装，在 research 目录 |
| Proposal Validation | 天盾 UAC 四级安全（P2.6）+ 回归测试 | 中——UAC 已设计，回归测试待建 |

**Agent Harness 的组成**（天道落点）：

| Harness 组件 | 天道落点 | 说明 |
|-------------|---------|------|
| 系统提示词 | 天规 `Tiangui` | 高层目标分解和提示词模板 |
| 工具使用规则 | 天机 `Tianji` + MCP 设备操控 | 工具调用策略、失败恢复、产物验证 |
| 验证器 | 天盾 `Tiandun` + UAC 四级安全 | 产物验证、安全门控、回归测试 |
| 运行时控制策略 | 圆桌协议 + AgentRuntime | 任务调度、资源管理、异常处理 |
| 轻量 middleware | L5-L6 系统层 | 不参与训练，纯逻辑编排 |

**关键洞察**：不同模型暴露出不同弱点，Harness 改进需**模型特异性**——天道目前是一套 Harness 通用，未按模型后端差异化。

**与已有信号的共振**：
- 与**信号九（独立研究者全脑架构）**强共振：核心大脑/世界大脑分离 → Harness 属于世界大脑的控制层
- 与**元认知优化文档**直接对齐：M1 状态指纹 → Weakness Mining 需要签名；M2 边界检测 → 循环检测；M3 统一签名 → 跨 Harness 版本比对

**论文**：https://arxiv.org/abs/2606.09498
**项目**：https://github.com/qzzqzzb/Self-Harness

#### 信号十一：VideoChat3 三状态流式感知 — 无明慢变量的离散工程实现（感知层证据）

2026-07-19，南京大学 + 上海 AI Lab + 南洋理工 + 北大联合发布 **VideoChat3**（4B 参数多模态视频理解模型，全栈开源），论文 arXiv 2607.14935。核心突破：**I3D-ViT 时空压缩（16倍）+ 自适应帧分辨率三状态闭环 + 四阶段渐进训练**。

**I3D-ViT 时空压缩**：将时序建模前移到视觉编码阶段，连续帧划分为短时片段→片段内联合时空注意力→时间维池化。相邻帧的运动线索与冗余信息在进入语言模型**之前**整合。越长越有价值：

| 视频长度 | VideoChat3 延迟 | Qwen3-VL 延迟 | 压缩比 |
|---------|----------------|-------------|--------|
| 512 帧 | 3.596s | 3.838s | 1.07x |
| 1024 帧 | 8.099s | 12.251s | 1.51x |
| 2048 帧 | 20.412s | 44.449s | **2.18x** |

**三状态流式感知**（⚠️ **P2.5 无明慢变量的关键工程证据**）：

| 状态 | 行为 | 无明值对应 | 认知行为 |
|------|------|----------|---------|
| `</Silence>` | 低分辨率观察，静默，低成本 | 0.80~0.95（高无明/固着） | 固着于"无关"判断，最低资源消耗 |
| `</Standby>` | 提高下一窗口分辨率，准备响应 | 0.20~0.50（中等无明/正常） | 检测到线索，平衡探索与利用 |
| `</Response>` | 证据充分，生成回答，回到监测 | 0.05~0.20（低无明/开放） | 开放响应，完成后回到保守 |

**关键实验数据**：自适应策略 F1=35.5 > 固定低分辨率 33.5 > 固定高分辨率 30.5，且视觉预算仅为始终高分辨率的 **30.2%**。**在合适时刻提高感知精度，比始终维持高分辨率更有效**——这正是无明慢变量"动态调制固着-开放程度"的核心精神。

**四阶段渐进训练**（对齐天道 DynamicBrainAssembler 11 阶段信息流）：
1. 视觉编码器预训练（I3D-ViT 从 MoonViT 初始化）
2. 视频-语言对齐（紧凑 token ↔ 语言空间）
3. 视频指令微调（通用指令遵循）
4. 长视频与流式指令微调（长程检索、时序定位、证据聚合、状态判断、主动响应）

**天道落点**：

| VideoChat3 设计 | 天道落点 | 说明 |
|----------------|---------|------|
| I3D-ViT 时空压缩 | `snn_encoder` + `spiking_cnn`（§5.3）+ `visual_spike_train`（§5.2） | 感知端时空融合，非逐帧后处理 |
| 三状态流式感知 | `attention_gating`（§5.4）+ `consciousness_gate` + P2.5 无明慢变量 | 三状态 = 连续无明的离散近似 |
| 自适应帧分辨率 | `world_model_system`（§5.6）流匹配组件 | "视觉端多做、推理端少做" |
| "重感知轻推理" | 核心/世界大脑分离（信号九） | I3D-ViT = 核心大脑感知层，Response = 世界大脑交互 |

**与已有信号的共振**：
- 与**P2.5（无明慢变量）**直接对齐且提供工程证据：三状态是连续无明的离散实现
- 与**信号九（独立研究者全脑架构）**强共振："重感知轻推理" = 核心大脑做感知/认知，世界大脑做交互
- 与**信号八（免训练共识）**共振：4B + 25M 样本达到竞争力（vs Qwen3-VL-4B 19 项中 18 项提升），数据效率 > 规模

**论文**：https://arxiv.org/pdf/2607.14935
**代码**：https://github.com/MCG-NJU/VideoChat3
**模型**：https://huggingface.co/collections/MCG-NJU/videochat3

> **十一条信号的统一指向**：信号一（Chollet，外部表现）+ 信号二（Scaling Law bug，内部机理）+ 信号三（花青，方向路标）+ 信号四（Anthropic J-space，架构收敛）+ 信号五（ABot-World，工程落地）+ 信号六（MIT PNAS，神经科学）+ 信号七（北大 PRA，参数效率 + 训练-推理对齐）+ 信号八（华哥三方向，免训练共识）+ 信号九（独立研究者，架构互补）+ 信号十（Self-Harness，系统层优化）+ 信号十一（VideoChat3，感知层优化）→ **从理论到实验到工程到脑科学到方向共识到架构实现到系统层自进化到感知层动态调制，证据链完整闭合：零梯度、零参数更新、纯矩阵运算、全脑模块化、核心/世界大脑分离、分级安全控制、Harness 自进化、重感知轻推理、动态调制固着-开放——十一条独立信号从十一个维度指向同一结论：AGI 的本质是架构创新，不是算力堆叠；模型能力只是一部分，外层控制策略同样可以搜索、验证、迭代；感知端动态调制比全量处理更高效。**

### 0.2 为什么天道需要预案

2026 年 7 月，十一条独立的外部信号（Chollet / Scaling Law bug / 花青 / Anthropic J-space / ABot-World / MIT PNAS / 北大 PRA / 免训练共识 / 独立研究者全脑架构 / Self-Harness / VideoChat3）从理论、机理、工程、架构、脑科学、参数效率、方向共识、架构实现、系统层优化、感知层动态调制十个维度共同指向同一结论。天道系统在架构意图上与该方向**高度同构**（神经符号融合 + LLM 降级为直觉引擎 + 语言≠思维 + 核心/世界大脑分离 + 重感知轻推理，已写入强制规则），但存在七个关键缺口：

1. **缺失程序合成**（Chollet 药方最硬核的一环）：有符号推理，无程序合成与搜索；
2. **缺失非语言推理模式**（MIT 证据指明）：推理链路有语言兜底，需补"失语症测试"；
3. **缺失归纳/演绎分离**（MIT 证据指明）：两种推理走同一路径，需拆分流；
4. **缺失无明慢变量**（信号九指出）：无全局认知刚度调制器，系统无法在"固着"与"开放"之间平滑调节；
5. **缺失分级安全控制**（信号九指出）：无 UAC 式四级安全模型，无法按操作风险自动分级授权；
6. **缺失 Harness 自进化闭环**（信号十指出）：有反思层和自修改模块，但无回归测试门控，无法验证 Harness 改进是否真的带来收益；
7. **缺失模型特异性 Harness**（信号十指出）：一套 Harness 通用所有模型后端，未按模型弱点差异化。

本预案的目的是：

8. 记录当前对齐度与差距，形成**共识基线**；
9. 给出**触发式**的分阶段应对方案（趋势兑现到什么程度 → 做什么），避免过早重注或被动踏空；
10. 所有动作严格遵守 [AGENT_RULES.md](../.trae/rules/AGENT_RULES.md)——**扩展现有、不建独立模块**。

---

## 一、现状评估：天道与 Chollet 判断的对齐度

### 1.1 已对齐（架构雏形已在）

| Chollet 角色 | 天道现有实现 | 位置 | 架构层 |
|---|---|---|---|
| 神经↔符号双向投影 | `SymbolicNeuralAdapter` / `NeuralSymbolicDualModel` / `BidirectionalDistillationPipeline` | [distillation.py](../src/common/L4_1_models/neural/learning/distillation.py) | L4 共享模型层 |
| 直觉先验（少数据反推） | `PhysicsPriorNetwork` | [physics_prior.py](../src/common/L3_0_base/models_cognitive/physics_prior.py) | L3 基类层 |
| 符号精确搜索（离散/可验证） | `ReasoningEngine`（传递闭包/属性继承/BFS 路径） | [tianshu/reasoning.py](../src/systems/tianshu/reasoning.py) | L6 天书系统 |
| 搜索 + 假设验证 | `DeepThinkingEngine`（CoT + MCTS/UCB1 + 假设生成验证） | [thinking/engine.py](../src/common/L3_0_base/models_cognitive/thinking/engine.py) | L3 基类层 |
| 反事实/因果规律 | `CausalInference` / `CounterfactualReasoner` | [causal_inference.py](../src/common/L4_1_models/reasoning/causal_inference.py) | L4 模型层 |
| LLM 降级为直觉引擎 | `reasoner` 三级可插拔：`ollama→local→stub` | [reasoner_factory.py](../src/common/L4_0_engines/agents/reasoners/reasoner_factory.py) | L4 引擎层 |
| 禁止 LLM 中心主义 | 规则 I「模型-系统分离」（层<组件<模块<系统） | [AGENT_RULES.md](../.trae/rules/AGENT_RULES.md) | 治理层 |

**结论**：天道**不是纯 scaling 派**，本身就是神经符号融合派；甚至用强制规则**预埋了"LLM 会被降级"**这一假设。

### 1.2 未对齐（核心缺口）

全库精确检索确认**不存在**以下能力：

- ❌ 程序合成 / 程序归纳（Program Synthesis / Induction）
- ❌ DSL 领域特定语言 / 语法搜索空间
- ❌ ARC-AGI 式抽象推理求解器 / 泛化评测锚点

同时，主模型 `CognitiveMatrixCore`（[core.py](../src/common/L4_1_models/matrix/core.py)）本质是 **4D 认知矩阵张量 + 波传播动力学**的**连接主义底座**。

---

## 二、差距诊断

### 2.1 一句话差距

**天道有"符号推理"，但没有"符号程序的合成与搜索"。**

用文章比喻对齐：
- Chollet 要的符号系统 = 能**修新路**的筑路公司（从少量观测合成可复用规则）；
- 天道现有符号侧 = 在**已有路网**里用 BFS/MCTS **找最短路**（地图内导航，不造路）。

### 2.2 派系定位（v1.4 新增 MIT 维度）

| 派系 | 主张 | 天道当前站位 |
|------|------|------------|
| Chollet（显式程序合成） | 神经引导 + 符号**合成新程序** | 🟡 缺程序合成，未真正靠拢 |
| Saund（涌现符号） | 概率网络已涌现符号行为，无需割裂 | 🟢 `SymbolicNeuralAdapter` 正是此路 |
| **MIT Fedorenko（语言≠思维）** | **推理不依赖语言网络，语言是后加的通讯模块** | 🟢 **AGENT_RULES 规则 I 预判了此结论** |

**当前天道更接近 Saund 派**（可微桥接融合），尚未在"纯符号程序搜索"上下注。但 MIT 脑科学证据为天道"语言系统只做通讯接口"的架构选择提供了直接验证——天道在工程纪律层面（规则 I）预判了顶级神经科学期刊（PNAS）的结论。

---

## 三、应对原则（强制约束）

所有落地动作必须满足 [AGENT_RULES.md](../.trae/rules/AGENT_RULES.md)：

| # | 原则 | 本预案的具体含义 |
|---|------|----------------|
| 规则 A | 不建独立模块 | 程序合成能力**扩展进 `DeepThinkingEngine`**，不新建 `program_synthesis` 系统 |
| 规则 C/J | 基类统一 + 同概念继承 | 新增搜索算子继承 `common.L3_0_base` 现有基类，DSL 原语沉积到 `variants/` |
| 规则 E | 配置驱动 | 程序原语表、搜索预算、评测集全部走 YAML（对齐 [reasoner.yaml](../configs/reasoner.yaml)） |
| 规则 I | 模型-系统分离 | 程序合成是**主模型内部能力**（C2/C3），不得升级为"天X"级独立系统 |
| 规则 G | 行数硬约束 | 新文件 ≤500 行；`engine.py` 若超限先按语义沉积拆分再扩展 |

---

## 四、分阶段行动方案（触发式）

> 每阶段独立可交付、可回退。未达触发条件的阶段**保持待命，不提前动工**。

### P0（前置阻塞项）：先补架构迁移缺口

**触发条件**：立即（这是所有后续阶段的地基）。

**问题**：`whole_brain` 包仅有骨架，主模型仍物理位于 `common/L4_1_models/matrix/`；规则里的 `foundation.base` 实际落地为 `common.L3_0_base`，存在**命名分叉**（详见 [TRINITY_ARCHITECTURE_MIGRATION_PLAN.md](./TRINITY_ARCHITECTURE_MIGRATION_PLAN.md)）。若不先厘清，新增"程序合成"组件将无法确定归属（whole_brain 还是 common）。

**动作**：
- 依 [TRINITY_ARCHITECTURE_MIGRATION_PLAN.md](./TRINITY_ARCHITECTURE_MIGRATION_PLAN.md) 明确程序合成能力的落点：**归入主模型内部能力，随 `DeepThinkingEngine` 所在的 L3 基类层**。
- 冻结命名决策：程序合成相关基类统一从 `common.L3_0_base` 导入，不引入新根路径。

**验证**：
```bash
python scripts/verify_integration.py
python scripts/check_directory_redundancy.py --strict
```

---

### P1（最小可行）：把 MCTS 从"搜动作"升级到"搜程序"

**触发条件**：趋势持续（Chollet 判断获更多实证）或团队决定主动布局。**推荐优先做**。

**核心思路**：`DeepThinkingEngine` 已有完整 MCTS（Selection/Expansion/Simulation/Backpropagation + UCB1）。程序合成的最小实现 = **把搜索节点的"动作"替换为"程序原语组合"**，无需新引擎。

**Files:**
- Modify: [thinking/engine.py](../src/common/L3_0_base/models_cognitive/thinking/engine.py)（若逼近 500 行，先按 `thinking/` 目录沉积拆 `search/` 子目录）
- Create: `src/common/L3_0_base/models_cognitive/thinking/dsl/primitives.py`（DSL 原语表基类，≤500 行）
- Create: `configs/program_synthesis.yaml`（原语集、搜索预算、验证器开关）
- Test: `tests/common/L3_0_base/models_cognitive/thinking/test_program_search.py`

**动作分解（TDD，bite-sized）**：
1. 写失败测试：给定输入输出样例对，`synthesize()` 应返回一段可执行程序使全部样例通过。
2. 运行确认失败（`synthesize` 未定义）。
3. 定义 DSL 原语表（继承 `common.L3_0_base` 基类；原语从 `program_synthesis.yaml` 读取，禁硬编码）。
4. 复用现有 MCTS：节点 = 部分程序，Expansion = 追加一个原语，Simulation = 执行程序对样例打分，Backprop = 传播通过率。
5. 运行确认测试通过。
6. 提交。

**验证**：
```bash
python -m py_compile src/common/L3_0_base/models_cognitive/thinking/engine.py
python scripts/check_orphan_classes.py --layer 3
python scripts/verify_integration.py
```

**产出**：一个"神经未介入、纯符号搜索"的程序合成基线（对照组）。

---

### P2（直觉引导）：神经打分函数接入符号搜索

**触发条件**：P1 基线跑通，且 P1 在评测集上因搜索空间爆炸而效率不足。

**核心思路**：这是 Chollet 范式的核心——**神经收窄搜索，符号给确定答案**。

**Files:**
- Modify: [distillation.py](../src/common/L4_1_models/neural/learning/distillation.py)（`SymbolicNeuralAdapter` 增加"程序先验打分"出口，不改核心结构）
- Modify: `src/common/L3_0_base/models_cognitive/thinking/engine.py`（MCTS 的 UCB1 先验项接入神经打分）
- Test: `tests/.../test_neural_guided_search.py`

**动作**：让 `SymbolicNeuralAdapter` 对"下一个原语"输出先验概率 → 作为 MCTS Selection 的先验权重（对齐 `engine.py` 文档中"CognitiveBranchPredictor 为 MCTS 提供先验概率"的既有设计）→ 对比 P1 基线的搜索步数下降幅度。

**验证**：神经引导版 vs P1 纯符号版，在同一评测集上**平均搜索节点数下降 ≥ X%**（X 在评审时定基线）。

#### P2.1 增强版：建立"推理→世界模型模拟→验证→修正"强闭环

**触发条件**：P2 神经引导跑通，且需要提升"长距离逻辑思考"的推理连续性（跨多步不漂移）。

**核心思路**：花青宣称的"长距离逻辑思考"实质是**推理→模拟→验证→修正的闭环连续性**。当前 `DeepThinkingEngine.mcts_plan()` 的 Simulation 阶段设计意图是调用世界模型（见 [engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/models_cognitive/thinking/engine.py) 第 18 行注释），但需确认是否已实装。本阶段将 Simulation 从"简单启发式打分"升级为"调用 `JEPAWorldModel` 或 `ClosedLoopWorldModel` 做真实状态推演"。

**Files:**
- Modify: `src/common/L3_0_base/models_cognitive/thinking/engine.py`（MCTS Simulation 阶段接入世界模型推演）
- Modify: `configs/program_synthesis.yaml`（增加 world_model_simulation 开关与配置）
- Test: `tests/.../test_world_model_simulation.py`

**动作**：将 `mcts_plan()` 的 Simulation 阶段改为调用世界模型做状态转换推演 → 推演结果作为奖励信号回传 → 推理链的每一步都受世界模型物理约束校验 → 避免跨多步推理漂移。

**v1.5 补充（北大 PRA 启发）— 世界模型训练时引入噪声前驱策略**：PRA 的并行 Rollout 近似揭示了一个通用问题——**所有 AR 模型在 teacher-forcing 训练下，训练看干净前缀 vs 推理吃带误差前缀，存在分布不匹配**。天道的世界模型在闭环推演中同样遭遇此问题。本阶段同步对世界模型训练引入**噪声前驱训练**：训练时对前一帧状态加可控噪声/扰动，让世界模型学会从"非完美前驱"出发做状态推演，降低闭环推理时的误差累积。噪声策略（幅度/频率/衰减）通过 `program_synthesis.yaml` 配置。

**Files 追加**:
- Modify: `src/common/L4_1_models/world_model/models/closed/loop/world/model.py`（增加 `noisy_prefix_training` 模式）
- Modify: `configs/program_synthesis.yaml`（增加 `noisy_prefix` 配置段：amplitude/frequency/decay）

**验证**：长链推理（≥5 步）的**结论一致性提升 ≥ Y%**（Y 在评审时定基线）；噪声前驱训练 vs 干净前驱训练，在闭环推演 20 步后**状态漂移量减少 ≥ Z%**（Z 在评审时定基线）。

#### P2.2 增强版：认知矩阵概念级可解释性读出层（Matrix-Lens）

**触发条件**：天盾/天规系统需要更强的内部状态审计能力，或 P2.1 闭环跑通后需要"读得出模型在想什么"来做安全监控。

**核心思路**：Anthropic 的 J-lens 证明了"从模型内部激活中读出可言语化概念"是可行的。天道的主模型 `CognitiveMatrixCore` 是**显式设计的工作台**（而非自发涌现的 J-space），天然有状态通道。本阶段为认知矩阵加一个**概念级解码层（Matrix-Lens）**——把 4D 张量状态映射到可解释的概念语义空间，让天盾/天规能直接读出"模型当前正在想什么概念"。

**概念映射：J-space ↔ 天道**

| J-space 概念 | 天道对应 | 位置 |
|---|---|---|
| 全局工作空间 | `CognitiveMatrixCore` 4D 状态张量 + 波传播 | [matrix/core.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/matrix/core.py) |
| 可言语化表征 | 语言系统脑区（language_system） | [cognitive_matrix_assembly.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/cognitive_matrix_assembly.yaml) |
| 内部推理中间步骤 | `DeepThinkingEngine` MCTS 节点 + 推理链 | [thinking/engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/models_cognitive/thinking/engine.py) |
| 选择性（容量瓶颈） | `DynamicBrainAssembler` 5 级激活 | [dynamic.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py) |
| 自监控 / 反思 | `MetaCognitionLayer.reasoning_with_reflection()` | [meta_cognition/layer.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/cognitive/meta_cognition/layer.py) |
| 对齐审计 | 天盾 / 天规系统 | `src/systems/tiandun/` / `src/systems/tiangui/` |

**天道的独特优势**：Claude 的 J-space 是自发涌现的（事后发现），天道的工作台是**主动设计**的——状态通道、可塑性字典（alpha/beta/gamma/decay）都是显式的。Matrix-Lens 不需要逆向工程黑箱，直接在显式状态上加概念解码即可。

**Files:**
- Create: `src\common\L4_1_models\matrix\concept_decoder.py`（矩阵状态 → 概念语义的解码层，≤500 行，继承基类；物理实装在 common 层）
- Create: `src/whole_brain/core/monitoring/__init__.py`（魂层薄壳重导出，对齐"魂不造零件、只组装"原则，与 P0-1 `whole_brain/core/` 薄壳一致）
- Modify: `src/common/L4_1_models/matrix/core.py`（增加 `get_concept_readout()` 接口，不改核心结构）
- Modify: `configs/model/cognitive/cognitive_matrix_assembly.yaml`（增加 concept_decoder 组件声明）
- Test: `tests/common/L4_1_models/matrix/monitoring/test_concept_decoder.py`

> **路径说明（P1-3 对齐）**：物理实装在 `common/L4_1_models/matrix/monitoring/`（已有目录，含 `hallucination_detection.py`、`knowledge_queries.py`），同时在 `whole_brain/core/monitoring/` 创建薄壳重导出，保持魂层接口完整性。天盾/天规通过 `whole_brain.core.monitoring` 访问，实际代码在 common 层。

**动作**：
1. 定义概念语义空间（从现有认知组件中提取概念词典，可配置）；
2. 训练/构造线性解码矩阵（概念向量 ↔ 状态张量切片的映射）；
3. 在 `CognitiveMatrixCore` 上挂载 `get_concept_readout()` 方法，返回当前活跃概念及其置信度；
4. 天盾/天规可调用此接口做实时安全审计（类比 J-lens 的对齐审计用途）。

**验证**：
- 给定已知概念输入，`get_concept_readout()` 返回的 Top-N 概念**命中率 ≥ Z%**（Z 在评审时定基线）；
- 概念解码延迟 < 单 tick 预算的 10%（不影响主认知循环）。

#### P2.2.1 增强版：免训练概念缓存 + 动态自净化（v1.6）

**触发条件**：免训练小样本学习成为顶会共识方向（信号八）；P2.2 Matrix-Lens 概念解码跑通后，需要降低重复解码开销。

**核心思路**：华哥梳理的第一方向"免训练特征外挂缓存库 + 动态自净化"可直接增强 Matrix-Lens——在概念解码之上加一个**免训练缓存层**：如果某个概念已在缓存中，直接用余弦相似度检索（零计算开销）；未命中才走完整 Matrix-Lens 解码。缓存随任务分布自动净化（低频概念过期、新概念扩容），保持缓存"小而准"。

**流水线**：
```
认知矩阵 4D 状态
    ↓
概念缓存层（新增，免训练，≤200 行）
    ├─ 检索命中 → 直接输出（跳过解码，延迟 < 0.1ms）
    ├─ 检索 miss → 走 Matrix-Lens 解码（原 P2.2 流水线）
    ├─ 动态自净化：低频概念 TTL 过期 + 新概念自动扩容
    └─ 置信度校准：缓存命中 → 提升置信度；miss → 降低
    ↓
Matrix-Lens 概念解码器（P2.2 已有，仅 miss 时触发）
    ↓
天盾/天规审计输出
```

**Files:**
- Create: `src/common/L4_1_models/matrix/monitoring/concept_cache.py` <!-- 历史路径 2026-08-17 死路径治理核查：无对应实现 -->（免训练概念缓存 + 动态自净化，≤200 行，继承基类）
- Modify: `src\common\L4_1_models\matrix\concept_decoder.py`（增加缓存查询入口 `get_cached_concept()`，不改核心结构）
- Modify: `configs/model/cognitive/cognitive_matrix_assembly.yaml`（增加 concept_cache 组件声明）

**验证**：
- 缓存命中率 ≥ X%（X 在评审时定基线，预期稳定后 ≥70%）；
- 缓存命中时延迟 < 0.1ms（vs 完整解码的 N ms）；
- 缓存大小稳定在预算内（自净化机制工作正常，不无限膨胀）。

#### P2.3 增强版：推理通路分离 — 归纳推理 vs 演绎推理

**触发条件**：MIT PNAS 论文证据——人脑的归纳推理和演绎推理走不同神经通路（"多需求网络"只在归纳推理时激活，演绎推理走另一条未知通路）。

**核心思路**：当前 `DeepThinkingEngine` 将 MCTS、CoT、假设验证全部混在一个类里，未区分归纳推理（从例子中找规律）和演绎推理（三段论/逻辑推导）。本阶段在 `thinking/` 下拆出独立的推理器并按任务类型路由。

**Files:**
- Create: `src/common/L3_0_base/models_cognitive/thinking/inductive/__init__.py` <!-- 历史路径 2026-08-17 死路径治理核查：无对应实现 -->（归纳推理器入口）
- Create: `src/common/L3_0_base/models_cognitive/thinking/inductive/reasoner.py` <!-- 历史路径 2026-08-17 死路径治理核查：无对应实现 -->（归纳推理器：世界模型模拟 + MCTS 搜索 + 样例驱动，≤500 行）
- Create: `src/common/L3_0_base/models_cognitive/thinking/deductive/__init__.py` <!-- 历史路径 2026-08-17 死路径治理核查：无对应实现 -->（演绎推理器入口）
- Create: `src/common/L3_0_base/models_cognitive/thinking/deductive/reasoner.py` <!-- 历史路径 2026-08-17 死路径治理核查：无对应实现 -->（演绎推理器：符号规则推导 + BFS + 三段论验证，≤500 行）
- Create: `src\common\L5_2_services\search\intent\router.py`（推理路由器：识别任务性质→分发到归纳/演绎通路，≤300 行）
- Modify: `configs/program_synthesis.yaml`（增加 reasoning_router 配置）

**动作**：
1. 在 `thinking/` 下按金字塔沉积式创建 `inductive/` 和 `deductive/` 子目录；
2. 实现 `InductiveReasoner`（归纳推理器）：从少量例子中找隐藏规则 → 世界模型验证 → 推广（类似 MIT 实验中的"数字序列找规律"任务）；
3. 实现 `DeductiveReasoner`（演绎推理器）：符号规则 + 三段论推导 + BFS 搜索空间；
4. 实现 `ReasoningRouter`（推理路由器）：根据任务特征（是否有样例？是否有明确规则？）自动分发到对应推理器；
5. 保持 `DeepThinkingEngine` 作为统一入口，内部委托给路由 + 分推理器。

**验证**：
- 归纳推理器在"数字序列找规则"类任务上通过率 ≥ W%（W 在评审时定基线）；
- 演绎推理器在三段论验证类任务上通过率 ≥ 100%（确定性问题）；
- 路由器分发准确率 ≥ 95%（人工标注 50 个混合任务做 ground truth）。

#### P2.4 增强版：非语言推理模式 — "失语症测试"

**触发条件**：MIT PNAS 论文证据——失语症患者推理能力完好，且语言网络在推理时无激活。天道推理链路的默认 fallback 链 `ollama→local→stub` 在 local model 不可用时**回退到外部 LLM**，这与"推理不依赖语言"的证据矛盾。

**核心思路**：在 `reasoner_factory.py` 中新增 `non_linguistic` 推理模式，该模式下**完全禁止 fallback 到 OllamaReasoner**，强制使用纯符号推理（MCTS + 世界模型 + 符号搜索）。作为天道的"失语症测试"——验证在语言系统完全不可用时仍能正常推理。

**Files:**
- Modify: `src/common/L4_0_engines/agents/reasoners/reasoner_factory.py`（增加 non_linguistic 模式，禁止语言 fallback）
- Modify: `configs/model/reasoner.yaml`（增加 non_linguistic 模式配置项）
- Test: `tests/systems/tiandao/L4_0_engines/agents/reasoners/test_non_linguistic.py`

**动作**：
1. 在 `reasoner_factory.py` 中新增推理模式枚举 `NON_LINGUISTIC`；
2. 此模式下 `resolve_reasoner()` 返回 `LocalModelReasoner`（自研模型）若不可用则返回 `StubReasoner`，**禁止 fallback 到 `OllamaReasoner`**；
3. 为 `StubReasoner` 补充最小符号推理能力（BFS + 规则匹配），确保非语言模式下仍有最基本推理；
4. 配置项 `reasoning_mode: non_linguistic` 可全局或按任务切换。

**v1.5 补充（北大 PRA 启发）— 非语言表征质量线性探测**：PRA 证明端到端 pixel-space 表征同时服务生成和理解，类比其 ImageNet linear probing（68.80% top-1），为非语言推理模式增加**表征质量验证**：在认知矩阵的状态切片上设计线性探测任务——给定非语言推理时的内部状态片段，预测其对应的语义类别/规则类型——量化非语言表征的可区分性。若探测准确率显著低于语言模式，说明非语言表征本身信息密度不足，需要增强。

**Files 追加**:
- Create: `tests/systems/tiandao/L4_0_engines/agents/reasoners/test_non_linguistic_representation_quality.py`（线性探测任务）

**验证**：
- 非语言模式下运行 MIT 类推理任务（数字序列找规律、图案矩阵补全、三段论），通过率与语言模式**无显著差异**（p > 0.05）；
- 验证 `OllamaReasoner` 在非语言模式下**零调用**（日志审计）；
- 非语言表征的线性探测准确率 ≥ 语言模式的 90%（若差距过大，触发表征增强）。

---

#### P2.5 增强版：全局认知刚度调制器（无明慢变量）

**触发条件**：信号九（独立研究者全脑架构）指出全局认知刚度调制是"全脑振荡产生的前提条件"；信号十一（VideoChat3）提供工程证据——三状态流式感知（Silence/Standby/Response）是连续无明变量的离散实现，自适应策略 F1=35.5 > 固定高分辨率 30.5，视觉预算仅 30.2%；P2.3 归纳/演绎分离跑通后，需要统一调节全系统模块的固着—开放程度。

**核心思路**：引入一个 0.05~0.95 的浮点慢变量 `avidya`（无明），不直接控制任何模块的输出，而是作为**全局衰减系数**作用于所有模块的 learning rate、exploration noise、plasticity decay——高无明时系统更固着于既有模式（保守），低无明时系统更开放（探索）。这是一个**跨模块的全局调制信号**，通过信息素场（或 wiring_groups）广播到所有脑区。

> **工程证据（信号十一 VideoChat3）**：VideoChat3 的三状态流式感知是本方案的离散近似：
> - `</Silence>` = 高无明（0.80~0.95）：固着于"无关"判断，最低资源消耗
> - `</Standby>` = 中无明（0.20~0.50）：检测到线索，平衡探索与利用
> - `</Response>` = 低无明（0.05~0.20）：开放响应，完成后回到保守
>
> 实验证明：动态调制比全量处理更高效（F1 35.5 > 固定高分辨率 30.5，预算仅 30.2%）。这直接支撑"无明慢变量优于固定资源分配"的核心假设。

**物理意义映射**：

| 无明值 | 认知状态 | 系统行为 |
|--------|---------|---------|
| 0.05~0.20 | 高度开放/探索 | plasticity decay 极低、exploration noise 大、快速学习新概念 |
| 0.20~0.50 | 正常学习 | 平衡探索与利用 |
| 0.50~0.80 | 保守/惯性 | plasticity decay 加速、优先使用已有模式、抗拒新概念 |
| 0.80~0.95 | 高度固着 | 几乎不更新参数、纯检索复用、应急保守模式 |

**无明慢变量的动态调节**：
- 任务不匹配度持续升高 → 无明降低（需要更开放）；
- 任务表现稳定/准确率高 → 无明缓慢升高（维持稳定）；
- 检测到异常/危险信号 → 无明快速升高（紧急保守锁定）；
- 用户主动切换模式 → 无明跟随预设模式值。

**Files:**
- Create: `src/common/L3_0_base/models_cognitive/avidya/modulator.py`（无明慢变量调制器，≤300 行，继承基类）
- Modify: `configs/model/cognitive/cognitive_matrix_assembly.yaml`（增加 avidya 全局调制器声明）
- Modify: `src/common/L4_1_models/matrix/core.py`（增加 `set_avidya()` / `get_avidya()` 接口，接入波传播的衰减系数）
- Test: `tests/common/L3_0_base/models_cognitive/avidya/test_modulator.py`

**动作**：
1. 实现 `AvidyaModulator` 类：维护 0.05~0.95 浮点状态 + 慢变量更新规则（指数滑动平均，变化率 < 0.01/tick）；
2. 将 avidya 值接入 CognitiveMatrixCore 的波传播衰减系数；
3. 接入 plasticity 字典（alpha/beta/gamma/decay）的全局缩放；
4. 实现自动调节逻辑（基于任务不匹配度和表现稳定性）和手动设置接口；
5. 记录 avidya 时间序列日志供分析。

**验证**：
- avidya 值在正常任务流下在 0.20~0.80 间平滑波动；
- 高无明模式下 plasticity decay 显著加速（参数变化幅度降低 ≥ 50%）；
- 低无明模式下新概念学习速度提升 ≥ 30%；
- avidya 变化率始终 < 0.01/tick（"慢变量"约束，无剧烈跳变）。

#### P2.6 增强版：UAC 四级安全控制模型

**触发条件**：信号九（独立研究者全脑架构）指出分级安全控制是"世界大脑"的必备组件；P2.1 世界模型闭环跑通后，系统具备了对外部设备的潜在控制能力，需要分级安全授权。

**核心思路**：在天盾/天规系统中引入四级安全控制模型，按操作风险自动分级授权。低风险操作静默执行，高风险操作需用户确认甚至理由说明。紧急模式（安全威胁）全自动执行不等待。

**操作风险分级（对齐信号九 UAC）**：

| 级别 | 操作类型 | 授权方式 | 天道示例 |
|------|---------|---------|---------|
| 级别 0 | 只读查询 | 静默执行 | 查询知识库、查询设备状态、读取日志 |
| 级别 1 | 低风险操作 | 通知后执行 | 开关灯、调空调、播放音乐、读写本地文件 |
| 级别 2 | 高风险操作 | 需用户确认 | 删除文件、网络请求、启动外部进程、修改配置 |
| 级别 3 | 危险操作 | 需确认 + 理由说明 | 自编程生成模块、删除设备注册、修改安全级别、系统级操作 |
| 紧急模式 | 安全威胁 | 全自动执行 | 检测到异常进程、资源耗尽、安全入侵 |

**与 MCP 设备操控的集成**（信号五 ABot-World + 信号九 UAC）：
- ABot-World 集成计划中 Phase 3 的物理设备控制必须经过 UAC 安全模型；
- 每个 MCP 设备在注册时声明其操作的风险级别；
- 未经 UAC 授权的 MCP 调用直接被天盾拦截。

**Files:**
- Create: `src/systems/tiandun/uac/__init__.py`（UAC 安全模型入口）
- Create: `src/systems/tiandun/uac/controller.py`（四级授权控制器，≤400 行，继承天盾基类）
- Create: `src/systems/tiandun/uac/policy.yaml`（操作→级别映射表，可配置）
- Modify: `src/systems/tiandun/__init__.py`（导出 UAC 接口）
- Test: `tests/systems/tiandun/uac/test_controller.py`

**动作**：
1. 在 `src/systems/tiandun/uac/` 下创建 UAC 子模块（金字塔沉积式，非新建系统）；
2. 实现 `UACController` 类：接收操作请求 → 查 policy.yaml 定级 → 按级别执行授权流程（静默/通知/确认/确认+理由）；
3. 实现紧急模式：监控关键安全指标（CPU/内存/磁盘/网络异常），触发后全自动执行预设应急操作；
4. 与 MCP 设备操控集成：所有 MCP 调用经 UAC 审核；
5. 所有 UAC 决策记录日志供审计。

**验证**：
- 级别 0/1 操作延迟 < 10ms（不阻塞正常流程）；
- 级别 2/3 操作正确触发用户确认流程（不绕过）；
- 紧急模式下自动执行应急操作且日志完整；
- policy.yaml 可热更新（不重启系统即可调整操作分级）。

#### P2.7 增强版：Harness 自进化闭环

**触发条件**：信号十（Self-Harness）证明"不改模型、只改 Harness"可获得 104% 提升；P2.6 UAC 四级安全跑通后，系统具备了 Harness 改进的安全门控能力，需补全回归测试闭环。

**核心思路**：借鉴 Self-Harness 的三步闭环——在系统层引入 Harness 自进化机制，让天道从失败轨迹中挖出弱点、提出有边界的 Harness 改进、通过回归测试验证后采纳。

**三步闭环对齐 Self-Harness**：

| Self-Harness 步骤 | 天道实现 | 说明 |
|------------------|---------|------|
| Weakness Mining | `ReflectionEngine`（L3/L4）+ M1 状态指纹 | 聚合失败轨迹，识别可复用的失败模式（循环、超时、产物缺失） |
| Harness Proposal | `GodelSelfUpdater`（研究目录待集成）+ 模型特异性模板 | 针对 Qwen/MiniMax/GLM 不同弱点，提出差异化 Harness edit |
| Proposal Validation | UAC 四级安全（级别 3：确认+理由）+ 回归测试门控 | held-in 提升且 held-out 不退化 → 采纳；否则拒绝 |

**Harness 组件的天道落点**：

| Harness 组件 | 天道落点 | 改进入口 |
|-------------|---------|---------|
| 系统提示词 | 天规 `Tiangui` | 提示词模板库（按模型后端版本化管理） |
| 工具使用规则 | 天机 `Tianji` | 工具调用策略（失败恢复、产物验证） |
| 验证器 | 天盾 `Tiandun` | UAC 四级安全 + 回归测试框架 |
| 运行时控制 | 圆桌协议 + AgentRuntime | 任务调度策略（探索→实现切换时机） |

**模型特异性 Harness 改进**（对齐 Self-Harness 观察到的三种模型弱点）：

| 模型后端 | 典型弱点 | Harness 改进策略 |
|---------|---------|-----------------|
| Qwen 系列 | 工具失败后陷入循环 | 循环检测（M2 边界检测）+ 失败后产物恢复 + 避免重复命令 |
| MiniMax 系列 | 找到线索后迟迟不交付 | 产物驱动提醒（先创建初始产物）+ 探索时长阈值 |
| GLM 系列 | Shell 状态和切换时机 | 环境变量跨命令确认 + 探索→实现切换策略 |

**Files:**
- Create: `src/systems/tiandun/harness/__init__.py`（Harness 自进化入口）
- Create: `src/systems/tiandun/harness/weakness_miner.py`（失败轨迹聚合器，≤300 行，继承天盾基类）
- Create: `src/systems/tiandun/harness/proposer.py`（Harness 提案生成器，≤400 行，按模型后端差异化）
- Create: `src/systems/tiandun/harness/validator.py`（回归测试门控，≤300 行，与 UAC 集成）
- Create: `configs/harness_templates/`（模型特异性 Harness 模板库，YAML 格式）
- Modify: `src/systems/tiandun/__init__.py`（导出 Harness 自进化接口）
- Test: `tests/systems/tiandun/harness/`

**动作**：
1. 实现 `WeaknessMiner`：从 `ReflectionEngine` 聚合失败轨迹，识别可复用模式（循环/超时/产物缺失/状态不一致）；
2. 实现 `HarnessProposer`：针对不同模型后端生成差异化 Harness edit（提示词调整、工具调用策略、验证规则）；
3. 实现 `ProposalValidator`：回归测试框架（held-in/held-out split），验证改进是否真的带来收益；
4. 与 UAC 四级安全集成：Harness 改进需经过级别 3（确认+理由说明）+ 回归测试通过；
5. 建立 Harness 版本管理：每次改进记录 commit hash、模型后端、提升幅度、回归测试结果，支持回退。

**验证**：
- Weakness Mining 能从失败轨迹中识别出循环/超时/产物缺失三种模式（准确率 > 80%）；
- Harness Proposal 生成的 edit 与模型弱点匹配（Qwen→循环检测，MiniMax→产物驱动，GLM→状态确认）；
- Proposal Validation 正确拒绝无效改进（held-in 提升但 held-out 退化 > 5% → 拒绝）；
- Harness 改进经 UAC 级别 3 确认（不绕过安全门控）；
- 终端任务 held-out 提升可观测（对标 Self-Harness 的 104%/28%/24%）。

---

### P3（泛化锚点）：引入 ARC-like 内部评测

**触发条件**：需要量化"天道在没见过的新任务上的泛化"，或对外汇报需对标 0.51% vs 100%。

**Files:**
- Create: `configs/eval/generalization_arc_like.yaml`（评测任务集声明）
- Modify: [reasoner.yaml](../configs/reasoner.yaml)（挂载评测链路）
- Create: `tests/eval/test_generalization.py`

**动作**：构造一批小型"首见即通关"的抽象任务（避开机械记忆），把 P1/P2 的程序合成能力挂到评测链路，产出**天道自身的泛化分数曲线**，直接对标文章基准。

**说明**：这是**度量工具**而非新系统，符合规则 I（不升级为独立系统）。

---

## 五、风险与回退

| 风险 | 说明 | 缓解 / 回退 |
|------|------|-----------|
| 过早重注 | 符号 vs 连接主义之争数十年未定论，Chollet"不可避免"缺时间表 | 触发式推进；P1/P2/P3 各自可停在原地不影响主线 |
| 搜索空间爆炸 | 纯符号程序搜索组合爆炸 | P2 神经引导剪枝；`program_synthesis.yaml` 限定原语数与深度预算 |
| 违反架构规则 | 冲动新建 `program_synthesis` 系统 | 强制走规则 A/I：只扩展 `DeepThinkingEngine` |
| 迁移缺口放大 | P0 未清就加组件，归属混乱 | P0 为硬前置，未完成不进 P1 |
| 双押被稀释 | 同时押 Chollet + Saund 导致两头都不深 | 用评测分数（P3）做客观仲裁，数据驱动决定加注方向 |

**总回退策略**：任一阶段失败或趋势证伪，均可**停在当前阶段**，已交付部分（DSL 原语、程序搜索、评测）作为独立能力保留，不污染主认知回路。

---

## 六、度量与验证命令

```bash
# 架构合规（每阶段必跑）
python scripts/verify_integration.py
python -m py_compile <改动文件>
python scripts/check_orphan_classes.py --layer 3
python scripts/check_duplicate_signatures.py
python scripts/check_directory_redundancy.py --strict

# 功能查重（P1 动工前）
python scripts/check_function_mapping.py -q "program synthesis"
python scripts/check_function_mapping.py -q "程序合成"
```

**关键指标**：
1. 程序合成基线通过率（P1）；
2. 神经引导后平均搜索节点数下降幅度（P2）；
3. 长链推理结论一致性提升（P2.1）；
4. 噪声前驱训练后闭环推演状态漂移量减少（P2.1，v1.5）；
5. 概念级解码命中率（P2.2，Matrix-Lens）；
6. 免训练缓存命中率 + 延迟（P2.2.1，v1.6，≥70%，<0.1ms）；
7. 归纳/演绎路由器分发准确率（P2.3，≥95%）；
8. 非语言推理模式通过率 vs 语言模式无显著差异（P2.4，失语症测试）；
9. 非语言表征线性探测准确率（P2.4，v1.5，≥语言模式的 90%）；
10. ARC-like 泛化分数（P3，对标 0.51% vs 100%）；
11. 无明慢变量平滑度 + 高低无明模式下的 plasticity 变化幅度（P2.5，v1.7，变化率<0.01/tick，高无明参数变化降≥50%，低无明学习速度提升≥30%）；
12. UAC 安全模型分级授权延迟 + 紧急模式触发覆盖率（P2.6，v1.7，级别0/1延迟<10ms，紧急模式100%触发）；
13. Weakness Mining 失败模式识别准确率（P2.7，v1.8，>80%）；
14. Harness Proposal 模型特异性匹配率（P2.7，v1.8，Qwen→循环检测，MiniMax→产物驱动，GLM→状态确认）；
15. Proposal Validation 无效改进拒绝率（P2.7，v1.8，held-in提升但held-out退化>5% → 拒绝）；
16. Harness 改进 UAC 级别3确认通过率（P2.7，v1.8，不绕过安全门控）；
17. 终端任务 held-out 提升幅度（P2.7，v1.8，对标 Self-Harness 的 104%/28%/24%）。

---

## 七、触发—决策树（预案核心）

```
监测外部趋势 + 内部需求
│
├─ 仅关注、无投入需求 ────────────→ 停在"共识基线"（本文档第一/二章）
│
├─ 决定主动布局 / 趋势获更多实证 ──→ 执行 P0（前置）→ P1（MCTS 搜程序）
│                                     │
│                                     ├─ P1 效率不足（搜索爆炸）→ P2（神经引导剪枝）
│                                     │       │
│                                     │       ├─ P2 后推理漂移（长链不一致）→ P2.1（世界模型强闭环）
│                                     │       │
│                                     │       ├─ 需内部状态审计 / 安全监控 ─→ P2.2（Matrix-Lens 概念解码）
│                                     │       │       │
│                                     │       │       └─ 需降低重复解码开销 ──→ P2.2.1（免训练概念缓存/自净化）
│                                     │       │
│                                     │       ├─ 需区分归纳/演绎推理通路 ──→ P2.3（推理通路分离）
│                                     │       │
│                                     │       ├─ 需验证"推理不依赖语言" ──→ P2.4（非语言推理模式/失语症测试）
│                                     │       │
│                                     │       ├─ 需全局认知刚度调制 ──→ P2.5（无明慢变量）
│                                     │       │
│                                     │       └─ 需分级安全控制 ──→ P2.6（UAC 四级安全模型）
│                                     │
│                                     │       └─ 需 Harness 自进化闭环 ──→ P2.7（Weakness Mining → Proposal → Validation）
│                                     │
│                                     └─ 需量化泛化 / 对外汇报 → P3（ARC-like 评测）
│
└─ 趋势证伪（scaling 重新领先）─────→ 冻结 P1+，保留已交付能力，回归主线
```

---

## 八、版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.9 | 2026-07-14 | 补入第十一条外部信号 — VideoChat3 三状态流式感知（感知层动态调制证据），I3D-ViT 时空压缩 16 倍 + Silence/Standby/Response 三状态闭环 = P2.5 无明慢变量的离散工程实现，自适应策略 F1=35.5 > 固定高分辨率 30.5，视觉预算仅 30.2%，4B+25M 样本竞争力；更新 P2.5 触发条件和工程证据引用；更新 0.2 节（十条→十一条，九维度→十维度，增加"重感知轻推理"）；十一条信号统一指向"感知端动态调制比全量处理更高效"，证据链完整闭合 |
| v1.8 | 2026-07-14 | 补入第十条外部信号 — 上海 AI Lab Self-Harness（系统层优化证据），不换模型只改 Harness 可获 104% 提升（Qwen3.5），三步闭环（Weakness Mining → Harness Proposal → Proposal Validation）；新增 P2.7 阶段 — Harness 自进化闭环（失败轨迹聚合器/提案生成器/回归测试门控），模型特异性改进（Qwen→循环检测，MiniMax→产物驱动，GLM→状态确认），与 UAC 四级安全集成；更新 0.2 节（九条→十条，五个缺口→七个缺口，新增 Harness 自进化闭环和模型特异性 Harness）；更新决策树（P2 分支新增 P2.7）；关键指标从 12→17 项（新增 Weakness Mining 准确率/Proposal 匹配率/Validation 拒绝率/UAC 确认率/held-out 提升幅度）；十条信号统一指向"模型能力只是一部分，外层控制策略同样可以搜索、验证、迭代" |
| v1.7 | 2026-07-14 | 补入第九条外部信号 — 独立研究者提出完全正交于 Transformer 的全脑 AGI 架构（架构互补证据），含 52 脑区信息素总线广播（Flux）、浮点动力场（无离散 token）、三自闭环（自感知/自适应/自编程）、核心大脑/世界大脑分离、UAC 四级安全模型；与天道高度共振（魂/体分离、CognitiveMatrixCore 连续状态、左脑本地推理），发现两个关键缺口（缺失无明慢变量全局认知刚度调制器、缺失 UAC 四级分级安全控制）；新增 P2.5 阶段——无明慢变量（0.05~0.95 浮点数调节全系统衰减系数和 reaction amplitude，高无明固着/低无明开放，变化率<0.01/tick）；新增 P2.6 阶段——UAC 四级安全控制模型（级别 0 静默执行→级别 3 确认+理由，紧急模式全自动）；更新 0.2 节（九条→九个信号，八维度，五个缺口）；更新决策树（P2 分支新增 P2.5/P2.6）；关键指标从 10→12 项（新增无明平滑度+变化幅度、UAC 延迟+覆盖率）；九条信号统一指向"AGI 的本质是架构创新，不是算力堆叠" |
| v1.6 | 2026-07-13 | 补入第八条外部信号 — "发论文的华哥"梳理免训练小样本学习三大 SCI 占坑方向（方向共识信号），核心精神"零梯度、零参数更新、纯矩阵运算代替算力"；方向 2/3 已被覆盖、方向 1（特征缓存+自净化）为 P2.2 提供轻量级增强；新增 P2.2.1 阶段——免训练概念缓存 + 动态自净化（检索命中→跳过解码/零延迟，miss→走完整解码，TTL 自净化）；更新 0.2/统一指向（七条→八条，六维度→七维度）；更新决策树（P2.2 分支下新增 P2.2.1）；关键指标从 9→10 项（新增缓存命中率+延迟）；八条信号从"缩小规模"延伸到"不要规模" |
| v1.5 | 2026-07-13 | 补入第七条外部信号 — 北大 PRA（Parallel Rollout Approximation）135M 模型反超 1.9B FARMER（FID 2.58 vs 3.60，参数量 1/14），511M PRA-Large 达 FID 1.94 pixel-space AR 新 SOTA；诊断为两个瓶颈（高维预测 + 训练推理分布不匹配）两个解法（低维中间态 + 并行 Rollout 近似）；关键洞察：pixel-space 表征同时服务生成与理解（linear probing 68.80%），与 MIT PNAS "语言不是唯一表征载体"跨模态呼应；P2.1 追加噪声前驱训练策略（对世界模型训练时输入加噪声模拟推理分布，降低闭环推演误差累积）；P2.4 追加表征质量线性探测（类比 PRA ImageNet linear probing）；0.2 节从六条→七条、五维度→六维度；关键指标从 7→9 项（新增状态漂移量、非语言表征探测准确率）；七条信号统一指向增加"参数规模回报亚线性，算法 > 规模；训练-推理分布对齐是 AR 通用瓶颈" |
| v1.4 | 2026-07-13 | 补入第五、六条外部信号——信号五：高德 ABot-World 5B 模型 + RTX 5090 跑通实时交互世界推演（工程落地证据），核心技术为因果注意力 + 相对 RoPE + FP8 量化，19GB 显存/16FPS/1.2s 延迟；信号六：MIT McGovern 实验室 PNAS 论文发现人脑推理不依赖语言网络（神经科学证据），失语症患者推理完好 + fMRI 显示语言网络在归纳和演绎推理中均无激活，语言网络仅占灰质不到 4%，杨立昆转发力挺；新增 MIT ↔ 天道架构对照表（6 项精确对齐，天道用 AGENT_RULES 规则 I 预判了 PNAS 结论）；新增 P2.3 阶段——推理通路分离（inductive/deductive/reasoning_router，金字塔沉积式）；新增 P2.4 阶段——非语言推理模式/失语症测试（禁止 OllamaReasoner fallback，纯符号推理）；更新 0.2 节从"单一缺口"扩展为"三个关键缺口"；更新派系定位（新增 MIT Fedorenko 维度）；更新决策树（P2 分支下新增 P2.3/P2.4 触发路径）；关键指标从 5 项增至 7 项；六条信号统一指向"语言是智能的接口，不是智能本身" |
| v1.3 | 2026-07-07 | 补入第四条外部信号 — Anthropic 论文《Verbalizable Representations Form a Global Workspace in Language Models》发现 Claude 内部存在 J-space 全局工作空间（五大功能属性：可报告/可控调制/内部推理/灵活泛化/选择性），J-lens 雅各比透镜技术，对齐审计与反事实反思训练应用；新增 J-space ↔ 天道概念映射表，指出天道显式工作台架构（CognitiveMatrixCore + DynamicBrainAssembler）与全局工作空间理论天然对齐且有主动设计优势；新增 P2.2 阶段 — 认知矩阵概念级可解释性读出层（Matrix-Lens），为天盾/天规提供内部状态概念解码能力；更新决策树，P2 分支下新增 P2.2 触发路径；关键指标增加至 5 项；四条信号统一指向"显式工作台 + 底层自动加工"双层架构收敛 |
| v1.2 | 2026-07-07 | 补入第三条外部信号 — 个人开发者花青 FlowerBlue 宣称自研 AGI 具备"长距离逻辑思考"能力（方向路标信号）；新增 P2.1 增强版 — 建立"推理→世界模型模拟→验证→修正"强闭环，将 MCTS Simulation 阶段从启发式打分升级为调用 `JEPAWorldModel`/`ClosedLoopWorldModel` 做真实状态推演，解决跨多步推理漂移；更新决策树，P2 分支下新增 P2.1 触发路径；三条信号统一指向"世界模型 + 符号推理/程序合成"为主方向 |
| v1.1 | 2026-07-06 | 补入第二条外部信号 — Diogo Almeida《Scaling Laws, Honestly》曝 2020 原始 Scaling Law 论文三个实验设计 bug（统一 token 量 / 余弦衰减归零 / 固定 token 无边界外推）+ Chinchilla 反证 + DeepMind Dieleman 背书；将 Chollet 信号标注为"外部表现证据"、Scaling bug 标注为"内部机理证据"，双重佐证核心假设；补充标题党甄别（"万亿算力全白烧"系夸大，缩放仍有效仅配比错误） |
| v1.0 | 2026-07-05 | 初始版本 — 基于 Chollet「深度学习引导的程序合成」判断与天道现状调研，形成对齐度评估、核心缺口诊断（缺程序合成）、四阶段触发式应对方案（P0 前置迁移 / P1 MCTS 搜程序 / P2 神经引导 / P3 ARC-like 评测）、风险回退与决策树 |

---

**一句话总结**：十一条外部信号从理论到脑科学到方向共识到架构实现到系统层自进化到感知层动态调制构成完整证据链——**语言是智能的接口，不是智能本身；参数规模回报亚线性，算法 > 规模；训练-推理分布对齐是 AR 通用瓶颈；免训练（零梯度/零参数更新/纯矩阵运算）正在从边缘变成主流；全脑模块化 + 核心/世界大脑分离 + 分级安全控制 + Harness 自进化 + 重感知轻推理 + 动态调制固着-开放是 AGI 架构共识；模型能力只是一部分，外层控制策略同样可以搜索、验证、迭代；感知端动态调制比全量处理更高效**。天道已用工程纪律（规则 I）预判顶级神经科学期刊（PNAS）的结论，且架构（魂/体分离、CognitiveMatrixCore 连续状态）与独立研究者的全脑方案从不同路径收敛到同一模式。唯独缺"程序合成""归纳/演绎分离""非语言推理模式""无明慢变量""分级安全控制""Harness 自进化闭环""模型特异性 Harness"七个能力。本预案主张**扩展 `DeepThinkingEngine` 的 MCTS 从搜动作到搜程序**、**分离归纳与演绎推理通路**、**增加非语言推理模式**、**世界模型噪声前驱训练**、**Matrix-Lens 免训练概念缓存**、**无明慢变量全局调制**、**UAC 四级安全控制**、**Harness 自进化闭环**（而非新建系统），以触发式分阶段推进，随时可停、可回退。

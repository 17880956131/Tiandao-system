# P1044 实测篇二：RSI 方法论 / 国内语料深挖 / RealTalk-CN 自然意图 / MEI 表演类反讽全量实测

> 文档编号：P1044B（自 [P1044 主篇](./P1044_多模态意图理解架构_意图算法构建验证测试_20261121.md) 规则 G 拆分出的实测姊妹篇；不重复分配新 P 编号，规则 M）
> 拆分说明（规则 G，2026-11-24）：本篇由原 P1044 文件 §16–§19 拆出，全部实测数字、规则 Q 事实/推断/未实现区分与节内溯源注记沿用原文，未改写结论；章节编号沿用原 P1044 全文编号。
> 溯源标注（规则 U）：作者（需求方）= 项目所有者（用户）；生成主体 = AI 助手（Doubao），AI 代理生成；模型版本 = 不编造具体模型名（以各节注记加载的实际模型为准）；各节具体工具来源 / 生成日期 / 内存口径见节首溯源 blockquote。
> 边界沿用主篇：副语言编码器 / 跨模态矛盾检测 / 情境状态 / 意图闸门当前均未落地，系统停在感知表征层，不宣称已具备意图理解。

## 篇章指针

- 主篇（架构设计 / 概念分析 / 落地形态 / 参考来源）：[P1044 多模态意图理解架构专项](./P1044_多模态意图理解架构_意图算法构建验证测试_20261121.md)
- 实测篇二：[RSI 方法论 / 语料深挖 / RealTalk-CN / MEI 实测](./P1044_实测篇二_RSI方法论语料深挖RealTalk与MEI实测_20261122.md)
- 实测篇三：[IUDvPP 锚点 / 真人三类语气 / NVSpeech 核查](./P1044_实测篇三_IUDvPP锚点真人三类语气与NVSpeech核查_20261123.md)
- 配套清单：[P1045 公开论文与开源项目参考清单](./P1045_多模态意图理解公开论文与开源项目参考清单_20261123.md)

---

## 16. 引入 RSI 前沿预训练方法论：评测纪律补强与可验证反馈闭环设计（2026-11-22）

> 溯源（规则 U）：AI 助手（Doubao）代理生成，2026-11-22；一手来源 arXiv:2611.10719v1（摘要页 + HTML 正文，本机直连可达、已核实）；二手来源为用户上传的 2026-11-19 中文解读截图。区分事实、推断与未实现，不编造模型名、版本与数字。

### 16.1 论文核实情况（事实）

- 一手已核实：标题《No Second Run: Does RSI Stop at Frontier Pre-training?》，arXiv:2611.10719，2026-11-07 提交，59 位作者（含 Pengfei Liu、Xipeng Qiu、Yu Qiao 等）。摘要确认：首个把 RSI 应用于从零开始的完整前沿预训练并详细报告；产物 801-30B-A3B-Base（30B-A3B MoE，11.8T tokens，三个月，新团队）；轻量 SFT 仅用于探测后训练空间，**摘要原文为"6B tokens, no RL"**。
- 二手待区分：截图是 2026-11-19 的中文解读（含 Table 9 智能体分数），其中"6.33B tokens""Tiny-SFT 无多种子重复"等更细表述来自该解读；本次抓取的一手摘要只写"6B"，**6.33B 这一精确值未在已核实的一手文本中独立确认**，引用时标注。
- 方法论原则已在一手 HTML 正文核实（16.2），非仅依赖截图。

### 16.2 RSI 方法论原则（一手核实，事实）

- 操作定义四步：**Propose（提出候选变更/假设）→ Run（训练/展开/执行以产生证据）→ Measure（对照替代人类判断的信号打分）→ Update（折叠为持久变更；递归时还修订产生变更的机制本身）**。
- 两个前提：①廉价、可重复的迭代；②与真实目标对齐的可靠信号。无外部信号则无可靠改进；信号弱/错位会退化为自我确认错误、模型坍缩、框架锁定。
- 验证层级：从形式验证器（最强）到模型内在自我评估（最弱）；弱信号不得单独驱动更新。
- 前沿预训练打破两个前提（单次运行数月不可重复、目标"后训练空间"无法从单一分数读出、改进对象是生产系统/组织而非模型），故不套用端到端单环，而**分解为三类六种可闭合小闭环**：①调试闭环（基础设施/数据调试，异常驱动，Measure 问"异常是否消失"，记录被排除的负结果）；②空间闭环（配方闭环，以 tiny-SFT、学习能力曲线、max-over-protocols 估计后训练空间，每项目仅闭合少数几次）；③经验→度量闭环（分类器开发/站点发现/抓取覆盖，把凭感觉的判断变成有评测集、可比较的度量）。
- 共享上下文基础设施 = 组织记忆：整合逐层 loss、逐模块梯度范数、专家负载均衡、超参变更、数据混合编辑、基础设施 diff、检查点评测，**保留负结果及其原因**；瓶颈是机构记忆，Update 在此持久化、递归在此发生。

### 16.3 可验证反馈闭环机制设计（本项目映射，未实现）

> 性质：机制设计/契约，不是已实现功能。当前无意图判定闸门、无在役行为、无在线学习；S1 网络分析是离线监督分类，不构成闭环。

| RSI 步骤 | 本项目落地位置 | 内容 |
|---|---|---|
| Propose | 意图判定闸门（第 5.1 节契约） | 输出 intent_label + confidence + evidence_channels；证据不足出 AMBIGUOUS |
| Run | L5 IntegrationOrchestrator 编排 | 按意图选可逆/低代价 action 执行，行为可观测、可回滚 |
| Measure | 外部确定性结果 + 验证层级 | 采集 outcome_success，强信号 formal/external 优先，self_assessment 降权 |
| Update | 共享上下文 + 分层更新 | 由"下游行为对错"驱动而非训练 loss；负结果 ruled_out 保留原因 |

- 反馈变量机器可读契约：`C:\Users\17880\Desktop\Tiandao-system\tmp\rsi\feedback_contract.schema.json`，含 intent_*、action_id/action_reversible/action_cost、outcome_success/outcome_signal_type/outcome_latency_ms/false_positive_flag、weight_update_allowed、update_disposition、ruled_out_reason。
- 闸门归属（规则 Y，机械/景观分层）：
  - **机械层（钢印，配置化、人工审批）**：意图类别集合、行为目录、意图-行为映射、成功判据函数、置信度阈值、AMBIGUOUS 触发、"可逆行为优先"约束；修订走配置/规则审批，禁止权重自由改写（对应论文 humans approve the fix）。
  - **景观层（权重，可学、可回滚）**：副语言编码器/融合/通道权重；只有 formal/external 反馈批量积累、通过第 6 节达标判据且在规则 W 内存闸门内，才进 WholeBrainTrainingEngine 统一离线更新；**禁止单条反馈在线改权重**。
  - 信号强度闸门：self_assessment 仅作探索，不能自我确认驱动更新。
- 已落 tmp 干跑验证器 `tmp\rsi\dry_run_feedback.py` 并实测通过：合法记录接受、弱信号标记权重更新被拒、ruled_out 缺原因被拒（ALL GATE CHECKS PASSED）；仅验证契约，不执行真实行为、不碰权重。

### 16.4 评测纪律补强：多种子结果（20 seeds，mean±std + bootstrap CI，事实）

- 方法：seeds 0..19，复用 feats.npz 不重提特征；同条件基线 majority/chance(1/k)/text-only 在相同折与种子下计算；std（分类器/划分随机性）与 CI（OOF 重采样）分列、不混淆。
- 关键修正（基于分布而非单点）：

| 任务 | 音频质心 UAR（随机折 mean±std [CI]） | 多种子判定 |
|---|---|---|
| MUStARD 反讽（chance 0.5） | 0.662±0.030 [0.546, 0.772] | 质心 20/20 赢多数类、CI 下限 0.546 > 0.5：弱-中等可重复信号；audio LR CI 下限 0.482 贴近机会 |
| MELD 情绪（chance 0.143） | 0.218±0.032 [0.135, 0.308] | **修正：随机折音频低于文本、CI 下限不高于机会，无稳定音频优势**；此前单点 0.286 的乐观表述不外延 |
| benozz 中文情绪（chance 0.125） | 0.086±0.029 [0.018, 0.171] | 随机折仅 3/20 赢多数类、均值低于机会与文本：无可靠音频信号 |

- 基线退化声明：LOSO/GroupKF 下多数类预测器常退化为 UAR≈0（MELD LOSO 0.000、benozz GroupKF 0.003），"20/20 赢多数类"在该折法证据力弱；严格参照是 chance 与 text-only。
- fusion 三任务仍与 audio LR 持平（UAR 差 0.000），无文本增量；SLURP 样本不足保持不可靠、RAMC 单标签 N/A。
- 内存（纯 CPU sklearn，非训练）：峰值 RSS 163.4MB、系统 66.9%、未用 XPU；**训练水位仍未测，禁止以计算水位替代**。

### 16.5 方法论资产优先（原则）

- 主资产：验证规程（多种子/同条件基线/CI）、闸门（内存 65%、两级验收、信号验证层级）、manifest schema、负结果与失败记录（sources_en/zh.md）、可复现脚本。
- 副产品：权重/检查点，registry 唯一登记、可回滚、不直接回流（规则 X）。对应论文"模型是副产品、方法论/共享上下文是主角"。

### 16.6 诚实边界与下一步（规则 Q）

- 不变事实：中文反讽真实音频为零、带意图/疑问标签中文语音未取得；acted 影视剧 ≠ 自然对话；非平行语料通道差是关联非因果；训练水位未测；意图层四件事均未落地。**不得宣称已具备意图理解或 RSI 能力。**
- 下一步（待拍板，不预设结论）：
  1. 若要真正闭合 16.3 行为闭环，需选一个窄域、可逆、带外部确定性成功判据的场景，先做机械层配置 + 离线验证，不直接在线学习；
  2. 是否扩样本、是否启动 LetsVPN 走国际通道补中文反讽、是否申请 gated 语料（RealTalk-CN/EmotionTalk），需用户决定；
  3. 同文本陈述/疑问/反讽平行真人录音仍为非阻塞小样本，工具链已在 tmp/s1_plus_block 就绪。

---

## 17. 国内可直连站点中文音频定向深挖：双口径清单（2026-11-22）

> 溯源（规则 U）：AI 助手（Doubao）代理生成，2026-11-22；两条互斥并行线——线1 覆盖 ModelScope/hf-mirror/GitHub/Zenodo（44 条记录），线2 覆盖 OpenDataLab/AI Studio/Gitee/数据堂/天池/讯飞/ScienceDB 等（20 条）；合计 64 条记录，关键样本经本机独立复核。区分事实、推断与未实现，不编造。

### 17.1 口径与可达性（事实）

- 两个口径严格分开：**数据集存在** vs **可直接下载**（匿名、无需审批/表单/QQ 群/网盘提取码）。
- 可达（未连 LetsVPN，本机实测）：ModelScope、hf-mirror、github.com（含 api.github.com）、zenodo.org、OpenDataLab、AI Studio、Gitee、datatang.com、天池、scidb.cn、bcebos CDN；不可达：huggingface.co 直连、drive.google.com、raw.githubusercontent.com、xfyun.cn、speechocean.com、Datatang OSS 桶、部分 ScienceDB/cstr 受限主机。hf-mirror 搜索 API 间歇 503。

### 17.2 关键修正：中文反讽音频不是零（独立复核）

- **MEI-mk11/Chinese_multimodel_sarcasm_dataset（GitHub，可直下）**：经 GitHub API 独立拉取 1.json 复核——共 **1500 条记录**，每条含 utterance/speaker/context/context_speakers/**sarcasm(bool)**；sarcasm 分布 **753 true / 747 false**（均衡）。音频为 m4a（AAC 44.1kHz 立体声，样本 3.5s 已解码）。
- 诚实限定：内容是相声/喜剧节目片段（岳云鹏、孙越等），**acted 表演类，不是自然对话**；m4a 需规范化为 wav；1.json 在第 8032 行有严格解析瑕疵，但 sarcasm 标签可完整提取。
- **wuxlxju/CNSCED（GitHub）部分 wav 可直下**：F/M 目录托管部分 wav，样本 F0007-0098-0.wav 为 44.1kHz，属自然新闻访谈情绪（修正此前"CNSCED 全量在 GDrive、不可达"的判断；全量仍在 GDrive，仓内仅部分）。

### 17.3 可直接下载清单（已验证，17 个样本文件）

**带目标标签（几乎全 acted）**

| 数据集 | 平台 | 任务/自然度 | 验证 |
|---|---|---|---|
| MEI 中文多模态反讽 | GitHub | 反讽 / acted | 2 m4a + 1500 条布尔标签（17.2） |
| OmniData/ESD | ModelScope | 情绪 / acted | 16k wav + metafile |
| Ananna-a（仓内 CASIA） | GitHub | 情绪 6 类 / acted | 16k pcm_s16le wav |
| Akishino（台湾） | GitHub | 情绪 3 类 / unknown | 44.1k wav |
| CNSCED（部分） | GitHub | 情绪 / natural | 44.1k wav |
| Datatang 42 人多情感 | ModelScope | 情绪 / acted | wav 可下，托管子集无情感映射，label 留空 |
| EmotionTalk / RealTalk-CN | ModelScope | 情绪/意图 | 大归档 HEAD 200、Range 206 匿名可达，整包未拉 |

**无目标标签（含 natural，证明可达但不入目标监督）**：Datatang 849h/1420h 自然口语（natural，无标签）、MAC_ASR 会议（8k）、PaddleSpeech 演示（16k 5s，无标签）。

- **RealTalk-CN 标签可直下、音频未拉**：`samples\realtalk\test.json` 892 条，字段含 audio_file 路径、意图整数、生成式标签（如"介绍影视作品"）、槽位、说话人性别/年龄/籍贯；音频整包 18.4GB 匿名 Range 可达，本次未拉取。

### 17.4 仅存在、不可直下（阻塞原因，要点）

- **HF 镜像 gated 403**：RealTalk-CN、EmotionTalk、InfoBayAI（ModelScope 有镜像可 Range，HF 侧 403）。
- **网盘/表单/QQ 群，无镜像**：CMMA（无 MS/HF 镜像，音频在 GDrive）、MCSH（无镜像，百度网盘 v8uj+GDrive）、MCSD（MS 上 Louis9403/MCSD 为同名撞库、是人脸 bmp；原始走表单→GDrive）、CCAC2025（QQ 群 649503826）、MHSRC（网盘链接留空）、DEBATE/VCEMO（无镜像/待发布）。
- **新平台受限**：OpenDataLab 的 ESD/EMOVIE/CH-SIMS/Emilia 走界面/CLI 鉴权或审批；ScienceDB 的 CIRE/T-MSPD 受限申请；中科大意图集需表单签字盖章；讯飞资源库需申请；Datatang 完整库需商务授权且 OSS 演示桶本机不可达。
- **纯文本无音频（已逐条隔离，不得冒充语音）**：comment1000（17,030 微博评论反讽）、Gitee 微博情感、天池情感竞赛、Datatang 单句意图文本、EmoContext；TiEmoCap 仅 .pt 特征（藏语）。
- Zenodo 检索可命中标题（Chinese Speech Prosody Benchmark、LinDaiyu、CFAD、THCHS-30 等），但文件接口 406，不可下。

### 17.5 综合判定（规则 Q）

- **事实**：可直下的中文音频比此前判断多，且中文反讽存在可直下的带标签音频（MEI，1500 条）。但：
  1. 带目标标签、可直下的集几乎全是 **acted 表演/棚读/影视**；natural 带标签集（RealTalk-CN）仅标签可读、整包音频未拉；
  2. 自然对话下情绪/意图可解码的**可靠监督证据仍未取得**；
  3. 未发现以"疑问语气/语调"为独立标注维度的公开中文音频集；
  4. 非平行语料通道差仍为关联非因果；训练水位未测；意图层四件事未落地。
- **推断（待验证）**：MEI 全量可做中文反讽离线监督，但只能证明表演场景；RealTalk 小批量 natural 音频若能分块拉取并对齐标签，才可能给出自然意图证据。
- **下一步选项（待拍板）**：
  1. 拉取并规范化 MEI 全量（1500，acted），先做中文反讽离线监督，明确标注表演口径；
  2. 用 Range 分块从 ModelScope 拉 RealTalk 少量 natural wav 对齐已直下标签，在内存/带宽受控下做自然意图验证（价值最高）；
  3. 启动 LetsVPN 或申请 gated 语料作为补充。
- 在此之前**不得宣称已具备意图理解或 RSI 能力**。

### 17.6 产物路径

- 双口径清单：`tmp\s1_deepdig\findings_known.jsonl`（44）、`findings_new.jsonl`（20）；表：`findings_table.md`、`findings_new.md`；样本：`tmp\s1_deepdig\samples\`（17 文件）；脚本与探针同目录，均 tmp 隔离、零 src 改动、不回流。

---

## 18. 自然意图验证（RealTalk-CN 真人对话）：证据不足、结论不可外推（2026-11-22）

> 溯源（规则 U）：AI 助手（Doubao）代理生成，2026-11-22；数据来自 ModelScope BAAI/RealTalk-CN（CC BY-NC-SA 4.0），分析复用 Emotion2Vec 768 维与既有评估口径。区分事实、推断与未实现，不编造。

### 18.1 数据获取（事实）

- 归档 `RealTalk-CN_data.tar.gz` 为单文件 18.42GB，gzip 压缩、成员不可随机定位，无独立 wav、无镜像/分片；实测下载带宽约 3MB/s。从字节 0 顺序流式扫描 **2048MB（约前 11.1%）**，经 622 成员/607 wav/72 命中，按预算保存 **12 条**。
- **distinct 说话人 4 个（目标 ≥5，未达标）**：G20011/G10039/G40004/G20042，各 3 条；意图 10 类，其中 **8 类仅 1 条**；标签冲突路径 7 条标 ambiguous（全量 172 路径存在意图冲突，取多数意图、不强行指派）。
- 两个工程问题及处理：①归档 wav 是对话级长录音（114.9–223.2s），整段喂 XPU 16GB 触发 OOM，改为按 `hdTimeStart/End` 切片到目标轮次（1.70–8.58s）后成功；②顶层 `text` 是意图概括短语（会泄漏标签），文本通道只使用 `文本content` 口语转写，排除标签泄漏。

### 18.2 评估结果（按 G-id GroupKFold(4)，seeds 0..19，bootstrap 1000 次 95% CI，UAR）

| 通道 | UAR mean±std [CI] | F1 | Acc |
|---|---|---|---|
| majority 基线 | 0.050±0.000 [0.000, 0.167] | 0.018 | 0.083 |
| text-only | 0.000±0.000 [0.000, 0.000] | 0.000 | 0.000 |
| audio LR | 0.000±0.000 [0.000, 0.000] | 0.000 | 0.000 |
| audio 质心 | 0.000±0.000 [0.000, 0.000] | 0.000 | 0.000 |
| fusion | 0.000±0.000 [0.000, 0.000] | 0.000 | 0.000 |

chance = 1/10 = 0.100；音频高于多数类的种子比例 LR 0/20、质心 0/20，所有 CI 下限为 0。

### 18.3 诚实判定（规则 Q）

- **本批数据无法判定自然对话音频是否携带可解码意图信号。** 结构性原因：4 说话人 < 5、10 类中 8 类单条，按说话人留出时折内类别常不在训练折，指标不具判别力。
- **0 结果也不能反推"音频无意图信号"**——这是样本不足导致的不可测，不是证伪。未用任何 acted 样本顶替 natural 结论，未外推。

### 18.4 内存（仅推理水位，规则 W）

- 特征提取：RSS 峰值 2127.6MB、系统 60.5%、可用 12.41GB、XPU 峰值 525.96MB；12/12 特征成功、12×768 无 NaN。评估为纯 CPU，RSS 147.1MB。
- **训练工作集水位仍未测，禁止以本推理水位替代。**

### 18.5 可判定门槛与下一步（待拍板）

- 要得到可判定的 natural 结论，需 ≥5（建议 ≥10）说话人、每意图类 ≥3–5 条、总量 ≥60–100 条，并复核切片时间戳与转写对齐。
- 成本事实：本轮 2GB 流仅换得 12 条/4 人，按 3MB/s 与归档顺序，扩到 100 条需更大预算与时间；归档剩余 89% 未扫描。
- 可选路径：①继续顺序扫描（慢、且早期多为非目标说话人，性价比低）；②启动 LetsVPN 或申请 gated 语料；③并行做 MEI 表演类反讽（acted，不能替代 natural）。
- 在此之前**不得宣称已具备意图理解或 RSI 能力**。

### 18.6 产物路径

- 结果：`tmp\s1_natural\natural_results.json`；报告：`tmp\s1_natural\analysis_report.md`；特征：`feats.npz`；切片话语：`wavs16k\`（12 条）；脚本：`stream_extract.py`、`extract_natural.py`、`eval_natural.py`；均 tmp 隔离、零 src 改动、权重不回流。

---

## 19. 表演类反讽全量验证（MEI 1500）：副语言未跑赢文本、矛盾模型不显著（2026-11-22）

> 溯源（规则 U）：AI 助手（Doubao）代理生成，2026-11-22；数据 GitHub MEI-mk11/Chinese_multimodel_sarcasm_dataset（相声/喜剧 acted），复用 Emotion2Vec 缓存与多种子/GroupKF/bootstrap 口径。区分事实、推断与未实现。

### 19.1 数据与规范化（事实）

- 全量 **1500 条全部规范化成功**；标签经本机逐块审计 **sarcasm true 754 / false 746**（与背景 753/747 差 1，以审计为准、0 mismatch，不凑数）。
- 说话人 raw 41 / 归并 38，**`speaker` 是艺名/表演角色而非唯一自然人**（2 条空 speaker：id 103/321）；分组按艺名聚合，不等同跨自然人留一。
- 801 条 LFS 指针对象经 batch API 取回，**sha256 校验 801/801 通过**；ffmpeg 转码 1500/1500（16k 单声道 s16le）；Emotion2Vec 特征 **1500×768、0 NaN**，未重下模型。
- 推理水位（仅推理，训练水位未测）：RSS 峰值 3486.8MB、系统 70.4%、XPU 峰值 835.08MB。

### 19.2 主结果（按说话人 GroupKFold5，20 种子，UAR mean±std [95% CI]）

| 通道 | UAR [CI] | 宏 F1 |
|---|---|---|
| majority | 0.414±0.021 [0.390, 0.438] | 0.407 |
| text | **0.697±0.016 [0.674, 0.720]** | 0.697 |
| audio LR | 0.650±0.008 [0.626, 0.674] | 0.650 |
| audio 质心 | 0.657±0.006 [0.633, 0.681] | 0.656 |
| concat fusion | 0.652±0.008 [0.628, 0.676] | 0.652 |
| incongruity | 0.654±0.008 [0.631, 0.678] | 0.654 |

chance=0.5、多数类准确率 0.5027。LOSO 与随机折趋势一致（LOSO text 0.709、audio 0.654–0.656；随机折 text 0.739、audio 0.667–0.678）。

- **副语言增益（audio − text，GroupKF5）：UAR −0.0468、F1 −0.0465（负）**；concat fusion（0.652）也低于单文本（0.697）。**未观察到副语言相对文本的正向增益。**
- 跨说话人泛化（分组−随机折）：各通道均为负，文本跌落最大（−0.0418）、音频质心最稳（−0.0098）。

### 19.3 显式矛盾建模（S2 前置）

- 实现：折内分别取 text/audio 概率，显式构造差值、绝对差、交互与不一致门控，元 LR 输出 incongruity score，无跨折泄漏。
- 相对 concat 仅高 **0.002–0.003**，胜 fusion 种子占比 70–100%，但**各通道 CI 高度重叠、差距在噪声范围内**。**不构成"显式不一致建模显著优于简单拼接"的证据**，未粉饰。

### 19.4 综合判定（规则 Q，重要修正）

- **事实**：在该全量、标签均衡、跨说话人严谨评估下，现成 Emotion2Vec + 浅探针的副语言通道**未跑赢文本**，融合也未超文本。这与早期小样本 MUStARD（音频质心看似占优）的乐观方向相反——样本扩大、口径补齐后，音频优势消失。
- **边界（双向克制）**：①不能据此断言"韵律不含信息"，更强的端到端联合模型或同文本平行对照或许能提取，当前只是"该编码器+浅探针未测到增益"；②同样不能把任何 acted 数字外推自然对话。
- **acted 边界**：所有指标只证明表演类反讽可被探针解码；natural 监督证据仍为缺口；训练水位未测；意图层四件事未落地。**不得宣称意图理解或 RSI 能力。**

### 19.5 产物路径

- 根目录 `tmp\s2_mei\`：报告 `analysis_report.md`、汇总 `summary.json`、明细 `mei_results.json`、特征 `feats.npz`、清单 `manifest.json`、1500 条 wav 在 `wav\utterance\`；脚本与日志同目录，均 tmp 隔离、零 src 改动、权重不回流。

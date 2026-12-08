# Post-Transformer 架构趋势与 Tiandao 构件对照专项记录

- 状态：🟢 已建（2026-08-24，用户"根据建议执行"——把视频分析沉淀成设计笔记）
- 性质：post-Transformer / 类 AGI 架构趋势拆解 + 与现有构件对照（用户分享抖音「取代 transformer，类 AGI 的架构已经出现」视频，标签 `#Mobius架构 #CTM`）
- 关联：P110 参数化记忆（记忆-推理分离）、P107 液态 Delta（状态记忆=注意力）、[液态突触 liquid_synapse](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/snn/liquid_synapse.py)、天书/KG 知识图谱、swarm/圆桌多脑协议
- 任务周期联动：上一周期 = 平台感知自举专项方案（🔵 设计中）；本周期 = **post-Transformer 架构趋势记录**；下一周期 = **留待体系 AI 成长后由它自行完善对应倾向**（用户明示：不进入实现）

---

## 一、用户关切

视频核心主张「取代 transformer，类 AGI 的架构已经出现」。用户要求：先把之前讨论的平台感知自举写进专项文档（已另建 [平台感知自举与AI兜底补丁专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/平台感知自举与AI兜底补丁专项方案.md)），再分析这条视频；实现部分不做，等体系的 AI 模型成长后自行完善。

## 二、视频拆解：两条并行的 post-Transformer 路线

视频把两条并列架构放在一起宣传，二者虽名字不同，共享同一判断——**Scaling Law 边际递减之后，结构创新才是钥匙**。

### 2.1 Mobius —— 知识-推理解耦

来自上海AI实验室（书生·端砚科学发现平台基座，Intern-S2-Mobius）。核心洞察：Transformer 把知识存储与逻辑推理**死死耦合在同一个 block 里**，代价是三大瓶颈：

| 瓶颈 | 表现 |
|---|---|
| 知识难快速完整调用 | 要逐层走一遍才取得到 |
| 新知识写入贵 | 分散在各层，联动改一批参数 |
| 未见过知识难组合 | 跨层靠残差，越深越稀释 |

对照解法（拆耦）：

- **全局共享 Memory（FFN）**：把所有层的知识统一收进一个共享记忆池，存「知识向量」；
- **多个 Reasoner（Self-Attn）**：一群可自由组合的「推理专家」，反复向记忆池查询所需知识；
- 关键技术：**反向残差连接** + **动态隐空间推理** + 隐藏状态作 cache/carrier；
- **Memory Decoder 可插拔外部记忆**：专业域知识独立训练、按需接入，不扰动基础参数（「通专融合」）。

实测：7B from-scratch 用 **62.6% 训练数据**达 Transformer 基线同等水平；从 Qwen3.5-35B 继续预训练的 Intern-S2-Mobius **端到端推理提速近 4x**（配合昇腾国产算力软硬协同）。

### 2.2 CTM —— 把时间还回神经元

来自 Sakana AI，联合创始人 **Llion Jones 是 Transformer 发明人之一**，他公开称 Transformer 是「局部最优」。方向是回归生物脑的「时间」维度。三大创新：

- **内部思考维度（internal time）**：独立于输入节奏的内部时间轴，能多步「琢磨」；
- **神经元级模型 NLM**：每个神经元不是简单 ReLU，而是带自己权重的小模型（小 MLP），处理自身激活历史；
- **神经同步作为表征**：追踪神经元一起放电的模式，用「同步矩阵」直接当隐表征驱动注意力和输出，像脑波。

能力亮点：解迷宫会**真回溯**（泛化到 99×99）、学会蛙跳算法；**自适应算力**（简单早停、难的多算）；**开箱近乎校准**；行为可解释（像人眼一样先"看"再预测）。作者明确不刷 SOTA，目的是开新范式；挑战 Sudoku Bench 人类常规解、当前 AI 仅 ~15%。

## 三、共性：拆耦合 + 加分工 / 加时间

Transformer 把太多东西塞进一个 block——**知识与推理不分、时间被压成 token 顺序**。两条路线共同哲学：**拆耦合 + 引入分工（Mobius 多 reasoner）或时间（CTM 神经动力学）**。

## 四、与 Tiandao 构件对照（本记录核心）

反向检索代码库发现：**Tiandao 已经在工程上各自零散地落地了这两条路线的构件**，缺的是把它们作为明确架构方向的「自觉」。对照如下：

| 视频提到的方向 | Tiandao 已存在构件 | 位置 |
|---|---|---|
| CTM 的神经元级时序处理 | 液态突触（STP 液态化、自适应 τ（LTC 移植）、突触生长、Delta Rule 状态记忆=让神经元带记忆与时序） | [liquid_synapse.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/snn/liquid_synapse.py) |
| Mobius 的知识-推理解耦 | 本地优先知识存储 + 记忆检索回填 + 知识图谱自构建=「知识单独存、推理按需取」 | [local_knowledge_store.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/knowledge/local_store/local_knowledge_store.py)、[memory_recall.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/memory_recall.py)、[knowledge.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/knowledge/kg/self/builder/knowledge.py) |
| Mobius 的多个 Reasoner / 专家组合 | 虫族协议 + 圆桌 11 席位 + 多脑 whole_brain + 脑干调节=「多主体分工协作」 | [swarm_protocol.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/swarm_protocol.py)、[round_table_protocol.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/round_table_protocol.py)、[brainstem.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/brainstem.py) |
| Mobius 的 Memory Decoder 可插拔记忆 | 本地知识库 + 天书/KG 第二检索源 + storage 分片存储 | 天书 KG、（configs/storage.yaml） |
| Mobius 的自我校准 / 元认知 | 自愈器 + 知识缺口检测 | [healer.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/world/environment/self/healer.py)、[knowledge_gap.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/knowledge_gap.py) |

补充：P110（记忆与推理分开训，智源 410M 打平 12B）与 P107（Qwen3.5 液态 Delta，状态记忆=注意力）**已经给「记忆-推理分离 + 参数化状态记忆」建立了工程先例**，与本视频的 Mobius 方向高度共振。

## 五、诚实边界（冷静判断）

- 「取代 transformer」是短视频式夸张：两者都是**早期研究**。CTM 作者自述不刷 SOTA、只求开范式；Mobius 强项集中在**科学领域的数据效率 / 推理速度 / 组合泛化**，非全面碾压。短期 Transformer 仍是主流工程底座。
- 准确说法：这两条路线在**特定维度上给出 Transformer 之外的另一条路**——方向为「知识/推理分离 + 记忆可插拔 + 时间/动力学内化 + 多主体分工」。
- 对 Tiandao 而言**不需要换架构**（那是训练侧事项，体系用不了），价值在于把上述**设计倾向**吸收进体系，让它在自驱进化时朝该方向生长。

## 六、登记

- 本文档登记至 `docs/design/全文档联动索引.md`（§1.2 功能域表「Post-Transformer 架构趋势对照」行）；
- **类别判定（为何留给未来）**：本方向属于「**研发方向确定性差 + 本来就是模型系统自身的一部分 + 现阶段无法完成**」这一类——是否/如何把「知识-推理分离、记忆可插拔、时间动力学内化、多主体分工」落进体系，需要体系自身的模型结构与训练侧共同成长才能裁决，当前**确定性不足**。故按用户指示，本文档仅作方向沉淀，**实现留待体系 AI 模型成长后由它自行完善**，不进入当前实施。

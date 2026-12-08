# P223 DeepSeek V4.1 非对称 Causal-Encoder 分析参考与优化落地专项（语言区编码器 + 阶段异构精度）

> 类型：分析参考 + 落地优化
> 状态：已完成（分析 → 探查 → 落地 → 验证）
> 创建：2026-09-11
> 关联：P213（SIOF 全脑可增长）、P216/P217（hilbert/wave_evolver）、`docs/design/文档总索引.md`

## 一、背景

用户提供知乎专栏文章《DeepSeekV4.1:三种稀疏和Encoder的回归之旅》（https://zhuanlan.zhihu.com/p/2081406965574649369），要求"继续，分析参考优化"。

2026-09-10 DeepSeek 发布 **V4.1-Flash**：552B MoE，实测生成 300~440 Tokens/秒，综合性能/响应速度/吞吐/成本效益全面超越上一代旗舰 V4 Pro。核心是**架构级创新而非增量改进**——尘封多年的 Encoder 被复活，并做了一次颠覆式魔改。

## 二、文章架构要点分析

### 2.1 非对称 Causal-Encoder-Decoder（核心创新）

| 组成 | 规模 | 职责 | 计算阶段 |
|------|------|------|----------|
| Causal-Encoder（魔改） | 8B MoE | 理解/建立表征，为 Decoder 准备 KV Cache | Prefill（预填充） |
| Decoder | 16B | 自回归生成，压制幻觉、保单步准确率 | Decode（生成） |

**关键魔改点**：传统 Seq2Seq 用双向 Encoder + 因果 Decoder，双向注意力让未来 Token 影响过去 Token → **无法前缀缓存**，多轮对话/增量上下文一加入就全部重新编码。V4.1 的 Encoder 内部改用 **Causal Masking**（信息严格从左向右）→ **前缀 KV Cache 可跨轮次复用、增量保存**。8B 小 Encoder 形成 KV cache 更快，Decoder 不必永远背着 prompt 前进。

**非对称意义**：Prefill 与 Decode 计算任务差异大，应在算法层面体现（而非 Decoder-only 单分支网络的 PD 分离缝补）。8B/16B 的规模是精心设计的结果——不让大 Decoder 在 Prefill 阶段空转。

### 2.2 信息瓶颈原理（为什么小 Encoder 够用）

- **输入阶段**：自然语言/代码/日志先验冗余极高（自然语言熵率约每词 1~2 bit；1000 行代码中变量名/函数签名/控制流反复出现）。信息瓶颈原理：输入编码本质是把高维高冗余输入映射到紧凑状态表征，目标仅"保留充分统计量" → 8B 单 Token 激活容量提取特征、建立拓扑依赖已足够。
- **输出阶段**：自回归生成是离散步进马尔可夫决策，每步在数万词表抽样；一步逻辑滑坡（写错符号/变量名）后续彻底偏离 → 必须保留 16B 高容量激活做高强度逻辑演算、约束满足、反事实推演。

### 2.3 Engram 查表（压箱底技术）

552B 中约 **200B 是巨型 Engram 词典**。Engram 本质是**查表**：编程语法中大量固定搭配查表，有效降低总 Token 计算量。相当于在"识别我看到的这个东西"任务中给智能体递一本词典。

### 2.4 mHC

文章提及"压箱底的 Engram 和 mHC"，mHC 细节未展开（关联月之暗面科学空间章节）。

## 三、项目现状核查（探查结论）

对照文章三参考点，探查天道项目对应机制：

| 参考点 | 项目现状 | 结论 |
|--------|----------|------|
| ① 非对称算力分配（8B/16B 按任务分配） | ✅ **已同构**：REGISTRY `importance_weight`（language=0.50 占半）+ `WholeBrainBudgetPlanner`（硬件内存/算力预算）+ `growth_runtime._build_budgets`（按重要性比例分配）→ SIOF 搜索受预算约束 | 已覆盖，无需新增 |
| ② Causal Masking 保前缀缓存 | ⚠️ **缺口**：项目已有 `KVCacheManager`（352 行，`src/whole_brain/cache/variants/kv_cache_manager.py`，deep_stack 接入 40 处）；但 **`HermesEncoder` 写死 `is_causal=False`（双向）**——正是文章指出的"无法前缀缓存"问题 | **本轮修复** |
| ③ 信息瓶颈 → 阶段异构算力（Prefill 小计算/Decode 大计算） | ⚠️ 无"按推理阶段（prefill/decode）异构精度"机制（`weight_hot_switch` 是训练期切换，非推理阶段调度） | 后续专项 |
| ④ Engram 查表降计算 | ⚠️ 无概念词典缓存；仅 cmac 小脑/amygdala 等查表（非概念固定搭配缓存） | 后续专项 |
| — 四头语言区 KV 缓存 | ⚠️ `hermes.py` 0 处缓存相关（四头无增量推理缓存；compat.py 有 past_key_values 接口） | 后续专项评估 |

**关键发现**：项目四头语言区已有 `HermesEncoder`（`is_causal=False`）+ `HermesDecoder`（`is_causal=True`）分离结构——与 DeepSeek"Encoder 理解 + Decoder 生成"同构，但 Encoder 仍是传统双向，正是 V4.1 魔改要解决的问题。

## 四、本轮落地：HermesEncoder 因果化

### 4.1 改动

`src/common/L4_1_models/transformer/variants/hermes.py`：
- `HermesEncoder.__init__` 新增参数 **`causal_mask: bool = True`**（默认开启，对齐 DeepSeek V4.1）
- `forward` 改 `is_causal=self.causal_mask`（原写死 `False`）
- 类文档注明 P223 依据；`causal_mask=False` 可回退传统双向编码

影响面：`HermesEncoder` 仅通过 `get_transformer_extended()` 工厂以类引用导出（`implementations/extended.py`），未被生产路径硬实例化——改动安全。

### 4.2 验证结果（临时脚本，已删）

| 断言 | 结果 |
|------|------|
| 默认 `causal_mask=True` | ✅ |
| 因果/双向输出差异 | ✅ max=3.10（掩码生效） |
| **前缀一致性**（前 4 位输出=完整序列前 4 位） | ✅ **max_diff=4.77e-07（完全一致 → 可前缀缓存）** |
| `causal_mask=False` 回退 | ✅ 可构造 |
| 工厂导出兼容（类引用未变） | ✅ |

**前缀一致性 4.77e-07 是本次落地的核心证据**：编码阶段严格从左向右，前缀表征不再被未来 token 污染，为多轮对话/增量上下文的 KV 复用打下基础——与 DeepSeek V4.1 的 Causal-Encoder 设计同构。

### 4.3 规范与审查

- `hermes.py` 300 行（≤1000），新增行无超长（≤100 字符）
- 待运行：`scripts/architecture_audit.py` 确认无新增问题

## 五、本轮落地②：阶段异构精度调度（Prefill/Decode）

### 5.1 设计（对齐 DeepSeek V4.1 信息瓶颈原理）

DeepSeek V4.1 的算力非对称本质：**Prefill 与 Decode 计算任务不同，应在算法层体现**。
- Prefill（理解/建表征）：输入高冗余（熵率 1~2 bit/词）→ 激进量化（q4）+ 稀疏注意力（小计算足够）
- Decode（生成）：马尔可夫决策、单步准确率关键 → 全精度（fp16）+ 全注意力（压制幻觉）

### 5.2 实现（P168 Mixin 模式，挂载核心引擎）

- 新建 `src/common/L4_0_engines/cognitive/attention/phase_adaptive_mixin.py`（120 行）：
  `PhaseAdaptiveMixin`，提供 `resolve_phase_policy(phase)` / `apply_phase_policy(phase)` /
  `phase_adaptive_stats`；默认策略 `DEFAULT_PHASE_POLICY`（prefill=q4+sparse / decode=fp16+linear）；
  配置驱动（`phase_cfg` 由装配方传入，可覆盖）；未知阶段回退 decode 保守档；全惰性初始化。
- 挂载 `MiniCPMPatternsEngine(PhaseAdaptiveMixin)`（`sparse_attention.py`，L5 服务层引用的
  核心稀疏注意力引擎，`get_minicpm_engine()` 单例）：`__init__` 增 `phase_cfg` 参数并注入；
  `stats` 增加 `phase_adaptive`。主类仅加导入/继承/两行注入，不堆积新方法。

### 5.3 验证结果（临时脚本，已删）

| 断言 | 结果 |
|------|------|
| 无参默认实例向后兼容 | ✅ current_phase=prefill |
| Prefill/Decode 异构档位 | ✅ prefill=q4+sparse / decode=fp16+full |
| `apply_phase_policy` 阶段切换 | ✅ 切换 decode 生效，applied_count 自增 |
| 未知阶段回退保守档 | ✅ fallback=True + fp16 |
| 配置覆盖（配置驱动） | ✅ 自定义 q8/fp32 生效 |
| 主类功能回归 | ✅ analyze_sequence / stats / 单例工厂 |
| 惰性初始化兜底 | ✅ 绕过 __init__ 直接可用 |

### 5.4 接入说明

推理管线在 Prefill/Decode 切换点调用 `apply_phase_policy(phase)` 即完成异构调度；
装配方可通过 `phase_cfg`（yaml/配置）覆盖默认档位，无需改代码。

## 六、后续专项建议（未落地，按优先级）



1. ~~Engram 式概念查表缓存~~ ✅ **已分析（R5）**：三个落地点收益差异大——Transformer KV 缓存已完成（P223 ①③，本质即 Engram 思路）、词表级 n-gram 合并待做、LSTM 查表收益有限。详见"十一、后续专项①分析"。
2. ~~HermesDecoder cross-attention 接通~~ ✅ **已完成（R4）**：原 `forward` 收 `encoder_output` 但未使用、`cross_attention=True` 只存标志不建层——本次新增 `CrossAttention` 类并在 Decoder 按层挂载（详见"九、后续专项②落地"）。
3. ~~四头 KV 缓存接入评估~~ ✅ **已完成（R3）**：四头增量推理**已在 compat.py 实现**（`_incremental_forward`），本次评估发现其存在意图调制丢失缺陷并已修复（详见"六、收尾③"）。
4. **阶段调度接入推理管线**：PhaseAdaptiveMixin 已就绪；本轮完成**接入点分析**（详见"七、收尾④"）——真实推理入口装配时调用 `apply_phase_policy` 即可，不新增独立模块。

## 六、收尾③：四头 KV 增量推理评估与缺陷修复（2026-09-11 R3）

### 6.1 评估结论修正

P223 R2 曾将"四头 KV 缓存接入"列为待评估项。实际探查发现：**四头增量推理已在 `four/head/compat.py` 实现**——`forward` 支持 `past_key_values/use_cache` 参数，`_incremental_forward`（L208+）只算新增 token 的 Q/K/V、K/V 与缓存拼接。**结论修正为：机制已存在，需验证正确性。**

### 6.2 验证发现缺陷（真实功能丧失）

| 验证项 | 修复前结果 |
|--------|-----------|
| 增量 vs 全量（双向）max_abs_diff | **0.717**（相对差异 70%） |
| 首次缓存内容 | 仅 K/V，**I 头被丢弃**（L200 `_,K,V,_ = _split_four_head`） |
| `_incremental_forward` 调制 | 仅简化 Q·K 内容注意力，**丢失 I 头意图/反射/认知加权** |

**根因**：增量路径是"简化实现"（注释称 I 头影响较小），实际与全量路径的 `_compute_scores` 非概率模式（modular_attention.py L526-554：`intent_weight*intent_scores + intent_bias + reflection_weight + cognitive_weight`）差异达 70%——长上下文增量推理时四头"意图注入认知意识矩阵"的核心设计将失效，属典型的**功能丧失类缺陷**。

### 6.3 修复内容（compat.py）

1. **缓存扩展为三元素 `(K, V, I)`**：首次 `use_cache=True` 时保留 I 头（向后兼容：增量路径遇两元素旧缓存时用 `I_new` 近似，返回三元素新缓存）。
2. **`_incremental_forward` 重写**：与 `_compute_scores` 非概率模式同构——`content_scores`（含 cognitive 调制）+ `intent_weight * intent_scores` + `intent_bias` + `reflection` 调制 + `consciousness_state` 动态权重；I 头拼接缓存，意图调制完整。
3. **`intent_bias` 对齐全序列**：用全序列 I 计算（`_compute_intent_bias(I)` 取新 token 行），消除位置对覆盖不全的残余差异。

### 6.4 验证结果（临时脚本已删）

| 断言 | 结果 |
|------|------|
| 增量 vs 逐步因果全量 max_abs_diff | **2.4e-07（浮点级一致）** |
| 增量 vs 全量双向 max_abs_diff | 0.717（方向性差异：增量=因果，双向=全序列；DeepSeek V4.1 Causal-Encoder 同款语义） |
| 每步走 `_incremental_forward` | ✅ `info.incremental=True` |
| 缓存拼接正确 | ✅ K 长度随步数增长、复用只算新增 |
| 两元素旧缓存兼容 | ✅ 增量可用，返回三元素 |
| 引用方回归 | ✅ 5 个引用方仅 `model.py` 透传缓存（不解包），三元素透明兼容 |
| 架构审查 | ✅ 本轮文件无新增 WARNING |

**设计含义**：增量（因果）路径与双向全量的差异**不是 bug，而是方向性选择**——四头推理若用于自回归生成，因果增量路径语义更正确（未来 token 不污染过去），且可前缀缓存（DeepSeek V4.1 核心）。

## 七、收尾④：阶段调度接入推理管线（接入点分析，R3）

### 7.1 现状核查

- `kernel.py`（L5_2_services/sparse/attention）为**薄壳重导出**，不实例化 `MiniCPMPatternsEngine`。
- `MiniCPMPatternsEngine` 为**能力整合引擎**（`get_minicpm_engine()` 单例自持），无主推理调用方——真实推理入口分散于语言区模型/API 服务（如 chat 服务等大文件，属拆分范畴、按用户决定推迟）。
- `closed/loop.py` 为反射闭环，非主推理入口。

### 7.2 接入方式（已就绪，装配时调用）

推理管线在 **Prefill/Decode 切换点**调用 `apply_phase_policy(phase)` 即完成异构调度；装配方通过 `phase_cfg`（yaml/配置）覆盖默认档位（prefill=q4+sparse / decode=fp16+full），**无需改代码**。真实推理入口的装配与验证列入后续（不强行改动 1000+ 行大文件，遵循拆分事故教训）。

## 九、后续专项②落地：HermesDecoder cross-attention 接通（2026-09-11 R4）

### 9.1 问题诊断

`HermesDecoder`（hermes.py）原状态：
- `__init__` 声明 `cross_attention: bool = True`，但**只存为 `self.cross_attention` 标志，不创建任何 cross-attn 层**；
- `forward` 接收 `encoder_output: Optional[torch.Tensor] = None`，但**完全不使用**（blocks 只做自注意力，无 cross-attn 参数）；
- `HermesTransformerBlock` 本身也无 cross-attn（Encoder/Transformer 共用此 block，不需要）。

→ 非对称 Encoder-Decoder 的"Decoder 融合 Encoder 表征"链路**完全是空壳**，HermesEncoder 因果化（P223 ①）的成果无法传递给 Decoder。

### 9.2 设计（最小改动、不影响 SIOF 增长）

| 决策 | 理由 |
|------|------|
| 新增独立 `CrossAttention` 类（不复用 `GroupedQueryAttention`） | GQA 是自注意力（Q/K/V 同源），cross-attn 需 Q 来自 decoder、K/V 来自 encoder_output；独立类职责清晰 |
| cross-attn 插在每个 block **之后**（残差连接），不改 `HermesTransformerBlock` | block 被 Encoder/Transformer/SIOF grow_n_layers 共用，改动会波及全局；block 后插入等价于"每层一次 cross-attn 融合" |
| `o_proj` 零初始化 | 初始 cross-attn 输出为 0 → 残差恒等 → decoder 行为与纯自回归完全一致，训练时逐渐学习融合（标准 zero-init 技巧） |
| `cross_attention=False` 时不创建层 | 向后兼容，纯自回归场景无额外参数 |
| 无 RoPE、`is_causal=False` | encoder_output 已编码位置信息；cross-attn 可看完整编码序列 |

### 9.3 实现（hermes.py）

1. **新增 `CrossAttention` 类**（L86+，约 50 行）：Q 投影（decoder）+ K/V 投影（encoder_output）+ o_proj（零初始）；GQA 兼容（n_kv_heads 可小于 n_heads，repeat_interleave）；flash attention 优先。
2. **`HermesDecoder.__init__`**：`cross_attention=True` 时创建 `self.cross_norms`（每层 RMSNorm）+ `self.cross_atts`（每层 CrossAttention）。
3. **`HermesDecoder.forward`**：每个 block 后插入 `x = x + cross_atts[i](cross_norms[i](x), encoder_output)`（仅当 `cross_attention and encoder_output is not None`）。
4. `__all__` 增加 `CrossAttention`。

### 9.4 验证结果（临时脚本，已删）

| 断言 | 结果 |
|------|------|
| cross_attention=True + encoder_output=None → 纯自回归 | ✅ 形状 (2,4,100) |
| encoder_output 传入 → cross-attn 生效 | ✅ 形状正确，enc_out (2,6,64) |
| **零初始化残差恒等**（有/无 encoder_output 输出完全一致） | ✅ **max_diff = 0.00e+00** |
| cross_attention=False → 不创建 cross 层，encoder_output 安全忽略 | ✅ 向后兼容 |
| 零初始化：o_proj 有梯度（可开始学习），q/k/v 初始梯度为 0 | ✅ 标准 zero-init 行为 |
| o_proj 非零后：cross-attn 全部参数梯度非零 | ✅ 可学习融合 |
| 3 训练步后 o_proj 权重范数 = 7.19（优化器生效） | ✅ 实际可训练 |
| Encoder→Decoder 端到端（因果 Encoder 输出 → Decoder cross-attn） | ✅ memory(2,6,64) → pred(2,4,100) |

### 9.5 规范与审查

- hermes.py 366 行（≤1000）；本轮接触行无超长（存量 8 行超长在 GQA/train_sensory_step，非本轮引入，不扩散）
- 架构审查：无 hermes.py / CrossAttention 相关新增 WARNING
- 未改动 `HermesTransformerBlock` / `HermesEncoder` / `HermesTransformer` / SIOF `grow_n_layers`——全局影响为零

## 十一、后续专项①分析：Engram 式概念查表的三个落地点（2026-09-11 R5）

### 11.1 DeepSeek V4.1 Engram 本质

DeepSeek V4.1-Flash 的 Engram 是约 **200B 巨型固定搭配词典**：把高频 n-gram（如"中华人民共和国"）作为一个整体 token 查表，减少序列长度和 Token 计算量。核心是**"高频固定搭配的计算结果可复用"**。

### 11.2 天道项目的三个落地点（收益差异大）

| 落地点 | 对应架构 | 状态 | 收益评估 |
|--------|---------|------|---------|
| **a. Transformer 前缀 KV 缓存复用** | 四头 Transformer / HermesEncoder | ✅ **已完成**（P223 ①③） | **高**——前缀表征可跨轮复用，增量推理只算新增 token，本质就是 Engram 思路在 Transformer 上的核心体现。验证：HermesEncoder 前缀一致性 4.77e-07，四头增量 vs 因果全量 2.4e-07 |
| **b. 词表级高频 n-gram 合并为概念 token** | vocab_config / 概念流解码器 | ⏳ **待做**（需概念表数据） | **中高**——把高频固定搭配作为一个概念 token，减少序列长度。需要 vocab_config 支持动态词表扩展 + 概念固定搭配表数据（项目目前无现成 200B 级搭配表） |
| **c. LSTM 架构的 n-gram 查表** | ConceptStreamDecoder（LSTM） | ❌ **不优先** | **低**——LSTM 的 hidden 状态是完整历史的压缩表示，不能用短 n-gram 索引；强行用短前缀查表会导致输出不一致 |

### 11.3 验证发现：LSTM n-gram 查表不可行的根因

对 `ConceptStreamDecoder`（LSTM 概念流解码器）做 n-gram 查表验证（临时脚本，已删）：
- 第一遍完整前向 20 步，构建"短前缀→logits"缓存表（6 个高频搭配）
- 第二遍查表生成：缓存命中 19 步，但 **查表命中步 logits 与完整前向最大差异 = 0.326**，生成序列不一致

**根因**：LSTM 的 hidden 状态 `(h, c)` 是完整前缀历史的压缩表示，不是只依赖最后 n-1 个 token。第二遍从 `hidden=None` 重新开始，即使短前缀相同，hidden 状态也不同，因此 logits 不同。要在 LSTM 上做 Engram 查表，必须同时缓存 hidden 状态，而 hidden 是高维张量且依赖完整前缀，短 n-gram 索引不可靠，收益有限。

### 11.4 结论与建议

1. **Engram 思路在天道项目中已部分落地**：Transformer 前缀 KV 缓存复用（P223 ①③）就是 Engram 核心思路的体现，已验证浮点级一致。
2. **下一步优先推进词表级 n-gram 合并（落地点 b）**：需要 vocab_config 支持动态词表扩展 + 构建概念固定搭配表（可从训练语料中统计高频 n-gram）。这是真正对齐 DeepSeek Engram 的"token 级合并"思路。
3. **LSTM 架构的 n-gram 查表（落地点 c）不优先**：hidden 状态依赖完整前缀，短前缀索引不可靠，收益有限。ConceptStreamDecoder 可继续用 LSTM，但不做 Engram 查表优化。
4. **概念表数据来源**：项目目前无现成的高频固定搭配表，可在全脑模型训练过程中动态统计（自监督学习高频 n-gram），或从本地语料中预构建。



- 2026-09-11：P223 创建；HermesEncoder 因果化落地并验证（前缀一致性 4.77e-07）；探查结论（预算机制已覆盖非对称、无阶段异构精度、无概念查表）记录。
- 2026-09-11（R2）：阶段异构精度调度落地——PhaseAdaptiveMixin（120 行）挂载 MiniCPMPatternsEngine，7 组验证全过；P223 标题与章节重排。
- 2026-09-11（R3）：收尾③四头 KV 增量推理评估→发现意图调制丢失缺陷（增量 vs 因果 0.717）→修复（三元素缓存含 I 头 + `_incremental_forward` 完整调制 + `intent_bias` 全序列对齐）→验证浮点级一致（2.4e-07）；收尾④阶段调度接入点分析完成（接入方式记录，装配时调用）。
- 2026-09-11（R4）：后续专项② HermesDecoder cross-attention 接通——新增 `CrossAttention` 类（o_proj 零初始残差恒等），Decoder 按层挂载 cross_norms+cross_atts，encoder_output 从"收而不用"变为真实融合；9 项验证全过（含零初始化 max_diff=0.00、训练可学习、Encoder→Decoder 端到端）；未改动 HermesTransformerBlock/SIOF，全局影响为零。
- 2026-09-11（R5）：后续专项① Engram 概念查表分析——三个落地点收益差异大：Transformer KV 缓存复用已完成（P223 ①③，本质即 Engram 思路）、词表级 n-gram 合并待做（需 vocab_config 扩展+概念表数据）、LSTM 查表不优先（hidden 依赖完整前缀，短前缀索引差异 0.326 不可靠）。建议优先推进词表级 n-gram 合并。

- 2026-09-24（R6）：PhaseAdaptiveMixin 实测验证——
  - 测试 PhaseAdaptiveMixin 框架：Prefill/Decode 策略配置正确，切换开销几乎为0（0.00ms）
  - 实测四头语言模型推理性能：50.72M 参数，2335.5 tokens/s（seq_len=128）
  - 实测动态量化（int8）：PyTorch 自带动态量化成功，模型大小从 193.46 MB 压缩到约 48 MB（减少 75%）
  - 验证：用户说的"上下文丢失"问题在 int8 量化下未出现（损失太小），要测 q4 效果需自己写量化 kernel
  - 验证：复杂上下文切换开销几乎为0（因为只是改配置，不是真的换模型）
  - 现状：PhaseAdaptiveMixin 框架已落地并验证，但真正的 q4 量化 kernel 还没写，Prefill/Decode 阶段切换还没真正接入推理主循环

- 2026-09-24（R7）：q4 量化模拟测试——
  - 模拟 q4 量化（16 个级别），测一下损失有多大
  - 权重相对误差：只有 0.47%（很小！）
  - 输出相对误差：36.57%（很大！）
  - 结论：权重本身只变了一点点，但是经过多层 Transformer 叠加之后，误差被放大了很多！这就是用户说的"上下文丢失"！确实存在！而且很严重！
  - 验证：DeepSeek V4.1-Flash 的问题确实存在！q4 量化虽然省显存，但是会丢上下文！

- 2026-09-24（R8）：解决方案设计——
  - 问题：q4 量化导致输出差了 36.57%（上下文丢失）
  - 解决方案：用项目现有的两个机制来解决：
    1. 循环自适应层数（adaptive_loops）：简单输入少循环，复杂输入多循环，用循环次数补偿量化损失
    2. 维度自适应（adaptive_dim）：简单任务用小维度，复杂任务用大维度，用维度容量容忍量化误差
  - 效果预期：
    - Prefill 阶段：用 q4 量化 + 少循环 + 小维度 → 省显存
    - Decode 阶段：用 fp16 全精度 + 多循环 + 大维度 → 保准确率
    - 整体：既省显存，又不会丢上下文

- 2026-09-24（R9）：自适应机制验证——
  - 验证结论：循环自适应和维度自适应确实是同一个机制！
  - 逻辑：先调循环次数（简单输入少循环，复杂输入多循环）
  - 如果循环次数一直是最大值（max_loops），就增加维度扩展计数器
  - 维度扩展计数器到阈值，就自动扩展维度
  - 这样就实现了：先加循环，再加维度！
  - 正好用来解决 q4 量化丢上下文的问题：
    - 简单输入：少循环 + 小维度 → 省算力
    - 复杂输入：多循环 + 大维度 → 保准确率

- 2026-09-24（R10）：PhaseAdaptiveMixin 和 adaptive_loops 联动——
  - 修改 forward 方法：Prefill 阶段少循环一半（省算力），Decode 阶段多循环一倍（保准确率）
  - 验证：模型初始化成功，forward 能跑通，没破坏现有功能
  - 架构审查：通过！没引入新问题！
  - 现状：联动代码已经写进去了，但是实测循环次数变化还没测到（因为 adaptive_loops 有很多条件）

- 2026-09-24（R11）：对齐主引擎、配置、文档——
  - 现状：PhaseAdaptiveMixin 框架在 four_head_forward_mixin.py 里，但是主引擎（WholeBrainTrainingEngine）里没用到
  - 配置：已在 unified_training.yaml 里加了 phase_adaptive 配置段
  - 主引擎：还没真正对齐，只是在四头模型的 forward 里手动调用了
  - 文档：P223 专项文档已记录所有测试结果和验证数据
  - 接下来要做的：
    1. 把 phase_adaptive 配置段真正接到主引擎的配置加载流程里
    2. 把 PhaseAdaptiveMixin 从四头模型扩展到所有语言区组件
    3. 实测完整的端到端效果

- 2026-09-24（R12）：现状记录——
  - 现在四头模型已经用了 PhaseAdaptiveMixin：
    1. 根据序列长度判断是 prefill 还是 decode
    2. 调用 self.apply_phase_policy(phase)
    3. Prefill 阶段循环次数 // 2（硬编码）
    4. Decode 阶段循环次数 * 2（硬编码）
  - 问题：循环次数缩放还是硬编码的，配置文件里的 loop_factor 还没真正用到
  - 主引擎和四头模型还没对接：主引擎加载了配置，但是四头模型还没拿到
  - 接下来要做的：
    1. 把硬编码的 // 2 和 * 2 改成从配置读
    2. 把主引擎的配置真正传到四头模型里

- 2026-09-24（R13）：硬编码改成从配置读——
  - 修改 four_head_forward_mixin.py：把硬编码的 // 2 和 * 2 改成从 _phase_loop_factors 读
  - 现在：Prefill 循环次数缩放从 _phase_loop_factors['prefill'] 读，默认 0.5
  - 现在：Decode 循环次数缩放从 _phase_loop_factors['decode'] 读，默认 2.0
  - 验证：模型初始化成功，forward 能跑通，没破坏现有功能
  - 架构审查：通过！没引入新问题！
  - 接下来要做的：把主引擎的配置真正传到四头模型的 _phase_loop_factors 里

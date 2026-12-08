# 架构对齐与语言模型树合并问题专项分析

> 创建日期: 2026-07-29
> 联动文档: WBCCM_ITERATION_AND_CONSCIOUSNESS_VERIFICATION.md
> 优先级: P0（生成路径B）+ P1（树合并断点）+ P2（MoE/lm_head对齐）

## 一、问题现象

生成文本为 BPE 碎片：`"ĠmuchĠmuchĤodelArray..."`，即使训练 50 步后 language_lm 从 8.50→0.99 仍无法生成可读中文。

## 二、根因分析（用户判断验证）

### 2.1 生成路径B完全绕过 core_encoder（P0 最关键）

**路径A**（`respond` → `generate` → `lm_forward` → `forward`）：
```
input_ids → embedding → core_encoder(self-attention 多层) → lm_head → next_token
```
✅ 经过 core_encoder，有上下文理解

**路径B**（`respond_from_cognitive_state` → `generate_from_cognitive_state`）：
```python
# model.py:593-616
lang_seed = cognitive_to_language(cognitive_state)      # 256→1024
first_logits = lm_head(lang_seed)                       # 直接 lm_head
hidden = lang_seed.unsqueeze(1)
for _ in range(max_new_tokens - 1):
    logits = lm_head(hidden[:, -1:, :])                 # ❌ 直接 lm_head，无 self-attention
    next_emb = embedding(next_token)
    hidden = cat([hidden, next_emb], dim=1)             # ❌ 只是 embedding 堆叠
```
❌ **完全绕过 core_encoder**！只是线性投影 + embedding 查表，没有 self-attention

**后果**：每个 token 独立生成，无上下文理解 → BPE 碎片

### 2.2 语言模型树合并的断点问题（P1）

当前合并逻辑（`build_language_model_tree`）：
```python
merged_n_layers = max(s.get("n_layers", 0) for s in all_specs)  # 取最大值
merged_d_model = max(s.get("d_model", 0) for s in all_specs)    # 取最大值
merged_vocab = max(s.get("vocab_size", 0) for s in all_specs)   # 取最大值
```

**问题**：只是"取最大值"，不是真正的"合并"

假设3个源模型：
| 模型 | n_layers | d_model | vocab |
|------|----------|---------|-------|
| A (Qwen2.5-0.5B) | 24 | 896 | 32000 |
| B (Qwen3-0.6B) | 28 | 1024 | 151936 |
| C (Qwen3.5-0.8B) | 36 | 1536 | 248320 |

硬件限制后合并：n_layers=6, d_model=1024, vocab=50000

**断点问题**：
- 模型A（24层）→ 只注入前6层，第7-24层权重丢失
- 模型B（28层）→ 只注入前6层，第7-28层权重丢失
- 模型C（36层，d_model=1536）→ SVD降维到1024后注入前6层

**树杈断点**（用户描述的"树杈梯度"）：
```
合并模型层:  L1   L2   L3   L4   L5   L6
模型A贡献:  ✓    ✓    ✓    ✗    ✗    ✗    ← 第4-6层断点
模型B贡献:  ✓    ✓    ✓    ✓    ✓    ✓    
模型C贡献:  ✓    ✓    ✓    ✓    ✓    ✓    (SVD降维)
```

第4-6层只有模型B和C贡献，模型A的语义在第3层断裂 → 梯度回传时被随机初始化的第4层噪声淹没

### 2.3 MoE 专家路由未对齐（P1）

`SelfAssemblingModel.__init__`（model.py:254-261）：
```python
if self.hardware.ram_mb > 8000:
    n_experts = min(4, self.hardware.ram_mb // 4000)
    layers["moe"] = nn.ModuleList([...])  # 4个专家
    layers["moe_gate"] = nn.Linear(self.d_model, n_experts)
```

但 `build_language_model_tree` 完全没有处理 MoE 的合并！
- 源模型有 MoE → 权重注入时丢失
- 多个源模型的 MoE → 未合并，只是顺序覆盖
- forward 中 MoE 参与计算（model.py:474-481），但生成路径B不经过 MoE

### 2.4 lm_head 对齐问题（P2）

源模型 lm_head：
- Qwen3.5-0.8B: `[248320, 1536]`
- Qwen3-0.6B: `[151936, 1024]`
- Qwen2.5-0.5B: `[32000, 896]`

合并后 lm_head: `[50000, 1024]`

**问题**：
1. 词表内容没有对齐！不同模型的 token id 含义不同
2. SVD 降维只是单模型操作，不是多模型合并
3. 多模型注入是顺序覆盖（后覆盖前），不是加权融合

### 2.5 embedding 词表对齐问题（P2）

同 lm_head 问题，不同模型的 embedding 词表未对齐：
- token id 100 在模型A是"的"，在模型B可能是"äł"
- 直接注入会导致语义错乱

## 三、修复方案

### P0: 修复生成路径B（最关键，立即执行）

在 `generate_from_cognitive_state` 中加入 core_encoder 处理：

```python
def generate_from_cognitive_state(self, cognitive_state, max_new_tokens=32, temperature=0.7):
    self.eval()
    if cognitive_state.dim() == 1:
        cognitive_state = cognitive_state.unsqueeze(0)
    
    # 1. 认知状态 → 语言种子
    lang_seed = self.layers["cognitive_to_language"](cognitive_state)  # [1, d_model]
    
    # 2. 生成第一个 token
    first_logits = self.layers["lm_head"](lang_seed)
    first_logits = first_logits / max(temperature, 1e-6)
    first_token = torch.argmax(first_logits, dim=-1, keepdim=True)
    generated = first_token
    
    # 3. 构建输入序列
    hidden = lang_seed.unsqueeze(1)  # [1, 1, d_model]
    
    # 4. 自回归生成（关键修复：每步经过 core_encoder）
    for _ in range(max_new_tokens - 1):
        # 经过 core_encoder 进行 self-attention
        x = self._run_core_encoder(hidden)  # 新增方法
        logits = self.layers["lm_head"](x[:, -1:, :])
        logits = logits / max(temperature, 1e-6)
        probs = torch.softmax(logits, dim=-1)
        next_token = torch.argmax(probs, dim=-1)
        generated = torch.cat([generated, next_token], dim=1)
        next_emb = self.layers["embedding"](next_token)
        hidden = torch.cat([hidden, next_emb], dim=1)
    
    return generated
```

### P1: 语言模型树合并处理断点

1. **层映射策略**：
   - 浅层模型权重映射到合并模型的对应层（按比例缩放）
   - 深层用最后一层复制填充（或零初始化 + LayerNorm）

2. **MoE 合并**：
   - 源模型有 MoE → 保留专家权重
   - 多个源模型的 MoE → 专家拼接（总专家数 = min(源专家数之和, 硬件上限)）

3. **词表对齐**：
   - 建立多模型词表的映射关系（相同 token 合并，不同 token 保留）
   - 使用 tokenizer 的词表作为锚点

### P2: lm_head/embedding 多模型合并

1. 建立词表对齐映射
2. SVD 降维时考虑多模型权重的加权融合
3. 不同模型的 lm_head 权重按方向标签加权（code方向偏重code模型，chat方向偏重chat模型）

## 四、验证标准

1. **P0 验证**：生成路径B输出可读中文（即使训练步数少）
2. **P1 验证**：合并后模型各层权重非空，无断点
3. **P2 验证**：多模型词表对齐，token id 语义一致

## 五、与现有文档的联动

- [WBCCM_ITERATION_AND_CONSCIOUSNESS_VERIFICATION.md](./WBCCM_ITERATION_AND_CONSCIOUSNESS_VERIFICATION.md)
  - P0语言中枢单点突破 → 本文档细化生成路径修复
  - P1梯度通路修复 → 本文档细化树合并断点修复
- [project_memory.md](../../memory/projects/...)
  - 2026-07-29 认知种子传递修复 → 本档修复生成路径B的下一步

## 六、参数拉伸损失量化分析（用户核心洞察验证）

> 用户判断："合并的语言模型架构当中参数就会产生断裂，需要拉伸参数的区间和层数，
> 在这个过程中必然导致这个参数损失和参数损坏，参数变化"

### 6.1 实际参数名对齐问题（比预期更严重）

**目标模型 core_encoder.0 的实际参数**：
```
fha.in_proj_weight: (3072, 1024)   ← QKV 合并矩阵 (1024*3)
fha.in_proj_bias:   (3072,)
fha.out_proj.weight: (1024, 1024)
fha.out_proj.bias:   (1024,)
ff1.weight: (4096, 1024)   ff1.bias: (4096,)
ff2.weight: (1024, 4096)   ff2.bias: (1024,)
norm1.weight/bias: (1024,)
norm2.weight/bias: (1024,)
```

**源模型（Qwen）的参数**：
```
transformer.layers.N.self_attn.q_proj.weight: (1024, 1024)
transformer.layers.N.self_attn.k_proj.weight: (1024, 1024)
transformer.layers.N.self_attn.v_proj.weight: (1024, 1024)
transformer.layers.N.self_attn.o_proj.weight: (1024, 1024)
```

**映射断点**：外部 `q_proj`/`k_proj`/`v_proj` → `attn_q`/`attn_k`/`attn_v`，
内部 `in_proj_weight` → `attn_qkv`，**分类不匹配，QKV 权重无法注入**！

### 6.2 拉伸操作导致的损失类型

| 操作 | 场景 | 损失类型 | 严重程度 |
|------|------|----------|----------|
| **SVD 降维** | [1024,3072]→[1024,4096] | 丢弃小奇异值方向 | 中 |
| **补零** | [1024,2688]→[1024,3072] | 引入384行零向量 | **高** |
| **均匀采样** | [248320,1024]→[50000,1024] | 丢失80% token embedding | **高** |
| **repeat复制** | [896,896]→[1024,896] | 重复128行 | 中 |
| **层复制** | 第3层→第4-6层 | 重复信息，梯度同质化 | **高** |
| **加权融合** | 多模型平均 | 语义混合，方向丢失 | 中 |

### 6.3 三模型注入损失量化

**模型A (Qwen3.5-0.8B)**: d=1024, layers=25, vocab=248320
- ✅ d_model 完全匹配（1024→1024）无 SVD 损失
- ⚠️ 层数: 25→6，丢失第7-25层权重（76%层丢失）
- ⚠️ 词表: 248320→50000，均匀采样丢失80% embedding
- ⚠️ QKV: 需要合并 q/k/v → in_proj（无损但需要代码支持）

**模型B (Qwen3-0.6B)**: d=1024, layers=28, vocab=151936
- ✅ d_model 完全匹配
- ⚠️ 层数: 28→6，丢失79%层
- ⚠️ 词表: 151936→50000，丢失67%

**模型C (Qwen2.5-0.5B)**: d=896, layers=24, vocab=151936
- ❌ d_model 不匹配（896→1024），需补零（128列零向量）
- ⚠️ 层数: 24→6，丢失75%
- ⚠️ FFN: [4864,896]→[4096,1024]，SVD+补零双重损失
- ⚠️ QKV: [2688,896]→[3072,1024]，补零384行+128列

### 6.4 核心结论

**用户判断完全正确**：参数拉伸必然导致损失，具体表现为：

1. **层断裂**（最严重）：25层→6层，76%的深层语义丢失
2. **词表断裂**：248320→50000，80%的token embedding丢失
3. **维度断裂**：896→1024补零，引入零向量破坏权重分布
4. **QKV合并断裂**：q_proj/k_proj/v_proj → in_proj_weight 需要concat，当前未实现

**断点填充（层复制）的副作用**：
- 把第3层权重复制到第4-6层 → 这些层学到相同的东西
- 梯度回传时，第4-6层的梯度完全相同 → 无法差异化学习
- 等效于只有3层有效，后3层是"复读机"

### 7. 新方案：从"有损拉伸"转向"无损对齐"

#### 方案A: 保持源模型原始架构（推荐）
```python
# 不拉伸，只注入完全匹配的权重
# d_model=1024 的模型（Qwen3.5/Qwen3）直接注入
# d_model=896 的模型（Qwen2.5）不注入 core_encoder，只注入 embedding/lm_head
```

#### 方案B: QKV 合并注入（修复 P0）
```python
# 把 q_proj + k_proj + v_proj concat 成 in_proj_weight
def merge_qkv_to_in_proj(state_dict, layer_idx):
    q = state_dict[f"...q_proj.weight"]  # [1024, 1024]
    k = state_dict[f"...k_proj.weight"]  # [1024, 1024]
    v = state_dict[f"...v_proj.weight"]  # [1024, 1024]
    in_proj = np.concatenate([q, k, v], axis=0)  # [3072, 1024]
    return in_proj  # 无损合并
```

#### 方案C: 词表对齐注入（修复 P1）
```python
# 不用均匀采样，而是建立词表映射
# 只注入两个词表共有的 token
def align_vocab_embedding(src_emb, src_vocab, tgt_vocab):
    tgt_emb = zeros([len(tgt_vocab), d_model])
    matched = 0
    for token, idx in tgt_vocab.items():
        if token in src_vocab:
            tgt_emb[idx] = src_emb[src_vocab[token]]
            matched += 1
    return tgt_emb, matched  # 只覆盖匹配的 token
```

#### 方案D: 渐进式层数对齐（修复 P2）
```python
# 不用层复制，而是用知识蒸馏
# 用源模型的第N层输出作为目标模型第N层的监督信号
# 让目标模型自己学习如何从第3层过渡到第4层
```

## 九、L3 张量层统一分散注入原则（2026-07-30 固化）

> 用户："关键是在于合并和分散，哪个更好用...究竟是分散的，又是合并的，究竟怎么回事儿？
> 该如何才能统一全部？注入到这个认知意识矩阵当中。"
> 用户："为什么要合并呢？...最初的设计方案，都是分开的注入方式。"

### 9.1 三层分离/合并概念澄清

项目存在三个层面的"分离/合并"，曾被混为一谈导致混乱：

| 层面 | 含义 | 项目设计 |
|------|------|---------|
| **L1 文件层** | 模型代码/参数权重/训练数据 分开存储 | ✅ 一直分离 |
| **L2 迭代叠加层** | 多版本权重通过 `CognitiveWeightStack` 累积融合 | ✅ 一直叠加 |
| **L3 张量层** | Q/K/V 注意力权重是分开存(分散)还是打包存(合并) | ❌ 曾混乱→现已统一 |

**关键结论**：
- L1、L2 一直是分离+叠加的，**从未合并过**
- 用户感知的"合并"实际指 **L3 张量层**
- L3 合并是降级路径逼出来的临时补丁，**不是设计**

### 9.2 L3 统一原则

**L3 张量层强制采用分散注入作为唯一标准**，4头transformer 的 Q/K/V/I 四个独立投影为唯一规范：

```
源模型(分散)        目标模型(分散)           认知意识矩阵
q_proj.weight  →   W_Q.weight
k_proj.weight  →   W_K.weight
v_proj.weight  →   W_V.weight
(无)           →   W_I.weight          ←   consciousness_state
(无)           →   intent_weight_net   ←   intent_weight
(无)           →   intent_bias_mlp     ←   coherence
```

### 9.3 已执行的修复（2026-07-30 设计 / 2026-07-31 落地验证）

| 修复项 | 文件 | 说明 | 状态 |
|-------|------|------|------|
| 修复1: 删除合并注入策略2 | [pretrained_inject.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/pretrained_inject.py) | `_merge_qkv_to_in_proj` 仅保留分散注入分支,原策略2(in_proj_weight)已废弃 | ✅ 2026-07-30 |
| 修复2: 移除 fallback 降级 | [compat.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/transformer/four/head/compat.py) | `FourHeadAttention`/`EnhancedFourHeadAttention` 加载失败直接 `raise RuntimeError`,不再降级到 `nn.MultiheadAttention` | ✅ 2026-07-31 |
| 修复3: 案例文档固化 | [INJECTION_UNIFICATION_CASE.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/archive/tasks_completed/INJECTION_UNIFICATION_CASE.md) | 完整记录L3统一决策与演化溯源 | ✅ 2026-07-30 |
| 修复3: 架构原则固化 | 本文档 9.1-9.5 | 在 `ARCHITECTURE_ALIGNMENT_AND_TREE_MERGE.md` 中固化原则与禁止事项 | ✅ 2026-07-30 |

### 9.3.1 落地验证结果（2026-07-31）

通过验证脚本 `_tmp_test_inject.py` 实测确认：

- ✅ `ModularAttention` 加载成功，无降级
- ✅ 4头投影矩阵 `W_Q/W_K/W_V/W_I` 形状全部为 `(64, 64)`
- ✅ 注入结果中 `in_proj_weight` 残留 = 0（无合并注入）
- ✅ `W_Q/W_K/W_V` 已 1对1 无损注入（与源 `q_proj/k_proj/v_proj` 差异 < 1e-6）
- ✅ `W_I` 未被注入，保留给认知意识矩阵运行时动态生成

### 9.3.2 名字漂移修复（2026-07-31 P0-fix）

落地验证时发现 3 处名字漂移问题阻塞 `ModularAttention` 加载，已通过别名修复：

| 文件 | 旧名 | 新名（实际定义） | 修复方式 |
|------|------|----------------|---------|
| [model_factory.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/models_base/model_factory.py) | `ModelRegistry` | `L3BaseModelRegistry` | 添加 `ModelRegistry = L3BaseModelRegistry` 别名 |
| [consciousness_gate.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/transformer/variants/consciousness_gate.py) | `ConsciousnessGate` | `ConsciousnessGateL424` | 添加 `ConsciousnessGate = ConsciousnessGateL424` 别名 |
| [adaln.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/transformer/variants/adaln.py) | `PatchEmbed` | `PatchEmbedAdaln` | 添加 `PatchEmbed = PatchEmbedAdaln` 别名 |

### 9.4 禁止事项

1. **禁止** 在目标模型中使用 `nn.MultiheadAttention`（其 `in_proj_weight` 是合并形式）
2. **禁止** 在 `_merge_qkv_to_in_proj` 中重新引入合并注入分支
3. **禁止** 在 `FourHeadAttention` 中重新引入 fallback 降级路径
4. **禁止** 用 `np.concatenate([q, k, v])` 把分散权重合并为目标张量

### 9.5 与 L2 迭代叠加的协同

L3 统一分散注入后，参数名稳定为 `W_Q/W_K/W_V/W_I`，不再随降级路径变化。这保证 `CognitiveWeightStack` 的4种叠加策略（加权融合、断点填充等）能正常工作，参数名一一对应。

**详见**: [INJECTION_UNIFICATION_CASE.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/archive/tasks_completed/INJECTION_UNIFICATION_CASE.md)


## 八、4头transformer设计哲学（用户核心澄清）

> 用户："不管有多少层，还是有多少中间路由，还是有多少自动剪裁，我的4头transformer的这个设计。
> 他是为了对接我的认知意识矩阵的呀，不然我为什么不用传统的transformer呢"

### 8.1 4头 ≠ num_heads=4

**4头transformer的真正含义**：4个独立投影头，不是注意力头数。

| 头 | 参数名 | 功能 | 传统transformer |
|----|--------|------|----------------|
| Q | W_Q | 查询投影 | ✅ 有 (q_proj) |
| K | W_K | 键投影 | ✅ 有 (k_proj) |
| V | W_V | 值投影 | ✅ 有 (v_proj) |
| **I** | **W_I** | **意图投影** | ❌ **没有** |

### 8.2 第4个头(I)对接认知意识矩阵

`ModularAttention.forward`（modular_attention.py:226-250）：
```python
# 传统注意力: scores = Q·K^T / √d
content_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale

# 4头注意力多了意图项:
intent_scores = torch.matmul(I, I.transpose(-2, -1)) / scale  # I·I^T
intent_bias = self._compute_intent_bias(I)                     # 意图偏置MLP

# 最终分数 = 内容分数 + 意图权重·意图分数 + 意图偏置
scores = content_scores + self.intent_weight * intent_scores + intent_bias

# 还对接 consciousness_state(意识状态):
intent_w, content_w = self._get_balanced_weights(I, consciousness_state, task_type=None)
scores = content_w * content_scores + intent_w * intent_scores
```

### 8.3 外部语言模型注入的正确策略

**外部模型（Qwen等）只有QKV，没有I**：
- ✅ q_proj → W_Q（可注入）
- ✅ k_proj → W_K（可注入）
- ✅ v_proj → W_V（可注入）
- ❌ W_I → **不注入**（保留随机初始化，这是认知意识接口）
- ❌ intent_weight, intent_bias_mlp, intent_weight_net → **不注入**（认知意识专属）

**之前的错误**：试图把 q_proj+k_proj+v_proj 合并成 in_proj_weight，
但目标模型实际用 W_Q/W_K/W_V/W_I 四个独立投影，导致参数名完全不匹配！

### 8.4 正确的参数名映射

```python
# 正确映射（目标用 W_Q/W_K/W_V/W_I，不是 in_proj_weight）
MAPPING = {
    "q_proj.weight": "W_Q.weight",      # 查询
    "q_proj.bias":   "W_Q.bias",
    "k_proj.weight": "W_K.weight",      # 键
    "k_proj.bias":   "W_K.bias",
    "v_proj.weight": "W_V.weight",      # 值
    "v_proj.bias":   "W_V.bias",
    "o_proj.weight": "out_proj.weight",  # 输出投影
    "o_proj.bias":   "out_proj.bias",
    # W_I 不映射 — 保留给认知意识矩阵
}
```

### 8.5 核心结论

**不能用传统transformer替代4头设计**：
1. 4头transformer的I(意图)头是认知意识矩阵的接口
2. 外部语言模型只能注入QKV部分，I头必须保留
3. 参数名映射应该是 q_proj→W_Q, 不是 q_proj→in_proj_weight
4. intent_weight/intent_bias_mlp/intent_weight_net 是认知意识专属，不注入


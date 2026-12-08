# P522 标准Transformer架构级Bug修复专项方案

> 日期：2026-08-31
> 状态：已修复并验证
> 影响范围：`src/common/L4_0_engines/language/four_head_model.py`

## 一、问题背景

加载Qwen2.5-0.5B预训练权重后，模型生成乱码。经过多轮排查，排除了tokenizer、四头层干扰、FFN映射、vocab_size不匹配、RMSNorm、RoPE freq_base等问题，最终定位到两个架构级bug。

## 二、根本原因

### Bug 1：Q/K/V投影层缺少bias

**现象**：即使从官方模型直接复制权重，logits相对差异仍达166%，官方预测"Paris"，我们预测乱码(id=95525)。

**定位过程**：
1. Embedding输出完全一致（差异0）
2. norm1输出完全一致（差异0）
3. q_proj输出差异巨大：我们std=0.76，官方std=7.92（差10倍）
4. 检查官方q_proj类型：`Linear(in_features=896, out_features=896, bias=True)`
5. 我们的W_Q：`nn.Linear(d_model, n_heads * head_dim, bias=False)`

**根因**：Qwen2.5-0.5B的Q/K/V投影层有bias=True，O投影层bias=False，FFN所有层bias=False。我们的实现全部使用bias=False，导致q/k/v输出缺少偏置项，注意力计算完全错误。

**修复**：将StandardTransformerBlock中的W_Q、W_K、W_V改为bias=True。

```python
# 修复前
self.W_Q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
self.W_K = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
self.W_V = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)

# 修复后
self.W_Q = nn.Linear(d_model, n_heads * self.head_dim, bias=True)
self.W_K = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=True)
self.W_V = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=True)
```

### Bug 2：因果掩码mask类型错误

**现象**：修复bias后，生成不再是乱码，但重复"is is is..."，logits相对差异84.7%。

**定位过程**：
1. 逐层对比隐藏状态：第一层差异35%，逐层放大到100%+
2. 注意力内部对比：norm1/q/k/v/scores完全一致（差异0）
3. **weights差异max_abs=0.999**（几乎完全不同）
4. 检查mask类型：我们的mask是`torch.bool`，官方是`torch.float32`

**根因**：mask生成代码使用`.bool()`后`.masked_fill(mask, float('-inf'))`，但masked_fill在bool张量上不会转换dtype，True仍然是True（数值1），而不是-inf。导致未来token没有被屏蔽，只是加了1.0的偏移，注意力权重完全错误。

```python
# 修复前（错误）
mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
mask = mask.masked_fill(mask, float("-inf"))  # 返回bool张量，True→1.0而非-inf

# 修复后（正确）
mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)
```

## 三、验证结果

### 3.1 与官方模型logits对比

| 指标 | 修复前 | 修复bias后 | 修复mask后（最终） |
|------|--------|-----------|-------------------|
| logits相对差异 | 165% | 84.7% | **0.0002%** |
| logits最大差异 | 27.87 | 20.95 | **0.000041** |
| 预测token | 乱码(id=95525) | "is" | **"Paris"** |

### 3.2 生成测试

**英文**：
- 输入："The capital of France is"
- 输出："Paris. It is the largest city in France and the second-largest city in Europe. It is located in the south of France, on the left bank"

**中文**：
- 输入："什么是人工智能？"
- 输出："它的发展历程是什么样的？人工智能的发展历程可以分为几个阶段，分别是：感知智能、认知智能、代理智能、机器智能..."

### 3.3 检查点

- 文件：`data/checkpoints/language/four_head_language_v6_int8.pt`
- 大小：472.7 MB（<1GB，符合WPS云盘限制）
- 量化：INT8（188个量化参数，144个FP32参数）
- 基础模型：Qwen/Qwen2.5-0.5B-Instruct

## 四、经验教训

1. **架构对齐必须精确到bias**：不同模型的bias配置不同，不能假设所有Linear都bias=False。Qwen2.5的Q/K/V有bias，O/FFN无bias。
2. **mask必须是float类型**：因果掩码必须使用`torch.full(..., float('-inf'))`生成，不能用`.bool()` + `.masked_fill()`。
3. **逐层对比是定位架构bug的有效方法**：从embedding开始，逐层对比隐藏状态，能快速定位差异从哪一层开始。
4. **注意力内部对比能精确定位**：对比q/k/v/scores/weights/attn_out的每一步，能区分是投影层问题、RoPE问题、mask问题还是softmax问题。

## 五、后续工作

1. 实现GGUF权重直接加载（包括bias项的映射）
2. 验证四头认知层和意识矩阵的微调效果
3. 全脑训练引擎端到端接入验证
4. 自定义QwenBPE tokenizer修复或替换为官方tokenizer

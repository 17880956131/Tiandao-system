# P190 三Qwen版本世代循环加载方案与执行记录

> ⚠️ **历史文档标记**
> 本文档为历史验证记录，其中描述的`data/seeds/`目录结构已失效。
> 当前模型文件已统一存储在`data/models/`下，GGUF模型在`data/models/gguf/`。
> 详见 [DOCUMENT_STATUS.md](../DOCUMENT_STATUS.md) 和 [P311_数据目录治理专项方案.md](P311_数据目录治理专项方案.md)。


> 日期：2026-09-06
> 状态：已执行并验证通过

## 一、问题背景

P189验证了"世代循环加载"（第三方权重作基底→训练增量作世代→循环加载）。用户进一步要求：**数据文件夹中的三个Qwen版本，作为三个世代加载进来，循环使用**。

## 二、三Qwen版本盘点

数据文件夹中可用的Qwen版本（均为GGUF量化格式）：

| 世代 | 版本 | 文件 | 架构 | 层数 | d_model | 词表 | 量化 |
|------|------|------|------|------|---------|------|------|
| 世代1 | Qwen2.5-0.5B | `data/seeds/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` | qwen2 | 24 | 896 | 151936 | Q4_K_M |
| 世代2 | Qwen3-0.6B | `data/seeds/Qwen3-0.6B-Q4_K_M.gguf` | qwen3 | 28 | 1024 | 151936 | Q4_K_M |
| 世代3 | Qwen3.5-0.8B | `data/seeds/Qwen_Qwen3.5-0.8B-Q3_K_M.gguf` | qwen35 | 25 | 1024 | 248320 | Q3_K_M |

（注：`data/model_repo/qwen-1.5b-q4`和`qwen-3b-q8`为0字节占位文件，不可用。）

## 三、架构兼容性分析

### 3.1 关键差异

三个版本的**架构完全不同**，不能放入同一个模型实例做增量世代：

1. **Qwen2.5-0.5B**：标准MHA，head_dim = 896/14 = 64
2. **Qwen3-0.6B**：head_dim = **128**（≠ 1024/16 = 64），且带QK-norm（q_norm/k_norm）
3. **Qwen3.5-0.8B**：**SSM+Attention混合架构**（融合QKV 6144维 + SSM状态空间层 + attn_gate），每4层有一个纯注意力层

### 3.2 加载兼容性实测

| 世代 | 映射张量 | 实际加载 | 跳过 | 加载率(按参数量) | 关键组件 |
|------|---------|---------|------|-----------------|---------|
| 世代1 Qwen2.5 | 290 | 290 | 0 | 78.05%（缺lm_head属正常） | 8/8 ✅ |
| 世代2 Qwen3 | 255 | 255 | 0 | **99.57%** | 8/8 ✅ |
| 世代3 Qwen3.5 | 130 | 102 | 28 | 62.11%（SSM/融合QKV跳过） | 4/8 ⚠️ |

### 3.3 代码修改（支持异构架构）

1. **`four_head_model.py` — head_dim显式参数**
   - `StandardTransformerBlock` 增加 `head_dim` 参数（默认 `d_model//n_heads`，保持Qwen2.5兼容）
   - `FourHeadLanguageModel` 增加 `head_dim` 参数并传递
   - RoPE频率使用 `self.head_dim` 而非 `d_model//n_heads`
   - 效果：Qwen3（head_dim=128）255个张量全部加载成功

2. **`gguf_weight_loader.py` — 异构架构尽力加载**
   - `load_to_model` 改为逐键按形状匹配：shape匹配→加载；不匹配→跳过（不崩溃）
   - 新增统计：`loaded_tensors` / `skipped_mismatch` / `skipped_mismatch_keys`
   - 效果：Qwen3.5的SSM/融合QKV层安全跳过，FFN/embedding正常加载

## 四、世代循环加载方案

### 4.1 架构设计

```
三个Qwen版本（架构不同）
    ↓ 各自独立实例（不共享权重）
世代1 = Qwen2.5-0.5B 实例  ←→  世代2 = Qwen3-0.6B 实例  ←→  世代3 = Qwen3.5-0.8B 实例
    ↓
按需加载（只驻留当前世代，省内存）
    ↓
循环切换: gen1 → gen2 → gen3 → gen1（环形）
```

### 4.2 配置驱动

`configs/multimodal_weights.yaml` 新增 `language_generations` 配置段：

```yaml
language_generations:
  enabled: true
  loop_mode: "cycle"       # cycle=环形切换 / manual=手动指定
  current_generation: 1    # 当前世代
  generations:
    - name: "gen1_qwen2.5_0.5b"
      model_path: ".../Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
      arch: {vocab_size, d_model, n_layers, n_heads, num_kv_heads, d_ff, max_seq_len}
    - name: "gen2_qwen3_0.6b"
      ...
      arch: {..., head_dim: 128}   # Qwen3的head_dim显式指定
    - name: "gen3_qwen3.5_0.8b"
      ...
```

### 4.3 代码实现（Mixin模式，P168）

新增 `src/common/L4_1_models/transformer/generation_cycle_mixin.py`：

- `load_generation_cycle(gen_index)`：按配置创建模型+加载GGUF权重（尽力加载）
- `next_generation()`：环形切换到下一世代（gen_N→gen_1）
- `unload_generation(model)`：释放世代模型（gc + CUDA cache清理）

接入方式：`MultimodalWeightLoader` 继承 `GenerationCycleMixin`（主类保持精简，符合P168）。

## 五、验证结果

### 5.1 三世代循环切换（配置驱动端到端）

| 循环 | 世代 | 加载张量 | 跳过 | logits均值 | 有限性 |
|------|------|---------|------|-----------|--------|
| 1 | gen1 Qwen2.5-0.5B | 290 | 0 | 3.139 | ✅ |
| 2 | gen2 Qwen3-0.6B | 255 | 0 | 3.806 | ✅ |
| 3 | gen3 Qwen3.5-0.8B | 102 | 28 | 1.950 | ✅ |
| 4 | gen1（环形回归） | 290 | 0 | 2.742 | ✅ |

**结论：✅ 世代循环切换正常（gen1→gen2→gen3→gen1），各世代独立推理，输出有差异。**

### 5.2 架构审查

- `scripts/architecture_audit.py`：**CRITICAL: 0**，无新增严重问题

## 六、使用方式

```python
from common.L4_1_models.transformer.multimodal_weight_loader import MultimodalWeightLoader

# 初始化（读取multimodal_weights.yaml的language_generations配置）
loader = MultimodalWeightLoader(
    config_path='configs/multimodal_weights.yaml')

# 加载指定世代
result = loader.load_generation_cycle(gen_index=1)
model = result['model']  # Qwen2.5-0.5B完整模型（num_loops=4循环增强）
model.eval()

# 循环切换到下一世代
result = loader.next_generation()  # gen1→gen2→gen3→gen1

# 释放世代（省内存）
loader.unload_generation(model)
```

## 七、与世代机制的关系

| 机制 | 作用 | 关系 |
|------|------|------|
| P189世代循环（训练增量） | 同一模型多代权重迭代 | 基底+Σdelta，可重建/融合 |
| P190世代循环（多版本） | 三个Qwen版本循环切换 | 各自独立实例，按需加载 |

**互补关系**：
- P190的世代1/2/3（第三方基底）是"来源"——承载Qwen原生能力
- P189的训练增量世代是"进化"——在基底上训练产生的全脑模型演化
- 两者可组合：P190循环提供不同基底，P189在选定基底层上累积训练世代

## 八、注意事项

1. **Qwen3.5部分加载**：SSM+融合QKV层无法映射到四头模型（架构本质差异），仅embedding/FFN/norm加载（62%）。如需完整使用Qwen3.5，需四头模型支持SSM架构（后续方向）。
2. **内存管理**：三个模型同时驻留约7GB（FP32），采用按需加载只驻留当前世代（约2.4GB）。
3. **词表差异**：Qwen3.5词表248320，创建模型时用对应词表大小，不能混用。
4. **head_dim显式化**：Qwen3需在arch中指定head_dim=128，否则形状不匹配。

## 九、关联文件

| 文件 | 说明 |
|------|------|
| `src/common/L4_1_models/transformer/generation_cycle_mixin.py` | 新增：世代循环加载Mixin |
| `src/common/L4_1_models/transformer/multimodal_weight_loader.py` | 修改：接入Mixin+解析世代配置 |
| `src/common/L4_0_engines/language/four_head_model.py` | 修改：head_dim显式参数 |
| `src/common/L4_1_models/transformer/gguf_weight_loader.py` | 修改：异构架构尽力加载 |
| `configs/multimodal_weights.yaml` | 修改：language_generations配置段 |
| `data/seeds/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` | 世代1（379.4MB） |
| `data/seeds/Qwen3-0.6B-Q4_K_M.gguf` | 世代2（461.8MB） |
| `data/seeds/Qwen_Qwen3.5-0.8B-Q3_K_M.gguf` | 世代3（494MB） |

## 十、后续待办

- [ ] Qwen3.5的SSM架构支持（需设计SSM块并映射ssm_*权重）
- [ ] 世代循环与训练引擎对接（选定世代后在其上训练，训练增量push回世代栈）
- [ ] 世代间对比验证（同一prompt在不同世代的生成质量对比）

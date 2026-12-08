# P209 模型侧: 循环机制与 KV cache 增长关系

**文档编号**: P209 (分类拆分 - 模型侧)
**创建日期**: 2026-09-08
**状态**: ✅ 已优化验证通过

## 文件归类说明

**本文件归类**: `1_model_side/` 模型侧优化

**归类原因**: 本章内容聚焦模型内部结构行为 — `num_loops` 循环机制如何影响 `StandardTransformerBlock` 的 KV cache 行为,以及四头层不产生 KV cache 的模型架构特性。所有分析均围绕模型内部前向传播、KV cache 保存/覆盖机制,属于模型架构层面的认知,不涉及系统配置或基础设施。

**涉及章节**:
- 第八章: 循环机制与 KV cache 增长关系 (8.1-8.6)

---

## 八、循环机制与 KV cache 增长关系

### 8.1 实测数据 (FourHeadLanguageModel, n_layers=2, kv_heads=2, head_dim=32)

| 循环次数 (num_loops) | seq_len=64 | seq_len=512 | 说明 |
|---------------------|-----------|-----------|------|
| 1 | 16,384 元素 | 131,072 元素 | 基准 |
| 2 | **16,384** (不变) | **131,072** (不变) | 循环时覆盖, 不累积 |
| 4 | **16,384** (不变) | **131,072** (不变) | 同上 |
| 8 | **16,384** (不变) | **131,072** (不变) | 同上 |

**关键发现**: 循环 1→8 次, KV cache 大小完全不变。`StandardTransformerBlock.forward` 每次循环**覆盖** `_kv_cache`, 不是累积。

### 8.2 KV cache 实际增长公式 (线性, 非指数)

```
KV_size = 2 × n_layers × kv_heads × head_dim × seq_len
         ↑      ↑          ↑         ↑          ↑
        常数   常数       常数     常数     唯一变量

实际占用 (fp16): KV_size × 2 bytes
```

### 8.3 各机制与 KV cache 的关系

| 机制 | 对 KV cache 的影响 | 实际关系 |
|------|-------------------|---------|
| seq_len (序列长度) | **线性增长** | KV ∝ seq_len — 唯一变量 |
| n_layers (层数) | 线性增长 | KV ∝ n_layers — 构造时固定 |
| num_loops (循环次数) | **不影响保存的 KV** | 推理时覆盖; 训练时计算图 N 倍 |
| 自适应循环 | 间接影响 | 复杂度高→循环多→**计算量**增加, KV 不变 |
| kv_heads / head_dim | 线性增长 | 构造时固定 |
| 四头层 (认知层) | **不产生 KV cache** | 产生 cognitive state (4 个专家头的 hidden state) |

### 8.4 循环机制详解

```
┌──────────────────────────────────────────────────────────────────┐
│  标准层循环机制 (num_loops):                                    │
│  同一组 layers 重复使用 N 次                                    │
│  ├─ 推理时: KV cache 覆盖 (只保存最后一次)  → 压缩有效        │
│  ├─ 训练时: 计算图保留所有循环 → 显存压力来自计算图, 非 KV   │
│  └─ 虚拟层数 = num_loops × n_layers (循环=虚拟层数扩展)       │
│                                                                 │
│  四头层 (FourHeadCognitiveLayer):                               │
│  ├─ 不产生 KV cache (无注意力机制)                            │
│  ├─ 产生 4 个专家头的 cognitive state                          │
│  └─ 压缩对象是 cognitive state, 不是 KV cache                  │
│                                                                 │
│  层数自适应:                                                    │
│  ├─ 项目中 n_layers 构造时固定 (不运行时增减)                 │
│  └─ 但 num_loops 相当于"虚拟层数"自适应                       │
│                                                                 │
│  维度自适应:                                                    │
│  ├─ d_model, head_dim 构造时固定                               │
│  ├─ head_dim 可通过参数指定 (≠ d_model/n_heads)              │
│  └─ 自适应循环次数根据输入复杂度调整 (非维度自适应)           │
│                                                                 │
│  压缩精炼循环的作用位置:                                        │
│  ├─ 标准层: 压缩 KV cache (推理时有效)                        │
│  ├─ 四头层: 压缩 cognitive state (4个专家的 hidden state)     │
│  └─ 世代栈: 管理 checkpoint 滚动窗口 (训练世代)              │
└──────────────────────────────────────────────────────────────────┘
```

### 8.5 压缩精炼循环能解决什么? 不能解决什么?

| 能解决 | 不能解决 |
|--------|---------|
| ✅ 推理时保存的 KV cache (覆盖最后一次) | ❌ 训练时计算图的中间状态 (梯度反传需要) |
| ✅ 长序列的 KV cache (seq_len 大) | ❌ 循环机制产生的计算量 (num_loops × FLOPS) |
| ✅ 四头层的 cognitive state | ❌ 模型权重本身的占用 |
| ✅ 世代栈的滚动窗口 (checkpoint) | ❌ 前向传播时的峰值内存 (attention 矩阵) |
| | ❌ 训练时计算图显存 → 需要梯度检查点 |

### 8.6 结论

KV cache 是**线性增长** (不是指数), 唯一变量是 `seq_len`; 循环机制 (`num_loops`) 不增加 KV cache (覆盖, 不累积), 但增加**计算量**; 压缩精炼循环能解决推理时的 KV cache 和 cognitive state, 但**不能解决训练时计算图的显存压力** — 那需要梯度检查点 (gradient checkpointing) 或混合精度训练来解决。

---

## 原文档位置

本文档内容源自原文档:
- **路径**: `c:\Users\17880\Desktop\Tiandao-system\docs\problems\P209_上下文压缩精炼循环问题诊断与优化.md`
- **原文档章节**: 第八章 (8.1-8.6)
- **原文档状态**: ✅ 已优化验证通过

**关联文件**:
- [src/common/L4_0_engines/language/four_head_model.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/language/four_head_model.py) — `StandardTransformerBlock` (含 KV cache 保存机制)
- [configs/context_lifecycle.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/context_lifecycle.yaml)

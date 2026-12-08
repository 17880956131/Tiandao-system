# 意图 Transformer（Intent Transformer）机制设计文档：意图注入方案演进

> **[P435] 正名注记（2026-10-01）**：本文档原题"四头注意力机制设计文档"。"四头"指 **Q/K/V/I 四个角色头**（三个标准注意力角色 + 一个意图通道，I 头对接认知意识矩阵），**不是注意力头数**（ModularAttention 的 num_heads 默认 8，与"四头"无关），也不是 4 个输入头。**统一称谓：意图 Transformer（Intent Transformer）**。正文中出现的"四头"均为该称谓的历史写法。
>
> 版本：v4.0（2026-08-07 P53 冷启动归因定稿）
> 日期：2026-08-07
> 状态：**P53 冷启动验证推翻"机制已弃"定论——坍缩归因为"预训练 decoder 权重 + 随机四头残差初始化失配"，非机制缺陷**。
> 方案现状：P42 独立投影（A 模式）长训稳定；P43 概率中线 + P44 条件注入在**加载预训练权重**时坍缩，但在**无权重冷启动**（P53）下全程稳定（8ep 不坍缩、pos_std 13×）。详见 §10.8。

---

## 0. 方案演进（决策记录）

| 版本 | 方案 | 实测结果 | 结论 |
|------|------|---------|------|
| P42 | 独立投影 I（intent_from_midline=False） | 8ep×600 CJK 0.97 稳定 | ✅ 稳定但 I 非"意图"（普通特征） |
| P43 | 概率中线注入 I + 门控回指 | 4 轮长训全部坍缩（0.98→0.30） | ❌ 自指闭环，已弃 |
| P44 | 条件注入 I（intent_from_condition） | **长训仍坍缩（0.97→0.25→0.58，avg_len 65→1.5）** | ❌ 输出残差注入致坍缩，已弃 |

**核心教训 v1**：把"注意力"（隐式、分布、逐位置的相关性）显式实体化为"意图"再反哺 Q/K/V，会形成自指循环——训练唯一稳定点是消除 I 影响（坍缩）。

**核心教训 v2（P44 长训新增）**：P43（中线来源）与 P44（条件来源）的 I 头来源完全不同，但长训**同样坍缩**（avg_len 均从 65+ 跌到 1.5）。两者的**共同结构**是"输出层直接加性残差注入"（`attn_output += 2.0·strength·I_eff`，residual_scale=2.0）——大尺度残差淹没了预训练注意力的有界输出（V 的凸组合）。**坍缩的真正主因是输出层意图残差的注入方式与强度，而非意图来源**。P42 A 模式（稳定）的 I 头只调制注意力分数（scores），输出保持有界——与 P43/P44 形成决定性对照。

---

> ⚠️ **以下第 1～9 章为 P43 概率中线方案的历史记录（已弃）**，仅作为决策溯源保留：
> 记录了"三角形体系 / 严格因果链 / 拓扑聚合 / 保护期"等被实测推翻的设计思路。
> **当前有效方案见第 10 章 [P44] 第三路径：条件注入**。阅读时以第 10 章为准。

---

## 1. [P43 历史] 核心设计原则

### 1.1 四头排列的因果层次

```
头序:  Q    V    K    I
       │    │    │    │
角色:  扫描 → 载体 → 匹配 → 接收
       │    │    │    │
功能:  找模式 → 带内容 → 对模式 → 取意图
       │    │    │    │
       ▼         ▼
     ┌─────────────────────┐
     │  Q·Kᵀ → softmax     │ ← 中央曲线（概率中线）
     │  = "哪些位置相关"    │   由 Q/K 共同生成
     └─────────┬───────────┘
               │ 加权
               ▼
     ┌─────────────────────┐
     │  midline = softmax  │ ← 意图的唯一来源
     │          (Q·K) @ V  │   V 被中央曲线加权
     └─────────┬───────────┘
               │ 注入
               ▼
     ┌─────────────────────┐
     │  I = W_I(midline)   │ ← 意图接收
     │  (不是独立投影)      │   I 从中央曲线取信号
     └─────────────────────┘
```

### 1.2 硬性约束

| 约束 | 说明 | 违反后果 |
|------|------|---------|
| **I 头必须来自中央曲线** | `I_input = softmax(Q·K) @ V`，不能是 `W_I @ V` 或 `W_I @ [Q,V,K]` | 意图与注意力脱钩，I 头变成独立语义头 |
| **Q/K 先生成中央曲线** | `softmax(Q·Kᵀ / √d_k)` 必须在 V 加权之前计算 | 没有"相关性拓扑"就没有意图 |
| **I 只接收不生成** | I 头不参与中央曲线的计算，只读取筛选后的 V | 意图污染：I 自己产生信号干扰三头共识 |
| **4 头影响 3 头** | I 头通过加性偏置调制 Q/K/V，不是乘性替换 | 乘性门控会"关掉"三头导致坍缩 |

---

## 2. [P43 历史] 三角形体系

### 2.1 三类三角形

| 类型 | 数量 | 形状 | 作用 |
|------|------|------|------|
| **单独三角形** | S×S | V_i → I_j 每个组合一个 | 局部意图绑定：每个 I 位置从哪些 V 位置取意图 |
| **重叠三角形** | S×(S-1)/2 | 多个 V 同时指向同一 I | 竞争与协作：多个语义源合成一个意图 |
| **整体三角形** | 1 | V_all → I_all 包络 | 全局协议：所有 V 语义汇聚为全局意图向量 |

### 2.2 三角形信息流

```
V 列 (语义)                    I 列 (意图)
S1 ●─────┐                     S1 ●
          ├──→ 单独三角形       │
S2 ●──┐  │                    ┌─┘
      │  │                     │  整体三角形
S3 ●──┼──┼──┐                 │  (全局协议)
      │  │  │                  │
S4 ●──┴──┴──┴──→ 重叠三角形   S4 ●
```

### 2.3 三角形的最终产出

| 层次 | 三角形 | 产出 | 用途 |
|------|--------|------|------|
| 局部层 | 单独三角形 | 位置-语义绑定关系 | 每个 I 位置的意图从特定 V 位置提取 |
| 中间层 | 重叠三角形 | 竞争/协作注意力权重 | 多个 V 位置合成完整意图 |
| 全局层 | 整体三角形 | **全局意图协议向量** | 注入 decoder 作为生成偏置信号 |

---

## 3. [P43 历史] 中央曲线的数学定义

### 3.1 概率中线

```
P = softmax(Q · Kᵀ / √d_k)
```

- **P(i,j)**：位置 i 与 j 的语义相关性
- **行向量 P(i,:)**：位置 i 的"关注范围"
- **中央曲线**：P 的每一行都是一个概率分布，总和为 1

### 3.2 意图源

```
midline = P @ V = softmax(Q·Kᵀ / √d_k) @ V
```

- midline 的每个位置 i：`midline_i = Σ_j P(i,j) · V_j`
- 只有与位置 i 相关的 V_j 才能贡献意图
- 这确保 I 头的意图**严格源自三头共识**

### 3.3 假序列退化处理

桥接场景（`language_bridge`）输入为 S=4 的假序列（单语义向量 repeat 4 次），此时：

```
Q = K = V (完全相同)
→ Q·Kᵀ 所有元素 = Q·Qᵀ / √d (常数)
→ softmax 每行 = [0.25, 0.25, 0.25, 0.25] (均匀分布)
→ midline_i = mean(V) (信息归零)
```

**处理策略**：S ≤ 8 且 Q 各位置近似相同时，使用 sigmoid 替代 softmax：

```
P = sigmoid(Q·Kᵀ / √d_k)  # 不强制归一化，保留原始区分度
midline = P @ V             # 每个 V 位置的贡献不被抹平
```

---

## 4. [P43 历史] I 头的三级加工

### 4.1 接收（从中央曲线取信号）

```
I_raw = midline  # 直接接收，无额外投影
```

### 4.2 加工（多层 MLP 级联）

```
I_processed = MLP_stack(I_raw)  # midline_layers 层
```

- 每层：Linear → GELU → Dropout → Linear
- 每 4 层加一次残差：`I_out = I_out + skip`
- 作用：非线性变换，增强意图表达能力

### 4.3 注入（三路径输出）

| 路径 | 公式 | 目标 | 作用 |
|------|------|------|------|
| **残差路径** | `output = output + 2·α·I_processed` | 输出层 | 意图作为输出偏置 |
| **门控路径** | `Q = Q + β·sigmoid(W_g·I_processed)` | Q/K/V 三头 | 加性调制（不替换） |
| **协议路径** | `protocol = mean(I_processed, dim=seq)` | 全局协议 | 注入 decoder 全局偏置 |

---

## 5. [P43 历史] 全局意图协议

### 5.1 协议生成

```python
intent_protocol = I_processed.mean(dim=1)  # (B, H, d_k) → (B, d_model)
intent_protocol = intent_protocol.reshape(B, -1)  # 展平
intent_protocol = self.protocol_proj(intent_protocol)  # 投影到 d_model
```

### 5.2 协议注入

```python
# 在 decoder 层注入
decoder_input = decoder_input + self.protocol_weight * intent_protocol.unsqueeze(1)
```

- `protocol_weight`：可学习标量，初始 0.5
- 协议作为全局偏置，影响所有位置的生成

### 5.3 协议 vs 残差 vs 门控

| 维度 | 残差路径 | 门控路径 | 协议路径 |
|------|---------|---------|---------|
| 作用范围 | 输出层每个位置 | Q/K/V 每个位置 | 全局所有位置 |
| 作用方式 | 加性偏置 | 加性调制 | 全局偏置 |
| 信息粒度 | 逐位置意图 | 逐位置门控 | 全局意图向量 |
| 训练稳定性 | 高 | 中（易坍缩） | 高 |

---

## 6. [P43 历史] 实现规范

### 6.1 代码结构

```python
class ModularAttention(nn.Module):
    def __init__(self, ...):
        # 1. 三头投影（Q/K/V 必须先于 I 计算）
        self.W_Q = nn.Linear(d_model, inner_dim)
        self.W_K = nn.Linear(d_model, inner_dim)
        self.W_V = nn.Linear(d_model, inner_dim)
        
        # 2. I 头加工层（从中央曲线接收，不独立投影）
        self.midline_mlp = nn.Sequential(...)  # midline_layers 层
        
        # 3. I→QKV 门控（加性调制）
        self.W_gate_qkv = nn.Linear(inner_dim, inner_dim * 3)
        
        # 4. 全局协议层（整体三角形产出）
        self.protocol_proj = nn.Linear(inner_dim * num_heads, d_model)
        self.protocol_weight = nn.Parameter(torch.tensor(0.5))
        
    def _compute_scores(self, Q, K, V, I, ...):
        # ========== 严格因果链 ==========
        
        # Step 1: Q·K 生成中央曲线
        scores = Q @ Kᵀ / √d_k
        
        # Step 2: 假序列检测与适配
        if is_pseudo_sequence:
            midline_gate = sigmoid(scores)  # 不归一化
        else:
            midline_gate = softmax(scores)  # 概率中线
        
        # Step 3: 中央曲线加权 V → 意图源
        midline = midline_gate @ V
        
        # Step 4: I 头加工（多层 MLP 级联）
        I_processed = self.midline_mlp(midline_flat)
        
        # Step 5: I→QKV 加性门控（不替换）
        gate = sigmoid(self.W_gate_qkv(I_processed))
        Q = Q + self.intent_gain * gate_Q  # 加性，不乘性
        K = K + self.intent_gain * gate_K
        V = V + self.intent_gain * gate_V
        
        # Step 6: 全局协议聚合
        intent_protocol = I_processed.mean(dim=seq)  # 整体三角形
        
        # Step 7: 重新计算中央曲线（Q/K 已被 I 调制）
        scores = Q @ Kᵀ / √d_k
        
        return scores, I_processed, intent_protocol, (Q, K, V)
```

### 6.2 参数初始化

| 参数 | 初始值 | 说明 |
|------|--------|------|
| `intent_weight` | 0.5 | I 头残差贡献 |
| `intent_gain` | 0.3 | I→QKV 门控强度（降低防坍缩） |
| `protocol_weight` | 0.5 | 全局协议注入强度 |
| `path_gate` | 0.5 | 双路径混合比（保留但弱化） |

### 6.3 训练稳定性保障

| 问题 | 解决方案 |
|------|---------|
| 乘性门控导致坍缩 | 改为加性偏置：`Q = Q + gain·gate` 而非 `Q = Q * (1 + gain·gate)` |
| I 头信号弱 | 保留 2× 残差系数，协议路径独立增强 |
| 假序列退化 | S≤8 自动切换 sigmoid，保持梯度信息 |
| 多头训练不稳定 | 每 4 层加残差，LayerNorm 前置 |

---

## 7. [P43 历史] 验证方案

### 7.1 冒烟测试

- 输入：随机张量 (2, 16, 256)
- 检查：输出形状、梯度正常、无 NaN
- 通过标准：loss 正常下降，生成非空

### 7.2 A/B 短训对比

| 模式 | 配置 | 预期 |
|------|------|------|
| A（独立投影 I） | `intent_from_midline=False` | 稳定但意图与注意力脱钩 |
| B（概率中线 I） | `intent_from_midline=True` | loss 更优，需验证不坍缩 |

### 7.3 长训稳定性

- 训练量：8ep × 600 steps
- 指标：CJK 比例 > 0.8，avg_len > 10
- 通过标准：不坍缩到单字/标点

---

## 8. [P43 历史] 与旧版的差异

| 维度 | 旧版（v1.0） | 新版（v2.0） |
|------|-------------|-------------|
| I 头输入 | softmax(Q·K)@V + V→I 直注（双路径） | 纯 softmax(Q·K)@V（单路径，严格因果） |
| 假序列处理 | sigmoid(Q·K)@V | sigmoid(Q·K)@V（保留） |
| I→QKV 门控 | 乘性：`Q * (1 + gain·gate)` | 加性：`Q + gain·gate` |
| 全局协议 | 无 | 新增 protocol_proj + protocol_weight |
| 双路径 | V→I 直注 + V→K→I 级联 | 保留但弱化（path_gate 初始化 0.5→0.3） |

---

## 附录：三角形体系图示

```
V 列（语义）                     I 列（意图）
  S1 ●──────┐                   S1 ●
            │  单独三角形        │
  S2 ●──┐   │  (V_i → I_j)      │
        │   │                    │
  S3 ●──┼───┼──┐                │  整体三角形
        │   │  │                 │  (V_all → I_all)
  S4 ●──┴───┴──┴──→ 重叠三角形  S4 ●
                    (多 V → 同一 I)

  ┌─────────────────────────────────────┐
  │  Q·Kᵀ → softmax → 中央曲线          │
  │  ↓                                    │
  │  midline = 中央曲线 @ V               │
  │  ↓                                    │
  │  I = MLP(midline)                     │
  │  ↓                                    │
  │  [P43-v3] 拓扑聚合: I += w·(adj@I)   │
  │  ↓                                    │
  │  ┌─ 残差: output += 2·α·I             │
  │  ├─ 门控: Q/K/V += β·gate(I)          │
  │  └─ 协议: protocol = mean(I) → decoder│
  │       └─ [P43-v3] 温度坍缩:          │
  │          gate *= sigmoid(1/T)        │
  └─────────────────────────────────────┘
```

---

## 9. [P43 历史] 多维拓扑 + 叠加态增强（2026-08-07）

### 9.1 拓扑化意图协议（I 头位置间图卷积）

**思想**：小说"多维拓扑矩阵重写 AI 底层"——意图不是孤立的位置向量，而是**流形**。

```
I_eff[j] ← (1-tw)·I_eff[j] + tw·Σ_i P(j,i)·I_eff[i]
```

- 邻接矩阵 `adj = softmax(Q·Kᵀ)`：三头中央曲线本身就是"位置间相关性拓扑"
- 图卷积 = 邻居意图聚合：每个 I 位置携带邻近位置的意图结构信息
- `topo_weight` 可学习（初始 0.3），S≥2 生效，S=1 退化为自身（不破坏单向量桥接）
- `adj` 用 `detach()` 冻结拓扑，避免梯度绕路破坏三头共识

### 9.2 叠加态温度坍缩（生成时意图定形）

**思想**：小说"非布尔概率叠加变量，被观测才坍缩"——意图在生成时才定形。

```
collapse = sigmoid(1/T)          # 坍缩系数
proto_gate = protocol_gate(proto) * collapse
```

| 温度 T | 坍缩系数 sigmoid(1/T) | 语义 |
|--------|----------------------|------|
| 高（探索） | 低 | 意图保持叠加未定形，协议弱注入 |
| 低（确定） | 高 | 意图坍缩为确定方向，协议强注入 |

- 生成时 `temperature` 同时控制 token 采样和协议注入强度
- 训练时 `protocol_temperature=None`，不引入额外调度复杂度

---

# 10. [P44 历史] 第三路径：条件注入

> 版本：v1.1 · 日期：2026-08-07 · 状态：**已弃（长训 4ep×300 仍坍缩）**——保留完整设计记录与数据，供决策溯源

## 10.1 设计动机：自指闭环坍缩根因

P43 四轮长训全部坍缩（v1: 0.97→0.59 / v3: 0.96→0.19 / v4: 0.98→0.30）后，经实测数据分析确认根因是**自指闭环**：

```
[P43 因果链]
Q/K/V ──→ softmax(Q·K) ──→ 概率中线 ──→ I 意图 ──→ 门控回指 Q/K/V ──→ 新概率中线
                        （实体化）        （反哺）           （闭环）
```

- **传统 Transformer 的"意图"本质**：注意力权重是**隐式、分布、逐位置**的相关性度量——它不实体化、不反哺、无循环，所以稳定。
- **P43 的错误**：把注意力显式实体化为 I 意图，再反哺 Q/K/V 形成循环反馈。训练的唯一稳定点是"消除 I 影响"（坍缩）——任何试图保留 I 信号的路径都被梯度推平。
- **P44 的转向**：意图的正确来源是**外部条件**（任务指令 / 用户意图 / 语义向量），而非注意力内部。I 头从外部条件注入，只做输出残差，绝不反哺 Q/K/V——消除自指闭环。

## 10.2 信息流（与 P43 的本质差异）

```
[P44 第三路径]  ★ = 关键（无回指箭头）
                        外部任务条件 (semantic / instruction)
                                    │
                                    ▼
                         cond_proj (Linear, gain=0.1)        ★ 唯一入口，与 Q/K/V 无关
                                    │
                                    ▼
                         midline_mlp（复用，加工意图，每4层残差）
                                    │
                    ┌───────────────┴───────────────┐
                    ▼                               ▼
            I_eff (B,H,1,d_k)               protocol_proj (Linear, gain=0.1)
                    │                               │
                    ▼                               ▼
        intent_residual (输出残差)       全局意图协议 → decoder 条件注入
        = 2·(cond_weight+dyn_w)·I_eff
                    │
                    ▼
              Q/K/V 注意力输出 ──加性──→ 输出层
```

- **I 头不生成 W_gate_qkv / W_I_v_direct**（代码层根本性杜绝回指）——这是与 P43 最关键的差异。
- Q/K/V 走标准注意力：`scores = Q·Kᵀ/√d_k`，与 P43 的"Step 5 重新计算中央曲线"完全不同。
- 无条件时 `intent_condition=None` → 零意图注入（退化安全，不改变 Q/K/V 行为）。

## 10.3 关键实现（modular_attention.py `_compute_scores` 条件分支）

```python
if self.intent_from_condition:
    cond = intent_condition or Q.detach().mean(dim=(2,3)) * 0.0  # 无条件→零意图
    cond = 维度适配(cond, d_model)          # bridge 场景 d_model=64
    cond_flat = self.cond_proj(cond)        # (B, inner)
    mid_out = midline_mlp(cond_flat)        # 每4层残差
    I_eff = mid_out.view(B, H, D).unsqueeze(2)          # (B,H,1,d_k)
    intent_protocol = self.protocol_proj(mid_out)       # (B, d_model) 全局协议
    intent_strength = self.cond_weight + dyn_w          # dyn_w 来自意识状态
    intent_residual = self.residual_scale * intent_strength * I_eff.expand(B,H,S,D)
    scores = Q·Kᵀ/√d_k                     # ★ 标准注意力，Q/K/V 未被调制
    return scores, intent_residual, (Q, K, V)
```

### 参数表

| 参数 | 初始值 | 说明 |
|------|--------|------|
| `cond_proj` | Linear(d_model, inner_dim), gain=0.1 | 条件向量投影为 I 头意图 |
| `protocol_proj` | Linear(inner_dim, d_model), gain=0.1 | 意图→全局协议（decoder 注入） |
| `cond_weight` | 0.5 | 条件注入强度 |
| `residual_scale` | 2.0 | 输出残差系数（沿用 P43-v4） |
| ~~`W_gate_qkv` / `W_I_v_direct`~~ | **不创建** | 无回指通道（核心差异） |

## 10.4 与 P43 的差异对照

| 维度 | P43 概率中线（已弃） | P44 条件注入（当前） |
|------|---------------------|----------------------|
| I 头输入来源 | `softmax(Q·K)@V`（注意力内部） | 外部条件向量 `cond_proj(cond)` |
| 自指闭环 | 有：I → 门控 → Q/K/V → 新中线 | **无**：I 只做输出残差 |
| Q/K/V 是否被 I 调制 | 是（加性门控 + 重算中线） | **否**（标准注意力） |
| 门控路径 | `W_gate_qkv`（sigmoid 加性） | 删除 |
| 拓扑聚合 | `topo_weight` 图卷积 | 删除 |
| 保护期冻结 | 前 2 epoch 冻结 I 机制 | 不需要（无坍缩风险结构） |
| 无条件退化 | 无 | 零意图注入（安全） |
| 训练稳定性 | 4 轮全坍缩 | 短训优 29%，待长训确认 |

## 10.5 调用方适配（e2e_language_bridge.py）

```python
# ① 初始化：bridge 四头切换为条件模式
self._four_head = ModularAttention(..., intent_from_condition=True, midline_layers=2)

# ② 生成：外部条件 = 用户语义向量
if getattr(self._four_head, "intent_from_condition", False):
    attn_kwargs["intent_condition"] = sem.unsqueeze(0)

# ③ 训练：外部条件 = 输入语义均值（batch 级用户意图）
if getattr(self._four_head, "intent_from_condition", False):
    cond_sem = input_semantic.reshape(batch, -1).mean(dim=1)
    attn_kwargs["intent_condition"] = cond_sem
```

## 10.6 验证数据

### 短训（120 步，`_tmp_verify_p44_condition.py`）

| 模式 | loss_first → last | loss_avg | 结论 |
|------|-------------------|----------|------|
| A（独立投影 I，P42 基线） | — | 12.91 | 稳定基线 |
| **C（条件注入 I）** | — | **9.14** | **优 29%**（短训，有误导性） |

### 长训（4ep×300，`_tmp_train_p44_condition_full.py`）★ 定论

| Epoch | avg_loss | cjk | avg_len | 生成样例 |
|-------|----------|-----|---------|---------|
| 1 | 8.92 | 0.97 | **65.5** | 长句 CJK（language_bridge 预训练质量） |
| 2 | 8.78 | 0.50 | **1.5** | "我，" / "，" / "的" |
| 3 | 8.52 | 0.25 | 4.0 | "，，有，" |
| 4 | 8.36 | 0.58 | 1.8 | "是的" / "，：" / "，你" |

**结论：P44 与 P43 同样坍缩**。训练 loss 持续收敛（8.92→8.36，与 P43 一致）但生成自 ep2 起坍缩为标点/短片段（avg_len 65.5→1.5）。

### 三方案长训决定性对照

| 方案 | I 头来源 | 输出注入方式 | ep1→ep4 cjk | avg_len | 判定 |
|------|----------|--------------|-------------|---------|------|
| P42 A | 独立投影 | 只调制**注意力分数**（scores） | 0.97 稳定（8ep） | 长句 | ✅ 稳定 |
| P43 B | 概率中线 | **输出残差**（scale 2.0）+ 门控回指 | 0.98→0.30 | 65→2.9 | ❌ 坍缩 |
| P44 C | 外部条件 | **输出残差**（scale 2.0） | 0.97→0.58 | 65→1.8 | ❌ 坍缩 |

**精化根因**：P43 与 P44 的 I 头来源完全不同（注意力内部 vs 外部条件），坍缩却同样发生——排除"意图来源"因素。共同结构只有"输出层直接加性残差注入"（`attn_output += 2.0·strength·I_eff`）。该残差（≈1.1×I 量级）淹没了预训练注意力的有界输出（V 的凸组合，量级 < 1），使 decoder 输入被退化信号主导 → 生成坍缩。P42 A 只调制 scores（输出保持凸组合的有界性），故稳定。

### 待探索方向（供后续决策，未实施）

1. **低残差注入**：residual_scale 降到 0.1~0.2，让意图残差作为微弱偏置而非主导信号（P43-v4 保护期渐进 0.5→2.0 曾推迟坍缩到 ep3，佐证强度是变量）
2. **scores 级注入**：仿 P42 A，I 头意图调制注意力分数而非输出值（保持输出有界性）
3. **冻结 decoder 微调四头**：language_bridge 预训练 decoder 固定，只训四头对齐（隔离四头学习 vs 全量破坏）

## 10.7 与传统 Transformer 的一致性论证

| 特征 | 传统 Transformer 注意力 | P44 条件注入 |
|------|------------------------|--------------|
| 相关性度量 | 隐式、分布、逐位置 | 隐式（scores 未实体化） |
| 循环 | 无 | 无 |
| 意图来源 | 训练数据隐含 | 外部条件（任务/语义） |
| 四头意义 | 3 头（Q/K/V）+ 扩展 | Q/K/V 三头 + I 头承载外部意图残差 |

P44 保留了"四头架构"的形态（Q/K/V/I 四路），但让 I 头成为**外部条件的载体**，与 Q/K/V 无自指耦合——既满足四头架构约束（不 fallback 到 nn.MultiheadAttention），又避免 P43 的坍缩陷阱。

## 10.8 [P53 归因定稿] 坍缩究竟受哪方面影响

> 2026-08-07 P53 冷启动验证（删除全部语言权重后从零训练）推翻 §10.5 前的"机制已弃"定论。

### 10.8.1 决定性对照（回答"哪方面的影响"）

| 路径 | 权重状态 | 训练量 | 结果 | 结论 |
|------|---------|--------|------|------|
| P42 A | 加载预训练 | 8ep×600 | ✅ 稳定（0.97） | scores 级调制天然稳定 |
| P43 B | 加载预训练 | 4ep×300 | ❌ 坍缩（0.98→0.30） | 输出残差破坏预训练 decoder |
| P44 C | 加载预训练 | 4ep×300 | ❌ 坍缩（0.97→0.58） | 同上（来源无关） |
| P51 | 加载预训练 | 600+步 | ❌ 坍缩（avg_len 2~4） | 三组对照排除参数/输入变量 |
| P52 | 加载预训练+冻结decoder | 4ep×300 | ✅ 稳定（0.97, avg_len 64~67） | 隔离"预训练能力被破坏"路径 |
| **P53** | **无权重冷启动** | **8ep×300** | **✅ 稳定（pos_std 13×，全程不坍缩）** | **无预训练能力可破坏 → 天然稳定** |

### 10.8.2 归因结论

1. **4 头概率中线机制本身无错误**：P53 冷启动（零预训练权重）下，概率中线注入 + I 头输出残差 + 门控回指全程稳定，pos_std 持续增长（9×→13×），位置分辨正常建立
2. **坍缩 = 权重初始化失配现象，非机制缺陷**：加载预训练 decoder 时，decoder 已有成熟语言能力；随机初始化的四头残差注入产生的梯度推动 decoder 退化（训练损失仍在降但生成坍缩）——"能力退化"路径
3. **冷启动 = "能力未建"路径**：decoder 与四头从零共同演化，无预训练能力可被破坏，机制自然平衡；生成质量仅受训练量/语料限制（ep6 cjk 0.89 峰值证实潜力）
4. **P42 A 的特殊性**：只调制 scores（输出保持 V 凸组合有界性），即使加载预训练也不坍缩——是"预训练兼容"路径的稳健选择；但 P53 证明概率中线注入（用户硬约束方案）在冷启动下同样可行

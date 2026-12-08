# L3 张量层注入统一专项案例（分散注入唯一化）

> **创建日期**: 2026-07-30
> **优先级**: P1（架构治理）
> **关联文档**: ARCHITECTURE_ALIGNMENT_AND_TREE_MERGE.md, SELF_ASSEMBLING_MODEL_DESIGN.md, WEIGHT_UNIFICATION_TASK.md
> **状态**: ✅ 已完成并落地验证（2026-07-31）

---

## 一、案例背景

### 1.1 用户核心疑问

> "为什么要合并呢？它和权重参数数据分离的那个机制，还有迭代叠加加载的机制，究竟有没有关联？
> 也就是说为什么我们之前会合并这个注意力权重成一个文件来使用的？
> 不管是开源的，还是我们当初最初的设计方案，都是分开的注入方式。"

### 1.2 关键澄清：三个层面的"分离/合并"被混为一谈

| 层面 | 含义 | 项目设计 |
|------|------|---------|
| **L1 文件层分离** | 模型源代码/参数权重/训练数据 分开存储 | ✅ 一直分离（WEIGHT_UNIFICATION_TASK.md） |
| **L2 迭代叠加层** | 多版本权重通过 `CognitiveWeightStack` 累积融合 | ✅ 一直叠加（4种叠加策略） |
| **L3 张量层分离** | Q/K/V 注意力权重是分开存(分散)还是打包存(合并) | ❌ 混乱源头 |

**核心结论**：
- L1、L2 一直是分离+叠加的，**从未合并过**
- 用户感知的"合并"实际指 **L3 张量层**
- L3 合并是**降级路径逼出来的临时补丁**，不是设计

---

## 二、L3 合并注入的演化溯源

### 2.1 第三方源权重——一直是分散的（从未合并）

Qwen / Llama / Qwen3.5 全部采用分散存储（[pretrained_inject.py:124-126](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/pretrained_inject.py#L124-L126)）：

```
q_proj.weight  [d, d]   ← 独立
k_proj.weight  [d, d]   ← 独立
v_proj.weight  [d, d]   ← 独立
```

**开源生态从未合并过**，这是行业事实。

### 2.2 项目最初设计——也是分散的（4头transformer）

[modular_attention.py:53-57](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/transformer/variants/modular_attention.py#L53-L57)：

```python
if variant in (AttentionVariant.FOUR_HEAD,):
    self.W_Q = nn.Linear(d_model, self._inner_dim)  # 分散
    self.W_K = nn.Linear(d_model, self._inner_dim)  # 分散
    self.W_V = nn.Linear(d_model, self._inner_dim)  # 分散
    self.W_I = nn.Linear(d_model, self._inner_dim)  # 意图头(对接认知意识矩阵)
```

**最初设计就是分散的**，目的是给 I 头(意图)留位置对接认知意识矩阵。

### 2.3 合并是"降级路径"逼出来的临时方案

[compat.py:49-57](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/transformer/four/head/compat.py#L49-L57) 的降级逻辑：

```python
if _MA is None:
    # 兜底: 用传统 MultiheadAttention
    self._inner = nn.MultiheadAttention(...)  # ← PyTorch内置,用合并的in_proj_weight
    self._fallback = True
```

**根因**：PyTorch 内置的 `nn.MultiheadAttention` 官方 API 就是用合并的 `in_proj_weight [3d, d]`，这是 PyTorch 的设计不是我们的设计。当 4头transformer 因循环导入加载失败时，被迫降级到 `nn.MultiheadAttention`，参数形式从分散变成合并。

为兼容这个降级路径，[pretrained_inject.py:530-636](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/pretrained_inject.py#L530-L636) 才写了"策略2：合并注入"，把源模型的 `q_proj+k_proj+v_proj` 用 `np.concatenate` 拼成 `in_proj_weight`。

### 2.4 演化路径图

```
最初设计: 分散 (W_Q/W_K/W_V/W_I)  ← 正确
    │
    ├─ 循环导入bug → ModularAttention加载失败
    │
    ▼
降级兜底: nn.MultiheadAttention (in_proj_weight)  ← PyTorch逼的
    │
    ▼
为兼容降级路径: 写了合并注入策略2  ← 临时补丁
    │
    ▼
混合共存: 又分散又合并  ← 混乱源头
    │
    ▼
2026-07-29 循环导入已修复(延迟导入) → 4头transformer可正常加载
    │
    ▼
2026-07-30 本案例: 废弃合并注入, 统一分散注入  ← 本次执行
```

---

## 三、与 L1/L2 机制的关系分析

### 3.1 与 L1 文件层分离机制——**无关**

- L1 分离是指：模型代码(.py) / 权重(.safetensors) / 数据(.txt) 分开存储
- 合并注入是张量**内部**的组织形式
- **两者完全正交**：无论 Q/K/V 是分散还是合并，都可以文件分离存储
- 用户疑问的"和权重参数数据分离机制有没有关联"——**没有直接关联**

### 3.2 与 L2 迭代叠加机制——**间接冲突**

`CognitiveWeightStack` 的 4 种叠加策略（加权融合、断点填充等）要求**参数名一一对应**才能叠加。

当一次迭代用分散(W_Q/W_K/W_V)、下一次降级成合并(in_proj_weight)时：
- 参数名对不上 → 叠加策略失效
- 断点填充找不到对应位置 → 树杈断点
- 这是之前发现的"fused=71 比 111 更少"的根因之一

**所以合并注入确实破坏了迭代叠加的连贯性**，这是间接关联。

### 3.3 真正的影响：参数损失

用户判断"合并架构参数拉伸必然导致参数损失和损坏"——在 L3 张量层这完全成立：
- `concat([q,k,v])` 本身无损
- 但目标 `in_proj_weight` 形状 `[3d, d]` 与源 `[d, d]×3` 维度不一致时，触发 SVD 降维 → **有损**
- 反过来降级后又想恢复分散 → 需要切片 → **再次有损**

---

## 四、统一方案：L3 张量层强制分散注入

### 4.1 设计原则

**L3 张量层统一采用分散注入**，4头transformer 的 Q/K/V/I 四个独立投影为唯一标准。

### 4.2 三步修复

#### 修复1: 删除 `_merge_qkv_to_in_proj` 策略2（合并注入分支）

[pretrained_inject.py:530-636](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/pretrained_inject.py#L530-L636) 的策略2 整段删除。
保留策略1（分散注入 q→W_Q, k→W_K, v→W_V）作为唯一路径。

#### 修复2: 移除 `FourHeadAttention` 的 fallback 降级

[compat.py:49-57](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/transformer/four/head/compat.py#L49-L57) 的降级路径删除。
ModularAttention 加载失败时直接 `raise RuntimeError`，不再静默降级。

#### 修复3: 文档固化原则

在 [ARCHITECTURE_ALIGNMENT_AND_TREE_MERGE.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/ARCHITECTURE_ALIGNMENT_AND_TREE_MERGE.md) 中新增"L3 张量层统一分散注入原则"章节。

### 4.3 统一后的注入拓扑

```
┌─────────────────────────────────────────────────────────┐
│  外部语言模型权重 (Qwen/Llama, 始终分散)                  │
│    q_proj / k_proj / v_proj                              │
└────────────┬────────────────────────────────────────────┘
             │ 分散注入 (1对1, 无损)
             ▼
┌─────────────────────────────────────────────────────────┐
│  4头transformer (SelfAssemblingModel.core_encoder)      │
│    W_Q ← q_proj    W_K ← k_proj    W_V ← v_proj         │
│    W_I ← (不注入, 留给认知意识矩阵)                       │
│    intent_weight_net ← (不注入)                          │
│    intent_bias_mlp ← (不注入)                            │
└────────────┬────────────────────────────────────────────┘
             │ W_I 输入 = 认知意识矩阵的输出
             │ (consciousness_state, intent_weight)
             ▼
┌─────────────────────────────────────────────────────────┐
│  认知意识矩阵 (CognitiveMatrix)                          │
│    输出: consciousness_state, intent_weight, coherence  │
│    这些直接喂给 W_I 头, 实现"意识注入到注意力"            │
└─────────────────────────────────────────────────────────┘
```

### 4.4 分散注入 vs 合并注入对比

| 维度 | 分散注入 | 合并注入 |
|------|---------|---------|
| 参数损失 | 无（1对1） | 有（concat+可能SVD） |
| 可扩展性 | 可加I头(意图) | 无法加I头 |
| 对接认知意识矩阵 | ✅ 直接通过W_I | ❌ 无I头位置 |
| 调试可读性 | 参数名清晰 | in_proj是黑盒 |
| 与传统架构兼容 | 需4头transformer | 兼容旧MultiheadAttention |
| 与L2迭代叠加兼容 | ✅ 参数名稳定 | ❌ 参数名随降级变化 |

**结论**：分散注入全面优于合并注入，应作为唯一标准。

---

## 五、执行验证清单

- [x] 修复1: 删除 `_merge_qkv_to_in_proj` 策略2 — ✅ 2026-07-30
- [x] 修复2: 移除 `FourHeadAttention` fallback 降级 — ✅ 2026-07-31
- [x] 修复3: 文档固化 L3 统一原则 — ✅ 2026-07-30/31 (案例文档+ARCHITECTURE_ALIGNMENT_AND_TREE_MERGE.md 9.1-9.5)
- [x] 语法检查: Python 编译通过 — ✅ compat.py + pretrained_inject.py
- [x] 注入路径测试: 仅走分散注入分支 — ✅ 验证脚本通过 (W_Q/W_K/W_V 1对1无损, W_I 不注入, in_proj_weight 残留=0)
- [x] 项目记忆更新: 记录本次案例决策 — ✅ project_memory.md 已追加2条约束

## 五.一、落地验证结果（2026-07-31）

通过临时验证脚本实测确认（脚本执行后已删除）：

```
=== INJECTION_UNIFICATION_CASE 修复1+2 验证 ===

[1] ModularAttention 加载: ModularAttention (无降级)
    4头投影矩阵形状: {'W_Q': (64, 64), 'W_K': (64, 64), 'W_V': (64, 64), 'W_I': (64, 64)}
    [OK] Q/K/V/I 四个独立投影矩阵全部就位

[2] in_proj_weight 残留: 0 (应为0)
    [OK] 没有合并注入残留

[3] 分散注入的 W_Q/W_K/W_V keys: 3
    _inner.W_Q.weight
    _inner.W_K.weight
    _inner.W_V.weight

[4] W_I 注入状态: result 中 W_I keys = 0 (应为0, 留给认知意识矩阵)
    [OK] W_I 未被注入, 保留给认知意识矩阵

=== 全部验证通过 ===
```

## 五.二、附带修复：名字漂移阻塞（2026-07-31 P0-fix）

落地验证时发现 3 处名字漂移问题阻塞 `ModularAttention` 加载链路，已通过添加历史别名修复：

| 文件 | 旧名（__init__.py 引用） | 新名（实际定义） | 修复 |
|------|------------------------|----------------|------|
| `L3_0_base/models_base/model_factory.py` | `ModelRegistry` | `L3BaseModelRegistry` | `ModelRegistry = L3BaseModelRegistry` |
| `L4_1_models/transformer/variants/consciousness_gate.py` | `ConsciousnessGate` | `ConsciousnessGateL424` | `ConsciousnessGate = ConsciousnessGateL424` |
| `L4_1_models/transformer/variants/adaln.py` | `PatchEmbed` | `PatchEmbedAdaln` | `PatchEmbed = PatchEmbedAdaln` |

这3处名字漂移属于历史类重命名（参见"同名异义重命名"任务）后的残留，外部 `__init__.py` 仍引用旧名。本案例修复2 移除降级路径后，这些隐藏的导入错误才暴露出来——之前因为有 fallback 兜底，错误被静默吞掉。

---

## 六、后续延伸任务（不在本次范围）

1. **多层映射实现**：源模型25层权重按比例映射到目标6层（解决层断裂）
2. **词表映射机制**：只注入源/目标共有 token embedding（解决词表断裂）
3. **MoE 路由对齐**：build_language_model_tree 处理 MoE 合并
4. **L2 叠加策略验证**：修复后重新跑训练，验证 fused 参数数回升

---

## 七、关联文档索引

- [ARCHITECTURE_ALIGNMENT_AND_TREE_MERGE.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/ARCHITECTURE_ALIGNMENT_AND_TREE_MERGE.md) — 架构对齐与树合并
- [SELF_ASSEMBLING_MODEL_DESIGN.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/archive/tasks_completed/SELF_ASSEMBLING_MODEL_DESIGN.md) — 自组装模型设计
- [WEIGHT_UNIFICATION_TASK.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/WEIGHT_UNIFICATION_TASK.md) — L1 文件层权重统一
- [WBCCM_ITERATION_AND_CONSCIOUSNESS_VERIFICATION.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/WBCCM_ITERATION_AND_CONSCIOUSNESS_VERIFICATION.md) — 全脑迭代与意识验证

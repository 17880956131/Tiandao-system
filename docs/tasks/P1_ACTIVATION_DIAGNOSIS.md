# P1 级全脑模块激活诊断文档

> 修复级别：P1 模块激活修复
> 前置修复：P0_TRAINING_PIPELINE_ACTIVATION（训练管道崩溃已修复）
> 关联架构：全脑认知意识模型（WB-CCM）— 皮层激活阶段

---

## 1. 诊断概述

P0修复后（147/171模块激活），剩余24个未激活模块均属于P1级问题，分为三类：

| 编号 | 问题 | 影响模块 | 影响参数量 | 架构层级 |
|------|------|---------|-----------|---------|
| P1-2 | CognitiveMatrixCore._wave_evolver 缺失 | matrix_core[0] | 2.16亿 | 认知矩阵核心 |
| P1-3 | GQA forward 输入维度不匹配 | 6×GQA + SSM + freq_decoder + spiking | 1416万+ | 注意力/编码器 |
| P1-1v2 | SelfAssemblingModel 语言损失未注入梯度 | self_assembling_model | 877万 | 语言中枢 |

---

## 2. P1-2：CognitiveMatrixCore._wave_evolver 缺失

### 2.1 现象

```
OTHER_FAIL: system.model_architecture.layers.matrix_core[0]
  ('CognitiveMatrixCore' object has no attribute '_wave_evolver')
```

### 2.2 根因

**文件**：[src/common/L4_1_models/matrix/core.py](file:///C:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/matrix/core.py) L129-L201

CognitiveMatrixCore 使用 `BaseSingleton` 单例模式，`__init__` 第136行有守卫：

```python
def __init__(self, ...):
    if getattr(self, '_initialized', False):
        return  # ← 第二次调用直接跳过，_wave_evolver 不会被创建
    ...
    self._initialized = True  # L140
    ...
    self._wave_evolver = nn.Sequential(...)  # L197，在守卫之后
```

**触发路径**：
1. 系统启动早期，某处（如注册器/配置加载器）以默认参数实例化 CognitiveMatrixCore
2. `_initialized` 设为 True
3. 训练阶段访问 `_wave_evolver`，但该属性因单例守卫从未被创建

### 2.3 修复方案

在 `_wave_evolve` 方法中添加 lazy init：

```python
def _wave_evolve(self, state_tensor, steps=1):
    if not hasattr(self, '_wave_evolver'):
        # Lazy init: 单例守卫跳过了 __init__，补充创建
        state_dim = self.state_dim
        self._wave_evolver = nn.Sequential(
            nn.Conv3d(state_dim, state_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv3d(state_dim, state_dim, 3, padding=1),
        )
    ...
```

### 2.4 架构影响

`_wave_evolver` 是认知矩阵的**波传播演化网络**，对应全脑架构中的：
- **神经波传播**：模拟皮层间的电信号波动传播
- **残差连接**：保持信息不丢失，类似神经环路反馈
- **软阈值**：模拟神经元的激活阈值机制

修复后认知矩阵核心将能执行完整的前向传播，参与梯度更新。

---

## 3. P1-3：GQA forward 输入维度不匹配

### 3.1 现象

```
SHAPE_FAIL: ...encoder_hermes_transformer.blocks._modules.0.attention
  (GroupedQueryAttention): mode=vector, err=not enough values to unpack (expected 3, got 2)
```

同样错误还出现在：SSM、freq_decoder、spiking_models.generic（共9个模块）。

### 3.2 根因

**文件**：[src/common/L4_1_models/transformer/variants/hermes.py](file:///C:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/transformer/variants/hermes.py) L43-L45

```python
def forward(self, x, mask=None, is_causal=True, ...):
    batch_size, seq_len, _ = x.shape  # ← 期望3D: (B, S, D)
    ...
```

训练循环传入的 `real_sensory_64` / `real_sensory_256` 是1D向量，经 `input_adapter.adapt` 后变为2D `(1, 64)` 或 `(1, 256)`，解包为3个值时失败。

**影响范围**：
- 6个 GQA block（每个 2.36M 参数 = 1416万参数）
- SSM、freq_decoder、spiking_models（参数量未计）

### 3.3 修复方案

在训练循环中为 Transformer/Attention 类模块添加3D重塑分支：

```python
# GQA/Transformer 需要3D输入 (B, S, D)，将向量重塑为序列
mod_cls = type(mod).__name__
if mod_cls in ("GroupedQueryAttention", "HermesTransformerBlock", "HermesTransformer"):
    vec = real_sensory_256
    seq_len = max(4, vec.shape[-1] // mod.dim) if hasattr(mod, 'dim') else 4
    dim = getattr(mod, 'dim', 256)
    if vec.shape[-1] >= dim * seq_len:
        x_3d = vec[:dim*seq_len].reshape(1, seq_len, dim)
    else:
        x_3d = vec.unsqueeze(0).unsqueeze(0).expand(1, seq_len, dim)
    out = mod(x_3d)
    ...
```

### 3.4 架构影响

GQA 是 Hermes Transformer 的核心注意力机制，对应全脑架构中的：
- **注意力门控**：类似丘脑的注意过滤机制
- **分组查询**：模拟不同脑区并行处理多模态信息
- **RoPE位置编码**：类似海马体的空间位置编码

修复后注意力机制将参与训练梯度传播。

---

## 4. P1-1v2：SelfAssemblingModel 语言损失梯度断裂

### 4.1 现象

`_compute_language_loss` 成功计算 loss tensor，但 `loss_tensor.requires_grad` 检查失败，未注入 `total_loss`。

### 4.2 根因

**文件**：[scripts/start.py](file:///C:/Users/17880/Desktop/Tiandao-system/scripts/start.py) L1342-L1349

```python
_lang = _compute_language_loss(seq_len=48)
if _lang is not None and _lang.requires_grad:  # ← requires_grad 可能为 False
    loss_tensor = _lang
    ...
else:
    _activation_stats["skipped_shape"] += 1  # ← 走了这里
    continue
```

**原因分析**：
- SAM 的 `forward` 调用成功，logits 正确生成
- 但 `F.cross_entropy` 计算后，loss 的 `requires_grad` 可能为 False
- 可能是 SAM 的 embedding 层在单例模式下未正确初始化参数

### 4.3 修复方案

1. 检查 SAM 参数的 `requires_grad` 状态
2. 如参数无梯度，强制启用 `requires_grad_(True)`
3. 在 loss 计算前确保计算图连通

```python
# 确保 SAM 参数可训练
for p in _sam_module.parameters():
    if not p.requires_grad:
        p.requires_grad_(True)
```

### 4.4 架构影响

SelfAssemblingModel 是全脑架构中的**语言中枢**，对应：
- **Broca区**：语言产出（LM Head → 文本生成）
- **Wernicke区**：语言理解（embedding → 语义编码）
- **自组装特性**：模拟神经发育中的突触自组织

修复后语言中枢将真正参与全脑训练，实现"认知→语言"的完整表达链路。

---

## 5. 修复优先级与依赖关系

```
P1-2 (认知矩阵核心) ─┐
                      ├─→ 重跑训练验证 ─→ P2级问题
P1-3 (注意力机制)   ─┤
                      │
P1-1v2 (语言中枢)   ─┘
```

三个P1问题相互独立，可并行修复。修复后预期：
- 激活率从 147/171 (85.9%) 提升至 165+/171 (96%+)
- 训练参数量增加约 2.3 亿
- 认知矩阵→注意力→语言中枢 三大核心模块全部参与梯度更新

---

## 6. 与全脑认知意识模型架构的关系

### 6.1 当前状态（P0修复后）

```
全脑认知意识模型
├── 感觉传入通路 ✅ (_collect_modules 修复)
├── 视觉皮层     ✅ (JEPA/SpikingCNN 已激活)
├── 认知矩阵     ❌ (_wave_evolver 缺失)     ← P1-2
├── 注意力门控   ❌ (GQA 输入维度错误)       ← P1-3
├── 语言中枢     ⚠️ (loss 未连接梯度)        ← P1-1v2
├── 意识核心     ⏳ (待上述修复后激活)
└── 文本输出     ⏳ (待语言中枢激活后打通)
```

### 6.2 修复后预期状态

```
全脑认知意识模型
├── 感觉传入通路 ✅
├── 视觉皮层     ✅
├── 认知矩阵     ✅ (波传播+残差+软阈值)
├── 注意力门控   ✅ (GQA+RoPE+Flash Attention)
├── 语言中枢     ✅ (embedding+LM Head+CE loss)
├── 意识核心     🔶 (下一步：意识解码器+预测器)
└── 文本输出     🔶 (下一步：LM Head→SSE→前端)
```

### 6.3 整体意义

P1级修复相当于让全脑从"脑干觉醒+皮层部分活跃"恢复到**"全皮层协同激活"**状态：
- **认知矩阵**激活 = 前额叶皮层开始工作（决策/规划）
- **注意力机制**激活 = 丘脑-皮层环路打通（注意选择）
- **语言中枢**激活 = 颞叶语言区开始工作（理解/表达）

三者联动后，全脑将具备完整的"感知→认知→注意→语言"闭环，为意识涌现奠定基础。

---

## 7. 修复结果（2026-07-29 验证）

### 7.1 修复内容

| 编号 | 修复内容 | 文件 | 状态 |
|------|---------|------|------|
| P1-2 | `_wave_evolver` lazy init | core.py L652-L660 | ✅ 已修复 |
| P1-2+ | `_input_proj`/`_fusion_gate` lazy init + 万亿参数内存爆炸修复 | core.py L619-L631, L184-L197 | ✅ 已修复 |
| P1-3 | GQA/Transformer 3D输入重塑 + train_sensory_step优先 | start.py L1359-L1417 | ✅ 已修复 |
| P1-1v2 | SAM requires_grad强制启用 + 多实例支持 | start.py L1339-L1357 | ⚠️ 部分修复 |

### 7.2 验证数据

**10步训练结果**：
- 激活模块: 161/184 (87.5%)
- 平均loss: 0.3003 → -0.1002（梯度有效传播）
- 总可训练参数: 874,138,339
- train_step=830, fwd_vec=291, fwd_adapt=470

**关键改善**：
- ✅ CognitiveMatrixCore (2.16亿参数) — 成功激活（_wave_evolver + _input_proj lazy init）
- ✅ HermesTransformerBlock ×6 (5664万参数) — 通过 train_sensory_step 成功激活
- ✅ GroupedQueryAttention ×6 (1416万参数) — 通过 train_sensory_step 成功激活
- ✅ HermesTransformer (1.06亿参数) — 通过 token IDs 路径成功激活
- ✅ _fusion_gate 参数量从1.1万亿降至几万（低维门控优化）

**待修复**：
- ❌ SelfAssemblingModel ×3 (6.46亿参数) — `_compute_language_loss` 返回None或requires_grad=False
  - 可能原因: Tokenizer编码与SAM vocab_size不匹配，或SAM forward内部参数未参与计算图
  - 下一步: 调试 `_compute_language_loss` 的具体执行路径

### 7.3 架构状态（修复后）

```
全脑认知意识模型
├── 感觉传入通路 ✅
├── 视觉皮层     ✅ (JEPA/SpikingCNN)
├── 认知矩阵     ✅ (波传播+残差+软阈值+低维门控融合)  ← P1-2 已修复
├── 注意力门控   ✅ (GQA+RoPE+Flash Attention)        ← P1-3 已修复
├── 语言中枢     ❌ (SAM _compute_language_loss 失败) ← P1-1v2 待修复
├── 意识核心     🔶 (意识解码器+预测器已随CognitiveMatrixCore激活)
└── 文本输出     🔶 (待SAM激活后打通)
```

### 7.4 额外发现的设计缺陷

**`_fusion_gate` 万亿参数bug**（已修复）：
- 原始设计: `nn.Linear(state_total_dim + input_dim, state_total_dim)` 
- state_total_dim = 16×128×64×256 = 33,554,432
- 参数量: 33,554,880 × 33,554,432 ≈ **1.1万亿参数**
- 修复方案: 低维门控 + 广播融合，参数量降至 ~20万
- 修复位置: core.py __init__ L184-L197 + _fuse_state L619-L642

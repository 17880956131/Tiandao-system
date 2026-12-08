# 全脑模型训练稳定性问题根因分析与修复方案 V2

**日期**: 2026-07-25
**级别**: P0（影响训练有效性）
**前置**: 基于 TRAINING_FIX_20260725.md 的修复成果（调用率 97.1%、梯度回传率 94.9%）

---

## 一、问题概述

在 V1 修复（调用率从 38.8% 提升至 97.1%，梯度回传率提升至 94.9%）的基础上，
经多步训练深度诊断发现当前仍存在 5 大类问题：

1. **2 个核心模块运行时失活** — thalamus 与 consciousness_bridge_hilbert 因维度不匹配在 train_step 中失败
2. **梯度消失严重** — 3步训练内辅助模块梯度衰减 40 倍
3. **梯度数量级严重不平衡** — vision_model 与 audio_encoder 梯度差 6 个数量级
4. **Loss 震荡不收敛** — 3步训练内 loss 在 11.35~11.79 之间震荡
5. **可训练参数占比仅 6.62%** — 主 LM 冻结导致 94.3% 参数不参与训练

---

## 二、问题详细分析

### 2.1 【P0】模块运行时失活

#### 2.1.1 thalamus（丘脑）失活

**现象**: 调用失败，错误信息：
```
stack expects each tensor to be equal size, but got [1, 3, 64, 64] at entry 0 and [1, 80, 64] at entry 1
```

**根因**: [brain_core.py#L143](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/neural/brain_core.py#L143) 中 `torch.stack(aligned, dim=0)` 要求所有模态特征形状相同，
但实际传入的：
- `text_features` (sensory_context): 2D 张量
- `vision_features` (audio_context 兜底): 4D 张量 [1, 3, 64, 64]（被误用为 vision）
- `cognitive_features` (hidden): 2D 张量

即使 brain_core.py 内部有维度对齐逻辑（[L131-L139](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/neural/brain_core.py#L131)），但只对齐了最后一维，未处理前面维度的差异。

**配置问题**: [call_specs.yaml#L52-L58](file:///c:/Users/17880/Desktop/Tiandao-system/configs/wiring/call_specs.yaml#L52) 中
```yaml
call_args:
  text_features: sensory_context
  vision_features: audio_context   # 错误：用 audio_context 作为 vision_features
  cognitive_features: hidden
```

#### 2.1.2 consciousness_bridge_hilbert 失活

**现象**: 调用失败，错误信息：
```
mat1 and mat2 shapes cannot be multiplied (1x64 and 128x128)
```

**根因**:
1. call_specs 配置 `consciousness_bridge_hilbert` 别名，但实际注册名为 `bridge`（TrainableConsciousnessBridge）
2. 配置的 `call_method: forward` 不存在，TrainableConsciousnessBridge 没有 forward 方法
3. 即使能调用，输入维度（64）与模块内部 Linear 层（128x128）不匹配

**修复策略**: 改用 `compute_hilbert_state` 方法，并配置维度适配到 `hilbert_dim`（64）

---

### 2.2 【P0】梯度消失

**现象**: 3步训练内辅助模块梯度衰减约 40 倍：

| 模块 | Step 1 max_grad | Step 3 max_grad | 衰减倍数 |
|------|-----------------|-----------------|----------|
| hilbert_space | 0.0057 | 0.00014 | 40x |
| snn_processor | 0.00031 | 0.0000077 | 40x |
| audio_encoder | 0.0000044 | 0.00000011 | 40x |
| dual_cognitive | 0.0000080 | 0.00000020 | 40x |

**根因**: 辅助 loss 权重过小（0.01~0.05），经过多层反向传播后梯度指数级衰减。
主 loss（cross_entropy）的梯度主要流向 vision_model 和 bridge，小梯度模块的梯度被 AdamW 的自适应学习率进一步压缩。

---

### 2.3 【P0】梯度数量级严重不平衡

**现象**: 同一步内不同模块 max_grad 跨 6 个数量级：

| 模块 | max_grad | 相对比例 |
|------|----------|----------|
| vision_model | 1.94 | 基准（1.0） |
| bridge | 0.79 | 0.41 |
| deep_transformer | 0.05 | 0.026 |
| hilbert_space | 0.005 | 0.0026 |
| snn_processor | 0.0003 | 0.00015 |
| audio_encoder | 0.000004 | 0.000002 |

**根因**:
1. 主 loss 直接通过 cross_entropy 流向 vision_model 和 bridge，梯度大
2. 辅助 loss 权重过小，小模块梯度被压制
3. 缺少 gradient clipping，大梯度模块可能震荡

---

### 2.4 【P1】Loss 震荡不收敛

**现象**:
```
Step 1: 11.5492
Step 2: 11.5330  ↓
Step 3: 11.7900  ↑ （反而上升）
```

**根因**:
1. vision_model 梯度过大（1.94）导致单步更新幅度过大，破坏已学到的特征
2. 缺少 gradient clipping
3. 多个辅助 loss 之间存在干扰，未做权重平衡

---

### 2.5 【P1】可训练参数占比低

**现象**:
- 总参数: 347.57M
- 可训练: 23.01M（6.62%）
- 冻结(主LM): 324.56M（94.3%）

**说明**: 主 LM 冻结是设计选择（避免大模型主导训练），但认知模块总参数量偏小（23M），
学习能力有限。此为架构层面问题，本期暂不调整。

---

## 三、修复方案（按优先级执行）

### P0-1: 修复 thalamus 维度失活

**修改文件**:
- `configs/model/wiring/call_specs.yaml` — 修正 call_args 配置
- `src/common/L2_0_tools/connectors/runtime_orchestrator.py` — 添加 thalamus 维度适配

**具体修改**:
1. call_specs.yaml: vision_features 改用 `spiking_vis_feat`（真实视觉特征）
2. runtime_orchestrator.py: 为 thalamus 添加 `flatten_to_2d` 适配模式，统一所有模态到 2D

**验证**: thalamus 调用成功，参数产生梯度

---

### P0-2: 修复 consciousness_bridge_hilbert 维度不匹配

**修改文件**:
- `configs/model/wiring/call_specs.yaml` — 改用 `compute_hilbert_state` 方法，调整输入维度
- `src/common/L2_0_tools/connectors/runtime_orchestrator.py` — 添加维度适配到 128

**具体修改**:
1. call_method: `forward` → `compute_hilbert_state`
2. call_args: `x: sensory_np` → `sensory: sensory_context`
3. 维度适配: pad_to_dim 到 128

**验证**: consciousness_bridge_hilbert 调用成功

---

### P0-3: 增大辅助 loss 权重解决梯度消失

**修改文件**:
- `src/common/L2_0_tools/training/self/evolving/orchestrator/trainer.py` — 调整辅助 loss 权重

**具体修改**:
| 辅助 loss | 原权重 | 新权重 | 说明 |
|-----------|--------|--------|------|
| hilbert_energy | 0.05 | 0.15 | 提升 3 倍 |
| multimodal_reg | 0.01 | 0.05 | 提升 5 倍 |
| audio_reg | 0.01 | 0.05 | 提升 5 倍 |
| snn_reg | 0.05 | 0.10 | 提升 2 倍 |
| deep_fusion_weight | 0.3 | 0.5 | 提升深度认知融合 |

**验证**: 3步训练后辅助模块梯度衰减 < 5 倍

---

### P1-1: 添加 gradient clipping 稳定训练

**修改文件**:
- `src/common/L2_0_tools/training/self/evolving/orchestrator/trainer.py` — 在 backward 后添加 clip_grad_norm_

**具体修改**:
```python
torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
```

**验证**: vision_model 梯度被裁剪到 1.0 以下，loss 不再震荡

---

### P1-2: 分组学习率解决梯度不平衡

**修改文件**:
- `src/common/L2_0_tools/training/self/evolving/orchestrator/trainer.py` — 优化器参数分组

**具体修改**:
| 组别 | 模块 | 学习率 |
|------|------|--------|
| 大梯度组 | vision_model, bridge | 0.0001（降低 10 倍） |
| 中梯度组 | deep_transformer, hilbert_space | 0.001（基准） |
| 小梯度组 | audio_encoder, snn_processor, dual_cognitive | 0.005（提升 5 倍） |

**验证**: 各模块梯度比例在 0.01~1.0 之间

---

### P1-3: 清理 example_module / decorated_module

**修改文件**:
- `configs/model/wiring/call_specs.yaml` — 删除 example_module 和 decorated_module 配置
- `configs/wiring/module_registry.yaml` — 删除对应注册项（如有）

**验证**: 激活率达到 100%（除维度问题模块外）

---

## 四、验证计划

### 4.1 单步验证
- 所有模块调用成功（除已清理的 example_module）
- 所有可训练 nn.Module 产生梯度

### 4.2 多步验证（5步）
- loss 呈下降趋势
- 梯度衰减 < 5 倍
- 梯度比例在 0.01~1.0 之间

### 4.3 流量控制验证
- daily_budget_bytes: 1073741824 (1 GB)
- training_process_interval: 1800s

---

## 五、修复记录

| 序号 | 优先级 | 修复项 | 修改文件 | 验证结果 |
|------|--------|--------|----------|----------|
| 1 | P0-1 | thalamus 维度失活 | call_specs.yaml, runtime_orchestrator.py | 待执行 |
| 2 | P0-2 | consciousness_bridge_hilbert 维度 | call_specs.yaml, runtime_orchestrator.py | 待执行 |
| 3 | P0-3 | 辅助 loss 权重 | trainer.py | 待执行 |
| 4 | P1-1 | gradient clipping | trainer.py | 待执行 |
| 5 | P1-2 | 分组学习率 | trainer.py | 待执行 |
| 6 | P1-3 | 清理示例模块 | call_specs.yaml | 待执行 |

---

## 六、预期效果

| 指标 | 修复前 | 修复后目标 |
|------|--------|------------|
| 模块激活率 | 97.1% (65/69) | **100%** |
| 梯度回传率 | 94.9% (37/39) | **100%** |
| 3步梯度衰减 | 40x | **< 5x** |
| 梯度比例范围 | 0.000002~1.94 | **0.01~1.0** |
| Loss 5步趋势 | 震荡 11.35~11.79 | **稳定下降** |
| 流量控制 | 1 GB | **1 GB**（保持） |

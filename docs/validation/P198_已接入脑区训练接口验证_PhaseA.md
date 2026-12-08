# P198 Phase A：8个已接入脑区训练接口验证

> 创建：2026-09-07
> 定位：Phase A 验证 — 8个"标已接入但未单独验证"脑区的加载+train_step接口验证
> 前置：P197（Phase B 5个待查脑区加载状态盘点）
> 关联：[alignment_strategy.md](../alignment_strategy.md) — 对齐护栏需建立在实际验证基础上

## 一、问题背景

P179 时标"已接入训练"的11个脑区中，3个（视觉/听觉/语言）在 P192/P193 有 loss 下降记录，其余8个**只有"已接入"标签，没有单独验证**：

| 脑区 | P179状态 | P192/P193验证 |
|------|---------|--------------|
| 视觉 | 已接入 | ✅ 有loss下降 |
| 听觉 | 已接入 | ✅ 有loss下降 |
| 语言 | 已接入 | ✅ 有loss下降 |
| 决策 | 已接入 | ❌ 无单独验证 |
| 情绪 | 已接入 | ❌ 无单独验证 |
| 记忆 | 已接入 | ❌ 无单独验证 |
| 推理 | 已接入 | ❌ 无单独验证 |
| 感知整合 | 已接入 | ❌ 无单独验证 |
| 认知核心 | 已接入 | ❌ 无单独验证 |
| 小脑 | 已接入 | ❌ 无单独验证 |
| 强化学习 | 已接入 | ❌ 无单独验证 |

本 Phase A 验证这8个脑区的**加载+train_step接口可执行性**。

## 二、验证设计

### 2.1 验证方法

对每个脑区：
1. 读取 `configs/brain_regions/{name}.yaml` 配置
2. 按 `python_path` 动态 import，按 `class_name` 实例化
3. 统计可训练参数
4. 检查 `train_step` / `train_step_standard` 接口签名
5. 用随机batch跑1步train_step，记录是否报错和loss

### 2.2 通过标准

- 加载不报错
- 可训练参数 > 0
- train_step/train_step_standard可执行（不报错）

## 三、验证结果

### 3.1 逐脑区结果

| 脑区 | 参数 | 接口 | train_step | loss |
|------|------|------|-----------|------|
| decision | 234,761 | train_step(batch, global_step) | ✅ | 0.000000 |
| emotion | 11,846 | train_step(batch, global_step) | ✅ | 0.000000 |
| memory | 139,808 | train_step(batch, global_step) | ✅ | 0.000000 |
| reasoning | 152,321 | train_step(batch, global_step) | ✅ | 0.352211 |
| sensory | 389,888 | train_step(batch, global_step) | ❌→✅→⚠️ | 见3.2 |
| cognitive | 131,712 | train_step(batch, global_step) | ✅ | 0.000000 |
| cerebellum | 147,968 | train_step_standard(batch, global_step) | ✅ | tuple |
| reinforcement_learning | 34,318 | train_step_standard(batch, global_step) | ✅ | tuple |

**加载成功：8/8 = 100%**
**train_step可执行：7/8 = 87.5%**

### 3.2 sensory脑区bug修复记录

**Bug 1（已修复）**：`train_step` 调用 `self.extract_features(images)` 但该方法不存在

```python
# 修复前
features = self.extract_features(images)

# 修复后（backbone_adapter.py line 216）
features = self.forward(images)
```

**Bug 2（测试数据局限，非代码bug）**：修复Bug 1后，conv2d报 `Expected 3D/4D input, got [2, 64]`

原因：sensory是视觉backbone，需要4D图像输入 `[batch, channels, height, width]`，但测试脚本传的是2D随机向量 `[2, 64]`。这不是脑区bug，是测试数据格式不对。

### 3.3 接口签名分布

| 签名类型 | 数量 | 脑区 |
|---------|------|------|
| train_step(batch, global_step) 标准签名 | 5 | decision/emotion/memory/reasoning/cognitive |
| train_step_standard(batch, global_step) 适配签名 | 2 | cerebellum/reinforcement_learning |
| train_step(旧签名) + train_step_standard | 2 | 同上（保留旧接口+新标准接口） |

### 3.4 loss=0问题分析

4个脑区（decision/emotion/memory/cognitive）train_step跑通但loss=0.000000：

**原因**：测试用随机batch的key名（来自wiring.input_sources）与脑区train_step内部期望的key不匹配。脑区在找不到匹配key时返回loss=0（优雅降级）。

**不是bug**：这是测试数据局限。要产生非零loss，需要按脑区期望的数据格式构造batch（如emotion需要VAD标注、decision需要state+reward等）。

**reasoning的loss=0.352211**：唯一产生非零loss的脑区，因为其input_sources（brain_state/memory_state）恰好与随机batch的64维向量兼容。

## 四、发现的问题与修复

### 4.1 已修复

| 问题 | 文件 | 修复 |
|------|------|------|
| sensory train_step调用不存在的extract_features | [backbone_adapter.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/sensory/backbone_adapter.py) | 改为self.forward() |

### 4.2 待处理（非阻断性）

| 问题 | 影响 | 建议 |
|------|------|------|
| 4个脑区loss=0 | 无法验证loss下降 | 需要按各脑区数据格式构造专用batch |
| sensory需4D图像输入 | 测试数据格式不对 | 需要构造 [2, 3, 64, 64] 图像batch |
| cerebellum/RL有旧+新两套接口 | 架构冗余 | 建议后续统一为train_step_standard |

## 五、更新后的22脑区完成度

| 状态 | 数量 | 脑区 |
|------|------|------|
| ✅ 有loss下降记录（P192/P193） | 3 | 视觉、听觉、语言 |
| ✅ train_step可执行（Phase A） | 7 | 决策、情绪、记忆、推理、认知核心、小脑、强化学习 |
| ✅ 可加载未跑train_step（Phase B） | 5 | dream、world_model、knowledge、sleep、thalamus |
| ⚠️ bug修复后需正确数据（Phase A） | 1 | sensory |
| ❓ 待查 | 6 | 基底节、前额叶细分、顶叶细分、扩散生成、体感区、语音合成 |

**加载完成度：16/22 = 72.7%**（与Phase B后一致）
**train_step可执行：10/22 = 45.5%**（Phase A 7个 + P192 3个）
**有loss下降记录：3/22 = 13.6%**（P192/P193）

## 六、核心结论

### 6.1 架构地基比预期稳

- 8个"标已接入"脑区**全部能加载**，参数量合理（11K-390K）
- 7/8的train_step/train_step_standard**可执行**
- 只发现1个真实bug（sensory extract_features），已修复

### 6.2 "完整训练"的真正阻塞点

不是"代码不能跑"，而是**"数据不匹配"**：

1. 4个脑区loss=0 — 需要专用数据集才能验证loss下降
2. sensory需4D图像 — 需要真实摄像头帧
3. Phase B的5个脑区未跑train_step — 需要验证train_step可执行性

**这解释了为什么22脑区联合训练没跑起来过** — 不是代码崩了，是各脑区数据格式不统一，联合训练时batch无法同时满足所有脑区。

### 6.3 跑完整训练的真正路径

```
当前: 各脑区train_step签名统一(batch, global_step) ✅
      但batch内容期望不统一 ❌

阻塞: 需要一个"统一batch适配层"
      把传感器原始数据分发为各脑区期望的格式

路径: Phase C → 设计统一batch适配层 → 22脑区联合训练首次试跑
```

## 七、后续

### Phase A 补充（可选）

为4个loss=0脑区构造专用batch，验证非零loss下降。

### Phase C（关键）

22脑区联合训练首次试跑 — 核心是设计统一batch适配层，让一个batch能同时喂给所有脑区。

### Phase D（后续）

完整世代进化训练（10步×2代，验证push/load/继续训练闭环）。

## 八、验证脚本

临时脚本 `tmp_phase_a_test.py`，验证完已删除（不创建独立验证脚本，遵循PROJECT_RULES 3.3）。

---

版本：v1.0 | 2026-09-07 | Phase A 完成

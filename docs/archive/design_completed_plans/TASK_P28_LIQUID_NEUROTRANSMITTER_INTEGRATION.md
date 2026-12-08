> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# P2-8 液态神经网络与神经递质系统集成

> **任务定位**：将已实现但未集成的液态神经网络（BrainFluid）和四大神经递质系统接入 WB-CCM 主信息流
>
> **核心问题**：液态神经网络和神经递质系统"有名无实"——代码存在但从未在意识生成过程中被调用
>
> **目标**：建立"认知矩阵 → 液态网络/神经递质 → 动态激活调制 → 意识态"的完整链路

---

## 1. 问题诊断：有名无实的液态系统

### 1.1 当前状态

| 系统 | 实现文件 | 存在性 | 集成度 | 角色 |
|------|---------|:------:|:------:|------|
| 液态神经网络编排器 | `snn/brain/fluid/orchestrator.py` | ✅ 完整 | ❌ 未调用 | 脑脊液介质 |
| 液态认知桥 | `liquid/variants/cognitive_bridge.py` | ✅ 完整 | ❌ 未调用 | 侧向连接+STDP |
| 血清素系统 | `neural/neurotransmitter_systems.py` | ✅ 完整 | ❌ 未调用 | 情绪稳定 |
| 谷氨酸系统 | `neural/neurotransmitter_systems.py` | ✅ 完整 | ❌ 未调用 | 兴奋+可塑性 |
| 乙酰胆碱系统 | `neural/neurotransmitter_systems.py` | ✅ 完整 | ❌ 未调用 | 注意力门控 |
| 去甲肾上腺素系统 | `neural/neurotransmitter_systems.py` | ✅ 完整 | ❌ 未调用 | 警觉增益 |

### 1.2 具体缺失

在 [dynamic.py](../src/whole_brain/assembler/dynamic.py) 的 `run_information_flow` 主循环中：

1. **液态神经网络零调用**
   - `brain_fluid_cfg` 被读取，`liquid_state` 作为脑区注册
   - 但 `BrainFluidOrchestrator.tick()` 从未执行
   - 没有"频率→脉冲→液态→解码→认知更新"的闭环

2. **神经递质系统完全缺位**
   - 动态激活只有"刺激强度"维度，没有"调质状态"维度
   - 同一刺激在不同情绪/警觉状态下反应完全相同
   - 没有神经递质对激活增益、阈值、适应速率的调制

3. **学习机制缺失**
   - 当前动态激活只有前向传播，没有 STP/STDP 可塑性
   - 谷氨酸系统的 LTP/LTD 能力完全浪费

---

## 2. 架构设计：液态网络作为神经递质介质

### 2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────┐
│                     输入刺激 (text/vision/audio)              │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│         感觉脑区动态激活 (DynamicBrainAssembler)              │
│         ✅ 已有：层级传播 + 侧抑制 + 神经适应                  │
└──────────────────────────┬──────────────────────────────────┘
                           │  动态激活分布 (77 脑区)
                           │  频率波动谱 F(t)
                           ▼
┌─────────────────────────────────────────────────────────────┐
│         ⭐ 液态神经网络 (BrainFluidOrchestrator)              │
│                                                              │
│  频率→电流编码 ──▶ LIF 脉冲序列 ──▶ 液态侧向连接             │
│                                    │                         │
│                          STDP 可塑性 ←─── 谷氨酸系统         │
│                          注意力门控 ←── 乙酰胆碱系统         │
│                          情绪稳定 ←─── 血清素系统           │
│                          警觉增益 ←── 去甲肾上腺素系统        │
│                          奖励强化 ←── 多巴胺系统 (新增)       │
│                                    │                         │
│  脉冲解码 ←── 发放率解码 ←─── 液态状态                       │
└──────────────────────────┬──────────────────────────────────┘
                           │  认知更新量 ΔC
                           │  神经递质水平向量
                           ▼
┌─────────────────────────────────────────────────────────────┐
│         ⭐ 神经递质调制动态激活 (P3 新增)                      │
│                                                              │
│  乙酰胆碱 → 激活增益 × 1.2 (注意力增强)                      │
│  去甲肾上腺素 → 阈值降低 (警觉提升)                          │
│  血清素 → 激活增益 × 0.8 (情绪稳定/抑制过激)                  │
│  谷氨酸 → 适应速率变化 (可塑性)                              │
└──────────────────────────┬──────────────────────────────────┘
                           │  调制后的动态激活
                           ▼
┌─────────────────────────────────────────────────────────────┐
│         意识指标计算 (ConsciousnessMetrics)                   │
│         ECI / Φ / 相干性 / 纯度 / 熵                          │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 四大神经递质的具体作用

| 神经递质 | 来源脑区 | 在系统中的作用 | 调制对象 |
|---------|---------|--------------|---------|
| **乙酰胆碱 (ACh)** | 基底前脑 | 注意力门控 + 觉醒调节 | 激活增益、信噪比 |
| **去甲肾上腺素 (NE)** | 蓝斑核 | 警觉增益 + 应急响应 | 激活阈值、响应速度 |
| **血清素 (5-HT)** | 中缝核 | 情绪稳定 + 冲动控制 | 抑制过激反应、情绪基线 |
| **谷氨酸 (Glu)** | 皮层全脑 | 兴奋性传导 + LTP/STD | 可塑性、学习速率 |
| **多巴胺 (DA)** | 中脑腹侧被盖区 | 奖励预测 + 强化学习 | 奖励信号、动机 |

---

## 3. 三阶段实施路线

### 3.1 P1：液态神经网络接入主信息流

**目标**：让 BrainFluidOrchestrator 真正跑起来

**工作内容**：
1. 在 `DynamicBrainAssembler` 中初始化 `BrainFluidOrchestrator`
2. 从动态激活分布中提取频率波动谱
3. 每步调用 `bfo.tick(freq_spectrum)`
4. 将液态解码结果反馈回认知矩阵/动态激活

**关键接口**：
```python
# 输入：频率谱 → 来自动态激活的空间分布
freq_spectrum = extract_frequency_features(dynamic_activation)

# 液态网络一步演化
liquid_result = self._brain_fluid.tick(freq_spectrum)
# liquid_result: {spike_count, liquid_v_mean, cognitive_delta, ...}

# 输出：认知更新量 → 调制动态激活
apply_liquid_modulation(dynamic_activation, liquid_result.cognitive_delta)
```

### 3.2 P2：四大神经递质系统集成

**目标**：血清素、乙酰胆碱、去甲肾上腺素、谷氨酸开始工作

**工作内容**：
1. 初始化四大神经递质模块
2. 每步根据意识状态/情绪水平计算各递质释放量
3. 递质水平影响液态网络参数（兴奋性、阈值、可塑性）
4. 递质水平作为意识状态的一部分输出

**递质释放触发条件**：
| 递质 | 触发条件 | 效果 |
|------|---------|------|
| 乙酰胆碱 | 新异刺激 + 注意力集中 | 皮层激活增益 ↑，信噪比 ↑ |
| 去甲肾上腺素 | 强刺激 + 威胁检测 | 激活阈值 ↓，响应速度 ↑ |
| 血清素 | 情绪波动大 + 焦虑状态 | 过激反应抑制，情绪基线稳定 |
| 谷氨酸 | 反复刺激 + 学习状态 | LTP/LTD 突触可塑性 |

### 3.3 P3：神经递质调制动态激活

**目标**：动态激活参数不再是硬编码，而是受神经递质状态调制

**工作内容**：
1. 将固定参数改为"基础值 × 递质调制系数"
2. 激活增益 = base × (1 + ACh_level × 0.5 - 5HT_level × 0.3)
3. 激活阈值 = base × (1 - NE_level × 0.4)
4. 适应速率 = base × (1 + Glu_level × 0.6)
5. 传播强度 = base × (1 + ACh_level × 0.3)

---

## 4. 与其他专项文档的联动

### 4.1 与 P2-6 意识验证的关系

**P2-6 新增验证维度**：

| 原实验 | 新增神经递质维度 | 新预测 |
|--------|-----------------|--------|
| GWT 点火 | 乙酰胆碱调制 | ACh 升高时点火阈值降低、传播更快 |
| 双眼竞争 | 去甲肾上腺素 | NE 升高时切换加快、主导期变短 |
| 睡眠-清醒 | 血清素 + 乙酰胆碱 | REM 睡眠 ACh 高、5-HT 低 |
| 微刺激扰动 | 谷氨酸 | Glu 升高时 STP 效应增强、记忆更持久 |

### 4.2 与 P2-7 可训练意识的关系

**P2-7 新增可训练参数**：

| 模块 | 可训练参数 | 损失函数 |
|------|-----------|---------|
| 神经递质释放门控 | 各递质释放阈值和增益 | 情绪预测损失 + 稳定性损失 |
| 液态网络连接 | STDP 学习率、侧向连接强度 | 重构损失 + 预测损失 |
| 递质-激活映射 | 调制系数矩阵 | 行为一致性损失 |

---

## 5. 预期效果与验证指标

### 5.1 集成成功的标志

- [ ] 液态神经网络每步 tick 正常运行，无报错
- [ ] 脉冲发放率在合理范围（0.01-0.5 Hz 平均）
- [ ] STDP 权重随时间变化（可塑性验证）
- [ ] 神经递质水平随刺激动态变化
- [ ] 同一刺激在不同递质状态下激活模式不同

### 5.2 对意识验证的提升

| 指标 | 预期提升 |
|------|---------|
| GWT 点火实验 | 5/7 → 6/7（传播速度验证） |
| 双眼竞争 | 2/4 → 3/4（NE 调制切换速率） |
| 睡眠-清醒过渡 | 2/3 → 3/3（递质水平变化验证） |
| 意识状态丰富度 | 从 ECI 单一维度 → 4 维递质空间 |

---

## 6. 技术风险与应对

| 风险 | 概率 | 影响 | 应对方案 |
|------|:----:|:----:|---------|
| 液态网络计算量大，拖慢推理 | 中 | 高 | 稀疏脉冲计算，可选禁用 |
| 神经递质参数过多难以调优 | 高 | 中 | 先固定基础参数，逐步放开 |
| 与现有动态激活逻辑冲突 | 中 | 中 | 加调制系数开关，0 时退化为原逻辑 |
| 生物学合理性难以验证 | 高 | 低 | 保持定性正确，不追求定量精确 |

---

## 7. 文件修改清单

| 文件 | 改动类型 | 说明 |
|------|---------|------|
| `whole_brain/assembler/dynamic.py` | 大幅修改 | 集成液态网络 + 神经递质 + 调制机制 |
| `whole_brain/state/brain_state.py` | 扩展 | 新增神经递质状态字段 |
| `whole_brain/consciousness/metrics.py` | 扩展 | 新增神经递质相关意识指标 |
| `configs/cognitive_matrix_assembly.yaml` | 扩展 | 新增神经递质配置节 |
| `scripts/test_neurotransmitter.py` | 新增 | 神经递质系统测试 |
| `scripts/test_liquid_integration.py` | 新增 | 液态网络集成测试 |

---

*文档版本: v1.0 | 创建日期: 2026-07-26*
*关联任务: P2-6 意识验证专项 | P2-7 可训练意识架构*

---

## 9. 执行进展

### 9.1 Phase 1 完成：液态神经网络接入主信息流 ✅

**实现位置**: `whole_brain/assembler/dynamic.py`

- `_init_consciousness_state()` 中初始化 `BrainFluidOrchestrator`（entity_dim=64, state_dim=16）
- `run_information_flow()` 每 tick 调用 `_tick_brain_fluid()`
- 频率谱 → 电流编码 → SNN 脉冲 → 液态网络 → 解码 → 认知更新量
- `_apply_fluid_modulation()`: 液态输出反馈微调动态激活（弱调制，系数 0.1）

**验证结果**:
- 每 tick 编码器脉冲 ~135，解码器脉冲 20~70（随刺激强度变化）
- 活跃实体数 7~24，总能量 140~152
- 单次 tick 开销 ~4.5ms

### 9.2 Phase 2 完成：四大神经递质系统集成 ✅

**实现位置**: `whole_brain/assembler/dynamic.py`

- `_init_consciousness_state()` 中初始化四大系统：
  - `SerotoninStabilizer` (emotion_dim=8) — 情绪稳定 + 冲动抑制
  - `GlutamateExcitatoryNetwork` (input_dim=64, hidden_dim=128) — 兴奋传导 + LTP
  - `AcetylcholineArousal` (signal_dim=64) — 注意力门控 + 觉醒调节
  - `NoradrenalineAlertness` (signal_dim=64) — 警觉增益 + 应急响应
- `_tick_neurotransmitters()`: 每 tick 运行所有递质系统

**验证结果**（刺激强度 0.3 → 0.93）:
| 递质 | 低刺激 | 高刺激 | 趋势 |
|------|--------|--------|------|
| 5-HT (血清素) | 0.376 | 0.161 | ↓ 消耗 |
| Glu (谷氨酸) | 0.118 | 0.310 | ↑ 兴奋 |
| ACh (乙酰胆碱) | 0.331 | 0.503 | ↑ 注意力 |
| NE (去甲肾上腺素) | 0.221 | 0.371 | ↑ 警觉 |

### 9.3 Phase 3 完成：神经递质 → 动态激活 闭环调制 ✅

**实现位置**: `whole_brain/assembler/dynamic.py` → `_apply_neurotransmitter_modulation()`

各递质对动态激活参数的调制：

| 参数 | ACh 效应 | NE 效应 | 5-HT 效应 | Glu 效应 |
|------|---------|---------|-----------|----------|
| 传播强度 | +增强 | - | - | +增强 |
| 激活阈值 | -降低 | +提高 | - | -降低 |
| 衰减速率 | - | +加快 | - | - |
| 侧抑制强度 | - | - | -减弱 | - |

**验证结果**（10 ticks 后参数变化）:
| 参数 | 基线 | 最终 | 变化 |
|------|------|------|------|
| decay (衰减) | 0.311 | 0.385 | +24% |
| propagation (传播) | 0.552 | 0.632 | +15% |
| threshold (阈值) | 0.168 | 0.172 | +2% |
| inhibition (侧抑制) | 0.507 | 0.572 | +13% |

### 9.4 验证脚本

- `scripts/test_p28_integration.py` — 完整集成验证脚本
- 检查 5 项：初始化、液态网络、四大递质、参数调制、闭环联动

---

## 10. 自动训练接入系统

### 10.1 问题背景

Phase 1~3 的实现中，每新增一个可训练组件（神经递质系统、液态网络）都需要：
- 手动在 `__init__` 中添加属性
- 手动在 `_init_consciousness_state` 中实例化
- 手动写 `_tick_xxx()` 方法调用 forward
- 手动写 `_apply_xxx_modulation()` 处理输出
- 手动绑定（`bind_upper_matrix` 等）
- 手动收集参数构建 optimizer

**问题**：每加一个组件都要改 `dynamic.py`，代码膨胀快，容易遗漏接线，训练不统一。

### 10.2 解决方案：元数据驱动 + 自动接入（金字塔沉积双层结构）

**L3 基础层（通用，可复用）**:
- 文件: `src/common/L3_0_base/base/mixin/auto_trainable.py`
- 类: `AutoTrainableMixin`
- 职责: 通用的自动发现、自动接线、参数收集、自动训练能力
- 可被任何模块继承复用

**L4 引擎层（特化，认知矩阵装配器）**:
- 文件: `src/whole_brain/assembler/auto_trainable.py`
- 类: `WholeBrainAutoTrainableMixin`（继承 `AutoTrainableMixin`）
- 职责: 追加扫描 `_neurotransmitter` / `_brain_fluid`、神经递质智能参数适配、`_hilbert_state` 接线目标

**设计理念**: 基类在上（L3），子类在下（L4）；抽象在上，具体在下。新增可训练组件只需声明 `_tiandao_meta.trainable = True`，零代码接入。

### 10.3 元数据字段（`_tiandao_meta` 新增）

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `trainable` | bool | `False` | 是否可训练（True=自动接入训练流程） |
| `train_method` | str | `""` | 训练方法名（空=自动检测 `train_sensory_step` / `train_step`） |
| `train_interval` | int | `1` | 训练频率（每N步训练一次） |
| `auto_wire` | list[str] | `[]` | 自动接线规则，如 `["bind_upper_matrix:cognitive_system"]` |

### 10.4 AutoTrainableMixin 五大核心能力

#### 10.4.1 自动发现 — `_auto_collect_trainables()`

扫描范围：
1. `_neurotransmitter` 字典中已实例化的组件
2. `_brain_fluid`（BrainFluidOrchestrator）
3. 注册表中带 `_tiandao_meta.trainable=True` 的预加载组件

自动去重，统一管理。

#### 10.4.2 自动接线 — `_auto_wire_components()`

按 `auto_wire` 规则自动调用组件的 `bind_xxx` 方法。

规则格式: `["bind_upper_matrix:target_name", "bind_lower_matrix:target_name"]`

目标解析优先级:
1. 装配器属性（`self.target_name`）
2. 注册表预加载组件
3. `_hilbert_state` / `_brain_state` 等核心对象

**已解决的问题**: Phase 1 中 `BrainFluidOrchestrator` 从未绑定认知矩阵的问题，通过 `auto_wire` 自动修复。

#### 10.4.3 自动调用 — `_auto_tick_trainables()`

根据 `_tiandao_meta.call_method` 和 `call_interval` 自动调用 forward/tick。

智能参数适配：
- `tick` 方法 → 传入 `freq_dict`
- `stabilize` / `stabilize`（血清素）→ 传入 `emotion_vec`
- `transmit`（谷氨酸）→ 传入 `x, pre_spike, post_spike`
- `modulate`（乙酰胆碱）→ 传入 `signal, task_relevance`
- `alert`（去甲肾上腺素）→ 传入 `signal, urgency, stress`
- 其他 → 尝试传 `sensory_tensor`，回退到 `emotion_vec`

调用结果自动写入 `state["auto_{name}"]`。

#### 10.4.4 自动收集参数 — `_auto_build_optimizer()`

从所有 trainable 组件收集 `requires_grad=True` 的参数，按 `id(p)` 去重，构建统一的 `AdamW` optimizer。

- 默认 lr: 1e-3
- 默认 weight_decay: 1e-5
- 支持 clip_grad_norm（max_norm=1.0）

#### 10.5 自动训练 — `_auto_train_step()`

根据 `train_method` 和 `train_interval` 自动执行训练。

兼容两种 `train_sensory_step` 实现：
- **A 模式**: 返回 tensor loss → 统一 backward + step
- **B 模式**: 自己调 backward，返回 float loss → 只统一 step

每步检查所有符合条件的组件，产生梯度后统一 `optimizer.step()`。

### 10.6 新增可训练组件的标准流程

**零代码接入**，只需在类上声明：

```python
class NewModule(nn.Module):
    _tiandao_meta = {
        "name": "new_module",
        "brain_region": "xxx",
        "brain_function": "xxx",
        "call_site": "aux_post",
        "call_method": "forward",
        "call_interval": 1,
        "priority": 50,
        "trainable": True,                    # 声明可训练
        "train_method": "train_sensory_step", # 训练方法
        "train_interval": 5,                  # 每5步训练一次
        "auto_wire": ["bind_target:cognitive_system"],  # 自动接线
    }
```

系统自动完成所有接入工作，不需要修改 `dynamic.py`。

### 10.7 验证结果

| 验证项 | 结果 |
|--------|------|
| 自动发现 trainable 组件 | 5/5 ✅ |
| brain_fluid 自动 bind 上下矩阵 | ✅（之前是断裂的） |
| 自动构建 optimizer（参数组数量） | 41 个 |
| 每 tick 自动调用 forward | ✅ |
| 自动训练（loss 产生） | 4 个递质系统 ✅ |
| 参数更新（20 tick 后） | 22/41 ✅ |

### 10.8 金字塔沉积结构

```
L3 基础层 (common/L3_0_base/base/mixin/)
│
└── AutoTrainableMixin          ← 通用：自动发现/接线/参数收集/训练
    │
    └── _collect_extra_trainables()  ← 钩子：子类追加特有组件
    └── _call_trainable()            ← 钩子：子类智能参数适配
    └── _resolve_wire_target()       ← 钩子：子类扩展接线目标
        ▲
        │ 继承
L4 引擎层 (whole_brain/assembler/)
│
└── WholeBrainAutoTrainableMixin  ← 特化：认知矩阵装配器层面
    │
    └── 追加扫描 _neurotransmitter / _brain_fluid
    └── 四大递质系统 + BrainFluid 智能参数适配
    └── _hilbert_state 接线目标
        ▲
        │ 继承
L4 DynamicBrainAssembler       ← 使用方
```

**沉积原则**：
- 通用逻辑上浮到 L3（可复用）
- 特化逻辑下沉到 L4（针对具体宿主）
- 子类通过重写钩子方法扩展，不改基类

### 10.9 与现有系统的关系

- 不替代 `UnifiedTrainingOrchestrator` / `TrainerRegistry`（那是更上层的服务级训练编排）
- 定位：认知矩阵装配器层面的自动接入，解决组件级训练孤岛问题
- 可作为 `TrainerRegistry.collect_param_groups` 的下层补充

### 10.9 验证脚本

- `scripts/test_auto_trainable.py` — 自动训练接入验证脚本
- 检查 5 项：自动发现、自动接线、optimizer 构建、自动调用、参数更新

---

## 关联文档

- **[P2-6 意识验证专项](TASK_P26_CONSCIOUSNESS_VERIFICATION.md)** — 意识验证框架、实验设计
- **[P2-7 可训练意识架构](TASK_P27_TRAINABLE_CONSCIOUSNESS.md)** — 端到端可训练意识模型设计

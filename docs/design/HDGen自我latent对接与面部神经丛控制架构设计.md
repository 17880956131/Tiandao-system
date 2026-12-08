# HDGen 对接全脑自我 latent 与面部神经丛控制架构设计

> **状态**：进行中
> **侧别**：模型侧
> **类型**：方案规划

---

## 一、背景与结论先行

P453 已证明 **HDGen（latent→512² 生成解码器）是通往"真实清晰形象"的正路**，比笔触路线真实。
但当前 HDGen 的 latent 是 `encode(pet_idle)`——**固定静态形象编码**，与全脑状态"两张皮"，
只能事后用认知值平移（`_liquid_latent`）。

**本设计把 HDGen 的 latent 换成"全脑自我 latent"，让形象像素真正成为"全脑神经状态的函数"**，
由**面部神经丛（pet_expression）作为全脑脑区**写入"表情维度段"来控制。

---

## 二、现状（已实现的两级控制）

| 层 | 控制器 | 粒度 | 现状 |
|---|---|---|---|
| 粗控 | 面部神经丛 `pet_expression.derive_expression` | 离散 6 mood + intensity | ✅ `mood → _MOOD_TINT` 主色调 |
| 细控 | 液态神经 `_liquid_latent` | 连续 energy/attention/entropy/eci | ✅ latent 维度段平移 → 逐像素重建 |

**核心缺口**：`render_pet_avatar_liquid` 的 base latent 来自 `encode(pet_idle)`（静态图编码），
不是全脑的自我 latent——"形象"与"全脑"仍是两层，只是事后调制。

---

## 三、目标架构：自我 latent = 身份 ⊕ 认知 ⊕ 表情

```
全脑 cognitive state
  ├─ IdentityVector（身份，ConsciousnessRegistry）  → latent 身份段
  ├─ 认知态（energy/attention/entropy/eci 连续）     → latent 认知段
  └─ 面部神经丛 pet_expression（表情 mood/intensity）→ latent 表情段
          │  concat 成 self-latent（128 维）
          ▼
  HDGen 解码器（全脑的生成解码器，非独立模块）
          ▼
  形象像素 = 全脑神经状态的函数（真正"衍射"到全脑）
```

### 3.1 latent 维度段划分（128 维，示例）

| 段 | 维度 | 来源 | 语义 |
|---|---|---|---|
| 身份段 | 0–31 | `IdentityVector`（SelfAvatarIdentity 身份向量） | 长相/身份特征（同一自我不变） |
| 认知段 | 32–63 | energy + attention | 能量/注意（活跃度） |
| 表情段 | 64–95 | 面部神经丛 mood + intensity | 表情（离散标签 + 连续强度） |
| 状态段 | 96–127 | entropy + eci | 熵/整合度（稳定性） |

> 维度段边界走**配置驱动**（规则 E），不在代码里写死 32/32/32/32。

### 3.2 面部神经丛的定位（关键）

**面部神经丛 = 全脑的一个脑区**（对应"面神经核→面神经丛"），职责唯一：
把"认知状态"转译为"表情信号"，写入 self-latent 的**表情段**。

```
面部神经丛输出：
  - 离散：mood ∈ {calm,happy,serious,curious,sleepy,laugh} → 表情段 one-hot 子段（粗控）
  - 连续：intensity + valence/arousal → 表情段连续子段（细控，平滑）
```

两级控制仍是：
- **粗控（离散）**：mood 标签 → 表情段 one-hot + `_MOOD_TINT`；
- **细控（连续）**：intensity/valence → 表情段连续平移 → 解码器逐像素精调。

---

## 四、控制链（完整）

```
用户交互 / 感知输入
   → 全脑 cognitive state（energy/attention/entropy/eci + emotion）
      ├─ IdentityVector（身份，稳定）
      ├─ 面部神经丛 derive_expression → {mood, intensity}
      └─ 认知态（连续）
   → 组装 self-latent = [身份段 | 认知段 | 表情段 | 状态段]
   → HDGen 解码器 → 512² 形象帧
   → 前端（/api/pet/image）呈现
```

**关键**：HDGen 解码器是**全脑的生成解码器**（注册进 module_registry，不是独立模块），
权重随统一训练自演化；self-latent 是它唯一的输入，不再有"静态图编码"这条旁路。

---

## 五、分阶段落地

| 阶段 | 内容 | 依赖 |
|---|---|---|
| **一** | latent 维度段配置化 + self-latent 组装器（身份/认知/表情/状态四段 concat） | ✅ 已落地（`self_latent.py` + `self_latent.yaml` + 路由） |
| **二** | 面部神经丛输出"表情段写入"（mood one-hot + intensity 连续） | ✅ 已落地（`_expression_vec`，复用 `pet_expression`） |
| **三** | HDGen 解码器改吃 self-latent（替代 encode(pet_idle)） | ✅ 已落地（`render_pet_avatar_self` + `/api/pet/image?mode=self`） |
| **四** | 权重训练：self-latent → 形象 端到端（身份→长相、认知→神态、表情→表情） | ✅ spike PASS（对齐 adapter，见 §五·1） |

---

### 5.1 执行记录（2026-10-02，四阶段全落地）

- **阶段一**：`src/common/L4_0_engines/cognitive/self_latent.py`（`SelfLatentAssembler` 单例）
  + `configs/model/cognitive/self_latent.yaml`（四段 32/32/32/32 + mood 词表）+ 路由登记。
  验证：dim=128、4 段；**身份段稳定**（不同认知下一致）；认知段/表情段正确响应。
- **阶段二**：`_expression_vec` 实现面部神经丛两级控制——mood → 段首 6 维 one-hot（粗控）、
  intensity → 段后 26 维连续（细控）；缺省自动复用 `pet_expression.derive_expression`。
- **阶段三**：`pet_avatar_gen.py` 新增 `render_pet_avatar_self`（self-latent → HDGen.decode）；
  `/api/pet/image` 支持 `mode=self`。验证：512² RGBA 输出、calm vs happy 像素差 17.1。
- **阶段四（对齐 spike，tmp/ 隔离）**：训练线性 adapter(128→128) 把 self-latent 对齐到
  HDGen 自编码 latent（near-neutral → encode(pet_idle)）。验证：**中性重建 MSE 0.0021（连贯）**、
  **happy vs neutral 像素差 0.018（表情驱动）** → SPIKE PASS。

---

## 六、诚实边界

- **对齐已通、幅度偏小**：spike 的 adapter 是"near-neutral → pet_idle"单目标训练，表情变化幅度（0.018）
  远小于 P453 液态神经（17）。要更大/更真实的端到端效果，需**配对数据 + 联合重训练**（身份→长相、
  表情→表情的对比损失）；
- **维度段语义是"约定"**：latent 各维度段的语义（身份/认知/表情）是**训练逼出来的对齐**，不是天然可分——
  需"身份不变/表情变"对比损失约束（阶段四正式版）；
- 面部神经丛已有（`pet_expression`），本设计把它从"标签输出"升级为"latent 表情段写入"，复用不重造；
- 阶段四 spike 属验证阶段单独训练（tmp/ 隔离、权重不回流全脑），正式版需注册进 `module_registry` 统一训练。

---

## 七、关联文档

- [P453 渲染与桌宠形象工程对齐优化专项](P453_渲染与桌宠形象工程对齐优化专项.md)（HDGen 生成解码器，正路已证）
- [P460 形象与能力联动对齐专项方案](P460_形象与能力联动对齐专项方案.md)（形象归一 + 能力接线）
- [世界模型驱动形象生成专项方案](世界模型驱动形象生成专项方案.md)（自我 latent → 形象 Tier 1/2）
- [P454 桌宠感知-认知-形象深度演化实时渲染闭环专项](P454_桌宠感知-认知-形象深度演化实时渲染闭环专项.md)（面部神经丛 + EVOL 连续调制）

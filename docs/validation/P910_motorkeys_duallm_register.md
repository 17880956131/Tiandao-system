# motor_cortex motor域 keys 接入验证 + 双 LM 并存登记（只读，架构决策留用户）

> 作者：天道系统治理线 / AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-29
> 生成模型：模型版本不可见（规则 U 诚实约束，禁止编造模型名）
> 关联：P910 bus 全量装配（84b11b8）、P911 判据落定（1332f24）
> 探针：`tmp/motorkeys_probe.py`（tmp/ 不提交）；结果：`tmp/motorkeys_result.json`

## 一、任务 2：motor_cortex motor 域 keys 接入验证

### 缺键清单（代码实查）
`motor_cortex_trainable_mixin.py:82-94` 按优先级读：`state → cognitive_input → brain_state → latent_state`，四键全缺才返回零 loss（`skipped=1.0`）。上轮全量装配 batch 这四键全缺（只有 audio/visual/spike/matrix/images/input_ids/labels）→ motor_cortex 梯度 0。

> 注：brain_region wiring 配置里的 `basal_ganglia_action/cognitive_state/emotion_state` 是 aspirational 接线声明，**真实 train_step 并不读这些键**；实际读 `brain_state` 等标准键。

### 接入方式
提供 P0-2 标准键 **`brain_state`**（标准 batch 键，非幽灵键，非 bus 契约 v1 新键——不触发契约扩展登记）。

### 梯度验证数值（零→非零对比）

| 情形 | batch | skipped | loss | 梯度范数 |
|---|---|---|---|---|
| A 无 brain_state（全量装配现状） | audio/images | **1.0** | 0.0 | **0.000000** |
| B 有 brain_state | brain_state [B,64] | 0 | 1.063 | **1.427968** |

**判定：motor_cortex 梯度 0→1.428 非零，接入成立。** 根因不是模型缺陷，而是全量装配 batch 缺标准键 `brain_state`；生产 bus 数据流需把 brain_state 落到 action stage。

## 二、任务 3：双 LM 并存登记（只读，本线不改）

### 现状表

| 项 | 实例 | 参数 | 来源 | 是否入统一优化器 |
|---|---|---|---|---|
| 基线装配 | `language_four_head` | 118.9M | load_config() 14 组件切片 | 是（5e3c0ae4 接线后） |
| 全量装配补挂 | `language_model`=FourHeadLanguageModel | 227.7M | 探针临时补挂 | 是（探针内） |

### 谁承载语言域
配置 `unified_training.yaml` 的 `language_model` 条目（enabled=True，brain_region=language → FourHeadLanguageModel，vocab 151936/d_model 896/6 层）是**配置登记的语言主干**；基线装配把它注册为 `language_four_head` id。

### 谁被训练/消费
- 基线 `language_four_head` 在 14 切片内，随 bus tick 反传。
- 全量装配探针额外实例化 `language_model`（227.7M）→ 同一引擎内两个 LM 实例并存，**统一优化器两组参数重复入组**。
- bus action stage 消费端未区分二者（main_loss 由哪个实例产出未在探针内区分）。

### 风险
1. **重复计算**：两个 LM 前向+反传，训练时间/显存近双倍（全量装配探针 peak WS 5.94 GiB 已含 227.7M）。
2. **权重不一致**：两实例独立更新，语言域表征分裂。
3. **消耗双倍**：optimizer 参数组翻倍，梯度存储/step 成本翻倍。

### 候选决策（推荐，留用户拍板）
- **推荐：保留单一语言主干**——以配置登记的 `language_model`（FourHeadLanguageModel）为准，下线/去重 `language_four_head` 别名实例；生产装配只注册一个语言 LM。
- 理由：避免双 LM 重复反传与权重分裂；统一优化器参数组应只含一个语言域主干。
- 本线**不改**（架构决策），仅登记。

## 三、诚实保留

- motor_cortex 梯度非零已实证（1.428），但生产 bus 数据流是否真把 brain_state 落到 action stage 属后续数据流接线，未在本线强行修复。
- 双 LM 并存为探针内补挂暴露的问题；生产装配（load_config）是否本就双实例，需在生产 whitelist 放开后复测确认（本线只读登记，不改配置）。
- 零生产代码改动（探针 tmp/ 不提交）；未回退 SIOF/ref 归一/P914/bus enabled/优化器接线。

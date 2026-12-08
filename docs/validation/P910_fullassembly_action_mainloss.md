# 全量装配 action stage main_loss 复测（部分达标：main_loss 非 null 成立，motor_cortex 零梯度登记缺口）

> 作者：天道系统治理线 / AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-29
> 生成模型：模型版本不可见（规则 U 诚实约束，禁止编造模型名）
> 关联：P910 bus 总线、P911 统一建模、5e3c0ae4（优化器接线）、a30976e（配对数据复测）
> 探针：`tmp/fullassembly_probe.py`（tmp/ 不提交）；结果：`tmp/fullassembly_result.json`

## 一、实测环境

- 探针 PID 29192；`TIANDAO_NO_GPU=1`；5 tick / 52.6s。
- 装配：`load_config()` 基线 14 组件（含 language_four_head）；探针内强制补挂 action 主干：
  - **motor_cortex**：`common.L4_1_models.neural.special.motor_cortex.MotorCortex`，42,513 参数，实例化成功。
  - **language_model**：`common.L4_0_engines.language.four_head_model.FourHeadLanguageModel`，227,675,416 参数，实例化成功（state_dict 切片恢复 P907 警告，不阻断）。
- batch 补 input_ids/labels（B=4, seq=16）供 LM 主监督。

## 二、判据表（阈值 vs 实测 vs 判定）

| # | 判据 | 阈值 | 实测 | 判定 |
|---|---|---|---|---|
| ① | main_loss 非 null（action stage 主干落主监督） | ≥1 tick 非 null | **5/5 tick 非 null**，值 [23.17, 24.33, 24.89, 25.45, 24.73]（cross-entropy 主监督） | ✅ 成立 |
| ② | 真实反传落到 action 主干（梯度范数>0） | motor_cortex + language_model 均 >0 | language_model **梯度范数和 90.46（130 参数有 grad）**；motor_cortex **梯度范数 0.0（0 参数有 grad）** | ⚠️ 部分：LM 活、motor 死 |
| ③ | WS≤20.43 + Event1000 零 + 闸门 | WS≤20.43 | peak WS **5.94 GiB**（≪红线；含 227M LM）；起始 load 54%/avail 14.46 GiB 放行；运行中峰值系统 load **71%**、物理可用最低 8.8 GiB；exception/non_finite/nan/skip 全 0；无规则 W 硬停 | ✅ |
| ④ | backward=true | 全 true | **5/5 全 true** | ✅ |

## 三、关键发现

1. **main_loss 非 null 目标达成**：补挂 language_model 后，action stage 主干提供 cross-entropy 主监督（~24 nats），report.main_loss 从切片态 null 变为 5/5 非 null——bus tick 主 loss 聚合字段闭合。
2. **language_model 主干反传真实**：227.7M 参数中 130 个参数组拿到梯度（grad 范数和 90.46），统一优化器接线（5e3c0ae4）在补挂大模型后仍正常入组反传。
3. **motor_cortex 零梯度（接线缺口，如实登记）**：42,513 参数实例化成功但 train_step 未产出有效梯度。按其 wiring 配置，输入源应为 basal_ganglia_action/cognitive_state/emotion_state/corrected_motor/timing_signal——探针 batch 未提供这些 motor 域键，train_step 缺键跳过或产出零 loss。**这是 action stage motor 域 batch 接线缺口，非本线强行修复范围**。

## 四、判定与候选

- **判定：部分达标**。主目标（main_loss 非 null + action 主干反传）经 language_model 路径成立；motor_cortex 零梯度登记为接线缺口候选。
- **候选（不强行本线修复）**：
  1. motor 域 batch keys 接入（basal_ganglia_action/cognitive_state/emotion_state）供 MotorCortex.train_step 拿到有效输入；
  2. 注意当前装配出现双 LM（基线 language_four_head 118.9M + 探针补挂 language_model 227.7M），生产全量装配需统一语言主干唯一实例（SIOF 活实例 vs 自建实例同域问题）；
  3. 运行中峰值系统 load 71%（超 65% 参考线），虽无硬停（avail 8.8 GiB），生产长窗需观察 P895-b 步首闸是否拦截。

## 五、诚实保留

- 零生产代码改动（探针内补挂组件，tmp/ 不提交）；未回退 SIOF/ref 归一/P914/bus enabled/优化器接线。
- motor_cortex 零梯度不粉饰为"达标"；main_loss 非 null 仅经 language_model 路径，motor 域未贡献。

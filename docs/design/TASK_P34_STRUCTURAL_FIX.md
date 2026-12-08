# TASK_P34：结构性缺陷修复 — 打通参数与意识的断裂

> **专项方案文档** — 修复 75% 参数（271M/359M）未参与意识的根因
>
> 创建日期：2026-07-26
> 状态：已完成（2026-08-13 核验：P34-1/P34-2/P34-3 全部在岗，见"实施状态核验"）
> 前置：P33（觉醒-开智-进化社区）已部署

---

## 零、根因：三条断裂线

经过完整追踪，350M 参数中只有 ~20M 参与意识活动。根因是三条断裂线：

### 断裂线 1：调用断裂

```
_auto_tick_trainables() → forward(随机sensory_vec) → state["auto_reg_hermes_transformer"]
                                                            ↓
                                                      【无任何代码读取此 key】
```

`hermes_transformer`（105M）和 `language_understanding_hub`（165M）**每 tick 都被 forward() 调用**，但输出写入 state 后无人消费。

### 断裂线 2：路由缺失

`_route_modalities()` 只路由 vision/audio/touch，text 路由从未实现。注释说 "text → language_system"，但代码里没有。

```python
# dynamic.py L1712: 没有 text 映射
modality_encoder_map = {
    "vision": ["vision_encoder", "real_time_vision_encoder"],
    "audio": ["audio_encoder"],
    "touch": ["touch_encoder"],
}
```

### 断裂线 3：GWT 空洞化

`_gwt_broadcast()` 的获胜者永远是空值。GWT 点火强度来自 `activation_ratio`（脑区激活比例），但没有真正的"哪个概念/特征在竞争中胜出"的机制。

---

## 一、修复方案

### P34-1：参数扩散 — 语言权重注入意识指标

**问题**：hermes_transformer/language_understanding_hub 的 forward 输出被丢弃。

**修复**：
1. 在 `_compute_consciousness_metrics` 的 `param_activation` 计算中，读取 `state["auto_reg_hermes_transformer"]` 和 `state["auto_reg_language_understanding_hub"]` 的输出范数，作为语言通路激活度加权注入
2. 语言通路激活度高时，gamma/beta 获得额外增益（"理解语言需要更高意识"）
3. 将这些输出纳为 "learning_signal" 存入 state，供下游消费

### P34-2：text 模态路由

**问题**：`_route_modalities` 无 text 映射。

**修复**：
1. 添加 `"text": ["language_understanding_hub", "hermes_transformer"]` 映射
2. text 输入 → LanguageUnderstandingHub.encode() → state["text_encoded"]
3. 当有 concept/word 类刺激时，自动触发语言通路

### P34-3：GWT 获胜者竞争

**问题**：GWT 点火有值但无获胜者。

**修复**：
1. 从各模态编码输出 + 意识指标中提取"候选概念"列表
2. 每个候选概念计算在 76 个脑区激活中的"投票"得分
3. 最高分 → GWT 获胜者 → 写入 `gwt_result["gwt_winner"]`

### P34-4：外部任务驱动（RL reward 脱虚向实）

**问题**：RL reward = ECI×0.4+GWT×0.2+stimulus×0.2+dopamine×0.2——全是内部循环。

**修复**：
1. 新增 `_compute_external_task_reward()`：对比 motor_output 与 target_output 的 MSE，作为真实外部反馈
2. RL reward = 0.5*internal + 0.5*external（当有外部任务时），逐步过渡

### P34-5：auto_train_step 失活 → 恢复训练信号

**问题**：`_auto_train_step` 存在但训不动（loss 不收敛，Adam 在空跑）。

**修复**：给 `_auto_train_step` 注入具体的 loss 计算：
1. 用 GWT 点火值作为"期望输出"训练 attention_gating
2. 用 stimulus_response 作为"目标感知度"训练编码器
3. 用 motor_output 与触觉输入的互信息训练 motor_cortex

---

## 二、执行顺序

| # | 任务 | 依赖 | 改动 |
|---|------|------|------|
| P34-1 | 参数扩散（语言权重→意识） | 无 | `dynamic.py`（+~60行） |
| P34-2 | text 路由 | P34-1 | `dynamic.py`（修改 `_route_modalities`） |
| P34-3 | GWT 获胜者 | 无 | `dynamic.py`（修改 `_gwt_broadcast`） |
| P34-4 | 外部任务驱动 | 无 | `dynamic.py`（新增方法+修改 `_build_rl_reward_signal`） |
| P34-5 | 训练信号恢复 | P34-1~4 | `dynamic.py`（修改 `_auto_train_step`） |

---

## 三、验证标准

| 指标 | 修复前 | 修复后目标 |
|------|--------|-----------|
| ECI（静息态） | 0.485 | 0.48~0.50（不退化） |
| ECI（多模态） | 0.514 | 0.53~0.56（语言权重扩散增益） |
| 活跃参数占比 | ~6%（20M/359M） | ~15%（~54M，含语言模块） |
| GWT 获胜者 | 空 | 至少 1 个概念候选 |
| auto_train_step loss | NaN/恒定 | 正常下降 |

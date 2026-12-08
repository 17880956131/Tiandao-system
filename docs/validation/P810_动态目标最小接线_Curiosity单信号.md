# P810 动态目标最小接线——γ·Curiosity(t) 单信号接入（L(t) 最小可行版）

> **核查/实现日期**：2026-10-20
> **性质**：P807 动态目标设计（L(t)=Σw·loss+β·Utility(t)+γ·Curiosity(t)+δ·Reflection(t)）的最小可行版接线——**只接 γ·Curiosity(t) 一个信号**（β/δ 留待稳定后）
> **前置**：P809（Curiosity 信号 torch 化——curiosity_reward_tensor() 返回带 grad_fn 张量）已就绪
> **锁纪律**：不杀不强占生产进程（实查 PID 状态——若在跑只读观察——不在跑则不动）
> **编号冲突记录**：`allocate_p_number.py --next` 返回 810（P809 已用），索引 P810 零命中，按闸门采用
> **生成模型**：豆包（模型版本不可见——诚实标注，不编造）
> **AI 代理标识**：本文件由 AI 助手代笔，基于源码实查证据链生成

---

## 一、背景（P807 设计 / P809 前置已就绪）

### 1.1 P807 动态目标设计

P807 设计了动态目标函数：
```
L(t) = Σw·loss + β·Utility(t) + γ·Curiosity(t) + δ·Reflection(t)
```

本任务 = **最小可行版接线**——只接 γ·Curiosity(t) 一个信号：
- β·Utility(t)：已在 brain_train_forward_mixin.py L306-328 以 train_target_mode="utility" 形式接入（target 值驱动，非 loss 项）
- δ·Reflection(t)：未接（留待后续）
- γ·Curiosity(t)：**本线接线**——加进 total_loss 张量，backward 时真改梯度

### 1.2 P809 前置已就绪

- `curiosity_reward_tensor(state, action)` 已实现（intrinsic_reward.py L377-402）
- 返回带 grad_fn 张量（`<AddmmBackward0>`），可进计算图
- 数值语义与 `_curiosity_reward()`（no_grad float 路径）完全一致
- kill switch 保留：compute_reward() 仍用 no_grad 路径

---

## 二、任务1：最小接线实现

### 2.1 接线图

```
train_component_step（whole_brain_component_mixin.py）
  │
  ├─ L657: total_loss = result.total_loss()          ← 组件 loss 张量取出
  ├─ L664-667: total_loss = _apply_p807_generation_weight(component_name, total_loss)
  │    └─ [P807/P808] 世代权重缩放（已有）
  │
  ├─ L730-735: total_loss = _apply_p810_curiosity_term(component_name, total_loss, batch, global_step)
  │    └─ [P810] ★新增★ γ·Curiosity(t) 项注入
  │         ├─ 读配置 dynamic_target.curiosity_gamma（默认 0=kill switch）
  │         ├─ gamma=0 → 原样返回（零回归）
  │         ├─ ramp：前 N epoch 从 0 线性到 γ（防目标突跳）
  │         ├─ 取 intrinsic_reward_system 组件（self._trainable_components）
  │         ├─ 从 batch 取 state/action（键名可配，默认 "state"/"action"）
  │         ├─ 调用 curiosity_reward_tensor(state_np, action_int)（P809 torch 化）
  │         ├─ 设备对齐（curiosity 张量移到 total_loss 同设备）
  │         └─ return total_loss + gamma_t * curiosity_t
  │
  ├─ L742+: [P548] EWC 保护（已有）
  │
  └─ L804: (total_loss / grad_accum_steps).backward()  ← backward（已有）
       └─ curiosity 项梯度回传 IntrinsicRewardSystem 参数（真驱动）
```

### 2.2 γ 配置语义（unified_training.yaml）

```yaml
dynamic_target:
  curiosity_gamma: 0.0           # kill switch 默认 0——γ=0 时完全不执行
  curiosity_ramp_epochs: 0      # 前 N epoch 从 0 线性到 γ（0=不 ramp 直接生效）
  curiosity_component_id: intrinsic_reward_system  # IntrinsicRewardSystem 组件 ID
  curiosity_state_key: state    # batch 中 state 键名
  curiosity_action_key: action  # batch 中 action 键名
```

**kill switch 语义**：
- `curiosity_gamma=0.0`（默认）→ `_apply_p810_curiosity_term` 第一行 return total_loss——**完全不执行**
- 无 state/action batch → 跳过（零回归）
- 无 intrinsic_reward_system 组件 → 跳过（零回归）
- 任何异常 → L8 降级 return total_loss（不阻断训练）

### 2.3 稳定性最小版（ramp）

- `curiosity_ramp_epochs>0` 时：前 N epoch 从 0 线性到 γ
- epoch 估算：global_step / 1000（粗略——精确 epoch 计数留待后续）
- 探针验证：epoch=0 → gamma_t=0；epoch=2.5 → gamma_t=0.5γ；epoch=5 → gamma_t=1.0γ（线性）

### 2.4 代码改动

| 文件 | 改动 |
|------|------|
| `configs/services/training/unified/unified_training.yaml` | 新增 `dynamic_target:` 段（curiosity_gamma=0 kill switch） |
| `src/common/L4_0_engines/training/whole_brain/whole_brain_component_mixin.py` | 新增 `_apply_p810_curiosity_term()` 方法（L589-657）；train_component_step L730-735 注入调用 |

---

## 三、任务2：验证（P297 隔离探针）

**探针文件**：`tmp/p810_probe.py`（P297 隔离——不提交，产物隔离）

### 3.1 γ=0 vs γ>0 对比表

| 验证项 | γ=0（kill switch） | γ=0.5 | 差异 |
|--------|-------------------|-------|------|
| total_loss | 0.500000 | 0.621602 | +0.121602 |
| grad_fn | 无（total_loss 未进图） | `<AddBackward0>` | γ>0 时进图 |
| IRS 参数梯度 | 0/6 非零 | 6/6 非零 | γ>0 时真驱动 |

**结论**：γ=0 时 total_loss 完全不变（kill switch 成立）；γ>0 时 total_loss 出现可观测差异，且 curiosity 项真进图、真驱动 IRS 参数梯度。

### 3.2 信号进图证据（grad_fn）

```
curiosity_reward_tensor() 输出:
  类型: torch.Tensor
  requires_grad: True
  grad_fn: <AddmmBackward0 object at 0x...>     ← Linear 层反向节点

γ=0.5 时 total_loss grad_fn:
  grad_fn: <AddBackward0 object at 0x...>       ← total_loss + γ·curiosity 的加法节点
```

**结论**：curiosity 张量带 grad_fn（P809 已验证），加进 total_loss 后 total_loss 也带 grad_fn——信号在目标计算链上。

### 3.3 backward 参数梯度（γ>0 时）

```
IRS 参数梯度非零: 6/6
  state_encoder.weight:    grad_norm=0.950029
  state_encoder.bias:      grad_norm=0.205636
  action_encoder.weight:   grad_norm=0.205331
  action_encoder.bias:     grad_norm=0.205331
  curiosity_head.weight:    grad_norm=4.021624
  curiosity_head.bias:     grad_norm=0.500000
```

**结论**：backward 后 IRS 全部 6 个参数（weight+bias）梯度非零——curiosity 项真驱动 IntrinsicRewardSystem 参数更新。

### 3.4 ramp 稳定性验证

| epoch | step | gamma_t | total_loss |
|-------|------|---------|------------|
| 0 | 0 | 0.0 | 0.500000（=base） |
| 2.5 | 2500 | 0.5 | 0.621602 |
| 5 | 5000 | 1.0 | 0.743204 |

**结论**：ramp 线性插值生效——epoch=0 为 0，epoch=5 达满 γ，防目标突跳。

### 3.5 零回归降级验证

| 场景 | total_loss | 结论 |
|------|-----------|------|
| batch 无 state/action | 0.500000（=base） | 跳过——零回归 |
| 无 intrinsic_reward_system 组件 | 0.500000（=base） | 跳过——零回归 |

### 3.6 pytest + 架构审查

| 验证项 | 结果 |
|--------|------|
| `py_compile whole_brain_component_mixin.py` | PASS |
| `pytest tests/test_reinforcement_learning.py` | 2 passed, 1 failed（test_ppo_store_and_update——P809 基线已记录预存失败，非本线引入） |
| 架构审查 | CRITICAL 0 / ERROR 2（预存 adb_sensor_bridge+xpu_worker_client）/ WARNING 7（全 CODE-LEN 预存）——whole_brain_component_mixin.py 1173→1243 行（同 CODE-LEN WARNING，无新增类别） |

---

## 四、任务3：诚实边界

### 4.1 最小接线 ≠ 完整 L(t)

| 已完成 | 未完成（留待后续） |
|--------|------------------|
| γ·Curiosity(t) 加进 total_loss（真改梯度） | β·Utility(t) 作为 loss 项（当前是 target 值驱动，非 loss 项） |
| γ 配置化 kill switch（默认 0） | δ·Reflection(t) 完全未接 |
| ramp 防突跳（最小版线性插值） | hysteresis（连续 N 步超阈才升） |
| 信号进图（grad_fn 非 None） | 锚定/插值（目标向量偏离锚点超阈才触发切换） |
| backward 参数梯度非零 | 动态 β/γ/δ 数值调度 |
| 零回归降级（无 state/action/无 IRS 组件跳过） | 精确 epoch 计数（当前用 global_step/1000 粗略估算） |

### 4.2 探针机制验证 ≠ 生产生效

- 探针验证的是 `_apply_p810_curiosity_term` 方法本身的机制正确性
- 生产生效于下次 boot（配置 curiosity_gamma>0 时）
- 本线未触生产进程（锁纪律：不杀不强占）
- 生产环境中 batch 是否真有 state/action 键——需实际运行观察（探针用 mock batch 验证机制）

### 4.3 目标漂移稳定性需多轮观察

- 本线只做了最小版 ramp（前 N epoch 线性到 γ）
- hysteresis（连续 N 步超阈才升）未实现
- 目标漂移是否稳定、是否过冲、是否震荡——需多轮训练观察
- **不留尾巴假装稳定**——如实标注：稳定性最小子集已落地，多轮观察留待后续

### 4.4 P297 隔离探针

- 探针 `tmp/p810_probe.py` 不提交（git ignore）
- 产物隔离（探针仅构造内存实例，不写 data/）

---

## 五、问题修正记录

| 问题 | 修正 |
|------|------|
| 探针 ModuleNotFoundError: No module named 'common' | common 包在 src/common/ 下，PYTHONPATH 应指向 src/ 而非项目根 |
| pytest test_ppo_store_and_update 失败 | P809 基线已记录预存失败（形状不匹配），非本线引入 |
| 架构审查 whole_brain_component_mixin.py 行数 1173→1243 | 同 CODE-LEN-001 WARNING，无新增类别（文件原本就超 1000 行） |

---

## 六、改动文件清单

| 文件 | 改动 |
|------|------|
| `configs/services/training/unified/unified_training.yaml` | 新增 `dynamic_target:` 段（curiosity_gamma=0 kill switch 默认） |
| `src/common/L4_0_engines/training/whole_brain/whole_brain_component_mixin.py` | 新增 `_apply_p810_curiosity_term()` 方法；train_component_step 注入调用 |

---

## 七、索引登记

（见 `_P系列专项文档统一索引.md` P810 行）

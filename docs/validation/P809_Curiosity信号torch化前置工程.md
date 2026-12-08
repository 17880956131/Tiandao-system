# P809 Curiosity信号torch化前置工程（动态目标 L(t) 的必经前置——只做信号torch化——不实现L(t)完整接线）

> **核查/实现日期**：2026-10-20
> **性质**：P807 任务3 最大工程缺口前置（动态目标 L(t)=Σw·loss+β·Utility(t)+γ·Curiosity(t)+δ·Reflection(t) 中 Curiosity 信号 torch 化）；本线只做信号可进计算图，不实现 L(t) 完整接线（hysteresis/锚定/插值留待下一阶段）
> **锁纪律**：实查 PID 文件 `data/states/tiandao_system.pid` 存在但 PID 12632 不在运行（`Get-Process` 返回 not found——陈旧锁），生产不在跑；本线改生产代码，无运行进程需避让
> **编号冲突记录**：`allocate_p_number.py --next` 返回 809（P808 已用），索引 P809 零命中，按闸门采用
> **生成模型**：豆包（模型版本不可见——诚实标注，不编造）
> **AI 代理标识**：本文件由 AI 助手代笔，基于源码实查证据链生成

---

## 一、背景（P807 任务3 缺口——动态目标必经前置）

P807 设计了动态目标 L(t)=Σw·loss+β·Utility(t)+γ·Curiosity(t)+δ·Reflection(t)，并指出**最大工程缺口 = Curiosity 信号 torch 化**（当前 IntrinsicRewardSystem numpy 在 torch 图外无 backward）。P808 启用了静态版世代间目标差异化（generation_loss_weights），动态目标留待 Curiosity torch 化后下一阶段。

**本线 = Curiosity 信号 torch 化前置工程**：将好奇心信号计算改为 torch 张量路径（可 backward），保持信号语义不变，预留接口供未来 γ·Curiosity(t) 直接加进目标函数。**不实现 L(t) 完整接线**（hysteresis/锚定/插值/动态 βγδ 数值留待下一阶段）。

---

## 二、任务1：现状核查（只读）

### 2.1 IntrinsicRewardSystem 信号语义与输入输出

**文件**：`src/common/L4_1_models/reinforcement_learning/motivation/intrinsic_reward.py`

| 组件 | 行号 | 实现 | 信号语义 |
|------|------|------|----------|
| `InverseDynamicsModel` | L32-114 | **纯 numpy**（权重 np.ndarray，手动梯度） | 预测动作概率分布，prediction_error = -log(probs[action]+1e-8) = 负对数似然 |
| `ForwardDynamicsModel` | L117-218 | **纯 numpy**（权重 np.ndarray，手动梯度） | 预测下一状态特征，prediction_error = MSE(pred_feat, target_feat) |
| `IntrinsicRewardSystem` | L221-444 | nn.Module（含 torch 层 + numpy 子模型） | 组合奖励：curiosity + empowerment + count_based + info_gain |

**组合好奇心信号**（`compute_reward()` L399）：
```python
curiosity_reward = 0.7 * torch_curiosity + 0.3 * forward_loss
```
- `torch_curiosity` = `self._curiosity_reward(state, action)`（L354-372）
- `forward_loss` = `self.forward_model.update(state, action, next_state, lr)`（L394，numpy 返回 float）

**输入**：state(np.ndarray), action(int), next_state(np.ndarray)
**输出**：`Dict[str, float]`（extrinsic/curiosity/empowerment/count_based/info_gain/total_intrinsic/total）

### 2.2 为什么在 torch 图外

| 原因 | 证据 |
|------|------|
| `_curiosity_reward()` 用 `torch.no_grad()` 包裹 | L371 `with torch.no_grad():` → 输出 float，无 grad_fn |
| `ForwardDynamicsModel`/`InverseDynamicsModel` 纯 numpy | 权重是 `np.random.randn()` 初始化的 np.ndarray（L53-56, L142-148），update() 手动 numpy 梯度（L85-114, L183-218） |
| `compute_reward()` 返回 `Dict[str, float]` | L426-434 所有值都是 float() 转换，张量已脱离计算图 |

**关键发现**：torch 层（state_encoder/action_encoder/curiosity_head via ModuleBuilder）**已存在且在计算图中**——`forward()`（L295-300）就是 torch Linear 链路。问题仅在于 `_curiosity_reward()` 用 `no_grad()` 显式剥离了梯度追踪。

### 2.3 CuriosityEngine（独立组件）

**文件**：`src/common/L4_0_engines/training/learning_tree/curiosity_engine.py`

- **已是 torch**：继承 `BaseTrainableComponent`，predictor 是 `nn.Sequential`（nn.Linear+ReLU）
- `get_curiosity_reward()`（L117-121）：返回 `mse_loss(predicted_next, next_state) * scale` → **张量带 grad_fn**
- `train_step()`（L80-115）：返回 `TrainStepResult(loss=novelty_loss)` → loss 带 grad_fn
- **与 IntrinsicRewardSystem 是两个独立组件**：CuriosityEngine 在 learning_tree（感知学习层），IntrinsicRewardSystem 在 reinforcement_learning/motivation（内在动机奖励）

### 2.4 与 emergence_predictor 的关系

**文件**：`src/common/L4_0_engines/training/whole_brain/whole_brain_component_mixin.py:1155-1163`

```python
ep = comps.get("emergence_predictor")
if ep is not None and hasattr(ep, "predict"):
    feats = [batch[k] for k in ("visual_features", "audio_features", "brain_state") ...]
    if len(feats) >= 2:
        coord["emergence"] = float(ep.predict(feats).mean().item())
```

- **emergence_predictor** = "群体涌现度"监控，观测多源特征（视觉/音频/脑状态），结果写入 `coord["emergence"]`
- **与 Curiosity 信号无数据流关系**：emergence_predictor 是 P449 神经活动流协调组件（coord dict），不进 total_loss；IntrinsicRewardSystem 是内在动机奖励系统
- P807 报告"emergence_predictor 仅观测进神经活动流"属实——二者独立，本线 torch 化不涉及 emergence_predictor

---

## 三、任务2：torch 化实现

### 3.1 设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 实现方式 | **新增方法** `curiosity_reward_tensor()`，不改 numpy 版 | P145 合规——信号计算是纯前向，backward 由未来统一引擎做 |
| 信号语义 | 与 `_curiosity_reward()` 完全相同的预处理和 forward() | no_grad 只影响图追踪，不影响前向计算值 |
| kill switch | `_curiosity_reward()`（no_grad float 路径）保留为 `compute_reward()` 默认 | 默认行为零变化，向后兼容 |
| 接入点 | 新方法返回带 grad_fn 张量，供未来 γ·Curiosity(t) 直接加进目标 | 预留接口，不接 L(t) 全链 |

### 3.2 代码改动

**文件**：`src/common/L4_1_models/reinforcement_learning/motivation/intrinsic_reward.py`

在 `_curiosity_reward()` 之后新增 `curiosity_reward_tensor()` 方法：

```python
def curiosity_reward_tensor(self, state: np.ndarray, action: int) -> torch.Tensor:
    """[P809] torch 化好奇心信号——返回带 grad_fn 的张量（可进计算图）

    与 _curiosity_reward() 使用完全相同的预处理和 forward() 调用，
    唯一区别：不包裹 torch.no_grad()，因此输出张量携带 grad_fn。

    信号语义不变：同样输入 → 同样数值（no_grad 只影响图追踪，不影响前向计算值）。

    预留接口：供未来动态目标 L(t) = Σw·loss + β·Utility(t) + γ·Curiosity(t) + δ·Reflection(t)
    中的 γ·Curiosity(t) 直接加进目标函数（backward 由统一引擎执行）。

    默认行为不变：compute_reward() 仍使用 _curiosity_reward()（no_grad float 路径），
    本方法为独立可选入口，不改变现有 loss 构成。
    """
    s = np.asarray(state, dtype=np.float32).flatten()
    if s.shape[0] < self.state_dim:
        s = np.pad(s, (0, self.state_dim - s.shape[0]))
    else:
        s = s[:self.state_dim]
    a = np.zeros(self.action_dim, dtype=np.float32)
    a[action] = 1.0
    device = next(self.parameters()).device
    s_t = torch.from_numpy(s).float().to(device).unsqueeze(0)
    a_t = torch.from_numpy(a).float().to(device).unsqueeze(0)
    # [P809] 不使用 no_grad——返回带 grad_fn 的张量，可直接进计算图
    return self.forward(s_t, a_t)
```

同时在 `_curiosity_reward()` docstring 中补充 kill switch 标注。

### 3.3 numpy vs torch 信号语义对照表

| 维度 | `_curiosity_reward()`（no_grad 默认路径） | `curiosity_reward_tensor()`（P809 新增） |
|------|------------------------------------------|------------------------------------------|
| 预处理 | state pad/truncate + action one-hot | **完全相同** |
| 计算 | `self.forward(s_t, a_t)`（state_encoder→action_encoder→curiosity_head） | **完全相同** |
| 梯度追踪 | `torch.no_grad()` 包裹 → 无 grad_fn | **不包裹** → grad_fn 非 None |
| 返回类型 | `float` | `torch.Tensor`（shape [1,1]） |
| 数值 | -0.40359628（探针实测） | -0.40359628（探针实测，**差值=0.0000000000**） |
| 用途 | `compute_reward()` 默认调用，返回 float 字典 | 预留接口，供未来 γ·Curiosity(t) 加进目标 |
| 改变现有行为 | 否（kill switch 保留） | 否（独立方法，compute_reward 不调用） |

---

## 四、任务3：验证（P297 隔离探针）

**探针文件**：`tmp/p809_probe.py`（P297 隔离——不提交，产物隔离）

### 4.1 grad_fn 证据（可进计算图）

```
--- 验证1: curiosity_reward_tensor() grad_fn ---
输出类型: <class 'torch.Tensor'>
输出 shape: torch.Size([1, 1])
requires_grad: True
grad_fn: <AddmmBackward0 object at 0x...>
PASS: grad_fn 非 None——张量可进计算图
```

**结论**：`curiosity_reward_tensor()` 返回张量 `requires_grad=True`，`grad_fn=<AddmmBackward0>`（Linear 层反向节点），确认在计算图中。

### 4.2 信号值对照（numpy vs torch）

```
--- 验证2: 数值对照（tensor vs no_grad float）---
curiosity_reward_tensor().item() = -0.40359628
_curiosity_reward() (no_grad)    = -0.40359628
差值 = 0.0000000000
PASS: 数值一致（no_grad 只影响图追踪，不影响前向值）
```

**结论**：同样输入（state_dim=16, action_dim=4, action=2, np.random.seed=42）→ 信号值完全一致（差值精确为 0）。信号语义未变。

### 4.3 backward 可执行

```
--- 验证3: backward 可执行 ---
backward() 执行完成, loss=0.260080
参数梯度非零: True
PASS: backward 可执行，梯度已流入 torch 参数
```

**结论**：对 `curiosity_reward_tensor()` 输出执行 `loss.backward()` 后，torch 参数（state_encoder/action_encoder/curiosity_head）获得非零梯度。确认张量可参与梯度计算。

### 4.4 默认行为不变（kill switch）

```
--- 验证4: compute_reward() 默认行为不变 ---
compute_reward 返回键: ['extrinsic', 'curiosity', 'empowerment', 'count_based', 'info_gain', 'total_intrinsic', 'total']
curiosity = -0.148211
total_intrinsic = 0.126908
total = 0.626908
PASS: compute_reward() 仍返回 float 字典——默认行为不变
```

**结论**：`compute_reward()` 仍返回 `Dict[str, float]`，未调用新方法，现有 loss 构成零变化。kill switch 成立。

### 4.5 pytest + 架构审查

| 验证项 | 结果 |
|--------|------|
| `py_compile intrinsic_reward.py` | PASS |
| `pytest tests/test_reinforcement_learning.py` | 4 passed, 1 failed（test_ppo_store_and_update 预存形状错误，基线已有） |
| 架构审查 | CRITICAL 0 / ERROR 2（adb_sensor_bridge+xpu_worker_client，预存他线）/ WARNING 7（全 CODE-LEN 预存）——intrinsic_reward.py 零新增 |
| 全量基线 | 1937 passed, 94 failed（预存失败，与本线无关） |

---

## 五、任务4：诚实边界

### 5.1 torch 化 ≠ 动态目标生效

**重要**：本线只做了 Curiosity 信号 torch 化（信号可进计算图），**不实现 L(t) 完整接线**。

| 已完成 | 未完成（留待下一阶段） |
|--------|----------------------|
| `curiosity_reward_tensor()` 返回带 grad_fn 张量 | γ·Curiosity(t) 加进目标函数的实际接线 |
| 信号语义不变（数值对照精确一致） | hysteresis（连续 N 步超阈才升） |
| kill switch（默认行为不变） | 锚定/插值（目标向量偏离锚点超阈才触发切换） |
| backward 可执行（梯度流入 torch 参数） | 动态 β/γ/δ 数值 |
| | Utility(t)/Reflection(t) 的 torch 化接线（P807 已设计但未实现） |

### 5.2 默认行为不变核实

- `compute_reward()` 仍调用 `_curiosity_reward()`（no_grad float 路径）——**未调用新方法**
- 返回类型仍为 `Dict[str, float]`——**未改变**
- curiosity_reward = 0.7 * torch_curiosity + 0.3 * forward_loss 公式——**未改变**
- numpy ForwardDynamicsModel/InverseDynamicsModel——**未改变**

### 5.3 P297 隔离探针

- 探针 `tmp/p809_probe.py` 不提交（git ignore）
- 产物隔离（探针仅构造内存实例，不写 data/）

### 5.4 锁纪律

- 实查 PID 12632 不在运行（陈旧锁），生产不在跑
- 本线改生产代码，无运行进程需避让

---

## 六、问题修正记录

| 问题 | 修正 |
|------|------|
| 基线 pytest 全量收集有 2 个预存导入错误（test_neuromorphic_ir.py / test_ckpt_weight_persistence.py） | 用 `--ignore` 跳过，非本线引入 |
| 基线全量 94 failed | 均为预存失败（test_exec_optimization/test_laptop_full/test_ratelimit/test_reasoner/test_reinforcement_learning/test_system_model_separation/test_vocal_motor_control），非本线引入 |
| `--deselect` 无法阻止收集阶段错误 | 改用 `--ignore` |

---

## 七、改动文件清单

| 文件 | 改动 |
|------|------|
| `src/common/L4_1_models/reinforcement_learning/motivation/intrinsic_reward.py` | `_curiosity_reward()` docstring 补 kill switch 标注；新增 `curiosity_reward_tensor()` 方法 |

---

## 八、索引登记

（见 `_P系列专项文档统一索引.md` P809 行）

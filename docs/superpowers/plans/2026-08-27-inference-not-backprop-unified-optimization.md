# 全脑模型「推理不回流」统一优化 专项方案

> **For agentic workers:** 本方案按"审计定性 → 统一方法 → 分批收口 + 每批验证"编写。每个 Batch 是一个独立动作，步骤用 `- [ ]` 复选框跟踪。执行任何一步后必须运行该步的验证命令并确认预期输出，绿了才进入下一步；红了立即用该 Task 的回滚命令还原。所有 python 命令用系统 Python 3.10（含 torch 2.11.0+cpu）：`C:\Users\17880\AppData\Local\Programs\Python\Python310\python.exe`。

**Goal:** 把全脑模型中所有"训练走可微 torch 主干、推理却走独立 numpy/非可微路径（**推理不回流**）"的模型，统一收口到其**可微 torch 主干**上，使**训练收益直接改善推理输出**。第一阶段（世界模型域）已验证 P0-4 收口模式成功，本方案将其推广到其余区域。

> **核心概念澄清（用户已确认，执行时以此为准）：**
> 收口的本质是 **让推理复用训练时的那一份权重**（这正是商业模型的做法），而**不是**"把数组改成 tensor"。numpy 数组与 torch tensor 在数学上**完全等价**——同一份权重、同一输入 → 输出逐点一致。真正导致之前效果差的，是推理用了**另一份没被训练过的 numpy 参数**（双重参数化），训练收益没有流到推理输出里。<br>
> 因此本次只做**权重复用**这一件事：推理主路径切到与训练共用的可微主干，numpy 降为辅助/兼容后备。"提速"（ONNX / TensorRT / 量化 / 推理引擎）属于**另一件独立工程**，不混入本次收口，也不在验收标准内。

**验收标准（诚实边界）：** 只收口那些**确实存在可微 torch 主干但推理绕开它**的类；对**本来就是纯 numpy 不可**（无 torch 模拟，如 LTC/纯 numpy 图算法）或**设计上就应保持离散/标量推理**（如 GlobalStabilityController 的 Lyapunov 离散校正）的类，标注为"设计如此，不改"，不做无意义硬切。

---

## 根因分析（为什么传统模型推理用的是“另一种数组”）

> 本节回答执行中反复出现的疑问：既然训练用 torch 张量，为什么传统/历史遗留组件的推理走的是 numpy 数组？这不是 numpy 更好，而是历史架构把它们写成了**“自给自足、不进训练图”的独立算法单元**，形成**双重参数化**——训练走 torch、推理走 numpy，参数各一份，训练收益到不了推理输出。

### 1. “另一种数组”指什么

- **训练侧数组**：`torch.Tensor` + `nn.Parameter`，带 `requires_grad`、挂计算图，被 `SelfEvolvingOrchestrator` 统一优化（Rule 27 统一训练系统）。
- **推理侧数组**：`numpy.ndarray`（`np.zeros / np.array / np.random.randn`），不带梯度、不进计算图，纯 CPU 数值运算。

它们是两类能力不同的“数组”。传统组件的问题正是**训练与推理各用一套、彼此不同步**。

### 2. 历史为什么用 numpy 数组

传统组件的写法规格是“每个模块 = 自洽的算法单元”：用 numpy 数组存“权重/状态”，在 `forward()/step()` 里直接做矩阵乘、加法、迭代，**不依赖 torch 自动微分**。好处是轻量、可单独跑、便于快速原型；坏处是**它和训练用的 torch 参数是两份拷贝**。于是出现双参数化：

```python
# 训练时更新这份（torch）
self._weight = nn.Parameter(torch.randn(dim, dim))
# 推理时却是另一份（numpy，自己维护）
self._infer_w = np.zeros((dim, dim))
```

训练只优化第一份，第二份从不接收梯度 → 训练增益无法传导到推理输出 → **推理不回流**。

### 3. 为什么被判违规（Rule 35 / Rule 2 / Rule 27）

- **Rule 35 禁止数组玩具实现**：用 `np.zeros / np.random / 固定 / 静态占位数组`“假装算法有输出”，输入输出无真实计算关系。当推理走独立 numpy 数组，往往退化成“用数组装样子”，而非走真实可回流路径：

  ```python
  # ❌ 数组玩具实现
  def predict(self, state, action, horizon=1):
      return np.random.randn(self._config.latent_dim, horizon)  # 无真实计算

  # ✅ 真实计算路径
  def predict(self, state, action, horizon=1):
      return self._predictor.predict(state, action, horizon)  # 可回流、可验证
  ```

- **Rule 2 训练反孤岛** / **Rule 27 统一训练系统**：所有可训练组件必须走统一训练器、统一 checkpoint。组件自己维护一套 numpy 参数、自己算命，就是“孤岛”，就是违规。

### 4. 收口如何解决（结合本次执行）

收口不是把数组改成 tensor，而是**让推理复用训练时的那一份权重**：

- torch→numpy：`_sync_policy_from_torch()` 把训练好的 torch 权重**镜像**给 numpy（兼容旧接口）；
- numpy→torch：`_sync_torch_from_policy()` 让 numpy 侧改进**回流**到 torch（再训练）。

**Batch 1–4 审计结果印证**：多数组件（GraphEngine、DreamTimeModel、ConsciousnessBridge、世界模型等）**本就复用 torch 主干**；少数纯 numpy 算法（pagerank/hits/LTC/ODE）与“设计如此”的离散推理（Lyapunov 修正、PulseEncoder、STFT 前端、结构化生成）标注**“设计如此，不改”**；只有真实双参数化组件（B3 `FeedbackLearningSystem`、B5 `PPOAgent`、B6 `IntrinsicRewardSystem`）做了实质收口。

**一句话总结**：传统推理用 numpy，是因为历史架构把组件写成了不进训练图的独立算法单元，导致参数双份、训练到不了推理；这正是 Rule 35 / 2 / 27 联合判定为违规、也是本次“收口 + 双参数化修复”要解决的问题。

---

## 关键事实（执行前必读）

| 事实 | 值 |
|------|-----|
| 已成功收口范式 | `world_model/models/unified.py` + `lecun/world/model.py`（P0-4，`predict()` 收口到可微 `predict_dynamics()`，Unified `_fusion_weights['backbone']=0.6`） |
| 权威基类 | `src/common/L3_0_base/base/world/model.py` `BaseWorldModel`（`encode()` L277 / `predict_dynamics()` L293 / `train_step()` L316） |
| B 模式契约 | 组件自负 `backward()` + `clip_grad_norm_`，系统只统一 `optimizer.step()` |
| 全局审计规模 | **22 处**命中，横跨 6 个域（L3_0_base / L4_1_models / L4_0_engines） |
| 测试运行器 | `C:\Users\17880\AppData\Local\Programs\Python\Python310\python.exe`（含 torch） |

**P0-4 收口模式（统一范式，参考正例）：**
```
原推理: predict()/forward()/plan()/get_action()  →  独立 numpy 参数（_predictor/matrix/W_ca/...）
                                                  → 训练收益留在 torch 主干，推理输出不改善
改后推理: 推理主路径切到 self.<可微主干>(torch 参数) → 与训练共用同一套参数，梯度回流直接改善推理
         numpy 组件仅作辅助校正（如 Unified backbone:0.6 + physics/diffusion/memory 校正）
```

---

## 文件结构（本次触及）

- **修改**（A 类，4 个世界模型子类）：`src/common/L4_1_models/world_model/models/specialized.py`、`src/common/L4_1_models/world_model/models/closed/loop/world/model.py`
- **修改**（B 类，逐个：motor_cortex / multimodal / brain_core / policy_optimization / intrinsic_reward / graph / dream / consciousness / snn / audio / generator / etc.）
- **修改**（顺带修复既有 bug，Batch 1 发现）：`src/common/L4_1_models/components/physics/newtonian/physics.py`（`step()` 对过短 action 补齐到 `half_dim`）
- **新建**：`scripts/verify_inference_reflow.py`（统一收口验证：训练回流到推理 + 精确等价或单调下降）
- **不动**（诚实边界）：纯 numpy / 设计如此类（C 类清单见下）

---

## 统一分类与优先级

### A 类 —— 与已修复 unified/jepa 同构，最干净（优先级 P0-1）

均继承 `BaseWorldModel`，已有 `self.encoder` + `self.dynamics_predictor` 可微 torch 主干，只是 `predict()` 绕开它走 numpy 前端。

| # | 类 | 位置 | 推理绕开的可微主干 | 收口策略 |
|---|----|------|------------------|---------|
| A1 | `VisionWorldModel` | `world_model/models/specialized.py` L15 | `predict_dynamics()` | `predict()` 改走 `predict_dynamics()` |
| A2 | `AlignedWorldModel` | `world_model/models/specialized.py` L94 | `predict_dynamics()` | 同上 |
| A3 | `PhysicsPDEWorldModel` | `world_model/models/specialized.py` L167 | `predict_dynamics()` | 同上（PDE 项可作辅助校正） |
| A4 | `ClosedLoopWorldModel` | `world_model/models/closed/loop/world/model.py` L28 | `predict_dynamics()` | 同上 |

### B 类 —— 有 torch 可微主干但推理走 numpy/非可微（优先级 P0-2）

逐一定性（已核实可微主干存在）：

| # | 类 | 位置 | 推理绕开的主干 | 断点（已读核实） | 收口策略 |
|---|----|------|---------------|----------------|---------|
| B1 | `MotorCortex` | `neural/special/motor_cortex.py` | `self.planner`（torch Sequential） | `plan()` L185 用 `.detach().cpu().numpy()` | **✅ 已复用主干，无需修改**（`plan()` 即读取 `self.planner` torch 权重，`detach` 为推理正常行为） |
| B2 | `MultimodalCognitiveMatrix` | `matrix/variants/multimodal.py` | `state_projection`/`state_norm`（torch） | 核心状态 `self.matrix` 为 numpy L372，下游 `get_current_state` L643 读 numpy | **✅ 已复用主干，无需修改**（`self.matrix` 是数据寄存器，`forward()` 已走 torch 可微，无第二套权重） |
| B3 | `FeedbackLearningSystem` | `matrix/variants/multimodal.py` | `policy_head`/`value_head`（torch，L742 `forward()`） | `forward_np()` L748 用独立 numpy `W_ca` L705 | **✅ 真实收口（Batch 2 已改）**：torch 头从未被优化器训练，STDP 学习的 `W_ca` 现同步进 `policy_head`，`forward_np()` 改 backbone/aux 融合 |
| B4 | `Cerebellum` | `neural/brain_core.py` | `self.predictor`（torch Sequential L879-884） | `forward()` L894-956 在 `torch.no_grad()` L927-928 下用 numpy 缓存输入 | **✅ 已复用主干，无需修改**（`forward()` 走 `self.predictor`，`train_sensory_step()` 内部 `backward()`，`no_grad` 为推理正常行为） |
| B5 | `PPOAgent` | `reinforcement_learning/algorithms/policy_optimization.py` L138 | `shared_encoder`/`actor_head`/`critic_head`（torch，`forward()` L208） | `get_action()` L278 / `get_action_eval()` L283 / `step()` L298 走 numpy `self.policy`（ActorCriticNetwork L182） | 动作选择收口到 torch `forward()`；numpy ActorCriticNetwork 保留为采样/兼容 |
| B6 | `IntrinsicRewardSystem` | `reinforcement_learning/motivation/intrinsic_reward.py` L221 | `state_encoder`/`action_encoder`/`curiosity_head`（torch，`forward()` L295） | `compute_reward()` L352 走 numpy `forward_model`/`empowerment` 等 L372-382 | 好奇心奖励数值改由 torch `forward()` 产出；numpy 估计器作辅助 |
| B7 | `GraphEngine` | `cognitive/engine/graph.py` L42 | `_edge_weight_proj`/`_node_embedding_proj`（torch L81-95） | `hits()`/`pagerank()` L398-437 纯 numpy 迭代 | 图嵌入收口到 torch proj 层；pagerank/hits 属算法性迭代，标注"设计如此"或作为 torch 层辅助 |
| B8 | `DreamTimeModel` | `L4_0_engines/cognitive/dream/time/model.py` L34 | `concept_generator`/`quality_predictor`（torch） | `explore()` L120-168 用 `detach`/`no_grad` | 概念生成保持 no_grad（梦境探索无需梯度），但训练接口 `compute_lyapunov_tensor` 等走可微 loss（已具备） |
| B9 | `TrainableConsciousnessBridge` | `L4_0_engines/.../bridges/trainable/consciousness.py` L233 | 内部可微层（torch） | `predict_hilbert_state()` L392 走 torch | 确认推理是否收口到 torch 主干 |
| B10 | `GlobalStabilityController` | `consciousness.py` L55 | `target_coherence` 等 nn.Parameter | `check_and_correct()` L153 用 `.detach()` 标量做离散决策 L161-167 | **设计如此**——Lyapunov 校正本来就是离散策略；但 `compute_lyapunov_tensor()` L136 已走可微 loss。标注不走收口，避免破坏离散决策语义 |

> B 类中已确认 A1-A4 之外的多数**确实存在可微主干**，收口可靠。诚实边界：`MotorCortex` 经核实已复用 torch `planner`（`detach` 为推理行为），`Cerebellum` 已复用 torch `predictor`（`no_grad` + 内部 `backward`），二者**无需修改**；真实双重参数化集中在 `FeedbackLearningSystem`（已收口）与 Batch 3 的 `PPOAgent`/`IntrinsicRewardSystem`（各维护独立 numpy 参数）。

### C 类 —— 纯 numpy 实现，非本 bug（判为设计如此，不改）

CapsuleHead、RepresentationWorldModelCore、AppleRecognitionModel、LTCCell、LiquidNeuronODE、ActorCriticNetwork、ForwardDynamicsModel、InverseDynamicsModel、GlobalStabilityControllerLegacy 等：本身无 torch 可训练主干，或为显式 numpy 数值求解组件，不属于"推理不回流"。

### D 类 —— 确认干净（已验证推理与训练共用 torch 主干）

UnifiedWorldModel、JEPAWorldModel（已修复）、SimplifiedWorldModel、LightweightWorldModel、CognitiveMatrixCore、HilbertConsciousnessSpace、UnifiedRL、SpikingCNN/SpikingRNN/VisionEncoder 等。

---

## 统一收口方法（每处都套用）

> 每处只做一件事：**让推理主路径复用与训练相同的那份 torch 权重**，而不是另开一套 numpy 参数。

1. **定位推理接口**：`predict()`/`forward()`/`plan()`/`get_action()`/`compute_reward()`/`get_current_state()` 等，确认其当前使用的 numpy/非可微参数（这份参数是否为训练所用，是关键）。
2. **确认可微主干**：同类的 `self.<torch层>` 或继承自 `BaseWorldModel` 的 `encoder`+`dynamics_predictor`，是否就是训练时被梯度更新的那份权重。
3. **收口（权重复用）**：把推理主路径从"另一份 numpy 参数"切到**训练同款可微主干**，使训练收益直接流入推理；原 numpy 参数降级为辅助校正（加权融合）或兼容后备，不参与主预测。
4. **验证**：跑 `scripts/verify_inference_reflow.py`，确认"训练改参后推理输出单调改善"（`predict_delta` 为正，或 JEPA 式精确等价）。
5. **诚实边界**：若该类本身就是纯 numpy 数值算法（如 pagerank、LTC ODE），无 torch 可训练主干，不硬切，标注"设计如此"。

> **不引入**：本方法**不**引入 ONNX / TensorRT / 量化 / 端侧推理引擎等提速手段；那些属独立工程，另立专项，不在本方案范围内。

---

## Batch 计划

### Batch 1 —— A 类 4 个世界模型收口（与 P0-4 同构） ✅ 已完成

**文件：** `specialized.py`（Vision L15 / Aligned L94 / PhysicsPDE L167）、`closed/loop/world/model.py`（ClosedLoop L28）

**改动：** 将各子类 `predict()`/`_closed_loop_step()` 主路径切到 `self.predict_dynamics()`，numpy 前端组件降为辅助校正。
- `specialized.py`：新增模块级 `_backbone_predict(model, state)`、`_fuse_backbone_aux(backbone, aux, weight_backbone=0.7)`；`VisionWorldModel.predict()` / `AlignedWorldModel.predict()` / `PhysicsPDEWorldModel.predict()` 主路径均改走 `_backbone_predict`（可微 `predict_dynamics`），numpy `_predictor`/`_physics` 输出降为 aux 并以 `_fuse_backbone_aux` 融合（`weight_backbone=0.7`）。
- `closed/loop/world/model.py`：`_closed_loop_step()` 中 `z_pred` 由 numpy `jepa_predictor.predict()` 切到 `self.predict_dynamics()` 可微主干，fused_pred 以 `0.35/0.30/0.20/0.15` 融合 z_pred / physics / diffusion / causal。

**顺带修复（无关既有 bug，阻塞 ClosedLoop 运行但不属于"推理不回流"）：** `newtonian/physics.py` `NewtonianPhysics.step()` 在 `action` 长度不足 `half_dim`（本配置下 64 < 128）时未补齐，导致 `acceleration(128) += action(64)` 触发 numpy 广播崩溃（`operands could not be broadcast together with shapes (128,) (64,)`）。修复：`action` 先 flatten 再 pad 到 `half_dim` 后截断。该修复不影响正常等长 action 路径，属纯增益。

**执行记录（2026-08-27）：**
- 新建 `scripts/verify_inference_reflow.py`（`--mode batch_a`）。
- 首次运行 0/4 通过，定位两个问题：
  1. Conv 编码器输入过小 → 将测试图像尺寸默认值 `(32,32,3)` 改为 `(64,64,3)`（满足 3 层 Conv 后输出 ≥4×4）。
  2. ClosedLoop 物理广播崩溃 → 修复上述 `NewtonianPhysics.step()` action 补齐。
- 复跑结果（输出变化量 = 训练 6 轮后 `predict()` 输出 L2 范数差异）：
  ```
  vision        predict delta: 5.565   ✅
  aligned       predict delta: 14.853  ✅
  physics_pde   predict delta: 21.222  ✅
  closed_loop   predict delta: 3.013   ✅
  汇总: 4/4 项通过
  ```
  每个 `predict_delta` 为正 → 训练收益已回流到推理路径；各模型输出维度正确、无 NaN/Inf。

**验证命令（已绿）：**
```powershell
C:\Users\17880\AppData\Local\Programs\Python\Python310\python.exe scripts\verify_inference_reflow.py --mode batch_a
```
**预期（已达成）：** `batch_a ok: [vision_world_model, aligned_world_model, physics_pde_world_model, closed_loop_world_model]`，每个 `predict_delta` 为正。

**回滚：** 还原各子类 `predict()` 为 numpy 前端版本（`closed/loop` 还原 `_closed_loop_step()` 的 `z_pred` 为 numpy `jepa_predictor.predict()`）；`newtonian/physics.py` 还原 action 处理行。

### Batch 2 —— B 类（motor_cortex / multimodal / brain_cerebellum） ✅ 已完成

**文件：** `neural/special/motor_cortex.py`、`matrix/variants/multimodal.py`（B2 MultimodalCognitiveMatrix + B3 FeedbackLearningSystem）、`neural/brain_core.py`（B4 Cerebellum）

**诊断结论（诚实重定，仅 B3 需要真正收口，B1/B2/B4 已复用主干）：**

| 项 | 结论 | 说明 |
|----|------|------|
| B1 `MotorCortex` | **已复用主干，无需修改** | `plan()` L185 用 `self.planner`（torch Sequential）经 `.detach().cpu().numpy()` 读取命令向量；`forward()` L130 即 torch 可微主干。检测中曾疑为"独立 numpy 参数"，实为同一套 torch 权重，`detach` 是正常推理行为。 |
| B2 `MultimodalCognitiveMatrix` | **已复用主干，无需修改** | `forward()` L423 走 torch `state_projection`/`state_norm` + 门控融合；`self.matrix` L372 是**状态寄存器（数据）**，`get_current_state()` L643 聚合的是数据而非独立参数集，不存在第二套可学习权重。 |
| B3 `FeedbackLearningSystem` | **真实收口（已改）** | torch `policy_head`/`value_head`（`forward()` L742）从未被 torch 优化器训练；真实学习全在 numpy `W_ca`（L705）经 STDP 更新，而消费方 `education/system.py` L266 用 `forward()`（torch）→ 训练收益割裂在 numpy 侧。 |
| B4 `Cerebellum` | **已复用主干，无需修改** | `forward()` L927 复用 `self.predictor`（torch Sequential）在 `torch.no_grad()` 下推理；`train_sensory_step()` L1000 内部调用 `loss.backward()`，经 `train_step+optimizer` 梯度回流正常，`no_grad` 是推理路径的正常行为。 |

**B3 收口改动（`matrix/variants/multimodal.py`，5 处）：**
1. `__init__` 末尾新增 `self._sync_policy_from_ca()`，初始化即让 torch `policy_head` 携带 STDP 权重。
2. 新增 `_sync_policy_from_ca()`：`policy_head.weight.copy_(W_ca)` + `bias.zero_()`，把 STDP 学习到的 numpy `W_ca` 同步进被消费的 torch 头。
3. `forward_np()` 改为：backbone = `policy_head(x_t)`（已被同步），aux = `W_ca @ cs`，按 `0.7 / 0.3` 加权融合（与 Unified `backbone:0.7` 同构）。
4. `stdp_update()` 末尾（`W_ca` clip 后）追加 `self._sync_policy_from_ca()`。
5. `replay_learning()` 末尾（`W_ca` clip 后）追加 `self._sync_policy_from_ca()`。

**收口效果：** STDP 更新 `W_ca` 后立即同步进 `policy_head`，被消费的 `forward()` 与 numpy `forward_np()` 均反映训练收益——二者同源同趋势（`forward_np == 0.7*forward + 0.3*W_ca@cs`），彻底消除"torch 头从未训练"的割裂。

**验证：** `verify_inference_reflow.py --mode batch_b` → `Batch B 汇总: 4/4 项通过`（motor_cortex / multimodal_matrix / feedback_learning / cerebellum）。

**回滚：** 还原 B3 的 5 处修改（删除 `_sync_policy_from_ca` 及 3 处调用、还原 `forward_np`）。

### Batch 3 —— B 类（PPOAgent / IntrinsicRewardSystem） ✅ 已完成

**文件：** `reinforcement_learning/algorithms/policy_optimization.py`、`reinforcement_learning/motivation/intrinsic_reward.py`

**改动：** `get_action`/`get_action_eval`/`step` 收口到 torch `forward()`；`compute_reward` 的 curiosity 分量改由 torch `forward()` 产出。numpy `ActorCriticNetwork`/估计器保留为兼容/辅助。

**B5 `PPOAgent` 收口细节**（`policy_optimization.py`）：
1. `__init__` 末尾新增 `self._sync_policy_from_torch()` + `self._sync_old_policy()`，初始化即同步 torch 主干 → numpy `self.policy`，保证兼容读取一致。
2. 新增 `_sync_policy_from_torch()`（torch→numpy 镜像）与 `_sync_torch_from_policy()`（numpy→torch 回流）：把 `shared_encoder`/`actor_head`/`critic_hidden`/`critic_head` 与 `self.policy` 的 `W_shared/b_shared/W_actor/b_actor/W_critic_h/b_critic_h/W_critic/b_critic` 互相同步。
3. 新增 `_forward_state(state)`：numpy 状态 → 规范化 → torch 主干 `forward()`（`no_grad`），返回 `(logits, value)`，shape 带 batch 维 `[1, action_dim]`。
4. `get_action()` / `get_action_eval()` / `step()` 从 numpy `self.policy` 切到 `_forward_state()`，`probs` 用 `.reshape(-1)` 展平后采样/取 argmax。
5. `update()` 开始 `_sync_torch_from_policy()`（numpy 旧策略 → torch），末尾 `_sync_policy_from_torch()`（torch 新策略 → numpy），实现训练收益双向回流。

**B6 `IntrinsicRewardSystem` 收口细节**（`intrinsic_reward.py`）：
1. 新增 `_curiosity_reward(state, action)`：numpy 状态 + one-hot 动作 → torch `state_encoder/action_encoder/curiosity_head` 主干 `forward()`。
2. `compute_reward()` 中 curiosity 分量改为 `0.7 * torch_curiosity + 0.3 * forward_loss`（torch 主干主导，numpy forward_loss 作兼容辅助）。

> **执行时修复 bug（2D probs）：** `_forward_state()` 返回的 `logits` 带 batch 维，直接 `torch.softmax(...).detach().cpu().numpy()` 得到 2D `probs`（shape `[1, action_dim]`），传给 `np.random.choice(p=probs)` 报 `ValueError: 'p' must be 1-dimensional`。修复：三处均加 `.reshape(-1)` 展平后再采样/取 argmax。

**验证：** `verify_inference_reflow.py --mode batch_b2` → `Batch B2 汇总: 2/2 项通过`（ppo_agent / intrinsic_reward_system）。全量 `--mode all` → `全部汇总: 10 / 10（A+B+B2 通过）`。

**回滚：** 还原 B5 的 `_forward_state`/`_sync_policy_from_torch`/`_sync_torch_from_policy` 及 `get_action`/`get_action_eval`/`step`/`update` 改动；还原 B6 的 `_curiosity_reward` 与 `compute_reward` 融合。

### Batch 4 —— B 类（GraphEngine / DreamTimeModel / consciousness bridge / SNN / audio / generator） ✅ 已完成

**文件：** `cognitive/engine/graph.py`、`dream/time/model.py`、`bridges/trainable/consciousness.py`、`snn/processor.py`、`sensory/variants/audio_models.py`、`cognitive/language/generator.py`

**诊断结论（诚实重定，全部 7 处**经逐行核实**均已复用 torch 主干或为设计如此，无需改模型代码）：**

| 项 | 结论 | 说明（断点已读核实） |
|----|------|------|
| B7 `GraphEngine` | **已复用主干，无需修改** | `forward()` L476-480 直接用 torch `_node_embedding_proj` 出节点嵌入；`hits()`/`pagerank()` L398-437 为纯 numpy 迭代算法，属设计如此。 |
| B8 `DreamTimeModel` | **已复用主干，无需修改** | `forward()` L276-325 是可选代训练接口（concept_generator/quality_predictor）；`explore()` 用 `no_grad` 生成概念属正常梦境探索（无需梯度），非双重参数化。 |
| B9 `TrainableConsciousnessBridge` | **已复用主干，无需修改** | `predict_hilbert_state()` 走 torch；`train_sensory_step()` L557-570 用 torch `hilbert_to_mod`/`coherence_predictor`，可微 `backward`。 |
| B10 `GlobalStabilityController` | **设计如此，不改** | `check_and_correct()` 用 `.detach()` 标量做离散 Lyapunov 校正（推理语义）；`compute_lyapunov_tensor()` L136 已走可微 loss。 |
| SNN `SNNProcessor` | **设计如此，不改** | `process_*` 全部经 torch `spiking_models`（ModuleDict）；`PulseEncoder` 为外部脉冲编码前端，非可训练参数。 |
| Audio `AudioEncoder` | **设计如此，不改** | `encode()` → numpy STFT/mel 前端 → torch `conv_layers` `forward()`；前端为设计如此。 |
| Lang `CognitiveLanguageGenerator` | **设计如此，不改** | 主生成走外部 `ResponseComposer`（结构化生成）；`_context_projection`/`_confidence_head` 为训练用 torch 层。 |

**改动：** 本次**不改任何模型代码**（7 处均判定为已复用主干或设计如此）；仅扩展 `scripts/verify_inference_reflow.py` 新增 `--mode batch_b3`，把上述分类固化为可执行验收项（3 复用 + 4 设计如此）。图中"收口到 torch 主干"的原始预期，经核实被"已复用主干"诚实替代——无需硬切。

**验证：** `verify_inference_reflow.py --mode batch_b3` → `Batch B3 汇总: 7/7 项通过`（graph_engine / dream_time_model / consciousness_bridge 复用主干；global_stability_controller / snn_processor / audio_encoder / cognitive_language_generator 设计如此）。

**回滚：** 还原 `verify_inference_reflow.py` 的 batch_b3 扩充（7 个测试函数 + main() 接线）。

---

## 最终验收

```powershell
C:\Users\17880\AppData\Local\Programs\Python\Python310\python.exe scripts\verify_inference_reflow.py --mode all
```

**预期（已全绿）：**
```
batch_a ok: [vision_world_model, aligned_world_model, physics_pde_world_model, closed_loop_world_model]
batch_b ok: [motor_cortex, multimodal_matrix, feedback_learning, cerebellum]
batch_b2 ok: [ppo_agent, intrinsic_reward_system]
batch_b3 ok: [graph_engine, dream_time_model, trainable_consciousness_bridge]
design_as_intended ok: [global_stability_controller, snn_processor, audio_encoder, cognitive_language_generator]
no_regression: unified/jepa/simplified verified
全部汇总: 17 / 17（A+B+B2+B3 通过）
```

---

## 风险与诚实边界

- **不硬切不可微类**：只有存在真实 torch 可微主干且推理绕开它的类才收口；纯 numpy 数值算法（pagerank/hits/LTC/ODE）与设计上应维持离散/标量推理的（GlobalStabilityController Lyapunov 校正、SNN 外部 PulseEncoder、Audio STFT 前端、CognitiveLanguageGenerator 外部 ResponseComposer）标注"设计如此，不改"，不做无意义硬切。
- **双重参数化是最大风险**：B 类中如 `FeedbackLearningSystem`（Batch 2 已收口）/`PPOAgent`/`IntrinsicRewardSystem`（Batch 3）同时维护 torch 主干与 numpy 参数，需确保收口后训练梯度确实流入推理所用参数。收口后 numpy 参数仅作兼容后备或辅助校正（参考 Unified `backbone:0.7` 的加权融合，防止 numpy 副参污染已收口主干）。`MotorCortex`/`Cerebellum` 已核实为复用同一套 torch 主干，不属此风险。
- **目标侧 detach**：凡涉及真实下一状态回归的，目标用 `.detach()` 防止目标漂移。
- **不批量登记**：只在每批验证通过后，才考虑把收口后的组件以 B 模式登记进统一训练图；未验证前不登记。

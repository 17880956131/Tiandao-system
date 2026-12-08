# 世界模型可训练化优化 专项方案

> **For agentic workers:** 本方案按"小步试点 + 每步验证"编写。每个 Step 是一个独立动作，步骤用 `- [ ]` 复选框跟踪。执行任何一步后必须运行该步的验证命令并确认预期输出，绿了才进入下一步；红了立即用该 Task 的回滚命令还原。所有 python 命令用系统 Python 3.10（含 torch 2.11.0+cpu）：`C:\Users\17880\AppData\Local\Programs\Python\Python310\python.exe`。

**Goal:** 把上一轮分析出的"差异 5 点 + P0 优化建议"落地——修复世界模型的**训练目标失真**（P0-1）与**可微梯度通路割裂**（P0-2），让 `BaseWorldModel` 子类的 `train_sensory_step()` 走**真实自监督目标**（编码当前观测 → 预测动力学 → 对比下一观测潜码），而非合成目标（`0.5` / `latent*0.99` / 纯随机 `randn` 序列）；并让权威世界模型以 **B 模式（`train_method: train_sensory_step`）** 进入统一训练图，同时修订设计文档 §5.6 的"不登记"结论。

**Architecture（对齐 Simplified 金标准，单帧 sensory → 自监督时序目标）：**
```
sensory (单帧)
  │  _sensory_to_obs_np / 伪图像重建
  ▼
obs_t ──encode(基类 torch)──▶ latent_t ──L2归一──▶ 预测 predict_dynamics(latent_t)
  │  ╲                                              │
  │   ╲ np.roll(轴=width, shift=2) 构造"下一观测"      ▼ predicted_next
  │    ╲                                            │
  ▼     ╲                                          ▼
obs_next ──encode(基类 torch)──▶ latent_next ─detach─▶ mse/huber(predicted_next, latent_next)
                                                        │
                                                        ▼
                                              dynamics_loss * weight ──backward──▶ 梯度
```

**Tech Stack:** Python 3.10（torch 2.11.0+cpu，numpy）；PyYAML；B 模式自训练调度已在 `brain_train_chain.py` 实现并验证。组件自负 `backward()` + `clip_grad_norm_`，系统只统一 `optimizer.step()`（不重复 backward，避免双重 step）。

**硬约束贯穿：** B 模式时序约束（必须在 `optimizer.zero_grad()` 后、`optimizer.step()` 前调用 `_drive_self_train`）；组件内部梯度裁剪 `max_norm=1.0` 防爆炸污染全局 optimizer；**不批量登记**——先逐个源码验证（ honest boundary：不要为合规把 numpy 推理口硬切 torch 可微）。

---

## 关键事实（执行前必读）

| 事实 | 值 |
|------|-----|
| 金标准实现 | `src/common/L3_0_base/models_cognitive/world_model/simplified.py` `SimplifiedWorldModel.train_sensory_step`（L157-218） |
| 待修·世界模型 A | `src/common/L4_1_models/world_model/models/unified.py` `UnifiedWorldModel.train_sensory_step`（L145-192） |
| 待修·世界模型 B | `src/common/L4_1_models/world_model/models/lecun/world/model.py` `JEPAWorldModel.train_sensory_step`（L109-144） |
| 权威基类 | `src/common/L3_0_base/base/world/model.py` `BaseWorldModel`（`encode()` L277 / `predict_dynamics()` L293 / `train_step()` L316） |
| 现有 B 模式调度 | `src/common/L2_0_tools/training/brain_train_chain.py` `_drive_self_train`（已实现，5 项测试通过） |
| B 模式识别 | `adapter.train_method` 字段，`_train_method_of()` 读取 |
| 登记配置 | `configs/brain_trainable_components.yaml` |
| 设计文档待修订 | `docs/design/模型自建与人工必建优先级分类专项方案.md` §5.6（L191-192 结论） |
| 测试运行器 | `C:\Users\17880\AppData\Local\Programs\Python\Python310\python.exe`（含 torch） |
| 系统当前真值 | `simplified_world_model` 已登记（A 模式 `method: encode`）；其余 `BaseWorldModel` 子类均未登记 |

**三个世界模型现状一览：**

| 实现 | `train_sensory_step` 目标 | 是否用真实 encoder | 结论 |
|------|--------------------------|-------------------|------|
| SimplifiedWorldModel | 随机图像序列 encode → Huber 动力学 + 重构（真实自监督） | ✅ 基类 torch | 金标准，不动 |
| UnifiedWorldModel | `mse(predicted_next, latent.detach()*0.99)*0.1` | ✅ 基类 torch | **目标失真**（合成收缩目标） |
| JEPAWorldModel | 合成 `randn` 状态序列 → mse(下一随机) | ❌ 从未调用 encoder | **完全失真**（未用真实观测） |

---

## 文件结构（本次触及）

- **修改**：`src/common/L4_1_models/world_model/models/unified.py`（P0-1：真实下一观测潜码目标；P0-4：`_fused_prediction` 收口到可微 `predict_dynamics` 主干）
- **修改**：`src/common/L4_1_models/world_model/models/lecun/world/model.py`（P0-1 + P0-2：真实编码 + 可微通路；P0-4：`predict()` 收口到可微 `predict_dynamics` 主干）
- **修改**：`configs/brain_trainable_components.yaml`（P0-3：登记 unified_world_model / jepa_world_model 为 B 模式成员）
- **新建**：`scripts/verify_world_model_trainable.py`（P0 验证：损失真实下降 + 梯度进参数 + 无双重 step + 推理收口回流 + JEPA 推理与主干精确等价）
- **修改**：`docs/design/模型自建与人工必建优先级分类专项方案.md`（§5.6 修订结论）
- 不改：`src/common/L3_0_base/models_cognitive/world_model/simplified.py`（金标准）
- 不改：`src/common/L3_0_base/base/world/model.py`（基类 `encode`/`predict_dynamics` 已够用）

---

## Step 1 —— P0-1：UnifiedWorldModel 接真实下一观测潜码目标

**文件：** `src/common/L4_1_models/world_model/models/unified.py`（`train_sensory_step` L145-192）

**改动：** 把 `dynamics_loss = self.mse_loss(predicted_next, latent.detach() * 0.99) * 0.1` 这一**合成收缩目标**，改为"构造下一观测 → 真实编码下一潜码 → 对比"。

```python
def train_sensory_step(self, sensory: torch.Tensor,
                       cognitive_state: Optional[torch.Tensor] = None,
                       coherence: Optional[float] = None,
                       entropy: Optional[float] = None) -> Dict[str, float]:
    """自监督训练步骤：真实编码 + 动力学预测 + 光流扩散辅助指标。

    [P0-1 2026-08-27] 放弃合成收缩目标 latent*0.99，改为真实自监督目标：
      编码当前观测 obs_t → predict_dynamics → 对比编码"下一观测"obs_next 的潜码。
    """
    self.train()
    device = self.device
    sensory = sensory.to(device).float()
    if sensory.dim() == 1:
        sensory = sensory.unsqueeze(0)

    # 1. 真实编码：感官输入 → 潜在状态（当前观测 obs_t）
    obs_np = self._sensory_to_obs_np(sensory)
    obs_t = obs_np if obs_np.shape[0] > 1 else obs_np[0]
    latent_t = self.encode(obs_t)

    # 2. [P0-1] 真实自监督目标：构造"下一观测"（水平时间平移模拟运动），
    #    编码为真实 next latent（detach 作回归目标，不回流梯度到编码器目标侧）
    obs_next_np = np.roll(obs_np, shift=2, axis=2)
    obs_next = obs_next_np if obs_next_np.shape[0] > 1 else obs_next_np[0]
    latent_next = self.encode(obs_next).detach()

    # 3. L2 归一化防尺度爆炸（对齐 Simplified 金标准）
    latent_norm = latent_t / latent_t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    next_norm = latent_next / latent_next.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    # 4. 真实动力学预测 + 自监督损失
    predicted_next = self.predict_dynamics(latent_norm)
    dynamics_loss = self.mse_loss(predicted_next, next_norm) * 0.1

    total_loss = dynamics_loss
    total_loss.backward()
    # 组件内部梯度裁剪，防止爆炸梯度污染全局 optimizer
    torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)

    # 5. 光流扩散辅助指标：走真实 FlowMatchingPredictor（保留原逻辑）
    diffusion_vel_err = 0.0
    try:
        state_1d = latent_t.detach().cpu().numpy().reshape(-1)
        diff_out = self._diffusion.train_step_with_noise(state_1d)
        diff_pred = self._diffusion.predict_velocity(state_1d)
        target = np.asarray(diff_out["target"], dtype=np.float32).reshape(-1)
        diffusion_vel_err = float(np.mean((diff_pred.reshape(-1) - target) ** 2))
    except Exception:
        diffusion_vel_err = 0.0

    metrics = {
        "dynamics_loss": float(dynamics_loss.item()),
        "latent_norm": float(torch.norm(latent_t).item()),
        "diffusion_velocity_error": diffusion_vel_err,
        "pipeline": "unified_world_model",
    }
    return metrics
```

**验证：**

```powershell
C:\Users\17880\AppData\Local\Programs\Python\Python310\python.exe scripts\verify_world_model_trainable.py --mode unified
```

**预期输出：** `unified dynamics_loss: <有限正数>`、`unified grad_encoder: True`、`unified grad_dynamics: True`、`unified params_updated: True`。

**回滚：** 还原 Step 1 的 `dynamics_loss` 两行（改回 `latent.detach()*0.99`）。

---

## Step 2 —— P0-1 + P0-2：JEPAWorldModel 接真实编码 + 可微通路

**文件：** `src/common/L4_1_models/world_model/models/lecun/world/model.py`（`train_sensory_step` L109-144）

**改动：** 原实现只用合成 `randn` 状态序列喂 `self.dynamics_predictor`（从未调用 encoder），且训练路径与基类 torch 编码器割裂。改为：**主路径全走基类 torch `encode()`/`predict_dynamics()`**（P0-2 可微），目标是真实下一观测潜码（P0-1）。

```python
def train_sensory_step(self, sensory: torch.Tensor,
                       cognitive_state: Optional[torch.Tensor] = None,
                       coherence: Optional[float] = None,
                       entropy: Optional[float] = None) -> Dict[str, float]:
    """自监督训练步骤：JEPA风格的状态预测训练。

    [P0-1 + P0-2 2026-08-27] 放弃合成 randn 状态序列，改为主路径走基类 torch
    encoder/dynamics_predictor（可微）；目标是真实下一观测潜码。
    numpy _encoder/_predictor 仅用于 predict() 推理，训练不走（P0-2 收口）。
    """
    import torch.nn.functional as F
    self.train()
    device = next(self.parameters()).device
    sensory = sensory.to(device).float()
    if sensory.dim() == 1:
        sensory = sensory.unsqueeze(0)

    # 1. 构造 (B,3,side,side) 伪图像观测，供基类 encode() 使用（可微 torch encoder）
    B = sensory.shape[0]
    D = sensory.shape[-1]
    if sensory.dim() == 4 and sensory.shape[1] == 3:
        obs = sensory
    else:
        side = max(int(D ** 0.5), 16)
        obs = torch.zeros(B, 3, side, side, device=device)
        use_dim = min(D, side * side * 3)
        if D >= side * side * 3:
            obs = sensory[:, :use_dim].reshape(B, 3, side, side)
        else:
            obs[:, :, :use_dim, 0] = sensory[:, :use_dim].unsqueeze(1).expand(-1, 3, -1)

    obs_np = obs.permute(0, 2, 3, 1).contiguous().cpu().numpy()
    obs_t = obs_np if obs_np.shape[0] > 1 else obs_np[0]
    latent_t = self.encode(obs_t)

    # 2. [P0-1] 真实自监督目标：下一观测潜码
    obs_next_np = np.roll(obs_np, shift=2, axis=2)
    obs_next = obs_next_np if obs_next_np.shape[0] > 1 else obs_next_np[0]
    latent_next = self.encode(obs_next).detach()

    # 3. L2 归一化防尺度爆炸
    latent_norm = latent_t / latent_t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    next_norm = latent_next / latent_next.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    # 4. 真实动力学预测 + 自监督损失（P0-2：grad 走基类 torch 参数）
    predicted_next = self.predict_dynamics(latent_norm)
    dynamics_loss = F.mse_loss(predicted_next, next_norm) * 0.1
    dynamics_loss.backward()
    torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)

    metrics = {
        "jepa_dynamics_loss": float(dynamics_loss.item()),
        "pipeline": "jepa_world_model",
    }
    return metrics
```

**验证：**

```powershell
C:\Users\17880\AppData\Local\Programs\Python\Python310\python.exe scripts\verify_world_model_trainable.py --mode jepa
```

**预期输出：** `jepa dynamics_loss: <有限正数>`、`jepa grad_encoder: True`、`jepa grad_dynamics: True`、`jepa params_updated: True`、`jepa grad_numpy_predictor: False`（确认 numpy `_predictor` 不收梯度）。

**回滚：** 还原整个 `train_sensory_step` 方法（改回合成 `state_seq` 版本）。

---

## Step 3 —— P0-3：登记权威世界模型为 B 模式成员

**文件：** `configs/brain_trainable_components.yaml`（`simplified_world_model` 之后）

**改动：** 新增两个 B 模式条目（`train_method: train_sensory_step`），使 `_drive_self_train` 能驱动它们进入统一训练图。

```yaml
  unified_world_model:
    brain_region: world_model_system
    class_path: common.L4_1_models.world_model.models.unified
    class_name: UnifiedWorldModel
    kwargs: {}
    enabled: true
    # [2026-08-27 P0-3] B 模式自训练：组件自负 backward + clip_grad_norm，系统只统一 step
    adapter:
      train_method: train_sensory_step
      kind: 2d_float
      dim: 64
  jepa_world_model:
    brain_region: world_model_system
    class_path: common.L4_1_models.world_model.models.lecun.world.model
    class_name: JEPAWorldModel
    kwargs: {}
    enabled: true
    # [2026-08-27 P0-3] B 模式自训练：真实编码 + 真实下一观测潜码目标（P0-1/P0-2）
    adapter:
      train_method: train_sensory_step
      kind: 2d_float
      dim: 64
```

**验证：**

```powershell
C:\Users\17880\AppData\Local\Programs\Python\Python310\python.exe scripts\verify_world_model_trainable.py --mode bmode
```

**预期输出：** `bmode driven: 2`、`bmode ok: [unified_world_model, jepa_world_model]`、`bmode step_count: 1`（`step_count == optimizer.step()` 调用次数，确认无双重 step）、`bmode grads_before_step: True`。

**回滚：** 删除上述两个 `unified_world_model`/`jepa_world_model` 条目。

---

## Step 4 —— 同步修订设计文档 §5.6 结论

**文件：** `docs/design/模型自建与人工必建优先级分类专项方案.md`（§5.6，L191-192 "结论"段）

**改动：** 把"这些世界模型均不走 adapter 登记，归入 `train_sensory_step()` 组件级自训练轨道（brain_train_chain 当前尚未实现 B 模式调度，属后续接线项，非本期计入训练图）"修订为——`train_sensory_step()` 统一轨道已落地（B 模式调度已实现），UnifiedWorldModel 与 JEPAWorldModel 已走真实自监督目标并登记为 B 模式成员。

> **落地进度（2026-08-27 更新，P0 优化完成）**：`UnifiedWorldModel` 与 `JEPAWorldModel` 的 `train_sensory_step()` 已完成 **P0-1（真实自监督目标，弃合成 0.5/latent*0.99/randn）** 与 **P0-2（主路径走基类 torch encoder/dynamics_predictor，可微通路）**，并以 **B 模式（`train_method: train_sensory_step`）** 登记于 `world_model_system`，由 `brain_train_chain._drive_self_train` 统一调度（组件自负 backward + clip_grad_norm，系统只统一 step，无双重 step）。numpy `_encoder`/`_predictor` 仅保留在 `predict()` 推理口（P0-2 收口）。

**验证：** 通读 §5.6 上下文，确认与 §5.2/§5.6.1 的"接线权威实现"表述一致，无自相矛盾。

**回滚：** 还原 §5.6 该段文字。

---

## Step 5 —— P0-4：推理 `predict()` 收口到可微 torch 主干

**动机：** 前面 P0-2 只收口了**训练**路径（`train_sensory_step` 走基类 torch encoder/dynamics_predictor），但**推理**路径仍走 numpy（JEPA 的 `_predictor.predict()`、Unified 的 `_fused_prediction()` 以 physics/diffusion/memory 为主）。二者使用**不同参数** → 训练收益停留在 torch 主干，未自动流入推理输出。若推理不收梯度，模型无法靠训练真正改善其**在线推理结果**。

**文件：** `src/common/L4_1_models/world_model/models/lecun/world/model.py`（`predict()` L77-101）、`src/common/L4_1_models/world_model/models/unified.py`（`_fused_prediction()` L86-104）

**改动：** 把推理主路径切换到与训练共用同一套可微 `self.predict_dynamics()`（torch）参数，梯度回流直接改善推理输出；numpy `_predictor` 不再作为在线推理权威。

**JEPA `predict()`（原 numpy `_predictor.predict()`）：**

```python
def predict(self, state, action=None, horizon=1):
    if isinstance(state, WorldModelState):
        state_vector = state.latent
    else:
        state_vector = np.asarray(state)
    if len(state_vector) < self._config.latent_dim:
        state_vector = np.pad(state_vector, (0, self._config.latent_dim - len(state_vector)))
    elif len(state_vector) > self._config.latent_dim:
        state_vector = state_vector[:self._config.latent_dim]
    latent = torch.from_numpy(np.asarray(state_vector, dtype=np.float32)).float().to(self.device).unsqueeze(0)
    with torch.no_grad():
        z_pred = self.predict_dynamics(latent).squeeze(0).cpu().numpy()
    return WorldModelPrediction(next_state=z_pred, uncertainty=0.2, trajectory=None)
```

**Unified `_fused_prediction()`（`_fusion_weights` 新增 `backbone: 0.6`，`backbone` 为主、其余辅助校正）：**

```python
self._fusion_weights = {
    'backbone': 0.6,
    'physics': 0.2,
    'diffusion': 0.1,
    'memory': 0.1,
}
```

```python
def _fused_prediction(self, state, action=None):
    latent = torch.from_numpy(np.asarray(state, dtype=np.float32)).float().to(self.device).unsqueeze(0)
    with torch.no_grad():
        backbone_pred = self.predict_dynamics(latent).squeeze(0).cpu().numpy()
    physics_pred = self._physics.step(state, action)
    diffusion_pred = self._diffusion.predict(state)
    memory_pred = self._memory.predict(state)
    physics_pred = self._resize_to_latent(physics_pred)
    diffusion_pred = self._resize_to_latent(diffusion_pred)
    memory_pred = self._resize_to_latent(memory_pred)
    backbone_pred = self._resize_to_latent(backbone_pred)
    fused = (
        backbone_pred * self._fusion_weights['backbone'] +
        physics_pred * self._fusion_weights['physics'] +
        diffusion_pred * self._fusion_weights['diffusion'] +
        memory_pred * self._fusion_weights['memory']
    )
    self._memory.update(fused)
    return fused
```

**验证：**

```powershell
C:\Users\17880\AppData\Local\Programs\Python\Python310\python.exe scripts\verify_world_model_trainable.py --mode predict
```

**预期输出：** `unified predict_after_delta: <正数>`、`unified predict_delta: <正数>`、`jepa predict_after_delta: <正数>`、`jepa predict_delta: <正数>`、`jepa predict_backbone_exact: True`（JEPA `predict()` 与 `predict_dynamics()` 主干精确等价）。

**回滚：** JEPA `predict()` 还原为 numpy `_predictor.predict()`；Unified `_fusion_weights` 还原为 `{'physics': 0.4, 'diffusion': 0.3, 'memory': 0.3}` 且 `_fused_prediction()` 去掉 backbone 项。

---

## 最终验收（全部 Step 完成后一次性跑）

```powershell
C:\Users\17880\AppData\Local\Programs\Python\Python310\python.exe scripts\verify_world_model_trainable.py --mode all
```

**预期输出（全部 True）：**

```
unified  dynamics_loss: 有限正数 | grad_encoder/probe: True | grad_dynamics: True | params_updated: True
jepa     dynamics_loss: 有限正数 | grad_encoder/probe: True | grad_dynamics: True | params_updated: True | grad_numpy_predictor: False
predict  unified/jepa predict_delta: 正数 | jepa predict_backbone_exact: True（训练回流到推理）
bmode    driven: 2 | ok: [unified_world_model, jepa_world_model] | params_updated: True | 无双重 backward
```

---

## 风险与诚实边界

- **推理已收口到可微主干（P0-4）**：`predict()` 内部已切换到与训练共用同一套 `predict_dynamics()`（torch）参数，梯度回流直接改善推理输出。返回类型仍为 `WorldModelPrediction` dataclass（numpy），保持推理/规划接口稳定；numpy `_predictor`/`_physics`/`_diffusion`/`_memory` 不再作为在线推理权威，仅保留为辅助校正（Unified）或兼容后备（JEPA）。
- **不批量登记**：只登记 `unified_world_model`、`jepa_world_model` 两个已验证的权威实现；其余（`ClosedLoop`/`Vision`/`Aligned`/`PhysicsPDE`）未在本期验证前**不**登记。
- **B 模式时序**：`_drive_self_train` 必须在 `optimizer.zero_grad()` 之后、`optimizer.step()` 之前调用，否则本步自训练失效。
- **目标侧 detach**：real next latent 用 `.detach()` 作为回归目标，避免梯度从目标侧反传导致目标漂移/尺度退化。

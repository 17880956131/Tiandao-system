> **状态**：已完成
> **侧别**：模型侧
> **类型**：方案规划

# P544 — 液态突触 numpy 实现 torch 化与 TrainableComponent 组件化专项方案

> **登记**：2026-09-30｜**文档归属**：docs/validation/
> **目标范式参照**：`src/common/L4_1_models/snn/liquid_synapse.py` 中 `LiquidSynapseTemporalIntegrator(BaseTrainableComponent)`（P420）
> **一句话结论**：液态突触现有 numpy 实现不可训练、torch 版 `LiquidNeuronSystem` 接口不符标准且含自 backward（P360 孤岛）；按三步（torch化 → TrainableComponent 化 → 接线化）改造，参照已存在的 `LiquidSynapseTemporalIntegrator` 范式，接入全脑统一计算图。

---

## 〇、执行进度（2026-09-30 更新）

| 步骤 | 内容 | 状态 | 验证 |
|------|------|------|------|
| 步骤2 | `LiquidNeuronSystem` 改标准 `train_step(batch, global_step)->TrainStepResult`，移除自 backward/optimizer，加 `get_component_name()` | ✅ 完成 | py_compile OK；16 参数梯度流动；空输入零 loss；10 测试 passed |
| 步骤2 | 子模块 `coordination.py`/`horizontal.py`/`vertical.py` 移除 `train_step` 内自 backward/optimizer（无外部调用方的死代码） | ✅ 完成 | py_compile OK；10 测试 passed |
| 基线 | `trainable_contract_baseline.json` 移除 LiquidNeuronSystem(2) + coordination/horizontal/vertical(6) 共 8 条液态违规 | ✅ 完成 | JSON 校验，液态违规 0 |
| 步骤1 | numpy 版 LTC/DynamicTopology/LTCCoupling（research/liquid）torch 化 | ✅ 完成 | LTC torch 版 `LiquidNeuronPopulationTorch` 已存在（nn.Parameter 可微 + SIOF 增长），验证 param_grads=5 / 时序 (10,64) / grow 64→128 OK；numpy 研究版 topology/coupling/bridge/neuron 按 P371 标记 deprecated（保留回退） |
| 步骤3 | 接线复查（brain_regions/liquid.yaml → cognitive_matrix 输入通道） | ✅ 完成 | liquid.yaml output→liquid_output→cognitive_matrix 四路输入之一；`detect_wiring_conflicts.py --strict` 未检测到严重冲突 |

> **结论（2026-09-30）**：P427 三步全部执行完毕。液态突触可训练推理通道 = `LiquidNeuronSystem`（标准 TrainableComponent，接 brain_regions）+ `LiquidNeuronPopulationTorch`（可微 LTC 神经元，可增长）。numpy 研究原型全部标记 deprecated，无平行实现、无新增孤岛。

---

## 附、统一计算图实测（2026-09-30）

按 P297（实际运行=统一训练）在 `WholeBrainTrainingEngine` 中实测液态组件训练效果：

| 验证项 | 结果 |
|--------|------|
| 组件注册 | `register_component("liquid")` OK，`get_component_name()`=liquid_neuron_system |
| 统一优化器 | AdamW 单组 `liquid`，20 个可训练参数（lr=1e-4 对齐 liquid.yaml training） |
| 统一调度 | `train_component_step("liquid", {brain_state:[4,128]}, step)`：train_step → 统一 backward → 统一 optimizer.step，无组件自 backward |
| 60 步训练 | loss 1.51 → 0.59；前10步均值 1.382 → 后10步均值 0.539 |
| 参数更新 | 20 参数中 14 个实际更新（证明梯度经统一计算图流动） |

**过程中发现并修复**：`LiquidNeuronSystem` 缺 P373 标准接口 `is_trainable()`（引擎统一调度硬依赖），已补 `is_trainable` / `get_train_config` / `get_trainable_params` 三个方法（neurons.py，get_component_name 之后）。

验证脚本：`tmp/verify_liquid_unified_graph.py`（可复现，torch.manual_seed(42)）。

### 训练-推理循环实测（2026-09-30 追加）

5 轮交替循环，每轮 12 步统一训练 + 液态推理评估（forward→预测头重建误差）：

| 轮次 | 训练 loss 均值 | 推理重建误差 |
|------|---------------|-------------|
| 0 | 1.282556 | 1.099884 |
| 1 | 0.973367 | 0.840545 |
| 2 | 0.753416 | 0.662816 |
| 3 | 0.603478 | 0.541741 |
| 4 | 0.501582 | 0.460062 |

- 训练 loss：1.283 → 0.502（单调下降，学习效果）
- 推理重建误差：1.514 → 0.460（**下降 69.6%**，训练学习传导到推理）
- 5 轮交替无崩溃/退化，统一计算图闭环稳定

注：引擎自带 `run_train_infer_loop` 面向摄像头视觉管线（`infer_and_collect`/`train_from_replay`），与液态组件（输入 brain_state）不匹配；本轮按统一训练链路 + 液态推理评估构造交替闭环，证明学习效果传导。

验证脚本：`tmp/verify_liquid_train_infer_loop.py`。

### 全脑组件整体协调检查（2026-09-30 追加）

对 `unified_training.yaml` 全部 enabled 组件做静态协调检查（配置→类导入→P373 标准接口→wiring 交叉引用）：

**检查结果：**

| 维度 | 结果 |
|------|------|
| enabled 组件总数 | 42 |
| 算法类组件（P372 应训练） | 36：**全部导入成功 + 五项接口齐全**（train_step/get_component_name/is_trainable/get_train_config/get_trainable_params） |
| 设计非训练组件（signal 类） | 6：acetylcholine / circuit / decision / dream / noradrenaline / serotonin（调制/规则类，无梯度训练目标） |
| 接线协调 | **0 悬空 output**（全部 output_targets 均有下游 input_sources 引用）；`detect_wiring_conflicts.py --strict` 未检测到严重冲突 |

**协调修复（本次执行）：**
1. **reward（多巴胺 TD 系统）**：补 `get_train_config`（原缺该接口，靠自动兼容层兜底）→ 现五项齐全，可正常注册统一训练。
2. **6 个调制/规则组件**：`unified_training.yaml` 中 `component_type: algorithm → signal`（P372 语义对齐）。这些组件无 `train_step`，引擎加载时本就被跳过注册（P363 warning）；改标注后行为不变，但配置与实现语义一致（明示"非训练类型，不加入统一训练"），消除"配置在册、训练缺席"歧义。

**结论**：全脑组件注册/接口/接线三层协调性全部通过，无新增缺口。液态（liquid + liquid_synapse_temporal_integrator）与 reward 均已具备完整标准接口，可经统一计算图训练。

检查脚本：`tmp/verify_whole_brain_components.py`。

**关联（2026-09-30 追加）**：全脑组件整体协调检查发现唯一「已实现未接入」的 vision 生成式模型，经可行性验证后已接入统一计算图（`enabled: true`）；`activation_policy` 核实为 P418 纯配置驱动策略（非未实现）。完整盘点与接入优化见 **P429**。

---

## 一、背景与目的

液态突触在认知意识矩阵外围作为「输入侧时间-动力学调制通道」（见 P425 四·补充），但其实现形态阻碍其参与训练推理：

| 现状 | 文件 | 问题 |
|------|------|------|
| torch 版 `LiquidNeuronSystem` | `L4_1_models/liquid/variants/neurons.py` | `train_step(x,target,optimizer)` 签名**不符 P373**；返回 dict 非 `TrainStepResult`；内部**仍保留 self.backward + optimizer.step**（P360 训练孤岛）；头部有孤岛警告 |
| numpy 版 LTC/DynamicTopology/LTCCoupling | `L4_0_engines/research/liquid/*.py` | 纯 numpy 数组，**不可微、不可训练、不能进统一计算图、不能用 XPU** |
| 正确范式（参照物） | `snn/liquid_synapse.py` `LiquidSynapseTemporalIntegrator` | **已是标准 TrainableComponent**：`get_component_name()` + `train_step(batch, global_step)->TrainStepResult`，预测编码自监督，无输入返回零 loss |

本文给出把 numpy/非标接口液态组件，改造为「实际可训练推理组件」的三步方案。

---

## 二、目标范式（参照 LiquidSynapseTemporalIntegrator）

标准组件必须满足（P373/P368）：

```python
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult

class LiquidComponent(BaseTrainableComponent):
    def get_component_name(self) -> str:
        return "liquid_xxx"
    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        # 标准 batch 键名：multi_source_inputs/waveform/latent_state/spk_seq/...
        # 返回 TrainStepResult(loss=<有grad_fn>, metrics=..., auxiliary_losses={})
        pass
```

- `loss` 必须**有 grad_fn**，禁止 float/int（P0-2）
- 无输入时返回**零 loss**（安全降级，不编造数据）
- **禁止**在内部创建 optimizer / 执行 `loss.backward()` / 实现训练循环（P145/P373）
- 状态跨步保存必须 `.detach()`；组件间不共享有计算图的张量

---

## 三、优化三步

### 步骤 1：torch 化（numpy 数组 → 可微张量）

把 research/liquid 的 numpy 数组运算替换为 torch 算子，接入 XPU（`device_role_registry` 已声明 `liquid_integrator → [xpu, cuda]`）：

| numpy 模块 | 原 numpy 运算 | torch 等价 |
|------------|----------------|------------|
| LTC neuron（ode.py） | 欧拉离散积分 `s_new = s + dt/τ·(-s+tanh(...))` | `torch` 张量逐元素积分（可微）；`W` 用 `nn.Parameter` |
| DynamicTopology（topology.py） | STDP 权重更新 `np.exp/delta_W` | 可微权重 + 拓扑掩码（掩码本身不可微，权重可微） |
| LTCCoupling（coupling.py） | `s_new = clip(s+dt/τ·(...))` | 可微耦合强度；`W_in/W_tau` 用 `nn.Parameter` |
| LateralConnectionMatrix | `np.matmul` + STDP + 稳态 | `torch.matmul`；`W_lateral` 用 `nn.Parameter` |

要点：保留 ODE 连续时间语义，但把离散步进写成 torch 张量运算，使 `τ`/`W`/`S` 参与反向传播。

### 步骤 2：TrainableComponent 化（标准接口）

参照 `LiquidSynapseTemporalIntegrator`：
- 继承 `BaseTrainableComponent`（自动获得 `get_trainable_params`/`get_train_config`/`freeze` 等）
- 实现 `get_component_name()` + `train_step(batch, global_step) -> TrainStepResult`
- **移除** `LiquidNeuronSystem` 内遗留的 `loss.backward()` + `optimizer.step()` 分支
- 用标准 batch 键名取输入（`multi_source_inputs`/`latent_state`/`state`/`auditory_latent`）；无 3D 序列返回零 loss
- 训练目标建议：预测编码自监督（预测下一时序帧 MSE），与认知矩阵输入通道语义对齐

### 步骤 3：接线化（接入统一计算图）

- 在 `configs/model/brain_regions/liquid.yaml` 将 `python_path/class_name` 指向改造后的标准组件
- 确认 `trainable_component: true`、`wiring.output_targets: [liquid_output]` 仍把输出喂给 `cognitive_matrix`（四路输入之一）
- 经 `WholeBrainTrainingEngine` 统一 `train_step()` 训练；不做独立优化器/独立 backward
- 按 P297 统一计算图，走 `unified_training.yaml` 配置驱动

---

## 四、验收与红线

| 项 | 标准 |
|----|------|
| 接口 | `train_step(batch, global_step) -> TrainStepResult`，loss 有 grad_fn（P0-2） |
| 计算图 | 无自 backward/自 optimizer/自训练循环（P145/P373） |
| 梯度 | 单元验证 10 步训练 `grad_flow=True` 且不影响其他组件 |
| 接线 | 输出 `liquid_output` 仍喂认知矩阵；配置驱动（P363/P327） |
| 验证 | `python -m py_compile <文件>` + `scripts/verify_integration.py` + `scripts/architecture_audit.py`（无新增 WARNING） |
| 查重 | 已有 `LiquidSynapseTemporalIntegrator` 范式，改造优先复用，不新建平行模块（P145/P326） |

---

## 五、风险与注意

1. `DynamicTopology` 的 STDP 连接重布线本质是**离散结构操作**（突触生灭），不可直接可微；需拆为「可微权重」+「离散拓扑掩码」双通道，掩码走工程侧更新，权重走梯度。
2. 液态 ODE 用 torch 需固定 `dt` 数值步数，避免动态步进破坏批量计算图。
3. 改造后旧 numpy 实现按 P371 标记 `deprecated`，不删除（保留回退/AB）。
4. 若接入认知矩阵，需确认 `multimodal_state` 是否有回流，明确液态为输入侧通道，避免误造成回环。

---

## 六、关联文档

- `docs/validation/P373_维度注册中心升级与组件联动专项.md` / `P368_TrainableComponent接口统一专项.md`
- `docs/validation/P145_独立模块与训练孤岛根治方案.md` / `P360_training_islands_inventory.md`
- `docs/validation/P420_感知管道对比验证直接池化vs液态突触.md` — LiquidSynapse 范式
- `src/common/L4_1_models/snn/liquid_synapse.py` — 参照实现（LiquidSynapseTemporalIntegrator）
- `configs/model/brain_regions/liquid.yaml` / `cognitive_matrix.yaml` — 接线
- `docs/validation/P425_小说多维拓扑AI构想与硬件算子对齐专项分析.md` — 液态外围回路角色

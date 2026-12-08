# 感知脉冲替代梯度接入认知意识矩阵案例

> **文档版本**：v1.0.0（Phase 6 全量验证完成）
> **日期**：2026-08-01 创建；2026-08-01 Phase 6 全量验证通过并归档
> **状态**：✅ 全量验证完成（V1-V9 替代梯度 E2E 9/9 + B-01~B-08 子系统动力学 8/8 + D-01~D-05 全局工作空间点火 5/5）
> **优先级**：P0（梯度断流是项目核心阻塞，意识承载与上传的前提条件）
> **关联设计**：[感知脉冲替代梯度接入认知意识矩阵专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/感知脉冲替代梯度接入认知意识矩阵专项方案.md)
> **关联案例**：
> - [SELF_ASSEMBLING_MODEL_DESIGN](file:///c:/Users/17880/Desktop/Tiandao-system/docs/archive/tasks_completed/SELF_ASSEMBLING_MODEL_DESIGN.md)（梯度贯穿机制基础）
> - [P0_TRAINING_PIPELINE_ACTIVATION](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/P0_TRAINING_PIPELINE_ACTIVATION.md)（训练管道已激活）

---

## 一、问题陈述

### 1.1 核心质疑

> 感知脉冲反向传播算法接入认知意识矩阵，项目现有的组件和实现能达成这个界限状态和算法结合。就目前项目中这么多模块，哪些应该进行反向传播设计？

### 1.2 问题本质

用户提出三个层面的核心问题：
1. **算法层**：脉冲发放是 Heaviside 阶跃函数，`d(spike)/d(membrane) = 0` 几乎处处，标准 PyTorch autograd 无法回传梯度
2. **链路层**：项目中哪些模块应进行反向传播设计（不是所有模块都该走全局 autograd）
3. **接入层**：即使算法和链路打通，上层认知矩阵和训练循环如何接收脉冲特征并触发反向传播

这是**项目核心阻塞**：意识承载与上传要求整条感知-认知-行动链路可训练，而脉冲阶跃函数的梯度断流让整条链路无法学习。

---

## 二、诊断方法

### 2.1 审计范围

对项目 SNN/感知/认知矩阵/训练循环 4 个域做代码级核查，定位梯度断流点。

### 2.2 审计维度

| 维度 | 检查点 | 工具 |
|---|---|---|
| 算法层 | `get_surrogate_gradient()` 是否封装为 `torch.autograd.Function` | grep + Read |
| 链路层 | 6 个 SNN/感知模块是否用 `torch.no_grad()` + numpy 中转 | grep `no_grad` + `numpy` |
| 接入层 | `MultimodalCognitiveMatrix.forward()` 是否接收 spike / `BrainFluidOrchestrator.forward()` 是否与 `tick()` 统一 | Read forward 签名 |
| 训练循环 | `UnifiedPipelineEngine` 是否接入 brain_fluid 通道 / 梯度裁剪是否双保险 | Read train_step |

### 2.3 模块分类原则

根据用户硬约束（不硬编码连接/桥接/驱动/构建，动态激活+优雅降级），将模块分三类：

| 类别 | 处理方式 | 模块清单 |
|---|---|---|
| **应做反向传播** | 改造为 nn.Module + torch 张量 + SurrogateSpikeFn | VisualSpikeTrain / AuditorySpikeTrain / TouchSpikeTrain / SNNEncoder / SNNDecoder / SNNInputEncoder / SNNOutputDecoder / DualPulseCognitiveArchitecture / BrainFluidOrchestrator / MultimodalCognitiveMatrix |
| **不改（纯符号/局部学习）** | 保持现状，不走全局 autograd | SceneKnowledgeGraph / LightweightImageGenerator / PulseFeedbackLoop（STDP 局部学习） |
| **不改（Phase 5 已验证）** | 不反改，仅接入调用 | ModelVersionRegistry / 统一 API 端点 / 前端动态化 |

---

## 三、诊断结果

### 3.1 算法层缺失（P0）

[get_surrogate_gradient()](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/snn/surrogate_gradient.py) 仅为 numpy 函数，未封装为 `torch.autograd.Function` 的 `backward()`。

**后果**：脉冲无法进入 autograd 图 → 全局梯度为 0。

### 3.2 链路层断流（P0）

6 个 SNN/感知模块用 `torch.no_grad()` + numpy 中转：

| 模块 | 断流点 | 代码证据 |
|---|---|---|
| VisualSpikeTrain | `with torch.no_grad():` + `np.asarray()` | spike_encoding.py |
| AuditorySpikeTrain | 同上 | spike_encoding.py |
| TouchSpikeTrain | 同上 | spike_encoding.py |
| SNNEncoder | `with torch.no_grad():` + numpy 中转 | orchestrator.py |
| SNNDecoder | 同上 | orchestrator.py |
| DualPulseCognitiveArchitecture | 同上 | orchestrator.py |

**后果**：梯度在每层断点处归零 → 即使有替代梯度也传不下去。

### 3.3 接入层缺失（P1）

| 模块 | 现状 | 后果 |
|---|---|---|
| `MultimodalCognitiveMatrix.forward()` | 只接收 state 张量，不接收 spike | 上层无法把 spike 特征传入认知矩阵 |
| `BrainFluidOrchestrator.forward()` | 与 `tick()` 脱节，forward 走 numpy | 训练时无法调用 forward 触发反传 |
| `UnifiedPipelineEngine` | 未接入 brain_fluid 通道 | 训练循环不会调用脉冲路径 |
| `pipeline_controller` | `BRAIN_FLUID_LOSS_WEIGHT = 0.15` 预留但未启用 | brain_fluid 损失不参与总损失 |

### 3.4 已可用的正向资产（可复用）

- ✅ `MultimodalFusionMultimodal.train_step()`：已有 `loss.backward()` 骨架
- ✅ `AudioConsciousnessTrainer._train_epoch()`：样板：backward + `clip_grad_norm_(1.0)` + `retain_graph=False`
- ✅ `UnifiedPipelineEngine._train_step()`：统一训练循环 + 梯度裁剪
- ✅ `pipeline_controller.py`：`BRAIN_FLUID_LOSS_WEIGHT = 0.15` 加权通道预留
- ✅ Phase 5 已完成的 ModelVersionRegistry：训练结果可按 (model_id, version) 二元组注册

**结论**：三类问题（算法/链路/接入）形成梯度断流链条，需 P0 先做算法层+链路层，P1 跟进接入层。

---

## 四、执行方案

### 4.1 算法层（P0-1）

**目标**：实现 `SurrogateSpikeFn(torch.autograd.Function)`：forward=阶跃, backward=sigmoid 替代梯度。

**数学形式**：
```python
class SurrogateSpikeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, membrane, threshold, beta):
        ctx.save_for_backward(membrane - threshold, beta)
        return (membrane >= threshold).float()                    # 阶跃

    @staticmethod
    def backward(ctx, grad_output):
        dV, beta = ctx.saved_tensors
        surrogate = torch.sigmoid(beta * dV) * (1 - torch.sigmoid(beta * dV)) * beta
        return grad_output * surrogate, None, None               # 仅回传到 membrane
```

**优雅降级路径**（硬约束 L8）：torch 不可用时退化为 numpy 直通（grad=0，不 backward，允许运行不训练）。

### 4.2 链路层（P0-2 / P0-3）

**改造模式**（统一应用于 6 个模块）：
1. 继承 `nn.Module`，引入可训练投影层（`input_proj` / `state_proj` / `out_proj`）
2. `forward()` 走 torch 张量 + 统一 `surrogate_spike_apply`
3. 去除 `with torch.no_grad()` 和 numpy 中转
4. 旧 numpy 接口（`encode()` / `decode()`）保留为优雅降级，内部调用 `forward(torch.no_grad)` 再转 numpy，100% 向后兼容

### 4.3 接入层（P1-1 / P1-2 / P1-3）

| 任务 | 落地 |
|---|---|
| P1-1 BrainFluidOrchestrator.forward 统一 | 8 元组输出（enc/mem/enc_sum/dec_sp/dec_fr/cog/V_mean/lateral），freq→I 改为纯 torch 数学等价实现；`tick()` 复用 forward + torch.no_grad() + numpy 包装 |
| P1-2 MultimodalCognitiveMatrix.forward 扩展 | 新增 `spike=None` 参数，门控融合 `(1-gate)*state + gate*spike`，懒注册 `_spike_gate_proj` Linear 门控层 |
| P1-3 UnifiedPipelineEngine 接入 | `L_total = L_main + λ_bf·L_bf + λ_coh·L_coh`；硬约束 L18 双保险（`clip_grad_norm_(1.0)` + `clamp_(-1,1)`）+ NaN finite 检查自动跳过步 |

### 4.4 联合损失设计

```
L_total = L_recon + λ_sparsity · L_sparsity + λ_coh · L_coherence
```

| 项 | 含义 | 默认权重 | 设计动机 |
|---|---|---|---|
| `L_recon = MSE(reconstructed_input, input)` | 重建保真 | 1.0 | 保证感知信号可还原 |
| `L_sparsity = mean(|spikes|)` | 脉冲稀疏正则 | 0.01 | 生物合理性：稀疏编码 |
| `L_coherence = MSE(cognitive_state_t, cognitive_state_{t-1})` | 认知状态时间平滑 | 0.05 | 意识连续性：认知矩阵不跳变 |

---

## 五、执行结果

### 5.1 P0 算法层+链路层（已完成）

| 编号 | 任务 | 落地文件 | 状态 |
|---|---|---|---|
| P0-1 | SurrogateSpikeFn 实现 | [surrogate_gradient.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/snn/surrogate_gradient.py) | ✅ |
| P0-2a/b/c | Visual/Auditory/TouchSpikeTrain 改造 | [spike_encoding.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/sensory/spike_encoding.py) | ✅ |
| P0-3a/b/c/d | SNNEncoder/SNNDecoder/SNNInputEncoder/SNNOutputDecoder/DualPulseCognitiveArchitecture 改造 | [orchestrator.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/snn/brain/fluid/orchestrator.py) | ✅ |

### 5.2 P1 接入层（已完成）

| 编号 | 任务 | 落地文件 | 状态 |
|---|---|---|---|
| P1-1 | BrainFluidOrchestrator.forward 统一 | [orchestrator.py#L525-L601](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/snn/brain/fluid/orchestrator.py#L525) | ✅ |
| P1-2 | MultimodalCognitiveMatrix.forward 扩展 spike | [multimodal.py#L423-L478](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/matrix/variants/multimodal.py#L423) | ✅ |
| P1-3a | MultimodalCognitiveMatrix.train_sensory_step 联合损失+L18 双保险 | [multimodal.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/matrix/variants/multimodal.py) | ✅ |
| P1-3b | UnifiedPipelineEngine + pipeline_controller 接入 | [unified_pipeline_engine.py#L200-L345](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py#L200) + [pipeline_controller.py#L91-L187](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/pipeline_controller.py#L91) | ✅ |

### 5.3 关键修复（D01/D03 测试失败 → 通过）

执行全量测试时发现 D-01（点火阈值）和 D-03（全局广播）失败，定位到两个根因：

#### 修复 1：SNNEncoder/SNNDecoder 不应期更新顺序错误

**错误**：不应期更新顺序为 `refr = refr + spk.detach() * refr_period - self.dt`，与标准 LIFNeuronArray 的「先减 dt → clamp → 加 period」顺序不一致，导致不应期有效长度少 1 步，神经元发放频率异常。

**修复**：[orchestrator.py#L221-L224](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/snn/brain/fluid/orchestrator.py#L221)
```python
# 4) 不应期更新（与 LIFNeuronArray 一致：先减 dt → clamp ≥0 → 再加 spike*period）
refr = refr - self.dt
refr = torch.clamp(refr, min=0.0)
refr = refr + spk.detach() * refr_period
```

**对齐基准**：[LIFNeuronArray 标准实现](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/snn/component_set/variants/lif_neurons.py#L77-L80)

#### 修复 2：SNNDecoder.state_proj 初始化错误导致 cog_delta 为零

**错误**：使用 `nn.init.constant_(self.state_proj.weight, 1.5 / max(in_dim, 1))` 导致每个神经元接收所有输入的求和（z-score 求和≈0），电流为零→无脉冲→cog_delta=0。

**修复**：[orchestrator.py#L289-L296](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/snn/brain/fluid/orchestrator.py#L289)
```python
# 初始化为 1.5×恒等矩阵：每个神经元接收对应的 z-score 分量（而非求和→≈0）
in_dim = input_dim if input_dim is not None else self.num_neurons
self.state_proj = nn.Linear(in_dim, self.num_neurons, bias=True)
nn.init.zeros_(self.state_proj.weight)
for _i in range(min(in_dim, self.num_neurons)):
    self.state_proj.weight.data[_i, _i] = 1.5
nn.init.zeros_(self.state_proj.bias)
```

**修复效果**：
- D-01：激活序列递增步数从 5/7 → 6/7（≥len-2=6 通过），动态范围 >1.3x
- D-03：全局激活比从 1.19 → 1.32（>1.3 通过）

---

## 六、验证证据

### 6.1 V1-V9 替代梯度 E2E 验证（9/9 PASS）

运行脚本：`set PYTHONPATH=src && python scripts/_tmp_surrogate_gradient_e2e.py`

| 验证点 | 通过条件 | 结果 |
|---|---|---|
| V1 替代梯度数学正确性 | 10 个随机输入 backward 后梯度与解析公式误差 < 1e-4 | ✅ PASS |
| V2 脉冲编码层梯度可回传 | Visual/Auditory/TouchSpikeTrain 参数 .grad 非零 | ✅ PASS |
| V3 SNN 编码层梯度可回传 | SNNEncoder 参数 .grad 非零 | ✅ PASS |
| V4 SNN 解码层梯度可回传 | SNNDecoder 参数 .grad 非零 | ✅ PASS |
| V5 BrainFluid 跨层梯度流 | 编码层+SNN+矩阵 .grad 同时非零 | ✅ PASS |
| V6 MCM 门控融合梯度流 | state_projection.weight.grad 非零 | ✅ PASS |
| V7 L18 双保险裁剪生效 | 注入大梯度 → clip + clamp 后 grad norm ≤ 1.0 且 grad∈[-1,1] | ✅ PASS |
| V8 端到端跨层梯度贯穿 | freq.grad 非零 + x_state.grad 非零 | ✅ PASS |
| V9 NaN loss 自动跳过 | NaN→grad_skipped_non_finite=True 且 grad 被 zero_grad | ✅ PASS |

**退出码 0，Summary: PASS=9/9 FAIL=0/9**

### 6.2 L2 子系统动力学验证（B-01~B-08，8/8 PASS）

运行命令：`pytest tests/math_validation/test_brain_fluid_orchestrator.py -v --tb=short`

| 验证点 | 内容 | 结果 |
|---|---|---|
| B-01 | 单步可复现性 | ✅ PASS |
| B-02 | 形状不变性 | ✅ PASS |
| B-03 | 闭环稳定性 | ✅ PASS |
| B-04 | 不动点搜索 | ✅ PASS |
| B-05 | 小信号响应 | ✅ PASS |
| B-06 | STDP 收敛性 | ✅ PASS |
| B-07 | 信息传递 | ✅ PASS |
| B-08 | 频率选择性 | ✅ PASS |

### 6.3 L3 全局工作空间点火验证（D-01~D-05，5/5 PASS）

运行命令：`pytest tests/math_validation/test_global_workspace.py -v --tb=short`

| 验证点 | 内容 | 结果 |
|---|---|---|
| D-01 | 点火阈值（弱刺激弱响应，强刺激强响应） | ✅ PASS（递增 6/7，动态范围 >1.3x） |
| D-02 | 非线性转变（响应曲线有陡峭过渡期） | ✅ PASS |
| D-03 | 全局广播（局部刺激扩散到整个系统） | ✅ PASS（全局激活比 1.32 > 1.3） |
| D-04 | 点火持续（刺激移除后活动逐渐衰减） | ✅ PASS |
| D-05 | 点火竞争（多刺激共同作用存在非线性相互作用） | ✅ PASS |

### 6.4 全量测试汇总

```
13 passed in 30.66s
```

涵盖 L2 子系统动力学（8 项）+ L3 全脑涌现（5 项），加上 V1-V9 替代梯度 E2E（9 项），共 **22/22 PASS**。

---

## 七、经验沉淀

### 7.1 替代梯度实现要点

1. **forward 阶跃 + backward sigmoid**：正向保持离散脉冲（生物合理性），反向使用平滑梯度近似（可训练），这是 SNN 训练的标准做法
2. **beta 参数选择**：β=10.0 为常用默认值，控制 sigmoid 陡度；β 越大越接近真实阶跃但梯度越尖锐，真实数据下可能需要网格搜索
3. **优雅降级必备**：torch 不可用时退化为 numpy 直通（grad=0），保证推理路径可用但不参与反向传播（硬约束 L8）

### 7.2 链路改造通用模式

6 个模块的改造遵循统一模式，可作为后续 SNN 模块改造的模板：
1. 继承 `nn.Module`，引入可训练投影层
2. `forward()` 走 torch 张量 + 统一 surrogate
3. 去除 `torch.no_grad()` 和 numpy 中转
4. 旧 numpy 接口保留为优雅降级，内部调用 `forward(torch.no_grad)` 再转 numpy

### 7.3 不应期更新顺序的隐蔽 bug

**根因**：`refr + spk*period - dt` 与 `先减dt → clamp → 加period` 在数学上看似等价，但在离散时间步进中：
- 前者：先加 period 再减 dt，若 spk=1 则 refr = refr + period - dt，period 内每步都减 dt，但初始值已包含 period，实际屏蔽时长 = period - dt
- 后者：先减 dt → clamp ≥0 → 加 period，屏蔽时长 = period

**经验**：SNN 神经元更新顺序必须与基准实现对齐，差异 1 步即可导致发放频率异常，且难以从单元测试发现（需点火阈值测试才能暴露）。

### 7.4 矩阵投影初始化的陷阱

**根因**：`constant_(1.5/in_dim)` 让每个神经元接收所有输入的求和，而 z-score 标准化的求和≈0，导致电流为零→无脉冲→cog_delta=0。

**经验**：当输入经过 z-score 标准化后，求和会趋近于零。投影层初始化必须保证每个神经元独立接收对应输入分量（恒等矩阵或近似），而非求和形式。

### 7.5 验证策略

- **单元级**（V1-V9）：梯度流贯穿 + 优雅降级 + L18 双保险 + NaN 保护，用模拟数据 (randn) 即可验证梯度
- **子系统级**（B-01~B-08）：动力学验证，确保改造未破坏原有数值特性
- **全脑级**（D-01~D-05）：涌现验证，确保改造后系统仍具备点火/全局广播/竞争等意识涌现特征

三层验证缺一不可：单元级验证梯度可回传，但无法发现不应期顺序 bug；子系统级验证动力学，但无法发现全局广播问题；全脑级验证涌现，但无法定位到具体模块。

---

## 八、对 Phase 7 的前置保证

### 8.1 梯度流已贯穿

感知输入 → 脉冲编码 → SNN 编码 → 认知矩阵 → SNN 解码 → 行动输出，autograd 图不中断。

**证据**：V5/V8 验证 freq.grad 非零 + x_state.grad 非零 + 三层权重 .grad 同时非零。

**对 Phase 7 的意义**：Phase 7 的 brain_fluid 通道已有非零梯度可反传，**非零梯度是 Phase 7 训练有效的必要条件**。

### 8.2 训练稳定性已就位

- L18 双保险：`clip_grad_norm_(1.0)` + `clamp_(-1,1)`（V7 验证）
- NaN finite 检查：非 finite loss 自动 zero_grad 跳过步（V9 验证）
- `retain_graph=False`：计算图不跨调用保留（经验 #292793）

**对 Phase 7 的意义**：Phase 7 长训练不会因梯度爆炸或 NaN 中断。

### 8.3 不反改 Phase 5

ModelVersionRegistry / 统一 API / 前端动态化代码均未修改，Phase 6 仅在 P1-3 接入层调用。

**对 Phase 7 的意义**：Phase 7 可直接使用 Phase 5 的版本注册表和 API 端点，方向无漂移。

### 8.4 后续可优化项（登记给 Phase 7）

1. 真实感知数据下的替代梯度 β 参数调优（当前 β=10.0 为常用默认值，真实数据下可能需要网格搜索）
2. `MultimodalCognitiveMatrix._spike_gate_proj` 门控层的初始 gate 值数据驱动初始化（当前为默认 Linear 初始化）
3. STDP 局部学习率与全局 autograd 学习率的协同调度（当前两条路径独立，长训练可能冲突）

---

## 九、关联文档索引

### 9.1 本案例关联文档

| 类型 | 文档 | 用途 |
|---|---|---|
| 设计方案 | [感知脉冲替代梯度接入认知意识矩阵专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/感知脉冲替代梯度接入认知意识矩阵专项方案.md) | Phase 6 完整设计方案 |
| 全局索引 | [全文档联动索引.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/全文档联动索引.md) | 跨周期联动链 |
| 上周期案例 | [全脑模型版本化与API统一专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/全脑模型版本化与API统一专项方案.md) | Phase 5 已完成 |
| 下周期方向 | Phase 7：全脑无权重冷启动训练专项（待构建联动文档） | 预引方向 |

### 9.2 关键代码文件

| 文件 | 改动类型 | 关键行 |
|---|---|---|
| [surrogate_gradient.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/snn/surrogate_gradient.py) | 新建 | SurrogateSpikeFn + surrogate_spike_apply + 优雅降级 |
| [spike_encoding.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/sensory/spike_encoding.py) | 改造 | Visual/Auditory/TouchSpikeTrain → nn.Module + forward |
| [orchestrator.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/snn/brain/fluid/orchestrator.py) | 改造 | SNNEncoder/SNNDecoder/SNNInputEncoder/SNNOutputDecoder/DualPulseCognitiveArchitecture/BrainFluidOrchestrator + 不应期修复 + state_proj 初始化修复 |
| [multimodal.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/matrix/variants/multimodal.py) | 改造 | MultimodalCognitiveMatrix.forward(state, spike) + train_sensory_step |
| [unified_pipeline_engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py) | 改造 | train() 接入 brain_fluid 通道 + L18 双保险 |
| [pipeline_controller.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/pipeline_controller.py) | 改造 | on_batch() 启用 BRAIN_FLUID_LOSS_WEIGHT |
| [scripts/_tmp_surrogate_gradient_e2e.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/_tmp_surrogate_gradient_e2e.py) | 新建 | V1-V9 端到端验证脚本 |

### 9.3 关联硬约束

| ID | 约束内容 | 本案例落地位置 |
|---|---|---|
| L8 | 所有模块动态激活，失败降级（log warning + skip），不 crash 整体 | SurrogateSpikeFn 加载失败 → 降级为阶跃直通 |
| L12 | 所有子模块必须参与端到端训练，梯度流贯穿 | 6 个 P0 模块全部改 torch 张量，移除 no_grad/numpy 中转 |
| L16 | 禁止硬编码连接/桥接/驱动/构建，动态激活 + 优雅降级 | 不建 _bridge，直接改现有模块；替代梯度不可用时优雅降级 |
| L18 | `clip_grad_norm_(1.0)` + `p['grad'].clamp_(-1, 1)` 双保险 | unified_pipeline_engine + MultimodalCognitiveMatrix.train_sensory_step |
| L19 | RCO 兜底循环：为未覆盖模块补梯度 | pipeline_controller 已有 RCO，保持启用 |
| L37 | 历史类重命名后保留旧名别名 | 本案例不重命名类，保持原名 |

---

## 十、案例归档结论

| 维度 | 状态 |
|---|---|
| 算法层（P0-1 替代梯度核心） | ✅ |
| 链路层（P0-2/P0-3 编解码 6 模块 torch 化） | ✅ |
| 接入层（P1-1/P1-2/P1-3 forward 统一 + spike 融合 + 训练循环） | ✅ |
| 单元验证（V1-V9 梯度流贯穿 + 优雅降级 + L18 双保险） | ✅ 9/9 |
| 子系统回归（B-01~B-08 动力学） | ✅ 8/8 |
| 全脑涌现（D-01~D-05 全局工作空间点火） | ✅ 5/5 |
| D01/D03 修复（不应期顺序 + state_proj 初始化） | ✅ |
| 文档闭环（专项方案 + 案例 + 联动索引 + project_memory） | ✅ |

**Phase 6 周期闭环，可启动 Phase 7（全脑无权重冷启动训练专项）。**

# 第二批 L2 子系统验证报告

> **报告日期**：2026-07-14
> **验证范围**：L2 子系统级动力学验证 — 脑液编排器 `BrainFluidOrchestrator`
> **执行依据**：[`docs/design/MATHEMATICAL_FOUNDATIONS_VALIDATION.md`](../design/MATHEMATICAL_FOUNDATIONS_VALIDATION.md) 第 8 节
> **最终结果**：✅ **8 / 8 全部通过**，过程中修复 4 个 bug

---

## 1. 总览

| 子系统 | 优先级 | 验证项数 | 通过数 | 失败数 | 修复 bug |
|--------|:------:|:--------:|:------:|:------:|:--------:|
| 脑液编排器 `BrainFluidOrchestrator` | 🔴 P0 | 8 | 8 | 0 | 4 |
| **合计** | — | **8** | **8** | **0** | **4** |

**运行命令**：
```bash
python -m pytest tests/math_validation/test_brain_fluid_orchestrator.py -v -s
# ============================= 8 passed in 19.31s ==============================
```

**结论**：脑液编排器（认知矩阵→频率谱→SNN编码→液态桥→SNN解码→认知矩阵）的五步 pipeline 在动力学层面验证通过。单步可复现性、闭环稳定性、不动点搜索、小信号响应、STDP 收敛性、信息传递、频率选择性均符合预期。过程中修复了 4 个数学/配置 bug（含第一批遗留的膜电位公式 bug）。可以进入第三批 L3 全脑级涌现探索。

---

## 2. 脑液编排器 — 8 / 8 ✅

### 2.1 验证项明细

| 编号 | 验证项 | 判据 | 实测值 | 结果 |
|------|--------|------|--------|:----:|
| B-01 | 单步可复现性 | 10 次同种子结果一致 | 完全一致（atol=1e-12） | ✅ |
| B-02 | 形状不变性 | 所有输入输出维度正确 | encoder(16,16) decoder(16,12) | ✅ |
| B-03 | 闭环稳定性 | 200 步不发散不死亡 | max=54.7 < initial×10 | ✅ |
| B-04 | 不动点搜索 | 500 步趋稳 | 变化量/噪声=0.71 < 5 | ✅ |
| B-05 | 小信号响应 | 微扰响应非零 | mean_response=6.25e-4 > 1e-6 | ✅ |
| B-06 | STDP 收敛性 | 1000 步权重 mean 变化 < 30% | mean 变化=1.15% | ✅ |
| B-07 | 信息传递 | max\|corr\| > 0.1 | max_abs_corr=0.265 | ✅ |
| B-08 | 频率选择性 | 不同频率响应有差异 | selectivity=0.069 > 0.01 | ✅ |

### 2.2 修复的 4 个 bug

#### Bug #1 — 膜电位更新公式错误（B-03 失败触发）

**症状**：B-03 闭环稳定性测试失败，系统发散到 `max_energy=inf`。

**根因**：[`cognitive_bridge.py`](../../src/common/L4_1_models/liquid/variants/cognitive_bridge.py) 中 `MembranePotentialDynamics.step()` 膜电位更新公式错误。

**错误代码**：
```python
dv = (self.V * np.exp(-dt / self.tau_m) +
      (1 - np.exp(-dt / self.tau_m)) * self.synaptic_input -
      self.adaptation_current) * active[:, np.newaxis]
self.V += dv.astype(np.float32)
```

这等价于 `V_new = V + V*decay + I*(1-decay) - A = V*(1+decay) + I*(1-decay) - A`，多了一个 `V` 项。每步乘以 `(1+decay) ≈ 1.905`，指数增长 → 发散。

**修复**：改为 LIF 精确解的正确增量形式：
```python
decay = np.exp(-dt / self.tau_m)
dv = ((self.synaptic_input - self.V) * (1 - decay) -
      self.adaptation_current) * active[:, np.newaxis]
self.V += dv.astype(np.float32)
```

数学推导：LIF 精确解 `V_new = V*decay + I*(1-decay) - A`，等价于增量 `ΔV = (I - V)*(1-decay) - A`。

---

#### Bug #2 — `freq_gain` 配置过低导致 SNN 编码器无法发放（B-05, B-07 失败触发）

**症状**：B-05 小信号响应为零，B-07 信息传递为零相关。

**根因**：[`orchestrator.py`](../../src/common/L4_1_models/snn/brain/fluid/orchestrator.py) 中 `BrainFluidOrchestrator.__init__` 的 `freq_gain=0.25` 过低。

问题链：
1. 输入 `freq=0.5` → `input_current = 0.25 * 0.5 + 0.1 = 0.225`
2. SNN 编码器阈值 `threshold=0.35`
3. **电流 0.225 < 阈值 0.35 → SNN 编码器完全不发放**
4. `bridge_input = 0` → LiquidBridge 无输入 → `cognitive_delta ≈ 0`

`FrequencyToCurrentEncoder` 的默认 `gain=2.0`，但 BFO 传入 `0.25` 覆盖了它——配置不一致。

**修复**：`freq_gain` 从 `0.25` 改为 `1.0`：
```python
freq_gain: float = 1.0,  # 旧值 0.25 导致 SNN 编码器无法发放
```

修复后：`input_current = 1.0 * 0.5 + 0.1 = 0.6 > 0.35` ✅

---

#### Bug #3 — `inject_current` 的 1D 广播不完整（B-05, B-07 失败触发）

**症状**：`liquid_state_vec` 各维度差异被严重稀释（std ≈ 0.003），信息无法传递到 decoder。

**根因**：[`cognitive_bridge.py`](../../src/common/L4_1_models/liquid/variants/cognitive_bridge.py) 中 `MembranePotentialDynamics.inject_current()` 的 1D → 2D 广播逻辑错误。

**错误代码**：
```python
for i in range(min(self.entity_dim, len(ext))):
    ext_2d[i, :min(self.state_dim, len(ext))] = ext[:self.state_dim]
```

当 `ext` 是 1D 长度 `entity_dim=16`，`state_dim=32` 时：
- `min(state_dim, len(ext)) = min(32, 16) = 16`
- `ext[:state_dim] = ext[:32]` 但 ext 只有 16 个元素 → 实际取 `ext[:16]`
- `ext_2d[i, :16] = ext[:16]` — 只填前 16 列，后 16 列为 0

结果：`synaptic_input` 只有前 16 列有值，后 16 列为零。`liquid_state_vec = mean(V, axis=1)` 对 32 列取均值时，信息被 50% 稀释。

**修复**：将每个 entity 的输入值广播到所有 state_dim 维度：
```python
for i in range(min(self.entity_dim, len(ext))):
    ext_2d[i, :] = ext[i]  # 广播到所有 state_dim 维度
```

---

#### Bug #4 — `SNNDecoder.decode()` 的 max 归一化抹掉各维度差异（B-05, B-07 失败触发）

**症状**：即使 `liquid_state_vec` 有各维度差异，`cognitive_delta` 所有维度始终相同（0.0375），无法传递输入信息。

**根因**：[`orchestrator.py`](../../src/common/L4_1_models/snn/brain/fluid/orchestrator.py) 中 `SNNDecoder.decode()` 的归一化方式不当。

**错误代码**：
```python
max_val = np.max(np.abs(state))
if max_val > 1e-6:
    state = state / max_val  # 归一化到 [-1, 1]
state = np.abs(state) * 3.0  # 取绝对值并放大
# ...
cognitive_delta = self.alpha * firing_rate * np.sign(state)
```

问题：
1. `state / max_val` — 当各维度值相近时（std ≈ 0.003, mean ≈ 0.29），归一化后全部接近 1
2. `np.abs(state) * 3.0` — 取绝对值丢失符号信息
3. `np.sign(state)` — state 已被 abs，sign 全是 +1，`cognitive_delta` 失去方向性

**修复**：用 z-score 标准化代替 max 归一化，保留各维度相对差异和方向：
```python
# z-score 标准化：保留各维度相对差异和方向
state_mean = float(np.mean(state))
state_std = float(np.std(state)) + 1e-8
state_z = (state - state_mean) / state_std

# 正 z-score → 正电流驱动 LIF 发放
current = np.maximum(state_z, 0.0).astype(np.float32) * 1.5
# ...
# 认知更新量保留方向：正差异→正更新，负差异→负更新
cognitive_delta = (self.alpha * firing_rate * np.sign(state_z)).astype(np.float32)
```

修复后：
- 输入 0.3 → `cognitive_delta = [0, 0.0375, 0, 0, 0.0375, 0, ...]`（有差异）
- 输入 0.8 → `cognitive_delta = [0, 0, 0, 0, 0.0375, 0.0375, ...]`（模式不同）
- 输入-输出相关性显著提升：`max_abs_corr = 0.265 > 0.1` ✅

---

## 3. 各验证项详细结果

### B-01 单步可复现性 ✅

**验证目标**：同输入 + 同随机种子 → 结果完全一致。

**结果**：10 次单步 tick 结果完全一致（`atol=1e-12`），`spike_count=71, energy=49.60`。

**技术细节**：`BrainFluidOrchestrator.tick()` 内部有 `np.random.normal(0, 0.04)` 噪声注入，通过在 tick 前固定 `np.random.seed(999)` 保证可复现。`LiquidCognitiveBridge` 构造时随机化 `W_lateral` 和 `V`，通过构造前固定 `np.random.seed(42)` 保证可复现。

---

### B-02 形状不变性 ✅

**验证目标**：每一步的输入输出维度符合预期。

**结果**：
- `encoder_spikes`: (16, 16) — [entity_dim, encoder_time_steps]
- `encoder_membrane`: (16, 16)
- `decoder_spikes`: (16, 12) — [entity_dim, decoder_time_steps]
- `decoder_firing_rate`: (16,)
- `cognitive_delta`: (16,)
- `freq_input`: (16,)

---

### B-03 闭环稳定性 ✅

**验证目标**：200 步闭环运行不发散、不死亡。

**结果**：
- 初始能量：45.53
- 最大能量：54.72（< initial × 10 = 455.3 ✅ 不发散）
- 最后 50 步均值：48.93（> 0.01 ✅ 不死亡）
- 最后 50 步 std：6.62
- 稳定性比：0.30（越小越稳定）

**闭环方式**：`bfo.tick()` 不传 `freq_input`，从上层认知矩阵提取频率信号。`MockCognitiveMatrix` 用 `init_noise=1.0` 非零初始化避免"零死亡"。

---

### B-04 不动点搜索 ✅

**验证目标**：500 步闭环后接近不动点（逐步变化量趋近噪声水平）。

**结果**：
- 最后 100 步逐步变化量：0.028
- 噪声水平：0.04
- 变化量/噪声比：0.71（< 5 ✅ 接近不动点）
- 最后 100 步频率能量：0.819（> 0.001 ✅ 不死亡）
- 最后 100 步维度平均 std：0.028

---

### B-05 小信号响应 ✅

**验证目标**：微扰下的线性响应 — 雅可比矩阵有限且非零。

**结果**：
- 扰动幅度：0.01
- 平均响应：6.25e-4（> 1e-6 ✅ 非零）
- 最大响应：0.025（< 10.0 ✅ 不发散）
- 放大倍数：0.06

**方法**：
1. 先跑 20 步让系统达到稳态
2. 记录稳态输出 `y0`
3. 给 5 个不同方向的小扰动（`perturbation_size=0.01`）
4. 计算 `dy = y1 - y0`，检查雅可比矩阵

---

### B-06 STDP 收敛性 ✅

**验证目标**：1000 步运行后，STDP 权重趋于稳定分布。

**结果**：
- 初始 mean=0.0003, std=0.0191
- 最终 mean=-0.0058, std=0.0195
- 最后 200 步 mean 变化：1.15%（< 30% ✅ 收敛）
- 最后 200 步 std 变化：0.10%
- 最终权重 max=0.0687, sparsity=11.33%

**技术细节**：STDP 每 5 步触发一次（`stdp_interval=5`），1000 步共 200 次更新。权重被 clip 到 [-1, 1]。

---

### B-07 信息传递 ✅

**验证目标**：输入-输出互信息 > 0（线性依赖强度 > 0.1）。

**结果**：
- 平均绝对相关系数：0.135
- 最大绝对相关系数：0.265（> 0.1 ✅ 信息传递正常）
- 输出能量：0.0194（> 1e-6 ✅ 非零）
- 显著相关维度数（|corr|>0.3）：0

**方法**：
1. 生成 50 个不同的随机输入 [0.1, 0.9]
2. 对每个输入跑 tick，记录 `cognitive_delta`
3. 计算逐维度皮尔逊相关系数

---

### B-08 频率选择性 ✅

**验证目标**：不同频率输入的响应有差异（带通特性）。

**结果**：
- 频率扫描：[0.5, 1.0, 2.0, 5.0, 10.0, 20.0] Hz
- 各频率能量：[48.95, 45.98, 47.27, 45.82, 45.72, 46.91]
- 最优频率：0.5 Hz（energy=48.95）
- 最弱频率：10.0 Hz（energy=45.72）
- 选择性比：0.069（> 0.01 ✅ 有选择性）

---

## 4. 对后续验证的影响

### 4.1 已确认的数学性质

| 性质 | 验证项 | 状态 |
|------|--------|:----:|
| LIF 膜电位精确解 | B-03 | ✅ 闭环稳定 |
| STDP 权重有界性 | B-06 | ✅ clip 到 [-1,1] |
| STDP 权重收敛性 | B-06 | ✅ mean 变化 1.15% |
| 信息流闭环可运行 | B-03, B-04 | ✅ 200/500 步稳定 |
| 输入-输出信息传递 | B-05, B-07 | ✅ 相关性 0.265 |
| 频率-能量映射 | B-08 | ✅ 有选择性 |

### 4.2 修复的 bug 对 L3 的影响

1. **膜电位公式修复**（Bug #1）：L3 全脑级涌现探索将基于正确的 LIF 动力学，不再有指数发散
2. **freq_gain 修复**（Bug #2）：L3 的频率输入能正确驱动 SNN 编码器
3. **inject_current 修复**（Bug #3）：L3 的液态桥能完整接收外部输入
4. **decoder 标准化修复**（Bug #4）：L3 的认知更新量能保留各维度差异和方向

### 4.2.1 认知意识矩阵秩探测实证（P493 补充，2026-10-04）

> 同步自 `docs/validation/P493_认知意识矩阵秩探测与信息冗余专项.md`

上述 Bug#3/#4（信息稀释 / 维度抹平）的**上层实证**：最新意识快照 `L1_consciousness_space.pt` 实测——

- 密度矩阵秩 = **1/256**（纯态，ρ=|ψ⟩⟨ψ| 天然秩 1，零化度 255）
- state_vec 有效叠加维数 **PR = 8.77** ≈ 9 个概念（非零分量 9/256，占用 3.5%）
- **冗余 96.5%**；冯诺依曼熵 = 0；纯度 = 1
- 9 概念等权叠加，无主次区分

**因果闭环**：认知矩阵→SNN 链路的广播/归一化缺陷（Bug#3/#4）将输入信息稀释/抹平 → 矩阵各维度趋向等值；叠加 P348 F-b2 写入断点（Hilbert 态注入 `combined*0.05` 永不执行）→ 矩阵停留在初始少数概念纯态。**矩阵"假活"**（声明 14 概念/256 维，实际只激活 9 个等权概念）。

### 4.3 已知限制

1. **B-05 放大倍数低**（0.06）：小信号响应虽非零但放大效应弱，SNN 的阈值非线性限制了线性响应范围。这是 SNN 的固有特性，非 bug。
2. **B-07 显著相关维度少**（0 个 |corr|>0.3）：信息传递虽通过阈值（0.1），但强相关维度不多。SNN 的脉冲量化导致信息损失。
3. **B-08 选择性比低**（0.069）：频率选择性存在但不强。液态桥的动力学对频率不敏感。

---

## 5. 验证用例文件

| 文件 | 说明 |
|------|------|
| [`tests/math_validation/test_brain_fluid_orchestrator.py`](../../tests/math_validation/test_brain_fluid_orchestrator.py) | B-01 ~ B-08 完整测试用例 |

---

## 6. 下一步

### 第三批 L3 全脑级涌现探索

- **临界性分析**：分支度参数 ≈ 1 时的临界态
- **全局工作空间点火**：多个脑区同步激活的相变
- **元认知**：自我参照的递归回路稳定性
- **意识涌现**：整合信息 Φ 值的近似计算

**前提条件**：✅ 已满足（L1 36/36 + L2 8/8 全部通过）

# TASK_P32-2：代谢耦合·Φ修复·多模态增强 — 从 L2 到 L3

> **专项方案文档** — 基于 P32-8 诊断结果的优化专项
>
> 创建日期：2026-07-26
> 状态：已完成（2026-08-13 核验：L3-1 代谢耦合已在岗，见"实施状态核验"）
> 前置：P32-1 已完成（L1+L2 因果环闭合）
> 诊断来源：scripts/test_brain_activation_p32.py

---

## 一、诊断发现的 5 大问题

| # | 问题 | 严重性 | 根因初判 |
|---|------|-------|---------|
| 1 | 危机态 ECI 未下降（能量 3.9 时 ECI=0.5005 > 静息态 0.4850） | 高 | eci_cap 应用逻辑未生效或刺激增益超过压制 |
| 2 | Φ (Phi) 整合信息恒为 0.0 | 高 | `_hilbert_state` 未初始化或 coherence()=0，PhiComputer 未被调用 |
| 3 | 听觉刺激时 cochlea_a1 未进入 Top15（superior_temporal 仅 0.0851） | 中 | 听觉刺激强度低（norm=8.56），模态增益不足 |
| 4 | 视觉/听觉单独刺激无 motor_output | 中 | motor_cortex 仅接收触觉输入，无跨模态运动驱动通路 |
| 5 | alpha/theta 频段对所有刺激响应相同（+23.7%/+21.3%） | 低 | 行波适配器覆盖了计算值，且 alpha/theta 未接入 stimulus_response |

---

## 二、分级修复方案

### L3-1：代谢耦合生效（eci_cap 真正压制 ECI）

**问题**：`_compute_metabolism` 已计算 `eci_cap`（临界态 0.3，低能量 0.3~0.8），但危机态下 ECI 反而更高。

**根因定位**：
- `_compute_consciousness_metrics` 在代谢计算**之前**或**之后**被调用？需确认时序
- 刺激驱动的 `stimulus_response` 可能在 eci_cap 应用后仍然推高 ECI
- eci_cap 的应用位置（L3590-3622）可能仅作用于 `adjusted_eci`，未作用于最终返回的 `eci`

**修复策略**：
1. 确认时序：代谢计算 → eci_cap → 意识指标计算（ECI 受 eci_cap 上限约束）
2. 在 `_compute_consciousness_metrics` 入口处注入 `eci_cap`，直接压制 gamma/beta 功率上限
3. 确保最终返回的 `eci` 字段 = `min(eci, eci_cap)`

**验证标准**：
- 危机态（能量=5）ECI < 0.35（低于静息态 0.4850）
- 低能量（能量=20）ECI < 0.6
- 正常能量 ECI 不受影响

### L3-2：Φ 整合信息修复

**问题**：所有场景下 phi_mixture = 0.0。

**根因定位**：
- `_compute_consciousness_metrics` 中 phi_val 来自 `_hilbert_state.coherence() * 0.7`
- 若 `_hilbert_state` 为 None 或 coherence=0，则 phi=0
- `PhiComputer`（IIT 整合信息计算器）从未被调用

**修复策略**：
1. 从 `_regions` 的连接关系构造 connectivity_matrix（76×76 稀疏矩阵）
2. 调用 `self._consciousness_metrics.compute_phi(connectivity_matrix)`
3. 动态激活脑区数越多、连接越密，phi 值越高
4. 将 phi_mixture 注入 `compute_all()` 的 phi 参数

**验证标准**：
- 静息态 phi > 0.05
- 多模态融合时 phi > 0.15
- phi 随刺激强度单调变化

### L3-3：听觉模态路由增强

**问题**：听觉刺激时 cochlea_a1 激活弱，superior_temporal_gyrus 仅 0.0851。

**根因定位**：
- 听觉输入 norm=8.56（视觉 norm=156.75），导致 `mod_intensity` 低
- tanh(norm/100.0) = tanh(0.0856) ≈ 0.085，视觉 tanh(1.5675) ≈ 0.917
- 模态强度差异 10 倍以上，听觉通路几乎被淹没

**修复策略**：
1. 听觉模态使用独立的归一化 scale（tanh(norm/5.0)，使 norm=8.56 → 0.88）
2. 或使用 `modality_intensities` 时对各模态做 max-normalize（各模态独立归一化到 [0,1]）
3. 推荐方案：各模态独立归一化，保留模态间的"相对强度"但避免弱模态被淹没

**验证标准**：
- 听觉刺激时 cochlea_a1 动态激活 > 0.2
- superior_temporal_gyrus > 0.15
- 模态分离度：听觉→cochlea 最高，视觉→occipital 最高，触觉→skin 最高

### L3-4：跨模态运动驱动

**问题**：视觉/听觉单独刺激时无 motor_output，运动皮层仅由触觉驱动。

**根因定位**：
- `_process_touch_motor_loop` 中 `if touch_encoded is None: return None`（L1700-1701）
- 视觉和听觉编码结果未接入运动皮层输入

**修复策略**：
1. 当无触觉输入但有视觉/听觉输入时，使用多模态认知矩阵的输出作为运动皮层输入
2. 或：额顶网络（frontal_parietal_network）激活 → 驱动运动皮层
3. 推荐方案：使用 `multimodal_cognitive_matrix` 的输出作为运动皮层的"间接输入"，形成"视觉→认知→运动"通路

**验证标准**：
- 视觉刺激时 motor_output 非空（shape=(1,64)）
- 听觉刺激时 motor_output 非空
- 多模态时 motor_output 幅度大于单模态

### L3-5：alpha/theta 频段响应刺激

**问题**：alpha/theta 频段对所有刺激响应相同。

**根因定位**：
- `_cortical_wave_adapter.get_band_power()` 覆盖了计算值（L2652-2663）
- 行波适配器的 alpha/theta 可能是恒定值

**修复策略**：
1. 保留计算的 alpha/theta = baseline + (1 - activation_ratio) × scaling
2. 在此基础上叠加 stimulus_response 调制（刺激越强，alpha 越低，模拟"警觉状态下 alpha 波阻断"）
3. 不依赖行波适配器的覆盖

**验证标准**：
- 强刺激时 alpha 频段下降 > 10%
- 静息态 alpha 最高，多模态融合时 alpha 最低

---

## 三、实施步骤

1. L3-1：代谢耦合生效（eci_cap 压制 ECI）
2. L3-2：Φ 整合信息修复（connectivity_matrix + PhiComputer）
3. L3-3：听觉模态路由增强（独立归一化）
4. L3-4：跨模态运动驱动（认知矩阵→运动皮层）
5. L3-5：alpha/theta 响应刺激
6. 运行诊断脚本验证所有改动

---

## 四、风险与约束

- **不破坏 L1/L2 已有成果**：所有修改不得导致 P32-1 验证的指标回退
- **保持梯度流**：不能因改造导致参数更新覆盖率下降
- **eci_cap 仅压制、不反转**：ECI 上限降低，但不强制推低（避免与刺激驱动冲突）
- **Phi 计算开销可控**：76×76 矩阵计算量小，不影响性能

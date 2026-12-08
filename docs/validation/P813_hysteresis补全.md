# P813 γ 档位 hysteresis 补全（阶段二——P810/P811 目标漂移稳定性缺口）

> **核查日期**：2026-10-20（本地时窗）
> **性质**：P810/P811 收口——hysteresis 机制设计 + 实现到 γ 信号链 + P297 隔离探针验证目标不震荡
> **编号冲突记录**：`allocate_p_number.py --next` 返回 813（P812 已用），索引 P813 零命中，按闸门采用
> **生成模型**：豆包（模型版本不可见——诚实标注，不编造）
> **AI 代理标识**：本文件由 AI 助手代笔，基于代码实读 + 隔离探针输出生成
> **锁纪律**：不杀不强占生产进程（实查 PID 31660 存活接管——只读观察——配置/代码改动落盘生效于下次 boot——不干预运行中进程）

---

## 一、背景：P810/P811 稳定性缺口（本线补全）

| 线别 | 已做 | 当时如实标注的缺口 |
|------|------|------------------|
| P810 | γ·Curiosity 最小接线（`_apply_p810_curiosity_term`——train_component_step 注入——curiosity_gamma=0 kill switch——curiosity_ramp_epochs=0 ramp 防突跳） | "hysteresis 未实现——目标漂移稳定性需多轮观察" |
| P811 | β target 驱动（已有机制）+δ aux CE（已有机制）三信号齐 | "hysteresis 未实现——目标漂移稳定性需多轮观察" |
| P812 | 生产端到端核验（PID 38756 只读） | 三信号 + batch 键 + 世代栈 p807_target_vector **均未坐实**（生产 batch 仅 `['system_state','system_z']`，无 state/action/reflection 键） |

**本线=hysteresis 补全**：γ 信号加 hysteresis（连续 N 步超阈才升/降——Schmitt trigger——防目标频繁跳变/震荡）——配置化（默认 0 关闭 kill switch——现行为零变化）。

---

## 二、任务1：hysteresis 机制设计

### 2.1 设计核心

γ 不再是固定配置值，而是**离散档位状态机**驱动：

- **档位**：level ∈ {0, 1, ..., levels-1}（默认 levels=4 → 4 档）
- **缩放因子**：`level_fraction = level / (levels - 1)`（level=0→0，level=max→1.0）
- **信号来源**：`curiosity_reward_tensor()` 输出的标量幅值 c = `curiosity_t.detach().item()`
- **Schmitt trigger 规则**（up_thresh > down_thresh 形成滞回死区）：
  - `c > up_thresh` 连续 `up_steps` 步 → level += 1（封顶 levels-1）
  - `c < down_thresh` 连续 `down_steps` 步 → level -= 1（封底 0）
  - 死区（down_thresh ≤ c ≤ up_thresh）→ level 不动，清两条 streak
  - 任一 streak 达阈值后立即清零（防连发连跳）

### 2.2 配置化键（dynamic_target 段下）

| 配置键 | 默认值 | 语义 |
|--------|--------|------|
| `curiosity_hyst_enabled` | `false` | kill switch——默认关=P810 行为零变化（level_fraction=1.0） |
| `curiosity_hyst_levels` | `4` | 档位数（0..levels-1） |
| `curiosity_hyst_start_level` | `0` | 初始档（保守起步——curiosity 信号连续超阈才挣得权重） |
| `curiosity_hyst_up_thresh` | `0.7` | curiosity 信号 > 此值连续 up_steps 步 → 升档 |
| `curiosity_hyst_down_thresh` | `0.3` | curiosity 信号 < 此值连续 down_steps 步 → 降档 |
| `curiosity_hyst_up_steps` | `3` | 连续 N 步确认升档 |
| `curiosity_hyst_down_steps` | `3` | 连续 N 步确认降档 |

### 2.3 与 ramp 的关系（如实设计）

**互补，不互斥**：
- `ramp` = 启动期 epoch 级线性平滑（前 N epoch 从 0 线性到 base_gamma）——防**启动突跳**
- `hysteresis` = 启用后 step 级档位跳变抑制（信号抖动时档位不频繁翻转）——防**稳态震荡**
- 两者相乘：`gamma_t = base_gamma × ramp_factor × level_fraction`
- ramp 管"从 0 到满"的启动斜率；hysteresis 管"满之后档位怎么选"的稳态稳定性

### 2.4 β/δ hysteresis 适用性如实判定

| 信号 | 当前机制 | 有无"档位"概念 | hysteresis 是否适用 |
|------|---------|---------------|---------------------|
| **γ·Curiosity** | 固定 gamma + ramp（P810）——**无档位** | 无（本线新增） | **适用**——本线主落地点 |
| **β·Utility** | `UtilitySignal.recent_mean(window=50)` 滑动窗均值——连续 target 值，本身即时域平滑 | 无离散档位（连续标量 target） | **不适用**——已有 50 步滑窗均值平滑，hysteresis（离散档位+N 步确认）是另一机制，叠加冗余 |
| **δ·Reflection** | `_attach_reflection_aux` 固定权重 0.05 CE——无动态权重 | 无（固定权重） | **不适用**——无档位概念、无目标跳变、无信号驱动权重 |

**结论**：hysteresis 主要落 γ（γ 当前是固定 gamma+ramp，本线加离散档位状态机）。β 已有滑窗均值平滑；δ 是固定权重 aux。不强行给 β/δ 加 hysteresis。

---

## 三、任务2：实现（生产代码改动）

### 3.1 改动文件

| 文件 | 改动 |
|------|------|
| `configs/services/training/unified/unified_training.yaml` | dynamic_target 段 +7 个 curiosity_hyst_* 配置键（默认 false/0）+ β/δ 适用性注释 |
| `src/common/L4_0_engines/training/whole_brain/whole_brain_component_mixin.py` | 重构 `_apply_p810_curiosity_term`（gamma_t→gamma_base 拆分，hysteresis 关时 P810 原路径零变化）+ 新增 `_p813_hysteresis_update` 方法（~55 行） |

### 3.2 实现要点

1. **kill switch 默认关**：`curiosity_hyst_enabled=false` → `_p813_hysteresis_update` 返回 1.0 → `gamma_t = gamma_base * 1.0` = P810 原值
2. **P810 原路径保护**：hyst 关时，`gamma_base <= 1e-12` 提前返回不调 IRS（与 P810 一致——避免 ramp 早期空跑 IRS）
3. **hyst 开时**：先调 IRS 得 curiosity_t（即使 level=0 也要观测信号以决定后续升档），再用 curiosity_t 幅值更新状态机 → level_fraction → gamma_t
4. **状态持久化**：`self._p813_hyst_level / up_streak / down_streak`（实例级，跨 step 持久；boot 后首次调用 lazy init）
5. **L8 降级**：hysteresis 任何异常 → 返回 1.0（不阻断 P810 主路径）

---

## 四、任务3：验证（P297 隔离探针）

**探针位置**：`tmp/p813_probe.py`（P297 隔离——不提交——产物隔离）

### 4.1 七项验证结果

| # | 验证项 | 结果 | 关键证据 |
|---|--------|------|---------|
| 1 | kill switch（hyst_enabled=false 默认）→ P810 零变化 | **PASS** | `level_fraction=1.0`；完整路径 total_loss=0.621602 == P810 期望 0.621602 |
| 2 | 状态机升档（连续 3 步 > up_thresh） | **PASS** | level 序列 [0,0,1,1,1,2]——step2 首次升档（非单步触发），step5 再升 |
| 3 | 状态机降档（连续 3 步 < down_thresh） | **PASS** | level 序列 [2,2,1,1,1,0]——step2 首次降档，step5 再降 |
| 4 | 死区（c=0.5 中带）→ level 不动 | **PASS** | 死区前 level=2，喂 10 步 c=0.5 后 level=2 不变 |
| 5 | **目标不震荡对照（hysteresis vs naive on 抖动信号）** | **PASS** | 同一 20 步交替信号 (0.9/0.1/0.9/0.1...)：**naive（无 N 步确认）level 翻转 20 次**；**hysteresis（N=3）level 翻转 0 次**（保持 start_level=0） |
| 6 | level=0 时 gamma_t=0 → total_loss 不变 | **PASS** | level=0 时 total_loss=0.5 == base=0.5（IRS 仍被观测但不进 loss） |
| 7 | level>0 时 grad_fn 真在图中 | **PASS** | result.grad_fn=AddBackward0；backward 后 IRS 6/6 参数梯度非零 |

### 4.2 关键对照证据（验证5——目标不震荡）

```
信号序列: 0.9, 0.1, 0.9, 0.1, ... (交替抖动 20 步)
naive（直接阈值，无 N 步确认）: level 翻转 20 次（每步都翻）
hysteresis（N=3 步确认）:       level 翻转 0 次（streak 永远达不到 3——被交替打断）
```

**结论**：hysteresis 在信号抖动时 level 稳定不翻转；naive 控制器每步都翻。这就是"目标不震荡"的直接证据。

### 4.3 pytest 回归

- 基线（改前）：8 passed, 1 failed（`test_ppo_store_and_update`——预存 PPO 形状错误，P809 基线已有）
- 改后：8 passed, 1 failed（**完全相同**——零新增失败）

### 4.4 架构审查

- 基线：CRITICAL=0 / ERROR=2（adb_sensor_bridge + xpu_worker_client 预存）/ WARNING=7（全 CODE-LEN 预存）
- 改后：CRITICAL=0 / ERROR=2（同上预存）/ WARNING=8
  - 新增 1 个 WARNING：`hilbert/consciousness_space.py:1014 行`——**非本线文件**（git status 显示该文件被他线修改，本线未碰）
  - 本线文件 `whole_brain_component_mixin.py` 1243→1304 行——同 CODE-LEN 类别（预存类别，非新增）
  - **零新增类别**

---

## 五、任务4：诚实边界

1. **hysteresis 补全 ≠ 稳定性已验证**：本线只验证了"hysteresis 状态机在 mock 信号序列下不震荡"（探针级）；多轮生产观察仍留待——不留尾巴假装稳定。
2. **探针 ≠ 生产**：探针用 mock curiosity 张量（`make_tensor_scalar`）验证状态机逻辑；生产 batch 键可用性 P812 已证未坐实（生产 batch 仅 `['system_state','system_z']`，无 state/action 键）——hysteresis 落盘后，生产 boot 时即使 `curiosity_hyst_enabled=true`，batch 无 state/action → IRS 不调用 → 状态机不推进 → 与 kill switch 等价。如实衔接 P812。
3. **β/δ 适用性如实判定**：β 已有 50 步滑窗均值平滑（连续 target 值，非离散档位）；δ 是固定权重 0.05 CE（无档位概念）——hysteresis 不强行落 β/δ，只落 γ。
4. **kill switch 默认关**：`curiosity_hyst_enabled=false`（默认）→ level_fraction=1.0 = P810 原行为，零行为回归（探针验证1实测）。
5. **P297 隔离**：探针 `tmp/p813_probe.py` 不提交，产物隔离。
6. **锁纪律**：不杀不强占生产进程（PID 31660 存活接管——只读观察——配置/代码改动落盘生效于下次 boot）。

---

## 六、问题修正记录

| 现象 | 处置 |
|------|------|
| 探针验证1 total_loss=0.5 与期望 0.621602 不符 | 查明 MockEngine 未继承 `_p813_hysteresis_update` 方法——L8 吞 AttributeError 返回 base；修复=MockEngine 加委托方法 |
| 探针验证2 升档断言 off-by-one（5 步只到 level=1，断言要 level=2） | 查明 N=3 步确认：0→1 需 3 步，1→2 需再 3 步=共 6 步；修正探针循环到 6 步 |
| 探针验证3 降档断言 off-by-one（同升档） | 同上修正 |
| 架构审查 WARNING 从 7→8 | 查明新增 `hilbert/consciousness_space.py:1014` 非本线文件（git status 显示他线改动）；本线文件仅行数增长同类别——零新增类别 |

---

## 七、改动文件清单

| 文件 | 改动 |
|------|------|
| `configs/services/training/unified/unified_training.yaml` | dynamic_target 段 +7 个 curiosity_hyst_* 配置键 + β/δ 适用性注释（+20 行） |
| `src/common/L4_0_engines/training/whole_brain/whole_brain_component_mixin.py` | `_apply_p810_curiosity_term` 重构 + `_p813_hysteresis_update` 新增方法（+69/-4 行，1243→1304） |
| `docs/validation/P813_hysteresis补全.md` | 本线新建 |
| `docs/validation/_P系列专项文档统一索引.md` | 登记 P813 行 |

**探针 `tmp/p813_probe.py` 不提交（P297 隔离）。**

---

## 八、索引登记

（见 `_P系列专项文档统一索引.md` P813 行）

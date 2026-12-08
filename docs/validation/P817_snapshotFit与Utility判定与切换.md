# P817 snapshot_fit 与 Utility 判定与切换（β 生产启用前提）

> **核查/实施日期**：2026-10-20
> **性质**：P812 反证收口——snapshot_fit vs utility 语义核查 + 判定 + 配置化切换 kill switch（**默认保持现状，不强行切换**）
> **前置**：P812（生产端到端核验——反证生产 target_mode=snapshot_fit 非 utility）/ P811（β·Utility 已有机制=target 值驱动 brain_train_forward_mixin.py L306-316）
> **锁纪律**：不杀不强占生产进程（实查 `data/states/tiandao_system.pid` pid=19404 看门狗拉起，全程只读观察；改动落盘生效于下次 boot，不干预运行中进程）
> **提交纪律**：git diff --stat 预查 working tree 他线未提交改动——显式路径 add 仅本线文件——提交前核暂存区（P815/P748 教训）
> **编号冲突记录**：`allocate_p_number.py --next` 返回 817（执行前实查，P816 已用），索引 P817 零命中，按闸门采用
> **生成模型**：豆包（模型版本不可见——诚实标注，不编造）
> **AI 代理标识**：本文件由 AI 助手代笔，基于源码实查 + 隔离探针输出生成

---

## 一、背景（P812 反证 → 本任务判定与切换）

- **P812 已坐实（反证）**：生产 09:26:44 L6478 `[P770] 启动期快照自动注入 target_mode=snapshot_fit _fixed_target_ready=True`——生产走的是 snapshot_fit，**不是** utility；β target 驱动生产未启用。
- **P811 已判定**：β·Utility 已有机制 = target 值驱动（`brain_train_forward_mixin.py` L306-316：`train_target_mode=utility` → `UtilitySignal.recent_mean()` → `t_val` → MSE target 动态化；非 loss 加项形态）。
- **本任务** = snapshot_fit vs utility 语义核查 + 判定 + 切换（β 生产启用前提）。

---

## 二、任务1：语义核查（只读——证据行号为据）

### 2.1 关键发现：snapshot_fit 与 utility 是**正交两轴**，不是二选一

本任务命题"snapshot_fit vs utility 切换"在实查后被证伪为**范畴错误**——二者作用于**不同组件、不同 loss 路径、不同目标量**，生产本就共存，不存在"把 snapshot_fit 切成 utility"这一合法操作。

| 维度 | snapshot_fit | utility |
|------|--------------|---------|
| **所属组件** | `LatentPrior`（`src/common/L4_1_models/integrations/latent_prior.py`） | 走 `compute_batch_loss` 通用前向→标量 MSE 路径的组件（物理引擎/世界模型等） |
| **配置键** | `p763.target_mode`（latent_prior 构造参数） | 组件 spec `train_target_mode`（brain_trainable_components.yaml） |
| **取值域** | `realtime` \| `snapshot_fit`（latent_prior.py L81/L94） | `constant`(默认) \| `input_norm` \| `utility` \| `action_outcome`（brain_train_forward_mixin.py L301/L306/L317/L329） |
| **目标量** | **矩匹配目标矩**（128 维 mu/var）——先验对角高斯拟合的均值/方差 | **标量 MSE target t_val**（0-1 标量）——组件输出应靠拢的标量值 |
| **loss 形式** | `mu_err + var_weight·var_err`（latent_prior.py L271-273，组件自有 train_step） | `F.mse_loss(out, full_like(out, t_val))`（brain_train_forward_mixin.py L335-336） |
| **snapshot_fit 语义** | 固定离线 compact 快照集矩（目标常数，先参数学凸拟合→收敛到平台；latent_prior.py L257-262） | —（与 snapshot_fit 无交集） |
| **utility 语义** | —（latent_prior 不消费 train_target_mode） | target=`UtilitySignal.recent_mean()`（环境效用均值，池空回退常数；brain_train_forward_mixin.py L306-316） |

### 2.2 差异 / 共存 / 切换影响

- **差异**：snapshot_fit 是 latent_prior **内部**"追移动矩 vs 拟固定矩"的选择；utility 是通用路径"标量 target 取常数 vs 取环境效用均值"的选择。两者目标量维度都不同（128 维矩 vs 标量）。
- **共存（生产现状）**：`p763.target_mode=snapshot_fit`（unified_training.yaml L1361）的同时，物理引擎组件 `train_target_mode: action_outcome`（brain_trainable_components.yaml L275）、另有组件 `input_norm`（L564）。**latent_prior=snapshot_fit 与其他组件的效用类 target 一直并行**——这正是"两轴正交"的生产证据。
- **切换影响（如实）**：
  - "把 latent_prior 从 snapshot_fit 切到 utility"**不是合法代码路径**——latent_prior 没有 utility 选项，其 train_step 不经过 compute_batch_loss 的 t_val。切了也无效果。
  - snapshot_fit 已被 **P769 实证达平台**（p763.enabled=true 注释 L1349：mu_gap=0.0 / frozen 14000 步 / loss→1e-5 机器地板 / 生成非退化）。动它=为零收益冒回归已收敛先验的风险。
  - "启用 utility"=在通用路径上把某组件的 spec `train_target_mode` 设为 `utility`（当前**无组件**如此设）。

---

## 三、任务2：判定 + 实施（配置化 kill switch，默认保持现状）

### 3.1 判定结论（按证据，不为"看起来启用"强行切换）

**判定：保持现状（snapshot_fit 不动）；β·Utility 不默认启用，仅暴露配置化 kill switch。**

理由：
1. **范畴厘清**：snapshot_fit 与 utility 正交，无"二选一"可切——强行"切换"是把两个不同轴混淆。
2. **snapshot_fit 已收敛**：P769 平台实证达标，保持不动是正确工程决策。
3. **utility 启用证据不足**：P812 观察窗生产 batch 退化（唯一实转储 keys=`['system_state','system_z']`，无真实多模态数据）；UtilitySignal 池在该窗口的真实馈入未坐实。此刻把某生产组件翻成 utility，要么池空静默回退 0.5（零收益），要么在无观察基础上改生产训练行为（风险）。
4. **前置就绪待 boot**：P815 已补生产 batch 键、P816 已落地可调用进化搜索器；β 生产生效的正确时机是 boot 后 UtilitySignal 池有真实记录、拍板再翻开关，而非本线强行启用。

### 3.2 实施（两处改动，默认零回归）

| 文件 | 改动 |
|------|------|
| `configs/services/training/unified/unified_training.yaml` | p815 块后新增 `p817:` 段：`utility_target_enabled: false`（kill switch 默认关）+ `utility_target_components: []` + 语义判定注释 |
| `src/common/L2_0_tools/training/brain_train_forward_mixin.py` | `compute_batch_loss` L301 `t_mode` 解析后新增 ~14 行 P817 挂钩：读 `p817` 配置（缓存到 `self._p817_cfg` 防热路径重复读 YAML），`enabled=true` 且组件在列表内 → `t_mode="utility"`（走 L306-316 既有分支）；L8 try/except 降级 |

**kill switch 语义**：
- `utility_target_enabled=false`（默认）→ 不干预，组件按自身 spec 解析 = **现状零行为回归**。
- `true` 时，列表内组件运行时强制 `train_target_mode=utility`（=β target 驱动生产生效）；池空自动回退常数（brain_train_forward_mixin.py L313 判空，失败安全）。
- **回滚 = 把 `utility_target_enabled` 改回 false**（纯配置，无需改代码）。

### 3.3 探针验证（P297 隔离——`tmp/p817_probe.py` 不提交，产物隔离）

真实 `UtilitySignal` + 真实 `LatentPrior` + 真实 `config_router`，16 断言全过（`PROBE_OK`）：

| 断言 | 结果 | 数值证据 |
|------|------|---------|
| A1 空池 `recent_mean=None`（回退常数） | PASS | — |
| A2 记录后 `recent_mean` 动态（≠常数 0.5） | PASS | 记录 [0.2,0.8,0.4] → **recent_mean=0.4667** |
| A3 constant 模式 t_val=0.5（对照固定） | PASS | 0.5 |
| A4 utility 动态 t_val(0.4667) ≠ constant(0.5) 可观测 | PASS | diff=0.03333 |
| B1 realtime(未注册) metrics `target_mode==0.0` | PASS | 0.0 |
| B2 `register_fixed_target` `_fixed_target_ready=True` | PASS | snapshot_n=64 |
| B3 snapshot_fit metrics `target_mode==1.0`（固定离线矩） | PASS | 1.0 |
| B4 `fixed_target_mu` 已注入（norm 非零常数） | PASS | fixed_mu_norm≈0.91 |
| B5 snapshot_fit prior_loss 有限 | PASS | loss≈0.265 |
| C1 默认 `utility_target_enabled=false`（零回归） | PASS | 真实配置读回 False |
| C2 默认 `utility_target_components` 空 | PASS | [] |
| C3 off 时 constant 组件保持 constant | PASS | — |
| C4 on+在列表 → 强制 utility（β target 驱动生效） | PASS | — |
| C5 on+不在列表 → 保持原 spec（隔离精准） | PASS | — |
| C6 on+在列表 → 覆盖原 action_outcome→utility | PASS | — |

**关键对照**：utility 模式 t_val=0.4667（随环境效用记录动态变化）vs snapshot_fit 目标矩=常数（`fixed_target_mu` 注入后 train_step 两次不随 batch 变，`target_mode` metric=1.0）——**β target 驱动在开关打开时确为动态化，与 snapshot_fit 的固定矩形成清晰对照**。

### 3.4 回归验证

- `py_compile` brain_train_forward_mixin.py：PASS；YAML 解析 `p817` 段读回正确。
- `pytest tests/common/test_matrix_consumers.py`：**7 passed**（与历线基线一致，零回归）。
- `scripts/architecture_audit.py`：CRITICAL 0 / ERROR 2（adb_sensor_bridge + xpu_worker_client 他线预存基线，与 P801-P816 一致）/ WARNING 8（全 CODE-LEN 预存文件，brain_train_forward_mixin.py 不在列）——**零新增类别**。

---

## 四、任务3：诚实边界（风险与回滚）

1. **切换影响生产训练行为（如实）**：本线**默认不切换**（kill switch 关），生产训练行为零变化。一旦日后 `utility_target_enabled=true` 并指定组件，该组件的标量 MSE target 将从 spec 常数改为 `UtilitySignal.recent_mean()`——这是**真实生产训练行为变更**，必须在 boot 后 UtilitySignal 池有真实记录、观察 β target 幅值稳定后再翻。
2. **回滚方式（配置化 kill switch）**：回滚 = `unified_training.yaml` 把 `p817.utility_target_enabled` 改回 `false`。无需改代码、无需重启期间改其他文件；下次 boot 即恢复现状。
3. **判定如实**：不强行切换。snapshot_fit 已收敛（P769）保持不动；utility 当前无组件启用且生产 batch 退化（P812），证据不足不翻开关——仅把机制暴露为可配置开关。
4. **探针如实**：utility 动态化（t_val=0.4667）与 snapshot_fit 固定矩（target_mode=1.0）数值为据；探针是隔离机制验证，**≠生产已跑通 β target 驱动**（生产生效需 boot + 开关翻 + 信号池真实馈入）。
5. **P297 隔离**：探针 `tmp/p817_probe.py` 不提交，产物隔离，不污染生产 data/。
6. **锁纪律**：生产进程 pid=19404 在跑，全程只读观察，不杀不强占不干预；改动落盘生效于下次 boot。

---

## 五、问题修正记录

1. **探针 C6 初版断言误配**：复用了只含 `world_model` 的 `on_cfg` 去测 `physical_engine`，断言"应被覆盖为 utility"失败——根因是 `physical_engine` 不在列表本就该保持 action_outcome（这正是 C5 的隔离语义）。修正为用 `utility_target_components=["physical_engine"]` 的配置重测，通过。
2. **PowerShell stderr 误判 exit 1**：探针运行时 config 自动扫描 v2 短名冲突提示（layers/attention/vision/world_model 等）与 torch UserWarning 走 stderr，被 PowerShell 当 NativeCommandError——实际 stdout 全 PASS 且打印 `PROBE_OK`，与 P815/P816 同类误报一致，非真失败。
3. **范畴澄清（最重要修正）**：任务原命题"snapshot_fit vs utility 切换"预设二者为同轴二选一，实查后修正为**正交两轴**——本线据此放弃"切换"叙事，改为"判定保持现状 + 暴露 utility kill switch"。

---

## 六、改动清单

- `configs/services/training/unified/unified_training.yaml`（+p817 段，~22 行注释+配置）
- `src/common/L2_0_tools/training/brain_train_forward_mixin.py`（+compute_batch_loss 内 P817 挂钩 ~14 行）
- 本文件 + 索引登记
- `tmp/p817_probe.py`（P297 隔离探针，**不提交**）

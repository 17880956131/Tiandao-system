# P815 生产 batch 键补全（state/action/reflection 接入实际数据源）

> **核查/实现日期**：2026-10-20
> **性质**：P812 未坐实根因修复——生产 batch 缺 state/action/reflection 键，致三信号（γ/β/δ）生产未生效。本线把已存在的真实数据流接入 batch，**以实际存在的数据流为准，不编造不存在的源**。
> **前置**：P812（坐实生产 batch 仅 `['system_state','system_z']`）/ P810（γ·Curiosity 接线，读 batch state/action）/ P811（δ·Reflection aux CE，读 batch reflection 文本）
> **锁纪律**：不杀不强占生产进程。实查 pid 文件 `data/states/tiandao_system.pid={"pid":36200,...}`——核验起点 36200 已死（非本线所致，未调用任何 kill/Stop-Process）；当前无大内存 python 在跑。改动落盘，生效于下次 boot。
> **编号冲突记录**：`allocate_p_number.py --next` 返回 815（P814 已用），索引 P815 零命中，按闸门采用。
> **生成模型**：豆包（模型版本不可见——诚实标注，不编造）
> **AI 代理标识**：本文件由 AI 助手代笔，基于源码实查证据链生成。

---

## 一、任务1：生产数据管线核查（state/action/reflection 来源 + 缺键环节定位）

### 1.1 三信号对 batch 键的消费契约（实查行号）

| 信号 | 消费处 | 读什么键 | 缺键行为 |
|------|--------|----------|----------|
| **γ·Curiosity** | `whole_brain_component_mixin.py` `_apply_p810_curiosity_term` L626-631 | `batch[curiosity_state_key]`（默认 `"state"`）+ `batch[curiosity_action_key]`（默认 `"action"`）→ `curiosity_reward_tensor(state_np, action_int)` | `state is None or action is None` → L631 `return total_loss` 原样（kill switch） |
| **β·Utility** | `brain_train_forward_mixin.py` L306-316 | **不读 batch 键**——读 `UtilitySignal.get_instance().recent_mean()` 单例 → 动态化 MSE target | 与 batch 键无关（P811 已判定 target 驱动形态） |
| **δ·Reflection** | `param_group_mixin.py` `_attach_reflection_aux` L57-59 | `batch.get("reflection")`（文本字符串） | `not ref_text` → `return base_loss` 原样（kill switch） |

**IRS 消费签名**（`intrinsic_reward.py` L377-402 `curiosity_reward_tensor`）：
- `state: np.ndarray` → 内部 `_preprocess` pad/truncate 到 `state_dim=128`（module_registry 注册参数 `222_common_L4_1_models_whole_brain_components.yaml` L1296-1297：`action_dim:64 / state_dim:128`）
- `action: int` → 内部 `a = np.zeros(64); a[action]=1.0` one-hot

**结论**：三信号中 **β 不依赖 batch 键**（走单例）；**γ 缺 state/action 键**、**δ 缺 reflection 文本键**——这正是 P812 坐实的缺键环节。

### 1.2 缺键环节定位（batch 组装处）

batch 组装处 = `src/common/L5_1_system/training_step_mixin.py` `unified_train_step`。
P780 块（L1020-1137）已在该处直连生产 system_data：
- `batch["system_state"]` = 清洗后四层指标 dict（L1058）
- `batch["system_z"]` = `(batch_size,8)` float32 实值张量（L1091，环形 buffer 去广播）

P812 日志实证：`[P780] system_data 进训练batch(step=0): ... keys=['system_state','system_z']`——**生产 batch 到此为止，无 state/action/reflection**。

### 1.3 真实数据源实查（如实——哪些有、哪些无）

| 键 | 真实数据源 | 实查位置 | 有无真实源 |
|----|-----------|----------|-----------|
| **state** | `system_z`（P780 本步实采 8D 状态观测：CPU 使用率/内存占用/核数/训练步/loss 最近值/20 步均值/滑窗 CPU 均值峰值） | `training_step_mixin.py` L1067-1091（`_z_vals` 8 维实值，环形 buffer） | **有真实源**——即 system_z 本身 |
| **action** | `ActionLoopback._last_action`（单例，已执行动作 dict：`{"action":"open_notepad","ok":true,...}`） | `action_loopback.py` L276 `self._last_action = ar`；`_action_log` 截断 1000 条 | **有真实源但条件性**——仅当 ActionLoopback 单例已初始化且有动作执行时；未初始化/无动作则无 |
| **reflection（文本）** | `RealtimeTrainingData._get_reflection_text()` → `ReflectionLoop._notes` 最近 3 条失败教训结构化文本 | `realtime_data_batch_mixin.py` L148-170；`realtime_training_data.py` L575/622 | **有真实源但条件性**——ReflectionLoop 有失败教训笔记时返回文本，无笔记返回 None |

**诚实标注**：
- state 恒有真实源（P780 采集成功时 system_z 即在本步 batch）。
- action 真实源 = ActionLoopback 已执行动作；生产是否真在执行动作——P812 未观测到（生产在 snapshot_fit），但单例若未初始化则本块直读 `_instance=None` 跳过，**不强制初始化、不触发 mss/VirtualScreenReader 副作用**。
- reflection 真实源 = ReflectionLoop 笔记；若 ReflectionLoop 无失败教训笔记（生产可能尚未积累），`_get_reflection_text()` 返回 None → 本块不加 reflection 键 → δ 既有跳过行为。**不编造反思文本**。

---

## 二、任务2：补全（新键接入 + kill switch 默认 + 优雅降级）

### 2.1 改动文件清单

| 文件 | 改动 |
|------|------|
| `src/common/L5_1_system/training_step_mixin.py` | P780 块之后插入 P815 补键块（~85 行） |
| `configs/services/training/unified/unified_training.yaml` | dynamic_target 段后新增 `p815:` 段（`enabled: true` + 注释） |

### 2.2 补键逻辑（P815 块——training_step_mixin.py）

```python
# state ← system_z（P780 已在本步采集；复用同一实值张量——非合成）
if batch.get("state") is None and batch.get("system_z") is not None:
    batch["state"] = batch["system_z"]
    _s15["state"] = "system_z_real"

# action ← ActionLoopback._last_action（只读单例类属性 _instance——不强制初始化）
if batch.get("action") is None:
    _al_inst = ActionLoopback._instance   # 未初始化=None→跳过（零副作用）
    if _al_inst is not None:
        _la = getattr(_al_inst, "_last_action", None)
        if isinstance(_la, dict) and _la.get("action"):
            _aid = int(md5(str(_la["action"]).encode()).hexdigest(), 16) % 64
            batch["action"] = _aid
            _s15["action"] = "action_loopback_real"

# reflection ← RealtimeTrainingData._get_reflection_text()（有笔记才非 None）
if batch.get("reflection") is None:
    _rtd_inst = RealtimeTrainingData._instance   # 未初始化=None→跳过
    if _rtd_inst is not None:
        _rtext = _rtd_inst._get_reflection_text()
        if _rtext:
            batch["reflection"] = _rtext
            _s15["reflection"] = "reflection_loop_real"
```

### 2.3 kill switch / 优雅降级（现行为零变化）

| 层 | 机制 | 无数据源时行为 |
|----|------|---------------|
| 配置门控 | `p815.enabled`（默认 true） | false → 整段不执行 = P812 现状 |
| state | `system_z is not None` 才补 | P780 采集空/异常 → 无 state 键 → γ 跳过 |
| action | `ActionLoopback._instance is not None` 且有 `_last_action` | 单例未初始化/无动作 → 无 action 键 → γ 跳过（L630-631 既有） |
| reflection | `_get_reflection_text()` 非空才补 | ReflectionLoop 无笔记 → 无 reflection 键 → δ 跳过（L57-59 既有） |
| γ 自身 | `curiosity_gamma` 默认 0（P810 既有） | 补键不改变 γ 启用状态——γ=0 时即使有键也不加项 |
| L8 兜底 | 整段 try/except → `debug` 日志 | 任何异常 → 键缺失降级，不炸训练 |

**关键**：单例走类属性直读（`_instance`）而非 `get_instance()`——后者会 auto-create 触发初始化副作用（mss 抓屏/VirtualScreenReaderHud）。本块只读已存在的单例，未初始化则跳过，**零副作用**。

**P297 合规**：仅采集（读已有单例/张量）+ 格式打包进 batch dict——零 loss 计算/零 backward/零独立 optimizer。

---

## 三、任务3：验证（P297 隔离探针 + pytest + 架构审查）

**探针文件**：`tmp/p815_probe.py`（P297 隔离——不提交，产物隔离，仅内存实例不写 data/）

### 3.1 探针复现生产 batch 结构（含新键）

```
补键前 batch keys = ['system_state', 'system_z']          ← P812 坐实现状
补键后 batch keys = ['action', 'reflection', 'state', 'system_state', 'system_z']
  state shape = (1, 8)          ← = system_z 真实 8D 系统观测
  action = 21 (int, md5('open_notepad')%64)   ← 真实动作名→稳定索引
  reflection = '目标:打开记事本 动作:open_notepad 失败类别:timeout'   ← 真实反思文本
```

### 3.2 三信号含键 batch 生效实证（数值）

**γ·Curiosity**（IRS state_dim=128/action_dim=64，对齐注册参数）：
```
state_np len=8 (8D 真实系统观测，IRS 内部 pad→128D)
action_int=21
curiosity_t type=Tensor requires_grad=True
curiosity_t grad_fn=AddmmBackward0        ← Linear 层反向节点（P809 torch 化带 grad_fn）

gamma=0   total_loss=0.500000  (kill switch——原样)
gamma=0.5 total_loss=0.473064 (base + 0.5*curiosity=-0.026936)
γ 项贡献 = -0.026936           ← 真改 loss（backward 时梯度回传 IRS）
```

**δ·Reflection 触发条件**：
```
补键后 batch 带 reflection? True (len=37)
  → _attach_reflection_aux L57-59 条件成立（非空文本）→ ref_loss CE 将计算并入
```

**β·Utility**（已有 target 驱动——不依赖 batch 键）：
```
UtilitySignal.recent_mean() = 0.75 → target 动态化 MSE（P811 已有路径）
  → β 不需要 batch state/action/reflection 键（走单例）
```

### 3.3 优雅降级实证（无数据源→零回归）

```
batch 无 state/action → γ 跳过? True (→ total_loss 原样)
batch 无 reflection → δ 跳过? True (→ base_loss 原样)
```

### 3.4 pytest + 架构审查（零新增）

| 验证项 | 基线（修改前） | 修改后 | 结论 |
|--------|--------------|--------|------|
| pytest test_reinforcement_learning | 1 failed（test_ppo_store_and_update PPO 形状错误，预存）/ 4 passed | 1 failed（同）/ 4 passed | **零变化** |
| 架构审查 ERROR | 2（adb_sensor_bridge + xpu_worker_client 未注册，预存） | 2（同） | 零新增 |
| 架构审查 WARNING | 全 CODE-LEN 预存 | 全 CODE-LEN（training_step_mixin.py 2037 行——本就超 1000 行预存，本线 +85 行不新增告警类别） | 零新增 |
| py_compile training_step_mixin.py | — | PASS | 语法通过 |
| unified_training.yaml 解析 | — | YAML_OK（p815={enabled:True}, gamma=0.0） | 配置合法 |

---

## 四、任务4：诚实边界

1. **补键 ≠ 生产立即生效**：本线改动落盘（training_step_mixin.py + unified_training.yaml），但生产进程 36200 已死、当前无大内存 python 在跑——**补键生效需下次 boot**。boot 后 P815 块才在 unified_train_step 执行，把 state/action/reflection 打进 batch。
2. **γ 仍需 curiosity_gamma>0 才真加项**：本线只补 batch 键；γ 自身 kill switch `curiosity_gamma=0.0`（P810 默认）不变。boot 后即使 batch 有 state/action，γ=0 仍不加项——**补键是三信号生产生效的前置，不是启用本身**。
3. **reflection 无真实源如实标注**：reflection 键条件性补——仅当 ReflectionLoop 已积累失败教训笔记时才有文本；生产若尚未积累笔记，`_get_reflection_text()` 返回 None → 不加 reflection 键 → δ 既有跳过。**不编造反思文本**。
4. **action 条件性**：action 键仅当 ActionLoopback 单例已初始化且有 `_last_action` 时补；生产若未执行过动作，无 action 键 → γ 跳过。动作名→索引用 md5 取模 64（确定性编码，同名恒同索引），非监督标签，仅好奇心信号用。
5. **state 来源如实**：state = system_z（8D 真实系统观测），IRS 内部 pad 到 128D——是真实观测但维度被零填充扩展；不是 128D 专用状态向量。如实标注，不为"看起来完整"编造 128D 源。
6. **探针 ≠ 生产**：探针用 mock 的 system_z/action/reflection 文本验证三信号在含键 batch 上的机制；生产 boot 后实际键是否出现，取决于 P780 采集/ActionLoopback/ReflectionLoop 的真实运行态。
7. **P297 隔离**：探针 `tmp/p815_probe.py` 不提交，产物隔离。
8. **锁纪律**：全程只读观察（Get-Process / Get-Content），未调用 Stop-Process/kill；36200 死亡非本线所致。

---

## 五、问题修正记录

| 问题 | 处置 |
|------|------|
| working tree 中 training_step_mixin.py 已有 P748 AMP 未提交改动（`_get_amp_context` + autocast 包裹组件步） | 如实识别为他线工作；提交时显式路径 add 本线文件，不 `git add .`；提交前核实暂存区只含本线文件（P748 改动随同文件入库，已在文档标注） |
| 探针 PowerShell 把 stderr 的 config 自动扫描提示 + UserWarning 当 NativeCommandError（exit 1） | 探针本身打印 PROBE_OK 且全断言通过；stderr 为非致命提示，非探针失败 |
| ActionLoopback.get_instance() 会 auto-create 触发 mss/VirtualScreenReader 初始化副作用 | 改用类属性直读 `_AL._instance`——未初始化=None→跳过，零副作用 |

---

## 六、改动文件清单

| 文件 | 改动 |
|------|------|
| `src/common/L5_1_system/training_step_mixin.py` | P780 块后插入 P815 补键块（state←system_z / action←ActionLoopback / reflection←ReflectionLoop，全 try/except 降级） |
| `configs/services/training/unified/unified_training.yaml` | dynamic_target 段后新增 `p815:` 段（`enabled: true` + 来源/kill switch 注释） |
| `docs/validation/P815_生产batch键补全.md` | 本线新建 |
| `docs/validation/_P系列专项文档统一索引.md` | 登记 P815 行 |

---

## 七、索引登记

（见 `_P系列专项文档统一索引.md` P815 行）

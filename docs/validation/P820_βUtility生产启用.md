# P820 β·Utility 生产启用（阶段二——P817 开关翻——池空如实分支）

> **核查/实施日期**：2026-10-20
> **性质**：P817 判定收口——boot 后实查 UtilitySignal 池真实记录现状，按证据决定是否翻 `p817.utility_target_enabled=true`。**本线走"池空如实分支"——不强行翻开关，等待池填充后下次 boot 再拍板**（用户诚实边界①预设分支）。
> **前置**：P817（snapshot_fit 与 utility 正交两轴判定 + kill switch 暴露 + 16 断言探针）/ P811（β·Utility 机制=target 值驱动 brain_train_forward_mixin.py L306-316）/ P815（生产 batch 键补全）/ P816（目标参数进化搜索器落地）
> **锁纪律**：不杀不强占生产进程（实查 `data/states/tiandao_system.pid` pid=8596，2026-10-20 11:58:09 boot，看门狗拉起新进程；全程只读观察，不干预运行中进程；改动落盘生效于下次 boot）
> **提交纪律**：git diff --stat 预查 working tree 他线未提交改动（18 文件 M + 大量 ??）——显式路径 add 仅本线文档+索引——提交前核暂存区（P815/P748 教训）
> **编号冲突记录**：`allocate_p_number.py --next` 返回 820（执行前实查，P819 已用），索引 P820 零命中，按闸门采用
> **生成模型**：豆包（模型版本不可见——诚实标注，不编造）
> **AI 代理标识**：本文件由 AI 助手代笔，基于源码/日志实查 + 隔离探针输出生成

---

## 一、背景（P817 判定 + 开关——本任务翻）

- **P817 已判定**：snapshot_fit 与 utility 是**正交两轴**，非同轴二选一。
  - snapshot_fit = `LatentPrior` 矩目标（P769 实证达平台，保持不动）。
  - utility = 通用标量 MSE target（`brain_train_forward_mixin.py` L306-316：`train_target_mode=utility` → `UtilitySignal.recent_mean()` → `t_val` 动态化）。
  - p817 kill switch（`unified_training.yaml` L373-375）：`utility_target_enabled: false`（默认关）+ `utility_target_components: []`（空=无组件被强制 utility）。
- **P817 判定的启用前提**："boot 后 UtilitySignal 池有真实记录可翻 `p817.utility_target_enabled=true` 并指定组件"——β·Utility 生产生效前提=池有真实记录。
- **本任务** = β·Utility 生产启用（P817 开关翻）。用户已拍板"依次执行"，但同时预设诚实边界①："池无真实记录→启用无意义如实标注（t_val 无源——等待池填充——不强行翻开关）"。

---

## 二、任务1：核实生产 UtilitySignal 池真实记录现状（只读观察）

### 2.1 生产进程与时间窗

| 项 | 实查值 | 证据 |
|---|---|---|
| 生产 pid | **8596** | `data/states/tiandao_system.pid` = `{"pid": 8596, "create_time": 1792468625.471526}` |
| boot 时刻 | **2026-10-20 11:58:09** | `logs/tiandao.log`：`[P561] 单例装配: utility_signal（UtilitySignal）` |
| 观察窗长度 | **~6 分钟**（11:58:09 → 12:04 探针时刻） | 日志时间戳 |
| UtilitySignal 单例 | 已装配 | 11:58:09 日志行（仅装配≠有记录） |

### 2.2 上游信号源调用链实查（record 的唯一入口）

UtilitySignal.record 本身不打日志（失败时才 `logger.debug`），故只能从上游调用点的日志痕迹反推是否被触发。

| 信号源 | 代码位置 | boot 后日志痕迹 | 判定 |
|---|---|---|---|
| **consistency**（自听一致） | `experience_recorder.py` L122 | 11:58:20 注册 `experience_recorder -> ExperienceRecorder`，**之后无任何 capture 调用日志** | **静默**——需语音输出闭环触发，日志全程仅虚拟 audio 采集（`采集状态 cam0: ... audio=502`），无语音输出 |
| **hallucination**（幻觉 verdict） | `experience_recorder.py` L126-128 | `hallucination_evaluator` 12:03:41 才激活（boot 后 5.5 分钟），激活后**无 verdict 产出日志** | **未触发**——评估器刚激活，KG=35 实体/0 三元组，无语言生成可评 |
| **task_success** | `reflection_loop.py` L212 | 11:58:46 `ReflectionLoop: 反思闭环激活: 抑制 600s, 缓冲 200 条` | **抑制期**——600s=10 分钟抑制窗，boot 才 ~6 分钟，**未到首次反思触发点** |
| **action_outcome** | `action_loopback.py` L296/L312 | 11:58:08 `ActionLoopback: 动作闭环激活: backend=physical`，**之后无 outcome 记录日志** | **静默**——动作闭环激活但无真实动作执行（视觉帧为虚拟 dshow0，`检测 0 框 frames=9600`） |
| **tool_outcome** | `tool_trajectory_recorder.py` L126 | 11:58:20 注册，MCP 网关仅 4 内部工具，**无工具调用日志** | **静默** |

### 2.3 历史 health 快照旁证

`logs/health_history/` 最近 3 个快照（11:57:08 / 10:54:05 / 09:49:30，均为 pid=8596 boot 前的上一进程）grep `utility|records|history_len|recent_mean` **零命中**——`health_report_mixin.py` L86-92 虽会聚合 `UtilitySignal.stats()`，但历史快照里该字段缺失，说明上一进程生命周期内池从未被 health report 观测到非零 records。

### 2.4 判定结论

**生产池当前无真实记录（证据充分）：**

1. boot 仅 ~6 分钟，ReflectionLoop 仍在 600s 抑制期（task_success 源未解锁）。
2. consistency/hallucination 源需语音输出闭环，生产日志全程仅虚拟 camera/audio 采集，无语音输出事件。
3. action_outcome 源需真实动作执行，当前视觉帧为虚拟 dshow0 检测 0 框。
4. tool_outcome 源无工具调用。
5. 历史 health 快照（上一进程）utility 字段零命中，旁证池长期馈入未坐实。
6. P817 文档 L58 自述："P812 观察窗生产 batch 退化（仅 `['system_state','system_z']`），UtilitySignal 池在该窗口的真实馈入未坐实"。

**→ 按用户诚实边界①：池无真实记录 → 启用无意义（t_val 无源）→ 不强行翻开关，等待池填充。**

---

## 三、任务2：启用决策（池空如实分支——不翻开关）

### 3.1 决策：保持 `utility_target_enabled: false`（配置零改动）

| 项 | 决策 | 理由 |
|---|---|---|
| `utility_target_enabled` | **保持 false**（不翻真） | 池无真实记录，翻真后 `UtilitySignal.recent_mean()` 返回 None，`brain_train_forward_mixin.py` L313 判空回退常数 0.5——**零收益**，徒增生产训练行为改变风险 |
| `utility_target_components` | **保持 []**（空列表） | P817 L45 实查"当前无组件 spec 设为 utility"；`brain_trainable_components.yaml` 里物理引擎=`action_outcome`（L275）、另有组件=`input_norm`（L564），**无组件证据指定为 utility 目标对象**。不编造组件 id。 |

### 3.2 探针验证 t_val 动态化机制（P297 隔离——`tmp/p820_probe.py` 不提交）

独立进程内实例化 `UtilitySignal`（不碰生产 pid=8596 内存单例），5 断言全过 `PROBE_OK`：

| 断言 | 结果 | 数值证据 |
|---|---|---|
| A1 空池 `recent_mean=None`（回退常数前置） | PASS | — |
| A2 记录 3 条 `[0.2,0.8,0.4]` → recent_mean=**0.4667**（动态≠常数 0.5） | PASS | diff=0.0333 |
| A3 再记录 1 条 1.0 → recent_mean 漂移到 **0.6000**（t_val 随记录动态化成立） | PASS | 0.4667→0.6000 |
| A4 stats 聚合 | PASS | records=4, history_len=4, by_source={test_a:2, test_b:2} |
| A5 空池回退 0.5（L313 判空）/ live 池 t_val 动态 | PASS | fallback=0.5 safe；live=0.5（record 0.3+0.7 均值=0.5，但机制上随 record 变化——见 A2/A3 漂移证据） |

**机制结论**：t_val 动态化机制本身可用（与 P817 16 断言探针互证）。**但机制可用 ≠ 生产池有记录**——生产池当前空，翻开关后 t_val 恒回退 0.5，无动态化可言。

### 3.3 生产实证（如实标注：本 boot 不热生效）

- 生产进程 pid=8596 启动于 11:58:09，**早于本线任何配置落盘**（本线配置零改动）。
- 即使本线翻真，`brain_train_forward_mixin.py` 内 `self._p817_cfg` 缓存是进程启动时读 YAML 的——**运行中进程不会重读配置文件**，故热生效不成立。
- 如实标注：**生产实际跑 utility 模式，需满足三重条件**：
  1. `p817.utility_target_enabled=true`（配置翻真）；
  2. `utility_target_components` 列表指定有证据的组件 id（待观察哪个组件的 spec 适合 utility 目标）；
  3. 下次 boot 后池有真实记录（recent_mean 非 None 且幅值稳定观察窗）。

---

## 四、任务3：诚实边界

### 4.1 训练目标行为改变影响（如实）

未来翻真后（非本线），被指定组件的训练目标将从：
- **现状**：组件按自身 spec 解析（`constant=0.5` / `input_norm` / `action_outcome`）。
- **翻真后**：`t_mode` 被 P817 挂钩强制覆盖为 `utility`，`t_val=UtilitySignal.recent_mean()`（0-1 动态标量）→ `F.mse_loss(out, full_like(out, t_val))`。

**风险**：t_val 随环境效用信号波动，组件输出被迫跟随环境效用均值——训练行为改变。池空时回退 0.5（安全），但池有记录后若 recent_mean 剧烈波动（如 0.1↔0.9），组件 target 抖动可能导致训练不稳定。**翻真前须观察池 recent_mean 幅值稳定窗（建议 ≥50 条记录、滑动窗标准差 <0.1）再拍板**。

### 4.2 回滚（kill switch——如实）

- 回滚 = 把 `unified_training.yaml` L374 `utility_target_enabled` 改回 `false`（纯配置，无需改代码）。
- 当前本线未翻真，回滚路径=下次 boot 前若池仍无记录，保持 false 即可。
- 配置化 kill switch 语义与 P817 一致：false=零行为回归（组件按自身 spec 解析）。

### 4.3 下次翻开关的前置条件（交回拍板）

| 条件 | 当前状态 | 达标判定 |
|---|---|---|
| ① 池有真实记录（records > 0，且 by_source 至少 2 个源） | ❌ 无 | 等 ReflectionLoop 600s 抑制窗过后 + 语音输出闭环跑通 + 真实动作执行 |
| ② recent_mean 幅值稳定（滑动窗 std < 0.1） | ❌ 未观测 | 需池 ≥50 条记录后观察 |
| ③ 组件列表有证据指定（哪个组件 spec 适合 utility） | ❌ 无组件 spec=utility | 需观察哪个组件当前 target 与环境效用相关性最高 |
| ④ 下次 boot 后生效 | ❌ 当前 boot 不热生效 | 配置落盘后看门狗重启进程即生效 |

---

## 五、问题修正记录

1. **任务原述"β·Utility 生产启用（开关翻）"预设翻真**——实查池无真实记录后，按用户诚实边界①走"不强行翻"分支。这不是任务未执行，而是执行了用户预设的诚实分支（"池无记录→启用无意义如实标注"）。
2. **探针 A5 初版闭包绑定 bug**：`t_val_utility` 闭包引用旧 us 对象，reset_instance 后未指向新 instance，导致 A5 打印 `0.6/0.5667` 而非 `0.5/0.5`，PROBE_FAIL。修正：显式传 pool 参数给 `t_val_utility(pool)`，重跑 PROBE_OK。机制结论不受影响。
3. **git diff --stat 预查**：working tree 有 18 文件 M + 大量 ??（他线未提交改动：sandbox.py/fusion_weight.py/cerebellum_predictor/quantum_neuron/dashboard.py 等），本线仅显式 add 文档+索引两个文件，不混入他线改动（P815/P748 教训）。

---

## 六、改动清单

| 文件 | 改动 |
|---|---|
| `docs/validation/P820_βUtility生产启用.md` | **新增**（本文件） |
| `docs/validation/_P系列专项文档统一索引.md` | **追加 P820 行**（仿 P819 格式） |
| `configs/services/training/unified/unified_training.yaml` | **零改动**（保持 `utility_target_enabled: false`，按池空分支） |
| `tmp/p820_probe.py` | P297 隔离探针，**不提交** |

**生产代码/配置零改动**——本线为"池空如实观察 + 机制探针互证 + 下次翻开关前置条件登记"，不强行翻生产训练行为。

---

## 七、锁纪律

- 不杀不强占生产进程 pid=8596（2026-10-20 11:58:09 boot），全程只读观察日志/pid 文件/health 快照。
- 本线零生产配置改动，故无"改动落盘下次 boot 生效"问题——生产进程行为完全不变。
- 探针在独立 Python 进程内实例化 UtilitySignal，不 attach 生产进程内存单例。

---

## 八、编号冲突记录

`allocate_p_number.py --next` 返回 **820**（执行前实查，P819 已用），索引 P820 零命中（当前最高 P819），按闸门采用。

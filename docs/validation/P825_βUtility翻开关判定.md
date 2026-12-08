# P825 β·Utility 翻开关判定（阶段二——四前置条件逐项复核——池空如实分支续）

> **核查/实施日期**：2026-10-20
> **性质**：P820 判定收口后续——P820 后生产又跑多轮（pid=32072，boot 14:02:09，观察窗 ~30 分钟，是 P820 观察窗 ~6 分钟的 5 倍），重新逐项复核四前置条件，按证据决定是否翻 `p817.utility_target_enabled=true`。**本线走"池空如实分支"续——不强行翻开关**（用户诚实边界①预设分支，P820 教训固化）。
> **前置**：P817（snapshot_fit 与 utility 正交两轴判定 + kill switch 暴露 + 16 断言探针）/ P820（β·Utility 生产启用——池空如实分支，pid=8596 boot 11:58:09 观察窗 ~6 分钟池空）/ P811（β·Utility 机制=target 值驱动 brain_train_forward_mixin.py L306-316）/ P815（生产 batch 键补全）
> **锁纪律**：不杀不强占生产进程（实查 `data/states/tiandao_system.pid` pid=32072，2026-10-20 14:02:09 boot，`Get-Process -Id 32072` 存活 ProcessName=python；全程只读观察日志/pid 文件/持久化文件，不干预运行中进程；改动落盘生效于下次 boot）
> **提交纪律**：git diff --stat 预查 working tree 他线未提交改动（20 文件 M + 大量 ??——他线：P768/P714/sandbox.py/fusion_weight.py/cerebellum_predictor/quantum_neuron/dashboard.py/mobile_governance 等）——显式路径 add 仅本线文档+索引——提交前核暂存区（P815/P748/P820 教训）
> **编号冲突记录**：`allocate_p_number.py --next` 返回 825（执行前实查，P824 已用），索引 P825 零命中（当前最高 P824），按闸门采用
> **生成模型**：豆包（模型版本不可见——诚实标注，不编造）
> **AI 代理标识**：本文件由 AI 助手代笔，基于源码/日志/持久化文件实查 + 隔离探针输出生成

---

## 一、背景（P820 判定 + 本任务重新判定）

- **P820 已判定**：池空不强行翻开关（pid=8596 boot 11:58:09，观察窗 ~6 分钟，五上游信号源全静默/抑制期）——机制可用（P817 16 断言 + P820 探针 5 断言双重互证）。
- **P817 已设计**：`p817:` 段（`unified_training.yaml` L373-375——`utility_target_enabled: false` kill switch 默认关——`utility_target_components: []`）——`compute_batch_loss` 挂钩缓存 `self._p817_cfg`——on+列表内→`t_mode=utility`。
- **本任务** = β·Utility 翻开关判定（四前置条件逐项复核——P820 后生产运行多轮）。用户已拍板"依次执行"，同时预设诚实边界①："不满足→如实标注不翻（P820 教训：池空不强行翻——不为了'完成'而强行翻）"。
- **与 P820 的差异**：P820 观察窗仅 ~6 分钟（ReflectionLoop 仍在 600s 抑制期）；本线 pid=32072 boot 14:02:09，观察窗 ~30 分钟（14:02→14:32），抑制期早已过，且证据方法从"日志痕迹反推"升级为"持久化文件直接扫描"。

---

## 二、任务1：重新核实生产 UtilitySignal 池状态（五源实查）

### 2.1 生产进程与时间窗

| 项 | 实查值 | 证据 |
|---|---|---|
| 生产 pid | **32072** | `data/states/tiandao_system.pid` = `{"pid": 32072, "create_time": 1792476129.823137}` |
| boot 时刻 | **2026-10-20 14:02:09** | `Get-Process -Id 32072` StartTime=2026/10/20 14:02:09 ProcessName=python |
| 观察窗长度 | **~30 分钟**（14:02:09 → 14:32 扫描时刻） | 日志/持久化文件时间戳 |
| UtilitySignal 单例 | 已装配 | 14:03:13 日志 `[P561] 单例装配: utility_signal（UtilitySignal）`；14:03:21 `注册组件: utility_signal -> UtilitySignal`（仅装配≠有记录） |

### 2.2 UtilitySignal 池的本质约束（先讲清楚为什么不能从内存直读）

`utility_signal.py` 是**纯内存单例**：`_instance` 懒加载，`_history: List[tuple]` 进程内列表，窗口 50/上限 100 条，**不落盘**。`record()` 成功时**完全静默**（仅失败才 `logger.debug`）。故池状态无法从磁盘直接读出，只能从上游 5 个写入点的触发条件 + 其持久化旁证文件反推本 boot 是否真的调过 `record()`。

### 2.3 五源写入点触发条件实查（逐个对照本 boot 持久化证据）

| 信号源 | 代码位置 | 触发条件（精确） | 本 boot 持久化证据 | record 条数 |
|---|---|---|---|---|
| **consistency**（自听一致） | `experience_recorder.py` L121-122 | 仅当 `monitor` 是 dict 且 `monitor.get("consistent")` 非 None（True/False） | `experience_triples.jsonl` 今日 14:00+ 共 67 条，**monitor 全为 null**（`"monitor": null`）→ `consistent` 恒为 None | **0** |
| **hallucination**（幻觉 verdict） | `experience_recorder.py` L123-128 | 仅当 verdict == "reliable"（记 1.0）或 ∈ {"hallucinated","unreliable"}（记 0.0）；"not_evaluable" 不触发 | 67 条 verdict 分布：**not_evaluable=67（100%）**；reliable/hallucinated/unreliable=0。尾行原文：`"verdict": "not_evaluable", "total_claims": 0, "reason": "无可评估断言（无已知实体断言或文本过短）"` | **0** |
| **task_success**（外部任务成功） | `reflection_loop.py` L198-212 | 仅当 `category` 为空（走 `_record_success`）且 `result.env_changed` 真或 `result.vision` 非 None | `reflection_notes.jsonl` 今日 14:00+ 共 39 条，category 分布：**visual_memory=34、no_change=5**，无空 category。尾行原文：`"goal": "[visual_memory]", "action": "[visual_memory:visual] tick=34 dim=128 sum=0.000", "category": "visual_memory"` | **0** |
| **action / action_outcome** | `action_loopback.py` L296-297 / L312 | 需真实动作执行并产出 outcome/env_changed | `ActionLoopback_32072.log`：14:03:11 激活 `backend=physical`，之后 14:04:23→14:08:42+ 全部 DEBUG 行 `mss 抓屏失败(降级虚拟屏): [P608-native-gate] 禁入原生模块 'mss' (enable_native=false)`——**无真实抓屏/无真实动作 outcome** | **0** |
| **tool_outcome**（工具可验证奖励） | `tool_trajectory_recorder.py` L126 | 配置 `enabled` 真 + 有工具调用产生 observation | `data/cache/tool_trajectory.jsonl` **不存在**（文件未创建）——配置默认关/无工具调用 | **0** |

### 2.4 历史 health 快照旁证（跨 boot 池长期馈入）

`logs/health_history/` 最近 3 个快照（`1792476133.json`=14:02:13 本 boot 启动时刻 / `1792468628.json`=11:57:08 / `1792464845.json`=10:54:05）grep `utility|records|recent_mean|by_source|history_len` **零命中**——`health_report_mixin.py` L86-92 虽聚合 `UtilitySignal.stats()`，但跨多 boot 的 health 快照里该字段始终缺失，旁证池长期从未被观测到非零 records。

### 2.5 判定结论（任务1）

**生产池当前仍无真实记录（五源全 0），证据充分：**

1. experience_recorder 在跑（67 条三元组落盘），但 `monitor=null` + verdict 100% `not_evaluable` → consistency/hallucination 两源 0 触发。
2. reflection_loop 在写笔记（39 条），但全是内部 `visual_memory` tick（世界模型自维护），非外部任务成功 → task_success 源 0 触发。
3. ActionLoopback 激活但 mss 抓屏被 P608 native gate 拦（`enable_native=false`）→ 降级虚拟屏 → 无真实 env_changed → action_outcome 源 0 触发。
4. tool_trajectory.jsonl 不存在 → tool_outcome 源 0 触发。
5. 跨 boot health 快照 utility 字段零命中，旁证池长期馈入未坐实。

**根因（比 P820 更精确）**：系统在感知/在训练（P627 batch 采样 14:21 起 keys 含 `action_outcome`，P822 进化驱动回路 14:11:33 激活 pop=4 gen=0），但**喂 UtilitySignal 的五个通道全部不满足触发条件**——语言生成是乱码（"沸额许勇启《般弃泌集弃望雄…"）→ 幻觉评估器无可评估断言；自听一致 monitor 未接线；反思全是内部视觉记忆 tick；屏幕抓取被原生门控拦。

---

## 三、任务2：四前置条件逐项复核

### ① 池有真实记录（≥1 条非默认）——**不满足 ❌**

- 五源本 boot 记录数全 0（见 §2.3）。
- `recent_mean()` 必然返回 None（`utility_signal.py` L77-78：`if not self._history: return None`）。
- **如实标注：不满足。**

### ② 幅值稳定（≥50 条滑窗 std<0.1）——**不满足 ❌**

- 池当前记录数 = 0，距 50 条门槛差 50 条。
- **如实标注：记录不足（0 < 50），不满足，不凑数。** 按任务标准"若记录不足 50 条如实标注不满足"。

### ③ 指定组件证据齐备（哪些组件 spec 应为 utility）——**不满足 ❌**

实查 `configs/services/training/unified/brain_trainable_components.yaml`：

| 组件 | train_target_mode | 证据 |
|---|---|---|
| 物理引擎（physics engine） | `action_outcome`（L275，train_target=0.5） | P820 L74 已登记，本线复核一致 |
| 想象绘制（ImaginationDrawingTrainer） | `input_norm`（L564） | P820 L74 已登记，本线复核一致 |
| **任何组件 = `utility`** | **无** | 全文件 grep `train_target_mode` 仅上述两类，**无组件 spec 设为 utility** |

- `utility_target_components: []` 保持空——**不编造组件 id**（P817 L45/P820 L74 一致）。
- **如实标注：无组件证据指定为 utility 目标对象，不满足。**

### ④ utility_target_enabled 翻真后的生产影响评估——**零收益+徒增风险 ❌**

翻真后的行为链（如实推演）：

1. `p817.utility_target_enabled=true` + 指定某组件 → `compute_batch_loss` 内该组件 `t_mode` 被 P817 挂钩强制覆盖为 `"utility"`。
2. `brain_train_forward_mixin.py` L306-316：`t_val = UtilitySignal.recent_mean()`。
3. 池空 → `recent_mean()` 返回 None → L313 判空回退常数 **0.5**（失败安全）。
4. 结果：被指定组件的训练目标从"自身 spec（constant=0.5 / input_norm / action_outcome）"被**强制改写为 utility 路径**，但 utility 路径又因池空回退到 0.5——**目标值表面换路径、数值仍 0.5，零收益**。

**风险**：
- 训练目标行为路径被改写（即使数值暂为 0.5），引入非必要的代码分支覆盖；
- 一旦池开始有记录（哪怕幅值未稳定），`t_val` 会立即跟随环境效用均值波动（0.1↔0.9），组件 target 抖动可能致训练不稳定（P820 §4.1 已预警）；
- 当前五源触发通道未打通，翻真后即使池未来有记录，也无法保证是"稳定的环境效用信号"还是"乱码文本产生的噪声 verdict"。

**回滚**：纯配置——把 L374 `utility_target_enabled` 改回 `false` 即回滚（kill switch 语义与 P817/P820 一致）。

---

## 四、任务3：判定——不翻开关（池空如实分支续）

### 4.1 决策：保持 `utility_target_enabled: false`（配置零改动）

| 项 | 决策 | 理由 |
|---|---|---|
| `utility_target_enabled` | **保持 false**（不翻真） | 四前置条件①②③全不满足，④零收益+徒增风险；翻真后 `recent_mean()=None`→回退 0.5，零动态化可言 |
| `utility_target_components` | **保持 []**（空列表） | 无组件 spec=utility，不编造组件 id |
| 配置文件 | **零改动** | `unified_training.yaml` L373-375 保持现状 |

### 4.2 探针验证 t_val 动态化机制（P297 隔离——`tmp/p825_probe.py` 不提交）

独立进程内实例化 `UtilitySignal`（不碰生产 pid=32072 内存单例），复跑核心断言，与 P817/P820 互证：

| 断言 | 结果 | 数值证据 |
|---|---|---|
| A1 空池 `recent_mean=None`（生产现状） | PASS | `len(_history)=0` → None |
| A2 记录 3 条 `[0.2,0.8,0.4]` → recent_mean=0.4667 | PASS | diff≠常数 0.5 |
| A3 再记录 1.0 → recent_mean 漂移到 0.6000 | PASS | 0.4667→0.6000 |
| A4 stats 聚合（records/by_source/history_len） | PASS | 与 utility_signal.py L99-108 一致 |
| A5 空池回退 0.5（L313 判空） | PASS | fallback=0.5 safe |

**机制结论**：t_val 动态化机制本身可用（与 P817 16 断言 + P820 5 断言三重互证）。**但机制可用 ≠ 生产池有记录**——生产池当前 0 记录，翻开关后 t_val 恒回退 0.5，无动态化可言。

### 4.3 下次翻开关的充要条件（交回拍板）

| 条件 | 当前状态 | 达标判定 | 解锁路径 |
|---|---|---|---|
| ① 池有真实记录（≥1，by_source ≥1 源） | ❌ 0 记录 | 等五源通道打通 | 语言生成从乱码→可评估文本（幻觉 verdict 非 not_evaluable）；自听一致 monitor 接线；反思产出外部 task_success；mss 抓屏放行或虚拟屏产出真实 env_changed；工具调用产生 observation |
| ② recent_mean 幅值稳定（≥50 条滑窗 std<0.1） | ❌ 0 < 50 | 需池先有记录再观察 | 池累积 ≥50 条后实测滑窗标准差 |
| ③ 组件列表有证据指定 | ❌ 无组件 spec=utility | 需观察哪个组件 target 与环境效用相关性最高 | 观察期结束后据实选组件 id |
| ④ 下次 boot 后生效 | ❌ 当前 boot 不热生效 | 配置落盘后看门狗重启进程即生效 | `self._p817_cfg` 进程启动时读 YAML，运行中进程不重读 |

---

## 五、问题修正记录

1. **任务原述"翻开关判定"预设翻真**——实查五源全 0 记录后，按用户诚实边界①走"不强行翻"分支。这不是任务未执行，而是执行了用户预设的诚实分支（"不满足→如实标注不翻——不为了'完成'而强行翻"）。
2. **配置路径修正**：任务原述 `configs/services/training/unified_training.yaml` 实际不存在；实查为 `configs/services/training/unified/unified_training.yaml`（L373-375）。已按实际路径核对，配置现状 `utility_target_enabled: false` 与任务描述一致。
3. **证据方法升级**：P820 仅靠日志痕迹反推（观察窗 6 分钟）；本线升级为直接扫描持久化文件（`experience_triples.jsonl` 67 条 / `reflection_notes.jsonl` 39 条逐行统计 verdict/category 分布），证据强度更高。
4. **git diff --stat 预查**：working tree 有 20 文件 M + 大量 ??（他线未提交改动：P768/P714/sandbox.py/fusion_weight.py/cerebellum_predictor/quantum_neuron/dashboard.py/mobile_governance 等），本线仅显式 add 文档+索引两个文件，不混入他线改动（P815/P748/P820 教训）。

---

## 六、改动清单

| 文件 | 改动 |
|---|---|
| `docs/validation/P825_βUtility翻开关判定.md` | **新增**（本文件） |
| `docs/validation/_P系列专项文档统一索引.md` | **追加 P825 行**（仿 P824 格式） |
| `configs/services/training/unified/unified_training.yaml` | **零改动**（保持 `utility_target_enabled: false`，按池空分支） |
| `tmp/p825_probe.py` | P297 隔离探针，**不提交** |

**生产代码/配置零改动**——本线为"池空如实复核（观察窗 5 倍于 P820 + 文件直扫）+ 机制探针三重互证 + 下次翻开关充要条件登记"，不强行翻生产训练行为。

---

## 七、锁纪律

- 不杀不强占生产进程 pid=32072（2026-10-20 14:02:09 boot，`Get-Process` 存活），全程只读观察日志/pid 文件/持久化文件/health 快照。
- 本线零生产配置改动，故无"改动落盘下次 boot 生效"问题——生产进程行为完全不变。
- 探针在独立 Python 进程内实例化 UtilitySignal，不 attach 生产进程内存单例。

---

## 八、编号冲突记录

`allocate_p_number.py --next` 返回 **825**（执行前实查，P824 已用），索引 P825 零命中（当前最高 P824），按闸门采用。

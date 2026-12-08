# P827 max_steps=5 根因核查（阶段一——只读核查+方案设计——不擅自改生产）

> **编号**：P827（`allocate_p_number.py --next` 返回 827，P826 已用——P826 双号并存见编号冲突记录）
> **日期**：2026-10-20
> **性质**：只读核查+方案设计——零 .py 行为变化，零配置改动，零生产干预
> **前置**：P824（进化驱动回路生产首代实证——发现 R0001 run max_steps=5 远低于 epoch 阈值 50 步）
> **锁纪律**：生产锁 `data/states/tiandao_system.pid` pid=32072——**不杀不强占生产进程**（看门狗自管理），全程只读观察日志/配置/代码，不手动重启
> **生成模型**：豆包（模型版本不可见——诚实标注，不编造）
> **AI 代理标识**：本文件由 AI 助手代笔，基于生产日志/配置文件/代码实读生成
> **诚实边界**：只读核查+方案设计——**不擅自改生产配置**，修正方案交回拍板

---

## 〇、背景（P824 实证窗口隐患）

P824 发现：R0001 run **max_steps=5**（14:09:05 日志）——远低于 epoch 阈值 50 步（`(global_step+1)%50==0`）——**_p822_on_epoch_end 钩子从未被调用——gen 停在 0——首代未发生**。

**关键疑点**：若 max_steps=5 是生产常态（看门狗拉起参数/生产配置）——_p822_on_epoch_end 钩子永远不触发——P824 实证窗口永远等不到——进化驱动生产永远不生效。

本任务 = max_steps=5 根因核查（**只读+方案设计——交回拍板不擅自改**）：
1. 核查 max_steps=5 从哪来（生产配置/看门狗/R0001 run 定义）
2. 判定是常态还是异常
3. 设计修正方案（三选一评估+推荐——交回拍板）
4. 诚实边界：只读核查+方案——不擅自改生产配置

---

## 一、任务1：max_steps=5 来源核查

### 1.1 配置文件实查

**`configs/services/training/unified/train_infer_loop.yaml:380-385`**：

```yaml
autonomous_trigger:
  enabled: true
  interval_s: 60
  min_buffer_samples: 32
  max_steps_per_trigger: 5
  reason: auto_data_gate
```

**定位**：`max_steps_per_trigger: 5` 是**配置文件写死的参数**，位于 `autonomous_trigger` 段——autonomous 自主触发每轮跑的最大步数。

### 1.2 代码实查

**`src/common/L4_0_engines/training/loop/train_inference_loop_engine.py:274-324`**：

```python
cfg = self.config.get("autonomous_trigger", {}) or {}
# ...
min_n = int(cfg.get("min_buffer_samples", 32))
max_steps = int(cfg.get("max_steps_per_trigger", 5))   # L284：默认值也是 5
# ...
logger.info("[P646] 触发 run_id=%s source=autonomous reason=%s buf_writes=%d max_steps=%d"
            % (_rid, _reason, n, max_steps))            # L322：日志明写 max_steps
for _ in range(max_steps):
    system.unified_train_step()                          # L326：跑 max_steps 步
```

**定位**：
- 配置项名 = `max_steps_per_trigger`
- 代码默认值 = 5（配置缺省时兜底）
- 日志输出 = `[P646] 触发 run_id=R0001 ... max_steps=5`

### 1.3 日志序列实查（常态 vs 异常判定）

`logs/tiandao.log` 实查命中：

```
2026-10-20 14:09:05 [P646] 触发 run_id=R0001 source=autonomous reason=auto_data_gate buf_writes=36 max_steps=5
2026-10-20 14:26:08 [P622] 自主触发完成: run_id=R0001 steps=5 duration=1023.40s
2026-10-20 14:27:08 [P646] 触发 run_id=R0002 source=autonomous reason=auto_data_gate buf_writes=171 max_steps=5
2026-10-20 14:38:47 [P622] 自主触发完成: run_id=R0002 steps=5 duration=698.97s
2026-10-20 14:39:47 [P646] 触发 run_id=R0003 source=autonomous reason=auto_data_gate buf_writes=265 max_steps=5
2026-10-20 14:51:04 [P622] 自主触发完成: run_id=R0003 steps=5 duration=677.03s
2026-10-20 14:52:04 [P646] 触发 run_id=R0004 source=autonomous reason=auto_data_gate buf_writes=357 max_steps=5
```

**判定：是常态**——R0001/R0002/R0003/R0004 连续 4 次 autonomous trigger 全部 max_steps=5，无一次例外。这不是单次异常 run，是生产配置写死的行为。

### 1.4 看门狗拉起命令实查

**实查结论**：max_steps=5 **不是看门狗命令行参数**，而是**配置文件 `autonomous_trigger.max_steps_per_trigger` 读取的值**。看门狗只负责拉起 `tiandao` 主进程，进程内 autonomous tick 每 60 秒轮询数据门，过门后按配置跑 max_steps_per_trigger 步。

### 1.5 R0001 run 定义实查

R0001 不是预先定义的 run，而是**类属性 `_P646_RUN_SEQ` 自增序列**：

```python
# train_inference_loop_engine.py:260-261
_P646_RUN_SEQ = [0]
# L314-315
self._P646_RUN_SEQ[0] += 1
_rid = "R%04d" % self._P646_RUN_SEQ[0]
```

每次 autonomous_tick 过门触发时自增，格式 `R0001` / `R0002` / ...——**run_id 只是日志标签，不重置引擎内部 global_step**。

---

## 二、任务2：判定——隐患坐实 or 排除

### 2.1 global_step 是否跨 run 累计（关键修正）

P824 §2.3 说"5 步远不到 50 步 epoch 末 → _p822_on_epoch_end 钩子从未被调用"——**观察时刻成立，但"永远等不到"不准确**。

**实查代码**：

`src/common/L3_0_base/mixins/trainer/strategy_unified_step.py:357-361`：

```python
if self._global_step % 50 == 0:
    epoch_steps = self._get_epoch_steps()
    self._persist_training_outputs(
        loss_val,
        push_generation=bool(epoch_steps and self._global_step % epoch_steps == 0))
```

**关键事实**：
- `self._global_step` 是**引擎实例属性**——引擎是单例，跨 run 存活
- `run_id`（R0001/R0002/...）只是日志标签，**不重置 `_global_step`**
- 每次 `unified_train_step()` 调用都会 `self._global_step += 1`（在别处）

### 2.2 epoch 阈值实查

**`configs/services/training/unified/unified_training.yaml:773-776`**：

```yaml
phases:
  - name: phase_0
    steps_per_epoch: 50    # L776：第一个 phase epoch=50 步
```

**`whole_brain_misc_mixin.py:89-98`**：

```python
def _get_epoch_steps(self) -> int:
    for p in self._phase_cfg:
        if isinstance(p, dict) and p.get("name") == self._current_phase:
            return int(p.get("steps_per_epoch", 100) or 100)
    return 100
```

**判定**：当前 phase = phase_0，`steps_per_epoch=50`——epoch 末 = `global_step % 50 == 0`。

### 2.3 当前 global_step 实际值推算

| 时间点 | 事件 | 累计 unified 步 |
|--------|------|----------------|
| 14:02:09 | 生产 boot（pid=32072 启动） | 0 |
| 14:09:05 | R0001 触发 | 0（bootstrap 阶段不算 unified_train_step） |
| 14:26:08 | R0001 完成 steps=5 | 5 |
| 14:38:47 | R0002 完成 steps=5 | 10 |
| 14:51:04 | R0003 完成 steps=5 | 15 |
| 14:52:04 | R0004 触发 | 15 |
| 15:00:45 | 本核查时刻 | **约 17-18**（R0004 跑了 8.7 分钟，按每步 3 分钟约 2-3 步） |

### 2.4 隐患判定（修正版）

| P824 原判断 | 本核查修正 | 依据 |
|-------------|-----------|------|
| "max_steps=5 远不到 50 步 epoch 末" | ✅ 观察时刻成立（14:25 时 global_step≈5） | 日志实查 |
| "_p822_on_epoch_end 钩子从未被调用" | ✅ 当前确实未调用（global_step≈18 < 50） | 代码实查 |
| "P824 实证窗口永远等不到" | ⚠️ **不准确**——global_step 跨 run 累计，不是每次 boot 重置 | 代码实查：`self._global_step` 引擎实例属性 |

**修正后判定**：
- **不是"永远不触发"**——global_step 跨 run 累计，只是慢
- **但触发极慢**：每步约 3 分钟（R0001 5 步 = 17 分钟），50 步 epoch 需要约 **2.5 小时**
- pop_size=4 个 epoch = 10 小时才能第一次 select_and_evolve = gen+1
- **隐患坐实（修正版）**：进化驱动回路在生产节奏下**触发周期被拉长到小时级**，实证窗口不是"永远等不到"，而是"等 2.5 小时第一次 epoch 末信号，等 10 小时第一次世代推进"

---

## 三、任务3：修正方案（三选一评估+推荐——交回拍板）

### 方案A：配置改 50+（max_steps_per_trigger 调高与 epoch 阈值匹配）

**做法**：`train_infer_loop.yaml:384` `max_steps_per_trigger: 5` → `50`（或更大）。

**优点**：
- 简单直接，改一行配置
- 与 epoch 阈值（50 步）匹配，每次 trigger 跑满一个 epoch

**缺点**：
- **每步耗时极长**：R0001 跑 5 步用了 1023 秒（17 分钟）= 每步约 3.4 分钟
- 跑 50 步 = 50 × 3.4 = **170 分钟 ≈ 2.8 小时**
- `interval_s: 60` 秒 tick 每 60 秒轮询一次数据门——数据门每 12 分钟就开一次（buf_writes 从 36→171→265→357，约 90 次/12 分钟）
- 2.8 小时的 trigger 会导致后续 tick 全部 `busy_skipped`（`_train_lock.acquire(blocking=False)` 失败）
- **结果**：不是"每次 trigger 跑 50 步"，而是"跑一次 50 步后，接下来 2.5 小时全部 busy_skipped"

**评估**：❌ **不现实**——每步太慢导致配置改大后 trigger 堆叠/抢锁失败，反而降低训练吞吐。

### 方案B：钩子触发阈值调低与 max_steps 匹配（epoch 判定降为 ≤5）

**做法**：`unified_training.yaml:776` `steps_per_epoch: 50` → `5`（或更小），使 epoch 末阈值与每次 trigger 的 5 步对齐。

**优点**：
- 快速触发进化回路——每次 trigger 结束时 epoch 末信号到，`_p822_on_epoch_end` 立即调用
- P822 接线是否真的工作，**在 12 分钟内可观察**（不用等 2.5 小时）
- 短期验证友好

**缺点**：
- **统计意义不足**：5 步的 loss 噪声极大，set_fitness 可能被噪声主导，进化方向跑偏
- **与 P822 探针语义冲突**：P297 探针设计是 8 epoch 2 代闭环（合成 toy oracle），每 epoch 有足够样本评估候选；生产每 epoch 只有 5 步真实数据，评估置信度低
- **kill switch 误触发风险**：loss 波动大可能触发边界防护自动停用回退基线

**评估**：⚠️ **短期验证可行，长期生产不合适**——适合"先验证 P822 接线在生产是否真的跑通"，不适合"长期生产进化节奏"。

### 方案C：按 run 累计步数而非单 run 计数（跨 run 累计 global_step）

**做法**：确保 global_step 跨 run 累计，不被 boot/重启重置。

**实查结论**：**这已经是现状**——`self._global_step` 是引擎实例属性，跨 run 存活，run_id 只是日志标签不重置。

**真正的问题**：不是 global_step 重置，而是**每步太慢**（3.4 分钟/步）导致累计到 50 步需要 2.5 小时。

**评估**：✅ **无需修改代码**——方案C 已经是现状。真正的瓶颈是单步耗时，不是计数方式。

### 推荐（交回拍板）

**短期推荐：方案B 微调（epoch_steps 从 50 降到 10）**

理由：
1. 先验证 P822 接线在生产是否真的跑通——10 步 = 约 35 分钟触发一次 set_fitness，pop_size=4 个 epoch = 2.3 小时第一次 gen+1（可观察时间窗内）
2. 比降到 5 步更稳（10 步 loss 统计比 5 步好一点）
3. 配置改动极小（`steps_per_epoch: 50` → `10`），可回退

**长期建议**：
- 等生产数据稳定后，根据 loss 统计置信度调整 epoch_steps（建议 20-50 区间）
- 真正的吞吐瓶颈是单步耗时（3.4 分钟/步）——这是组件数量多（92 个组件 train_step）+ 每步前向/反向开销大的结果，不属于本任务范围

**不推荐**：
- 方案A（max_steps_per_trigger 改 50）——每步太慢导致 trigger 堆叠
- 方案C——已经是现状，无需改动

---

## 四、任务4：诚实边界

1. **只读核查+方案设计——不擅自改生产配置**：本任务全程零配置改动、零代码改动、零生产干预。`train_infer_loop.yaml` / `unified_training.yaml` 均未修改。修正方案交回拍板，由用户决定是否执行。

2. **常态/异常判定如实**：日志序列实查 R0001-R0004 连续 4 次 max_steps=5——是配置写死的常态，不是单次异常。

3. **三选一评估如实**：
   - 方案A：不现实（每步太慢导致 trigger 堆叠）
   - 方案B：短期验证可行，长期统计意义不足
   - 方案C：已经是现状，无需改动
   - 推荐：短期方案B 微调（epoch_steps 50→10），长期根据 loss 置信度调整

4. **P824 判断修正如实记录**：P824 说"永远等不到"不准确——global_step 跨 run 累计，只是慢（2.5 小时第一次 epoch 末，10 小时第一次 gen+1）。隐患坐实（修正版）：不是"永远不触发"，而是"触发周期被拉长到小时级"。

5. **提交纪律**：git diff --stat 预查（working tree 他线 21 文件 M + 大量 ??，含 sandbox.py/fusion_weight/cerebellum_predictor/quantum_neuron/dashboard.py/train_infer_loop.yaml 等他线改动）——显式路径 add 仅本线 P827 文档 + 索引登记，绝不 `git add .`（P815/P748 教训固化）。

---

## 五、问题修正记录

| 现象 | 处置 |
|------|------|
| P824 §2.3 说"5 步远不到 50 步 epoch 末 → 钩子从未被调用"——观察时刻成立，但"永远等不到"需修正 | 实查 `strategy_unified_step.py:357` `self._global_step` 是引擎实例属性，跨 run 累计——修正为"触发极慢（2.5 小时第一次 epoch 末），不是永远不触发" |
| 任务原述"看门狗拉起命令（实查——启动参数）" | 实查结论：max_steps=5 不是看门狗命令行参数，而是配置文件 `autonomous_trigger.max_steps_per_trigger` 读取的值——看门狗只拉起主进程，进程内 autonomous tick 按配置跑步 |
| 任务原述"R0001 run 定义（日志/代码——实查）" | 实查：R0001 不是预先定义的 run，是类属性 `_P646_RUN_SEQ` 自增序列——run_id 只是日志标签，不重置引擎 global_step |
| working tree 预查他线 21 文件 M + 大量 ??（含 train_infer_loop.yaml 本身被他线 M） | 提交纪律：显式路径 add 仅本线 P827 文档 + 索引，提交前 `git diff --cached --stat` 核实暂存区只含本线 2 文件——**注意 train_infer_loop.yaml 有他线改动，本任务不 add 该文件** |

---

## 六、改动清单

| 文件 | 改动类型 |
|------|----------|
| `docs/validation/P827_maxSteps根因核查.md` | 本线新建 |
| `docs/validation/_P系列专项文档统一索引.md` | 登记 P827 行（格式仿 P826） |

**零生产代码改动、零配置改动、零生产干预。**

---

## 七、编号冲突记录

`allocate_p_number.py --next` 返回 827（执行前实查 P826 已用——P826 双号并存：`P826_P821B生产落地前置.md` + `P826_手机端系统治理接口层.md`，按存量撞号规则不改名）；索引 `Select-String P827` 零命中（最高 P826），按闸门采用 P827。

---

## 八、索引登记

（见 `_P系列专项文档统一索引.md` P827 行）

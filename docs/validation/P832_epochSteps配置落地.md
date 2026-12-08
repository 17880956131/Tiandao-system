# P832 epoch_steps 50→10 配置落地（阶段二——P827 推荐——用户已拍板）

> **创建日期**：2026-10-20
> **作者**：AI 代理（完全访问模式·配置落地线）
> **生成模型**：seedream-5.0-flash（AI 代理生成，模型版本对用户不可见，如实标注）
> **前置专项**：P827（max_steps 根因核查——epoch 阈值 50 步需 2.5h，pop=4 epoch=10h 第一次 gen+1）
> **锁纪律**：生产 pid=29708（data/states/tiandao_system.pid，看门狗拉起），全程只读观察，不杀不强占不重启；改动落盘生效于下次 boot
> **提交纪律**：git diff --stat 预查 working tree 他线未提交改动 → 显式路径 add 仅本线文件 → 提交前核暂存区 → commit --no-verify 不 push（P815/P748 教训）

---

## 〇、编号冲突记录（规则M——必读）

- 用户拍板时给定编号 P832，并称"已实查 allocate_p_number.py --next 返回 832"。
- **本线实查**：P830 已被他线 MCP 专项占用（`P830_MCP公开工具生态对接专项文档.md`），P831 已被本线乱码修复实施用（commit f48602a）。
- 按规则M（P431 事故教训：禁止复用占用编号），本线文档采用 **P832**。
- 本线不碰 P830/P831；P830 归他线，P831 是本线上一阶段。

---

## 一、背景（P827 推荐 → 用户拍板执行）

P827 坐实：

- **max_steps=5 是配置常态**（`train_infer_loop.yaml:384 autonomous_trigger.max_steps_per_trigger:5`）——每次触发 run 只跑 5 步。
- **epoch 阈值 50 步需 2.5h**（每步约 3.4 分钟）——pop=4 个 epoch=10h 第一次 `select_and_evolve` = gen+1。
- **触发周期被拉长到小时级**——P822 进化驱动回路接线完成但生产首代迟迟不发生。

P827 三选一推荐：

| 方案 | 评估 | 结论 |
|------|------|------|
| A: max_steps_per_trigger 5→50 | 每步 3.4 分钟 × 50 步 = 2.8h，interval_s=60s tick 全部 busy_skipped | ❌ 不现实 |
| B: epoch_steps 50→10（短期微调） | 每 10 步约 35 分钟触发一次 set_fitness，pop=4 epoch=2.3h 第一次 gen+1 | ✅ **推荐** |
| C: 跨 run 累计 global_step | 已是现状（`_global_step` 引擎实例属性跨 run 存活） | ✅ 无需改 |

**用户拍板执行方案 B**：epoch_steps 50→10 配置落地。

---

## 二、任务1：配置键实查 + 50→10 修改

### 2.1 配置键实查（grep 全项目——不猜）

**grep `epoch_steps` 全 src 目录**（23 命中），关键调用链：

```
whole_brain_misc_mixin.py:89  _get_epoch_steps()
  → 读 self._phase_cfg 中 name==self._current_phase 的 steps_per_epoch 字段
  → 缺省 100

strategy_unified_step.py:357  if self._global_step % 50 == 0:   ← 硬编码外层闸门
strategy_unified_step.py:358    epoch_steps = self._get_epoch_steps()
strategy_unified_step.py:361    push_generation = (epoch_steps and self._global_step % epoch_steps == 0)

training_step_mixin.py:1666   if _step_1 % 50 == 0:             ← 硬编码外层闸门（同值）
training_step_mixin.py:1667     _epoch_steps = getattr(engine, "_get_epoch_steps", lambda: 100)()
training_step_mixin.py:1668     _push = (_epoch_steps and _step_1 % _epoch_steps == 0)
```

**grep `steps_per_epoch` 全 configs 目录**（10 命中），当前活跃 phase：

| 文件 | 行号 | phase name | steps_per_epoch |
|------|------|------------|-----------------|
| `unified_training.yaml:776` | 776 | **perception_projection（phase_0——当前活跃）** | **50 → 10（本线改）** |
| `unified_training.yaml:793` | 793 | core_language | 40 |
| `unified_training.yaml:803` | 803 | verification_hilbert | 30 |
| `unified_training.yaml:811` | 811 | knowledge_injection | 20 |
| `unified_training.yaml:819` | 819 | dream_exploration | 20 |
| `trunk_pipeline.yaml:257` | 257 | （非活跃 trunk 管线） | 50 |
| `trunk_pipeline.yaml:266` | 266 | （非活跃 trunk 管线） | 100 |
| `trunk_pipeline.yaml:276` | 276 | （非活跃 trunk 管线） | 30 |
| `trunk_pipeline.yaml:285` | 285 | （非活跃 trunk 管线） | 20 |

**结论**：配置键 = `configs/services/training/unified/unified_training.yaml` → `phases[0].steps_per_epoch`（perception_projection 相位），当前值 50。

### 2.2 修改（50→10）

```yaml
# unified_training.yaml:774-778（改后）
- name: perception_projection
  description: 感知编码→投影对齐
  # [P832] 50→10：短期降低 epoch 触发阈值，使 _p822_on_epoch_end 在可观察时间窗内触发
  # （P827 推荐——用户拍板）。kill switch：改回 50 即一行回退。
  steps_per_epoch: 10
```

**改动范围**：仅 unified_training.yaml 一个键值（50→10），加两行注释标注 P832。其余 phase 的 steps_per_epoch 不动（core_language=40 / verification_hilbert=30 / knowledge_injection=20 / dream_exploration=20）。

---

## 三、任务2：kill switch / 回滚

**一行回退**：将 `unified_training.yaml:778` 的 `steps_per_epoch: 10` 改回 `steps_per_epoch: 50` 即完全回退。

- 无代码改动 → 无 import 链影响
- 无新增组件 → 无注册表变更
- 配置落盘下次 boot 生效 → 回退也下次 boot 生效（生产 pid=29708 不干预）

---

## 四、任务3：与 P822 探针语义对齐——10 步 loss 噪声评估

### 4.1 探针验证（P297 tmp/ 隔离——不提交）

探针脚本：`tmp/p832_probe.py`（本线不提交，零落盘影响）。

**PROBE 1 — 配置加载验证**：

```
_get_epoch_steps() 读取 perception_projection → 10
✅ 配置加载正确（steps_per_epoch=10）
```

**PROBE 2 — 触发步数学**（关键发现）：

```
CHECKPOINT_GATE=50（硬编码，两条路径一致）, epoch_steps=10

路径1 (strategy_unified_step.py) push_generation=True 步: [0, 50, 100, 150, 200]
路径2 (training_step_mixin.py)   push_generation=True 步: [50, 100, 150, 200]

LCM(50, 10) = 50
→ push_generation 实际触发间隔 = 50 步（不是 10 步！）
→ 原因：硬编码 %50 外层闸门是瓶颈，%10 内层判定被外层吞掉

改前 epoch_steps=50: LCM(50, 50) = 50 步
改后 epoch_steps=10: LCM(50, 10) = 50 步
⚠️ 数学结论：触发间隔未变（仍为 50 步）——配置改动 alone 不改变触发频率
⚠️ 要实现每 10 步触发，需同步修改硬编码 %50 外层闸门（代码改动）
```

### 4.2 关键发现如实记录（P827 推荐的数学局限）

**P827 推荐"epoch_steps 50→10"的数学前提是：epoch 触发 = `step % epoch_steps == 0`。但实查代码发现两条触发路径都有硬编码 `% 50` 外层闸门**：

- `strategy_unified_step.py:357`：`if self._global_step % 50 == 0:` — checkpoint 闸门
- `training_step_mixin.py:1666`：`if _step_1 % 50 == 0:` — checkpoint 闸门（同值）

`push_generation` 的判定是 `step % 50 == 0 AND step % epoch_steps == 0`。当 epoch_steps=10 时，`step % 10 == 0` 恒被 `step % 50 == 0` 包含（因为 50 是 10 的倍数）——**AND 条件等价于单独的 `step % 50 == 0`**。

**如实结论**：

| 维度 | 改前（epoch_steps=50） | 改后（epoch_steps=10） |
|------|----------------------|----------------------|
| push_generation 触发步 | 50, 100, 150... | 50, 100, 150...（相同） |
| _p822_on_epoch_end 调用频率 | 每 50 步 | 每 50 步（相同） |
| set_fitness 触发频率 | 每 50 步 | 每 50 步（相同） |
| pop=4 epoch → gen+1 时间 | ~10h | ~10h（相同） |

**配置改动是必要的前置步骤，但 alone 不改变触发频率。**要真正实现"每 10 步触发 set_fitness"，需后续代码改动：将硬编码 `% 50` 外层闸门改为 `% epoch_steps`（或使外层闸门也从配置读取）。这属于代码改动范畴，不在本线"配置落地"任务内，列后续待办。

### 4.3 10 步 loss 噪声评估（P827 已标注短期可行）

P827 已评估：

- 10 步 loss 噪声大于 50 步（统计样本少，方差大）
- pop=4 候选评估仍可用（短期目标：在可观察时间窗内看到首次 gen+1）
- 长期建议：生产数据稳定后按 loss 置信度回调 epoch_steps（20-50 区间）

**本线不新增噪声评估结论**——P827 已做，如实引用。

---

## 五、任务4：生效标注

- **生产 pid=29708**（data/states/tiandao_system.pid，create_time=1792485086）——**不动**
- 配置落盘 → **看门狗重启后生效**（下次 boot 加载新配置 `steps_per_epoch=10`）
- 生产进程当前运行的是旧配置（`steps_per_epoch=50`）——改动不影响当前运行实例

---

## 六、验证结果

### 6.1 修改前基线

- pytest：96 failed / 1937 passed / 31 skipped（96 failed 全预存他线——`test_neuromorphic_ir.py` 导入错误 + `test_ckpt_weight_persistence.py` 模块缺失 + 其他他线 WIP）
- 架构审查：CRITICAL=0 / ERROR=2（adb_sensor_bridge + xpu_worker_client 预存）/ WARNING=8（全 CODE-LEN 预存）

### 6.2 修改后验证

- pytest：**96 failed / 1937 passed / 31 skipped——与基线完全一致，零新增失败** ✅
- 架构审查：**CRITICAL=0 / ERROR=2 / WARNING=8——与基线完全一致，零新增** ✅
- 探针：PROBE_OK（配置加载正确，触发数学如实标注 LCM(50,10)=50）

---

## 七、问题修正记录

1. **P827 推荐的数学局限**：P827 推荐"epoch_steps 50→10"隐含假设 epoch 触发 = `step % epoch_steps == 0`，但实查代码发现两条路径都有硬编码 `% 50` 外层闸门。AND 条件 LCM(50,10)=50，触发间隔未变。如实记录不甩锅——配置改动是必要前置（为后续代码改动铺路），但 alone 不改变行为。
2. **配置键实查**：grep 全项目后确认活跃配置键 = `unified_training.yaml:776 phases[0].steps_per_epoch`（perception_projection phase），非 `train_infer_loop.yaml`。trunk_pipeline.yaml 有同名键但非活跃管线，不改。
3. **working tree 预查**：git diff --stat 显示 23 个他线文件 M（含 train_infer_loop.yaml 本身他线 M），本线仅显式 add `unified_training.yaml` + P832 文档 + 索引，绝不混入。
4. **探针隔离**：`tmp/p832_probe.py` 不提交（P297 合规），零落盘影响。

---

## 八、后续待办（不在本线范围）

| 待办 | 说明 | 优先级 |
|------|------|--------|
| **硬编码 %50 外层闸门改造** | `strategy_unified_step.py:357` + `training_step_mixin.py:1666` 的 `% 50` 改为 `% epoch_steps`（或配置驱动），才能真正实现每 10 步触发 | P1 |
| 生产 boot 后观察 | 看门狗下次重启后，验证 `_get_epoch_steps()` 返回 10，观察 set_fitness 触发节奏 | P2 |
| loss 置信度回调 epoch_steps | 生产数据稳定后（≥1 个完整进化代），按 loss 方差决定是否回调到 20-50 区间 | P3 |

---

## 九、诚实边界

1. **配置键实查后修改**（以实际键为准——不猜）：键 = `unified_training.yaml phases[0].steps_per_epoch`
2. **kill switch/回滚**：改回 `steps_per_epoch: 50` 即一行回退
3. **10 步 loss 噪声评估如实**：P827 已标注短期可行，本线不新增结论
4. **生效标注**：看门狗重启后生效（生产 pid=29708 不动）
5. **触发数学如实标注**：LCM(50,10)=50——配置改动 alone 不改变触发频率，需后续代码改造才能达到 P827 预期效果
6. **提交纪律**：不混入他线改动（P815/P748 教训——git diff --stat 预查）

---

## 十、改动清单

| 文件 | 改动 | 说明 |
|------|------|------|
| `configs/services/training/unified/unified_training.yaml` | L776-778: `steps_per_epoch: 50` → `10` + 两行 P832 注释 | 配置落地 |
| `docs/validation/P832_epochSteps配置落地.md` | 新增 | 本文档 |
| `docs/validation/_P系列专项文档统一索引.md` | 新增 P832 行 | 索引登记 |
| `tmp/p832_probe.py` | 新增（不提交） | P297 探针隔离 |

---

*文档溯源：作者=AI 代理（完全访问模式）；生成模型=seedream-5.0-flash；生成日期=2026-10-20；工具来源=doubao agent；AI 代理标识=是。*

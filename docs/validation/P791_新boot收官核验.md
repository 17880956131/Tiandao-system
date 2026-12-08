# P791 新 boot 重启核验（含 P790 双修复生产坐实）

> **性质**：生产 boot 只读核验——不改生产逻辑、不杀他线进程、不强占锁。
> **前序**：P790（双修复探针 18/18 PASS，生产 boot 核验待做）。
> **观察窗口**：2026-10-18 19:28 ~ 19:48（约 21 分钟）。
> **诚实边界**：坐实/未坐实严格区分，未触达项如实标注，不假装。

---

## 一、背景

P790 完成双修复，探针态 18/18 PASS，但探针加载的是修复后代码、生产进程（PID 17832）加载的是修复前代码，故生产 boot 核验挂账本线：

- **修复①**：`whole_brain_ae` 补入 `_P741_BACKFILL_TARGETS`（whole_brain_component_mixin.py:46），复用 P726 backfill——解决 P789 生产中 whole_brain_ae "未在训练装配表中共享声明休眠"、WholeBrainAE 从未实例化的根因。
- **修复②**：WeightSafety 基线有效性闸门（weight_safety_mixin.py：import math + current_loss 非有限/≤0.0 → invalid_loss_skip 不建基线不判退化；存量 0.0/nan 基线自愈 rebaseline）——解决 P789 生产中 0.0000 基线致任何正 loss 判退化、连续 3 次回滚到 step=0 死循环、step 推进被重置阻断。

本线目标：在含修复代码的新 boot 生产日志中，坐实①whole_brain_ae 进装配表、②recon_system metric 生产输出、③step 连续推进、④WeightSafety 零误触发。

---

## 二、锁状态检查（17832 状态/处理）

| 项 | 实查值 |
|----|--------|
| 旧 PID 17832 | **已让出**——不存在于进程表（P790 记录时 WS 14.3GB/CPU 63667s，现已退出） |
| PID 文件内容 | `{"pid": 57972, "create_time": 1792322855.99}`（JSON 格式，非裸数字） |
| 当前持锁进程 | PID 57972（python，19:27:35 启动，命令行 `tmp\memory_probe\probe_launcher.py start --no-browser --port 5050`，父 PID 27288） |
| 看门狗状态 | 19:09:02 ~ 19:28:02 每分钟报"主进程不存在→自动拉起"（崩溃-重启循环）；19:28 后 57972 稳定持锁，看门狗停止拉起 |
| 单实例锁有效性 | 19:35:08 PID 49924、19:43:12 PID 57100 两次重复启动均被单实例锁正确拒绝（"已有天道实例运行中 PID=57972，退出码 0"）——锁机制正常 |
| 处理 | **不杀不强占**——57972 为合法新 boot（含 P790 修复代码），只读观察，符合"他线进程存活则不杀不强占"约束 |

**结论**：17832 已让出，看门狗于 19:27:35 拉起新 boot（57972），本线未另起进程、未强占。

---

## 三、boot 重启（资源评估 + 启动进度 + P790 修复确认）

### 3.1 资源评估

| 项 | 值 |
|----|-----|
| 总内存 | 31.43 GB |
| 可用内存（本线开始时） | 17.38 GB（已用 44.7%） |
| boot 后持锁进程 WS | 1.67GB(启动) → 2.65GB → 7.0GB → 12.5GB → **18.5GB**(19:48) |
| 运行模式 | **light**（OSAL：无 GPU/RAM<8GB 分支；d_model=64，层数=1，头数=4，批大小=1，主设备=cpu） |
| LLM | DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf（CPU 加载，慢） |

### 3.2 P790 修复代码在磁盘确认（进程启动前已落盘）

- **修复①** whole_brain_component_mixin.py:46：`"whole_brain_ae",  # [P790] 柱1 全脑自编码器——P789 recon_system 未生产根因补注册`，位于 `_P741_BACKFILL_TARGETS` 列表末位（与 latent_prior/causal/imagination/differentiable_brush/pet_avatar/generative_vision 同列）。
- **修复②** weight_safety_mixin.py：L19 `import math`；L136-137 `if (not math.isfinite(cur)) or cur <= 0.0: return {"action":"none","reason":"invalid_loss_skip",...}`；L148-154 存量基线非有限/≤0 → `rebaseline` 重建。

进程 57972 启动于 19:27:35，晚于 P790 提交（18:10），故**加载的是含修复代码**。

### 3.3 boot 时间线（生产日志）

| 时间 | 事件 |
|------|------|
| 19:27:35 | probe_launcher 转发 main.py，P610 xpu-disabled guard，OSAL 初始化（light 模式） |
| 19:29:20 | SystemOrchestrator 启动，ActivityTaskScheduler 激活（降频 x4） |
| 19:31:10 | UnifiedTrainingLoop 注册 |
| **19:31:23** | **WholeBrainAE 初始化 + [P726] 配置补注册:whole_brain_ae（见第四节坐实）** |
| 19:31:30 | [P726] 配置补注册完成：7 个组件 |
| 19:31:32 | [P226] 加载标准语言模型 DeepSeek-1.5B-gguf（CPU 加载，耗时） |
| 19:33:02 | brain_train_chain：全脑组件加载完成 54 成功/2 失败（16 脑区；2 失败=onnxruntime 原生闸降级） |
| 19:38:44 | [闭环] unified_training：18/19 组件存在 |
| 19:38:47 | [Orchestrator] whole_brain 装配：2733 组件 168 脑区 |
| 19:38:50 | **[P631] 引擎未就绪，本拍跳过 reason=prewarm；[P618] tick 心跳 gate_open=False buf_writes=0 steps=0** |
| 19:41:35 | WholeBrainAE 第二次初始化（重装配阶段） |
| 19:42:14 | 训练配置加载完成：5 个阶段；[P633] 标准语言已装配跳过 #3 |
| 19:42:40 | [P363] laya_decision_bridge 实例化失败（onnxruntime 原生闸，降级） |
| 19:48:20 | 进程仍存活 WS=18.5GB/CPU=3039s，日志仍在写，但训练门未开、steps=0 |

---

## 四、坐实逐项（生产日志证据行）

### 4.1 whole_brain_ae 进装配表 —— ✅ 坐实

生产日志铁证（tiandao.log / P760_WholeBrainAE_57972.log）：

```
19:31:23 [P760.WholeBrainAE] WholeBrainAE 初始化: vision=64 text=512 matrix=256 → shared=128 | frozen=[] | real_text_source=randn
19:31:23 [WholeBrainTrainingEngine] 组件 whole_brain_ae 已注册到训练引擎
19:31:23 [WholeBrainTrainingEngine] [P726] 配置补注册: whole_brain_ae (WholeBrainAE) —— 声明组件已进训练装配
19:31:30 [WholeBrainTrainingEngine] [P726] 配置补注册完成: 7 个组件
19:41:35 [P760.WholeBrainAE] WholeBrainAE 初始化: vision=64 text=512 matrix=256 → shared=128（重装配阶段再次实例化）
```

**判定**：P789 挂账根因（whole_brain_ae "未在训练装配表中共享声明休眠"、WholeBrainAE 初始化日志零命中）**在生产中消除**——backfill 路径实际触发，WholeBrainAE 类被实例化两次（vision=64/text=512/matrix=256/shared=128，与 P790 探针同形），并注册进训练引擎。**P790 修复①生产坐实。**

### 4.2 recon_system metric 生产输出 —— ❌ 未坐实（本窗口未触达）

全日志（tiandao.log + P760_WholeBrainAE 专用日志）**零命中** `recon_system` / `enc_s` / `dec_s` / `recon_vision/text/matrix/system` 行。

**差异分析（诚实）**：
- WholeBrainAE 已实例化（4.1 坐实），但 P760 专用日志**仅有初始化行，无 train_step 输出**——即 `WholeBrainAE.train_step()` 在本观察窗口内**从未被统一训练循环调用**。
- 根因不是 P790 修复失效，而是**训练门未开**：19:38:50 `[P631] 引擎未就绪 reason=prewarm` + `gate_open=False buf_writes=0 steps=0`。light/CPU 模式下，unified_train_step 尚未进入首步（P788/P789 已证：CPU light 模式 75 组件单轮遍历 ~2.5h，step=0 本身就要走很久）。
- 即：whole_brain_ae 进了装配表（前半段修复生效），但训练循环还没走到调用它 train_step 的那一步（后半段待首步到达）。

**判定**：修复①的下游（AE 真跑起来产 recon loss）需等训练门开启、首 unified_train_step 执行后方可见。本 21 分钟窗口未到，如实记录未坐实，不假装。

### 4.3 step 连续推进（0→1→2+） —— ❌ 未坐实（仍在 prewarm/step=0 前）

全日志零命中 `step=[1-9]`、零 `unified_train_step` 进入行、零 `[P361] 跨步组件训练`。最后一次训练门相关心跳为 19:38:50 `steps=0`。

**诚实区分**：
- P790 修复②消除的是"0.0000 基线→误判退化→回滚到 step=0→死循环重置 step"的**阻断机制**；
- 本窗口 step 未推进，是因为 light/CPU 模式 prewarm 尚未完成首步（环境遍历速度约束），**不是**修复②又把 step 重置了。
- P789 记录的生产中 step=0 单轮遍历需 ~18:20 才走完；本 boot 19:27 才启动，到 19:48 仍在装配/预热属预期。

**判定**：step=1+ 连续推进未在本窗口观察到。修复②是否消除回滚阻断，需等训练循环真正跑出若干步、观察 WeightSafety tick 后才能判定（见 4.4）。

### 4.4 WeightSafety 零误触发 —— ❌ 未坐实（无 tick 可观察）

全日志零命中 `weight_safety` / `回滚` / `rollback` / `基线` / `退化` / `bad_count` / `snapshot` 行。

**诚实**：P789 生产中 WeightSafety 在首 tick 拿 0.0000 建基线、连续 3 次误回滚。本 boot 因训练门未开、无 total_loss tick，WeightSafety 闸门代码**已加载但未被执行**——既无"误触发回滚"（好迹象：P789 的 3 次回滚未重现），也无"基线=非0 正常建立"的正面证据。

**判定**：零误触发在本窗口成立（无任何回滚记录），但"基线闸门实际拦截 0.0000"的正面坐实待训练 tick 出现后补。与 P789 对照：本 boot 截至 19:48 零回滚，对比 P789 同期（16:29/16:57/17:26 三次回滚）——无回滚是积极信号，但需更多训练步数确认。

### 4.5 四键 real / backward —— 待首步（本窗口无新证据）

P788/P789 已坐实四键 real（matrix_compact/text_cls/vision_z/system_state+system_z）与 backward grads>0。本 boot 尚未进入 unified_train_step，无新的四键/grad 证据可复核。如实标注：本窗口未产生新的四键/backward 日志，不重复引用 P788/P789 旧证据冒充本 boot 坐实。

---

## 五、全链路稳定性

- **进程稳定**：PID 57972 全程存活（19:27:35→19:48:20，21 分钟无崩溃），WS 单调增长至 18.5GB，CPU 累计 3039s。
- **无 nan/inf 激增**：本窗口无训练 loss 输出，故无可观察的发散；XPU worker 相机帧持续（dshow0 frames=22770，检测 0 框=虚拟相机，非异常）。
- **记忆回放 loss=nan（P430 A8 存量）**：本窗口未进入训练步，**未再现也未消除**——如实挂账为存量，非本线引入。
- **非致命警告（如实记录，非本线引入）**：
  - `[P661] tokenizer 不可用，回退占位: tokenizer not assembled`
  - `[P659] OCR/audio 联调异常: UnboundLocalError('_t661')`
  - `[InitEngine] 后处理失败: WholeBrainSystem 没有属性 'complete_trainer'`
  - onnxruntime 原生闸致 laya_decision_bridge / simplified_world_model / unified_world_model 降级跳过（light 模式预期行为）。
- **CPU 竞争**：本线观察期间另跑 pytest（11.5s）+ 架构审查，与生产进程共享 CPU，如实标注。

---

## 六、不回归

| 检查 | 结果 |
|------|------|
| `pytest tests/common/test_matrix_consumers.py` | **7 passed in 11.50s**（与 P790 基线 7 passed 一致） |
| `scripts/architecture_audit.py` | **ERROR 2**（adb_sensor_bridge + xpu_worker_client，他线基线）+ **WARNING 7**（全 CODE-LEN 存量：generic.py 1029/training_engine.py 1039/whole_brain_component_mixin.py 1100/training_step_mixin.py 1743/dashboard.py 1041/system_orchestrator.py 1090/serve_train_coordinator.py 1038）——**零新增类别** |

whole_brain_component_mixin.py 1100 行（P790 +10 行注释）本就在 WARNING 列表内，非新增。

---

## 七、诚实边界

1. **锁状态**：17832 已让出，57972 为看门狗拉起的合法新 boot，本线不杀不强占——如实。
2. **whole_brain_ae 进装配表**：✅ 生产坐实（WholeBrainAE 两次实例化 + [P726] 补注册行）——P790 修复①生产生效。
3. **recon_system metric / step 连续推进 / WeightSafety 正面行为**：❌ 本 21 分钟窗口未坐实——根因是 light/CPU 模式 prewarm 未完成、训练门 gate_open=False/steps=0，训练循环尚未进入首步；**不是 P790 修复失效**（修复①已让组件进装配表，修复②代码已加载无回滚）。区分"修复消除阻断机制" vs "环境遍历速度未走到"。
4. **零回滚**：本 boot 截至 19:48 零 WeightSafety 回滚记录（对比 P789 同期三次回滚）——积极信号，但正面坐实待训练 tick。
5. **记忆回放 loss=nan**：P430 A8 存量，本窗口未触达，如实挂账。
6. **本线零代码改动**——纯只读核验，未改任何生产逻辑；发现异常只记录不修复。

---

## 八、核验结论

**部分坐实（1/4 生产正面坐实，3/4 待训练循环走到首步）：**

| 坐实项 | 判定 |
|--------|------|
| whole_brain_ae 进装配表（P790 修复①） | ✅ **坐实**（生产日志 WholeBrainAE 实例化 + [P726] 补注册） |
| recon_system metric 生产输出 | ❌ 未坐实（AE 已实例化但 train_step 未被调用，训练门未开） |
| step 连续推进 0→1→2+ | ❌ 未坐实（仍 prewarm/steps=0，CPU light 模式环境约束） |
| WeightSafety 零误触发 | ⚠️ 零回滚（积极），但闸门正面行为待 tick |
| 不回归（pytest/架构审查） | ✅ 坐实（7 passed / ERROR2+WARNING7 零新增） |

**核心判定**：P790 修复①（whole_brain_ae backfill）在生产 boot 中**确认生效**——P789 挂账的"组件未进装配表"根因已消除。修复②（WeightSafety 基线闸门）代码已加载、本窗口零回滚，但因训练循环尚未走出 prewarm 进入首步，recon_system/step/WeightSafety 的下游正面证据需在后续 boot（或本 boot 继续运行至首 unified_train_step）补验。**未假装生产坐实未达项。**

**下一步观察方向（不属本线修复）**：等 PID 57972 训练门 gate_open=True、buf_writes>0、出现首 unified_train_step 后，复核 recon_system/enc_s/dec_s loss 有限非 nan、step=0→1 推进、WeightSafety 基线非 0 且不误回滚。

---

## 九、改动与提交

- **本线零生产代码改动**（纯只读核验 + 本文档 + 索引登记）。
- **编号冲突记录**：Select-String 索引实查 P791 零命中（最高 P790），按闸门采用。

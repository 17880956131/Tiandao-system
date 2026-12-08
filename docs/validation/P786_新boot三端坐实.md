# P786 新 boot 合并核验——感知/训练/行动三端生产坐实（部分坐实）

> 日期：2026-10-18
> 作者：AI 代理（P786 核验线）
> 工具：豆包 Seed 模型日志取证 + PowerShell 只读观察
> 前置：P784（五要素生产坐实复核）/ P785（行动端 OSAL 接通）
> 性质：只核验不改生产逻辑；他线进程持锁只读观察，不杀不强占。

---

## 一、背景与本线定位

P784 复核发现：PID 43836 启动于 10:33，早于 P782（11:41）/P783（11:59）提交，
故运行中进程不含 P782/P783 修复代码，导致 [P770] 注入与 recon_system metric
在生产日志双双缺失（探针态已达标、生产未生效）。P785 确认 PID 43836 已退出、
无锁窗口可用。

本线目标：在**含 P782+P783+P785 代码的新 boot** 中，把五要素 + 行动端在
**生产日志（非探针）**里坐实，完成感知/训练/行动三端收官。

---

## 二、锁状态确认（诚实边界①）

| 项 | 实测 |
|----|------|
| PID 文件 | `data/states/tiandao_system.pid` = `{"pid": 53092, "create_time": 1792298366.49}` |
| PID 53092 存活 | **存活** python 进程，启动 2026-10-18 12:39:26，WorkingSet=16.65 GB，CPU 累计 7927s |
| 命令行 | `tmp\memory_probe\probe_launcher.py start --no-browser --port 5050` |
| 与 P785 所述 | P785 说 PID 43836 已退出——属实；但**其后又起了新 boot PID 53092（12:39）**，持锁中 |

**处理：不杀、不强占。** 按诚实边界①，他线进程持锁即只读观察，不假装重启。

### 2.1 时间线判定——本 boot 含哪些修复代码

```
P782 提交  11:41:43
P783 提交  11:59:12
P784 提交  12:28:03
PID 53092 启动 12:39:26   ← 含 P782/P783/P784
P785 提交  13:02:36       ← PID 53092 启动于 P785 之前 23 分钟
```

- PID 53092 **含 P782/P783 代码**（正是 P784 等待的 boot）。
- PID 53092 **不含 P785 代码**（P785 在进程启动后才提交）。
- P785 行动端 `p785.enabled` 默认 false，即使代码在进程内生产也不自发触发，差异影响有限（见第六节）。

---

## 三、资源评估（诚实边界④）

| 项 | 实测 |
|----|------|
| 内存总/已用/空闲 | 31.4 GB / 86.9% / **空闲仅 4.1 GB** |
| PID 53092 单进程常驻 | 16.65 GB |
| 是否再起第二个 boot | **否**——86.9% 高水位 + 他线持锁，再起必 OOM/抢锁。改为只读观察 PID 53092 |

P773 曾证 resident 峰值 16.76 GB、预检 72% 可行；当前 86.9% 已高于该线，
且锁被他线持有，**本线不重启**，直接对在跑的 PID 53092 取生产证据。

---

## 四、五要素 + 行动端坐实逐项（生产日志证据）

日志目录：`logs/modules/*_53092.log`、`logs/tiandao.log`。

### 4.1 四键 real —— ✅ 坐实

**证据行 1（13:17:51，common_53092.log:8686 / common_L5_1_system_53092.log:311）：**
```
[P767] 三柱接回键生产(step=0): {'matrix_compact': 'real', 'vision_z': 'real_visual_features_64d', 'text_cls': 'real_hub'}
```

**证据行 2（13:17:56，common_53092.log:8694 / common_L5_1_system_53092.log:315）：**
```
[P780] system_data 进训练batch(step=0): mem_used=87.0% cpu_cores=14 loss_latest=0.000 loss_avg=0.000 keys=['system_state', 'system_z']
```

| 键 | 生产值 | 判定 |
|----|--------|------|
| matrix_compact | `real`（P774） | ✅ 坐实 |
| text_cls | `real_hub`（P770） | ✅ 坐实 |
| vision_z | `real_visual_features_64d`（P778 采集步） | ✅ 坐实 |
| system_state / system_z | `real`，keys=['system_state','system_z']（P780） | ✅ 坐实 |

四键在 PID 53092 生产日志 step=0 全部为 real，与 P784 复核一致，无回退。

### 4.2 [P770] 启动期快照自动注入 —— ⚠️ 表层修复坐实 / 懒触发未坐实

**P782 表层修复证据（✅ 装配层已生效）：**
- 12:43:39 / 12:55:10（logs/tiandao.log:2414-2415, 4491-4492）：
```
WholeBrainTrainingEngine: 组件 latent_prior 已注册到训练引擎
WholeBrainTrainingEngine: [P726] 配置补注册: latent_prior (LatentPrior) —— 声明组件已进训练装配
```
- 13:12:23（unified_optimizer_mixin）：`注册组 latent_prior: 2 参数, lr=1.00e-03`，
  并出现在 13:12:34 的 `[P366] 已注册 75 个优化器组` 名单中。
- 对比 P784：此前 latent_prior 不在训练装配表（静默跳过）；本 boot 已进表。**P782 修复在生产装配层坐实。**

**懒触发注入证据（❌ 未坐实）：**
- 全量 53092 日志搜 `register_fixed_target` / `snapshot_fit` / `P770` / `懒注入` / `装配就绪`：**均 0 命中**。
- 根因：P770 设计为"首训练步懒采集 512 真实 compact → register_fixed_target"，
  触发点在**第一个 train_step**内；而本 boot 窗口内训练循环未执行一个 backward（见第五节），懒注入自然不触发。
- 旁证 13:13:33 `[P690] 跨会话未命中样例: ['latent_prior.prior_mu', 'latent_prior.prior_logvar']`。

**判定：P782 装配层修复生产可见；[P770] 快照注入完成（懒触发）生产未坐实——差一个真训练步。**

### 4.3 recon_system metric（P783 第 4 模态）—— ❌ 未坐实

- 全量 53092 日志搜 `recon_system` / `WholeBrainAE` / `第4模态` / `system_z_recon` / `ae_recon`：**均 0 命中**。
- 根因：recon_system 重建 loss 在 train_step 内计算并聚合，本 boot 未跑训练步，metric 无产出。
- **判定：P783 消费端代码在进程内（boot 晚于 P783 提交），但生产 loss 记录行未出现——未坐实，差一个真训练步。**

### 4.4 行动端（P785）—— ❌ 未触发（如实标注）

- `p785.enabled` 默认 false，生产不自发发通知（P785 既定门控）。
- PID 53092 启动于 P785 提交前，**P785 代码本就不在该进程内**。
- consciousness 志（tiandao_consciousness_53092.log）末段只有 `[意识守护] 自我锚定 self_p 0.3x→0.3x` 心搏，
  无 `decide()` 第 4.5 步钩子、无 `_run_notify`、无 ActionLoopback notify 行。
- **判定：行动端生产触发待开开关，且代码未入本进程——不在本线范围，如实记录状态。**

---

## 五、全链路运行证据（诚实边界②）

### 5.1 已达成
- 13:12:45（unified_optimizer_mixin）：`统一优化器构建完成: 74 组 / 1363 参数 / AdamW`。
- 13:14:05（joint_batch_assembler_mixin）：`P256 硬件探测: camera=True mic=False touch=False`，随后 P249/P259 批量装配
  （语料源不可用降级内置、无真实音频池、占位图回退合成——存量数据降级，非本线引入）。
- 13:17:51/56 四键 real 进 batch（见第四节）。
- 统一加速后端（UnifiedAccelCoordinator）：torch/native 可用，device=cpu；openvino/onnxruntime/intel_npu 被 P608 native-gate 禁入（存量基线）。

### 5.2 未达成（决定性）
- **全量日志搜 `backward` / `optimizer.step` / `train_step` / `unified_train_step` / `grad_flow`：零命中。**
- `loss_latest=0.000 loss_avg=0.000`（P780 行内）——训练步从未产出非零 loss。
- 进程 CPU 实测：6 秒窗口 CPU 增量 0.1s（≈2% 单核），非计算态。
- 日志最后写入 13:18:36，截至取证（13:31+）沉默 13 分钟以上；consciousness 心搏同停于 13:18:34。
- **无 nan / 无 inf / 无 WeightSafety 回滚**——但这是"没跑训练"的结果，不是"跑了不发散"的证据。

### 5.3 存量异常（非本线引入，如实记录）
- 12:54:19 / 12:55:20（tiandao_start）：`[P614] 自主循环异常: TypeError('%d format: a real number is required, not NoneType')`。
- 12:53:32：`[P661] tokenizer 不可用，回退占位`；`[P659] OCR/audio 联调异常: UnboundLocalError('_t661')`。
- 全程 DEBUG 噪声：`SPO-2: PerceptionBridge._collect_multimodal_from_pool() takes 1 positional argument but 2 were given`（签名失配，被门控降级，未炸主链）。

**全链路判定：boot 走完装配 + 四键真实数据采集，但训练循环在本窗口内未执行一个 backward。
P782 装配修复与四键 real 在生产可见；[P770] 懒注入与 recon_system loss 因"无真训练步"而无生产证据。**

---

## 六、不回归核验

| 检查 | 结果 |
|------|------|
| pytest `tests/common/test_matrix_consumers.py` | **7 passed**（18.11s） |
| `scripts/architecture_audit.py` | ERROR=2（adb_sensor_bridge + xpu_worker_client，他线基线）；WARNING=7（全部 CODE-LEN 文件行数存量）；INFO=2096；**零新增类别** |
| 全量 pytest 收集备注 | `test_neuromorphic_ir.py`（缺 `list_reserved_backends`）与 `test_ckpt_weight_persistence.py`（缺 `whole_brain.assembler.checkpoint_loading_mixin`）为他线存量收集错误，与本线无关；本线只跑指定 7 项并全过 |
| 生产行为 | p785.enabled=false，行动端零自发动作；本线零代码改动，纯核验 |

---

## 七、诚实边界与差异分析

1. **锁被他线持有**：PID 53092（12:39 起）持锁，未杀未强占，全程只读观察。
2. **boot 跑不到注入步/recon_system**：P782/P783 修复在装配层已加载可见，但
   [P770] 懒注入与 recon_system loss 都挂在第一个 train_step 之后；本 boot 训练循环未进 backward，
   故两者无生产 loss/注入行。这延续了 P781/P784 的"探针可复现 / 生产未到步"差异。
3. **行动端默认关**：p785.enabled=false，且代码未入本进程；生产触发待开开关，不在本线范围。
4. **内存高水位**：86.9%（空闲 4.1 GB），本线未重启，避免 OOM。

**结论：部分坐实。**
- 坐实：四键 real（matrix_compact/text_cls/vision_z/system_state+system_z）；latent_prior 已进训练装配表与优化器组（P782 表层修复生产可见）。
- 未坐实：[P770] 快照懒注入完成行；recon_system metric 生产 loss 行；行动端生产触发。
- 阻塞点：本 boot 训练循环未跑真 backward（CPU 2%、日志沉默、loss=0），而非 P782/P783 代码未加载。

**下一步建议（不擅自改，另行报告）：**
等 PID 53092 自然退出/他线释放锁后，在含 P785 代码的新 boot 中持续观察训练循环是否进入 backward；
若训练循环持续不进步，需定位 P614 自主循环 TypeError（NoneType 格式化）与 SPO-2 签名失配是否阻塞了训练线程，
再决定修复方向。

---

## 八、编号冲突记录

`Select-String` 索引实查 `P786` 零命中（最新为 P785），按 P 编号闸门采用 P786，无冲突。

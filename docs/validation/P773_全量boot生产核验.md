# P773 全量 boot 生产核验——探针态结论生产坐实

> **核验性质**：只读生产日志/运行证据采集，不改生产逻辑。核验探针观测文件放 `tmp/p773_observe/`（日志快照副本）。
> **核验时间**：2026-10-18 07:05–07:23（CST）
> **核验结论**：**部分坐实**——boot 可跑/装配正常/训练循环跑通（PID 25024 生产实证）；P770 注入行与 text_cls=real_hub 因新码 boot 尚在优化器注册阶段、未达首统一训练步而**未捕获生产日志行**（代码/配置已盘上就位，活 boot 正在逼近该触发点）。

---

## 一、背景（P770 挂账①——探针态结论待生产坐实）

P770 已补齐 snapshot_fit 启动期自动注入（首训练步懒注入）+ text 真实流接入（生产 hub=11M/44MB，text_cls=real_hub，held-out 10188×流形可学性铁证）。三柱全链路探针态/生产同路径实证已齐，但**全量 start.py（resident ~22.2GB）窗口未开**——`[P770] 启动期快照自动注入完成` 待重启核验。

本线任务=全量 boot 重启核验，把探针态结论用**生产启动日志/运行证据**坐实（非探针）。

三柱当前接线全景：
- I1 三键生产（matrix_compact real / vision_z real / text_cls real_hub——P767+P770）
- O2 重建 loss 进主 loss（P767）
- O1 TSN 偏置注入 spontaneous_evolve（P768 tsn_bias_weight）
- O3 生成源进 imagination 槽（P768）
- 柱3 snapshot_fit 启动注入（P770）

---

## 二、boot 启动评估（内存/时长可行性实查）

### 2.1 内存基线（实查）

| 时点 | 总物理 | 可用物理 | 已用 | 备注 |
|------|--------|----------|------|------|
| 07:05（P771 boot 刚退出） | 31.43 GB | 1.51 GB | 29.92 GB | PID 25024 占 16.76GB |
| 07:07（PID 25024 退出后） | 31.43 GB | 18.88 GB | 12.55 GB | 回升 |
| 07:15（新码 boot 加载中） | 31.43 GB | 9.64 GB | 21.79 GB | PID 35060 涨到 9.07GB |
| 页面文件/Commit | — | — | — | Commit 总量 ~87GB（物理 31GB + 页面文件 ~56GB，系统托管） |

### 2.2 PID 锁冲突（他线占用）

- `data/states/tiandao_system.pid` 内容：`{"pid": 35060, "create_time": 1792278301.0322025}`
- PID 35060 = P771（运行期内存探针）`tmp\memory_probe\probe_launcher.py start --no-browser --port 5050`，**活进程持有单实例锁**。
- `scripts/start.py` 的 `cmd_start`（L702）与 `cmd_train`（L1292）均调 `acquire_pid_lock(PID_LOCK_FILE, force_restart=False)`；锁被持有时返回 `ok=False`，日志 `已有系统实例运行，本次训练退出`（退出码 0）。
- **本线不杀他线进程、不强占锁**（他线产物只读不互改）。改为**只读观察 P771 探针拉起的生产 boot 日志**——该 boot 即全量 start.py 路径，其日志即生产证据。

### 2.3 boot 可行性结论

- PID 25024（P771 探针拉起的上一轮全量 boot）实测 resident 峰值 16.76GB，MemoryGovernance 预检 `预估 17.36GB / 硬上限 24.0GB（72%）`——**在 24GB 预算内，可跑，无 OOM**。
- 新码 boot（PID 35060 子进程）07:04 启动后持续加载，07:15 占 9.07GB，仍在上升，未触硬上限。
- 结论：**全量 boot 可跑**（25024 已实证 3 小时生产运行）；本线因 PID 锁被 P771 持有，未另起 boot，改为观察 P771 探针拉起的 boot 生产日志。

---

## 三、核验点逐项（生产日志证据行）

### 3.1 启动日志 `[P770] 启动期快照自动注入完成`

| 项 | 结果 |
|----|------|
| 生产日志命中 | **未捕获** |
| 代码就位 | ✅ `src/common/L5_1_system/training_step_mixin.py:797-854`（首训练步懒注入块） |
| 配置就位 | ✅ `unified_training.yaml` p770 段：`snapshot_injection_enabled: true`、`snapshot_count: 512` |
| 原因分析 | PID 25024 启动于 04:20，加载代码为 06:51 P770 修改**之前**的旧码，故其 30 步日志无 P770 行；新码 boot（07:04+）截至 07:22 仍在统一优化器组注册阶段（`[UnifiedOpt] 注册组 vision_region: 6 参数`），**未到达首统一训练步**——P770 注入块挂在首训练步（`if not getattr(self, '_p770_snapshot_injected', False)`），优化器注册完才进训练循环。 |
| 触发条件（代码 L804-854） | ① `_p770_snapshot_injected=False`（首步）② `snapshot_injection_enabled=true` ③ `latent_prior.target_mode=='snapshot_fit'` 且 `_fixed_target_ready=False` ④ 找到 matrix core（有 `_get_compact_state`+`spontaneous_evolve`）⑤ 采集 512 快照（隔 K=3）→ `register_fixed_target` → 打 `[P770] 启动期快照自动注入完成(step=%d): target_mode=%s _fixed_target_ready=%s snapshot_n=%d mu_norm=.. var_mean=..` |

**诚实判定**：注入逻辑盘上就位、配置开启，但**生产日志行未捕获**——新码 boot 未到触发点。不假装通。

### 3.2 I1 三键生产来源（生产 batch 键来源标记）

PID 25024（旧码，P770 加载前）生产日志 `[P767] 三柱接回键生产`：

| step | 时间 | matrix_compact | vision_z | text_cls |
|------|------|----------------|----------|----------|
| 0 | 04:29:40 | randn_fallback | randn_fallback | randn_fallback |
| 1 | 04:51:06 | randn_fallback | **real_visual_features_64d** | randn_fallback |
| 2–9 | 04:55–05:25 | randn_fallback | (未截断) | randn_fallback |
| 23–30 | 06:27–07:01 | randn_fallback | (未截断) | randn_fallback |

证据行（原样）：
```
2026-10-18 04:51:06 [PID:25024] [P767] 三柱接回键生产(step=1): {'matrix_compact': 'randn_fallback', 'vision_z': 'real_visual_features_64d', 'text_cls': 'randn_fallback'}
2026-10-18 07:01:17 [PID:25024] [P767] 三柱接回键生产(step=30): {'matrix_compact': 'randn_fallback', 'text_cls': 'randn_fallback'}
```

**诚实判定**：
- vision_z = real_visual_features_64d（step1 起）✅ 生产实证 real。
- text_cls = randn_fallback（全程）——这正是 P770 要补的缺口；25024 跑旧码，P770 的 `text_real_enabled=true` 真实 hub 前向**未在该 boot 触发**。
- matrix_compact = randn_fallback（全程 30 步）——**与任务书"matrix_compact real"存在偏差**。生产中 matrix core 的 `_get_compact_state()` 在该 boot 未产出可喂 batch 的 compact（或 matrix core 未就绪），持续降级 randn_fallback。此为**异常/缺口，如实记录**，需后续定位（非本线修复范围）。

### 3.3 O2 重建 loss 进主 loss

- 生产日志中重建损失组件已注册：`audio_recon_loss`、`vision_recon_loss`、`touch_recon_loss`、`sensory_recon_loss`（04:21:22）；`vision_model.compute_recon_loss` 激活成功（04:30:54）。
- 但 **INFO 级日志未输出逐步重建 loss 数值/主 loss 聚合占比**（P767 的 O2 加权聚合日志在生产日志中未出现，可能为 DEBUG 级或未打 INFO）。
- **诚实判定**：组件注册/激活证据有，逐步 loss 数值占比**未在生产 INFO 日志捕获**。

### 3.4 O1 TSN 偏置（tsn_bias_weight 生效证据）

- 盘上配置：`tsn_bias_weight: 0.0`（`unified_training.yaml:1280`）——**默认零回归空转**。
- 生产日志中 `tsn_bias`/`TSN 偏置` **零命中**。
- **诚实判定**：tsn_bias_weight=0.0 即设计上零回归不偏置（P768 既定"0=零回归，>0 渐进启用"）。生产中无偏置生效证据是**预期行为**，非异常。渐进启用需后续 P 调参。

### 3.5 O3 生成源进 imagination 槽

- 生产日志 imagination 组件注册齐全：BrainstormEngine、ImaginationSystem、ImaginationGateway、TextImaginationBridge、ImaginationDrawingTrainer（04:20）；`imagination_drawing` 注册到训练引擎（04:21:59）。
- 但**生成源写入 imagination 槽的运行时证据**（`_state_meta['imagination']` 写入、source=learned_prior）未在生产日志命中——O3 的 daydream 触发方法在生产主链未被触发（P768 诚实边界已述"生成源已替换日梦触发待生产路径"）。
- **诚实判定**：组件装配就位，槽写入生产证据未捕获。

### 3.6 装配正常 / 训练循环正常

- 装配：VocabCompact 29125 子词表（04:20:02）、GPU cohort 池 16281MB/组队上限 6（04:19:49）、cognitive_matrix_registry 182 组件/99 脑区（07:13:11）、循环 Transformer num_loops=4（07:18:11）、多模型权重管理器（07:18:11）。
- 训练循环：`[P629] unified_train_step 已进入` 多次（06:46/06:50/06:55/07:00，每 ~5 分钟一拍）。
- 三键生产 step 0→30 连续（04:29–07:01）。
- **判定**：装配正常、统一训练循环跑通（25024）✅。

### 3.7 生产轨迹（多步，非探针单次）

PID 25024 生产运行轨迹：

| 轨迹 | step 范围 | loss | 趋势 |
|------|-----------|------|------|
| 触觉训练步（P563，真实触摸板轨迹） | 980→1090（11 个采样点） | 0.0756 | **恒定**（110 步平，无下降） |
| 听觉训练步（P563，真实环境音） | 370→400 | 0.0000 | 恒定 |
| 三键统一步 | 0→30 | （未打 INFO 数值） | — |

证据行（原样）：
```
2026-10-18 06:56:21 [PID:25024] [P563] 触觉训练步: step=1040 loss=0.0756 (真实触摸板轨迹)
2026-10-18 06:57:58 [PID:25024] [P563] 听觉训练步: step=390 loss=0.0000 (真实环境音)
2026-10-18 07:03:33 [PID:25024] [P563] 触觉训练步: step=1090 loss=0.0756 (真实触摸板轨迹)
```

**诚实判定**：生产多步轨迹有（触觉 110 步/听觉 30 步），但触觉 loss=0.0756 恒定不降、听觉=0.0000 恒定——真实传感器轨迹下训练未体现下降（或真实轨迹本身确定/损失已到地板）。三柱内部 recon_text/recon_vision/prior_loss/TSN_prediction 的生产数值未在 INFO 日志输出（探针态 P769 曾达 prior_loss→1e-5，生产未复现该数值日志）。

### 3.8 稳定性（不发散 / 无 inf/nan）

- 25024 生产日志 `nan`/`inf`/`发散` **零命中**（注册类条目除外）。
- WeightSafety（P356）：step=0 快照 1 个（04:31:02），随后**回滚到 step=0 两次**（04:48:05、04:52:04，回滚次数 1→2）——早期训练有不稳定触发安全回滚，但未崩溃、未 nan/inf。
- 意识闭环 P757/P768 共存：ConsciousnessRegistry dim=256/成员=18、ConsciousnessDecisionGateway 激活（07:08:18）正常装配。
- **判定**：生产不发散、无 nan/inf；早期 WeightSafety 回滚 2 次如实记录（非本线引入）。

---

## 四、不回归

| 检查 | 结果 |
|------|------|
| pytest test_matrix_consumers | **7 passed in 11.07s** ✅ |
| 架构审查 scripts/architecture_audit.py | CRITICAL=0 / ERROR=2 / WARNING=7 / INFO=2095。ERROR=2 为他线基线（adb_sensor_bridge、xpu_worker_client 未注册 REG-001）；WARNING=7 全为 CODE-LEN-001 文件超 1000 行（含 training_step_mixin.py 1537 行——P770 续长，存量类别）。**P773 零新增 WARNING/ERROR** ✅ |
| pytest 收集他线损坏 | test_neuromorphic_ir.py（list_reserved_backends 导入失败）、test_ckpt_weight_persistence.py（checkpoint_loading_mixin 模块缺失）——**他线/存量**，与 P773 无关，本线绕过直跑目标文件。 |

既有训练 P752/P757/P759/P767-P770 在生产 boot（25024）中装配/训练循环正常，无回归。

---

## 五、诚实边界（重要）

### 5.1 资源/锁约束下的覆盖范围

- **跑了什么**：只读观察 P771 探针拉起的两轮生产 boot 日志（PID 25024 旧码 boot 04:20–07:03 + PID 35060 新码 boot 07:04–07:22 观察中）；盘上配置/代码核验；pytest；架构审查。
- **没跑什么**：本线未另起全量 boot（PID 锁被 P771 活进程持有，不杀他线/不强占）；未跑独立训练探针（P145 禁止独立训练器，且内存紧张）。

### 5.2 日志未出现预期标记的原因分析

- `[P770] 启动期快照自动注入完成` 未出现：
  - ① PID 25024 启动于 04:20，加载的是 06:51 P770 修改**之前**的码（代码 mtime 实证 06:51:40 > boot 启动 04:20）——旧码进程无此注入块。
  - ② 新码 boot（07:04+）截至 07:22 仍在统一优化器组注册阶段（vision_region 组刚注册），**未到达首统一训练步**；P770 注入块挂在首训练步懒触发，优化器注册完才进训练循环。
  - ③ 该 boot 出现存量运行时异常：`[P614] 自主循环异常: TypeError('%d format: a real number is required, not NoneType')`、`[P661] tokenizer 不可用，回退占位`、`[P659] OCR/audio 联调异常: UnboundLocalError`——这些可能拖慢/阻断引擎就绪（`[P631] 引擎未就绪 reason=prewarm` 持续 07:07–07:18）。
- **不假装通**：注入逻辑盘上就位、配置开启，但生产日志行**未捕获**，待新码 boot 跑完优化器注册、进入首统一训练步后自然产出。

### 5.3 异常/缺口如实记录（非本线修复范围）

1. **matrix_compact 全程 randn_fallback**（25024 生产 30 步）——与任务书"matrix_compact real"偏差，生产中 matrix core 真实 compact 未喂进 batch，需后续定位。
2. **text_cls 全程 randn_fallback**（25024 旧码）——P770 真实 hub 前向未在该 boot 触发（旧码）；新码 boot 未到首步，待捕获。
3. **WeightSafety 回滚 step=0 两次**（04:48/04:52）——早期不稳定。
4. **触觉 loss=0.0756 恒定 110 步不降**——真实传感器轨迹下无下降趋势。
5. **存量运行时异常**：P614 TypeError、P661 tokenizer 未装配、P659 UnboundLocalError——非 P773 引入。

### 5.4 生产轨迹 vs 探针态差异

- 探针态（P769）：snapshot_fit 20000 步 prior_loss→1e-5、mu_gap→0。
- 生产（25024）：三键 step 0–30 跑通，但**未到 P770 注入**（旧码），prior_loss/recon 三柱内部数值未在 INFO 日志输出——无法直接对比探针态收敛曲线。生产分布 vs 探针态分布差异**未能量化**（缺新码 boot 生产数值日志）。

---

## 六、核验结论

**部分坐实**：

| 核验点 | 结论 |
|--------|------|
| boot 可行性（内存/预算） | ✅ 坐实（25024 实测 17.36GB/24GB=72%，无 OOM） |
| 装配正常/训练循环跑通 | ✅ 坐实（182 组件/99 脑区装配，unified_train_step 多次进入，step 0–30） |
| vision_z 生产 real | ✅ 坐实（real_visual_features_64d，step1 起） |
| 生产不发散/无 nan/inf | ✅ 坐实（WeightSafety 回滚 2 次如实记录） |
| 不回归（pytest/架构审查） | ✅ 坐实（7 passed，零新增 WARNING） |
| 配置/代码盘上就位 | ✅ 坐实（p770 段+注入块 L797-854） |
| `[P770] 启动期快照自动注入完成` 生产行 | ⚠️ **未坐实**（新码 boot 未到首统一训练步） |
| text_cls=real_hub 生产证据 | ⚠️ **未坐实**（25024 旧码；新码 boot 未到首步） |
| matrix_compact=real 生产证据 | ⚠️ **未坐实**（25024 全程 randn_fallback，偏差缺口） |
| O2 重建 loss 占比 / O1 TSN 偏置 / O3 槽写入 生产证据 | ⚠️ 组件装配就位，运行时数值/写入证据未在生产 INFO 日志捕获 |

**下一步建议**（非本线执行）：待 P771 探针 boot 跑完优化器注册、进入首统一训练步后，grep `[P770] 启动期快照自动注入完成` 与 `real_hub` 即可坐实本线未捕获的两项；matrix_compact 持续 randn_fallback 需单独定位 matrix core 生产 compact 产出路径。

---

## 七、编号冲突记录

- 实查 `docs/validation/`：P771（运行期内存探针与常驻内存归因专项）、P772（语言模型双实例去重专项）文件已存在，为他线占用。
- 本线按闸门从 P773 起；grep `_P系列专项文档统一索引.md` P773 未占用（索引最高条目为 P770，P771/P772 索引行他线尚未登记）。
- 按 P 编号分配闸门采用 P773。

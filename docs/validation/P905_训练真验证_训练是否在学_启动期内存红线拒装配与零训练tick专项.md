# P905 训练真验证专项：训练到底在不在学（启动期内存红线拒装配 + 零训练 tick）

| 项 | 值 |
|----|----|
| 作者 | Tiandao-system 机制验证专项 |
| 生成模型 | Doubao 编程智能体（本会话实际执行；模型版本号对助手不可见，按规则 U「不可见诚实约束」不臆造） |
| 生成日期 | 2026-10-28 |
| 验证目标 | 用真数据回答"训练到底在不在学"——采样 loss 收敛曲线 + 世代前后对比（铁律：活着 ≠ 有效，须给 loss 真降/权重真更新的前后对比） |
| 验证方式 | 走系统既有主入口 `main.py start`（不建独立训练器/独立脚本/补丁脚本，P145），采样 stdout 日志与既有状态文件 |

---

## 一、一句话结论

**不在学——训练连一个完成的训练 tick 都没跑成，就在启动期被系统自己的内存红线闸门拦下，随后物理内存爆炸，被迫止损。**

全程（00:33:41 → 00:41:30，约 7 分 49 秒）stdout 日志中 `训练-服务协调器: tick 训练步完成 loss=...` 出现次数为 **0**；心跳本次记录 `tick=0`；世代链无新增 delta。进程是活的、编排器在加载，但**没有任何一次 loss 计算→反传→优化器 step→权重更新**闭环发生——这正是"活着 ≠ 有效"的典型反例（在装配 ≠ 在学）。

---

## 二、时间线与止损记录

| 时刻 | 事件 |
|------|------|
| 2026-10-28 00:33:41 | 启动 `.venv\Scripts\python.exe main.py start`（Start-Process 后台）；包装进程 PID 46536，真实主进程 PID 28752 |
| 00:35:22 | 系统就绪（Flask :5050），主进程 3.85GB，内存 50.2% |
| 00:39:48 | 巡检：无 tick loss；内存已 77.8% |
| 00:40:08 | 内存 76.0%，主进程 12.1GB，空闲 7.5GB |
| 00:41:09 | 内存 **88.9%**，主进程 14.9GB（60 秒 +2.8GB），空闲仅 3.5GB 且仍在涨 → 达提前止损条件 |
| 00:41:30 | **止损**：记录最后快照 → `Stop-Process -Name python -Force` → 删 `data/states/tiandao_system.pid` |
| 00:41:53 | 止损复核：python 进程 0 个，内存回落 30.1%（空闲 22GB），PID 锁已清 |

启动前硬性检查（00:30 实测）：
- `Get-Process python`：成对瞬时进程反复生灭（峰值 57MB 后自退，连续 15 秒采样为 0），判断为助手自身工具基础设施，非常驻训练进程；启动时刻无常驻 python。
- `data/states/tiandao_system.pid`：不存在。
- 内存：38.1% → 38.7%（<45% 启动线）。三项通过。

---

## 三、loss 采样曲线表

**空表——0 条有效采样。** 原因：系统未产出任何一条 `tick 训练步完成` 日志行。

| tick | global_step | loss | 时间 | mode | 备注 |
|------|-------------|------|------|------|------|
| — | — | — | — | — | 全程 0 个完成 tick |

判定依据（`src/systems/whole_brain_system/L5_1_system/serve_train_coordinator.py:670`）：正常在学应输出
`训练-服务协调器: tick 训练步完成 loss=X.XX (累计训练步=N, mode=orchestrator_real) [src=真实数据源] [c=.. aux=..] [grad_params=a/b grad_norm=..]`。
本次 35879 字节 stdout 全日志中该行计数 = **0**。

---

## 四、世代 / 训练步前后对比

| 指标 | 启动前（基准） | 止损后 | 变化 |
|------|----------------|--------|------|
| `data/generations/gen_chain.yaml` | 4 代，最新 gen_004，loss.language=0.0565，delta_norm=29.58，mtime 2026-10-27 23:26:58 | 仍 4 代（1903B 字节数不变），mtime 被改写为 00:39:53 | **无新 delta、无新代**（文件被重写但内容相同） |
| 心跳 `tick` | 历史记录均 tick=0 | 本次 pid=28752 @00:36:23 仍 **tick=0** | 训练计数零增长 |
| 自环 seq | 7639 @23:23:23 | 7640 @00:38:28（goal=self_monitor, action=probe） | 仅自监控探针，非训练步 |
| 累计训练步 `_total_trained_steps` | — | 未出现（无 tick 日志） | 0 |

→ 没有任何"世代前后权重差"，因为根本没产生可提交的 delta。

---

## 五、根因诊断（日志行号取自 logs/train_verify_20261028_0033_out.log）

1. **内存装配即越红线（自拒接线）**：
   - L57 `⚠ [P895-c] 装配完成后内存 66.0% > 红线 65%，拒绝继续（裁剪后峰值仍不够，须回炉）`
   - L58 `⚠ 魂觉醒失败，降级为独立组件模式`
   - L59 `⚠ [P895-c] 装配已越红线，跳过接线编排/自动接入/权重叠加等后续装配阶段`
   - L64 `⚠ [P895-c] 已越红线，跳过模块自动接入（55 模块注册）`
2. **训练引擎优化器构建被跳过**：L825 `⚠ WholeBrainTrainingEngine 初始化跳过: 'WholeBrainTrainingEngine' object has no attribute 'build_optimizer'`——即便有 tick 进来，主优化器也没建起来。
3. **参数量与硬件错配**：OSAL 判定运行模式 `light`（d_model=64 / 1 层 / batch=1 / CPU），但统一训练系统仍加载 **46 个可训练组件、合计 544,553,225 可训练参数**，其中 `brain_fluid` 单组件 **530,696,499 参数**（float32 权重 + AdamW 双状态 + 梯度在 31.4GB 物理内存上 eager 加载 → 主进程 12→14.9GB/分钟级膨胀）。
4. **真实感知输入缺失**：L173 `特征提取失败: OpenCV(5.0.0) ... error: (-5:Bad argument) in function 'resize'`（Camera_Eye/视觉链路异常）；L197 `ConceptGraph 世代加载失败（invalid load key, '{'）`。按规则 R，无真实 batch 时协调器本应返回 unavailable 空转，而不是学噪声。

**因果链**：544M 参数（530M 集中在 brain_fluid）在 31.4GB 内存上 eager 装配 → 启动即触 P895-c 65% 红线 → 系统自拒接线/自动接入/权重叠加，魂觉醒降级独立组件 → WholeBrainTrainingEngine.build_optimizer 缺失导致优化器构建跳过 → 第一个训练 tick 尚未完成，物理内存已冲到 88.9% → 被迫强杀。

---

## 六、数据来源与原始记录

- stdout 日志：`logs/train_verify_20261028_0033_out.log`（35879 字节，2026-10-28 00:33–00:41）
- stderr 日志：`logs/train_verify_20261028_0033_err.log`（0 字节，无异常堆栈）
- 状态文件：`data/states/heartbeat.jsonl`（本次行 `{"ts":"2026-10-28 00:36:23","pid":28752,"tick":0,...}`）、`data/states/autonomous_loop_log.jsonl`（seq 7640）
- 世代文件：`data/generations/gen_chain.yaml`（4 代，未变）
- 采样锚点代码：`serve_train_coordinator.py:670`（tick loss 日志行）、`orchestrator.py:1346 get_statistics()`

---

## 七、自检结果（写入交付）

- [x] 文档可打开、表格数据与日志采样一致（tick 计数 0、内存曲线逐点实测、世代 4 代未变）。
- [x] 止损已完成：`Get-Process python` = 0 个；`data/states/tiandao_system.pid` 已删除且复查不存在；内存由 88.9% 回落至 30.1%–30.3%（空闲约 22GB），达到 <45% 目标。
- [x] 未触碰他线在途文件（weight_hot_switch.yaml / mcp_hub_governance_mixin.py / serve_train_coordinator_orchestrator_mixin.py / bootstrap_core.py / serve_train_coordinator.py / trainer.py / 内存配置均只读未改）。
- [x] 未建独立训练器/独立脚本/补丁脚本；走 `main.py` 系统既有路径采样。
- [x] 未提交 git。

## 八、后续建议（仅记录，不在本专项执行）

1. `brain_fluid` 单组件 530M 参数与 31.4GB 内存 + light 模式严重错配，是启动即爆内存的主因；需先裁剪/量化/分片加载该组件，训练才有可能在内存红线内跑完一个 tick。
2. `WholeBrainTrainingEngine.build_optimizer` 属性缺失导致引擎初始化跳过，需修复后才谈得上"在学"。
3. 视觉 resize 失败导致无真实感知 batch，即使引擎修好也会 unavailable 空转——真训练数据通路未打通。

## 九 运行态最新结论（同一时点）

> 来源：`docs/validation/_P系列专项文档统一索引.md` 第七节 7.6（2026-11-07 同一时点），2026-11-09 归位至此。原文逐字保留。

- 当前实例 PID 88520 存活，已进入真实训练（R0014/R0016 轮次）；两轮启停均为 `POST /api/console/shutdown` 优雅退出，未触发强杀。
- 四项修复判定：encoder `cv::UMat` 361→0（未再复现）、`random` NameError 10→0（未再复现）、P344 23 mixin 非 fallback 且真实 backward、diff_brush"不再抛异常"成立但"真在学"不成立。

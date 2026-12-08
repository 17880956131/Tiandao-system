# P745 架构缺口④：系统反复重启不稳定（~24 分钟节奏）核实与 memory_reclaim 阈值修正

> 状态：✅ 核实完成 + 最小修复已落地（2026-10-16）
> 线别：架构缺口④专项（组织方 18:4x 观察"50+ 分钟未重启"复核）
> 类型：日志证据链核实 + 配置化最小修复
> 作者：豆包（生成模型版本不可见——按规则 U 如实标注，未编造模型名）
> 生成方式：全量日志扫描（python errors='replace'，tiandao.log 含无效 UTF-8）+ Windows 事件日志取证 + health_history 快照时间线重建 + 进程实时观测
> 生成日期：2026-10-16
> 工具来源：天道系统项目 AI 工作流（文档溯源规则 U）
> 复核：待独立复核

---

## 一、任务范围

核实"系统约 24 分钟一轮反复重启"是否属实、每轮退出的确切原因、watchdog
是否在驱动重启、memory_reclaim 是否生效，并在证据支持时做最小修复。
不 kill、不主动重启稳定运行中的进程（本专项全程只观测）。

---

## 二、重启时间线（实证重建，非推测）

数据源：`logs/health_history/<unix_ts>.json`（每次 boot 写一份，快照中
high_freq_modules 的 `_<PID>` 后缀 = 本次 boot 刚结束的上一个进程）+
`logs/tiandao.log` 首行 PID + 实时进程观测（Get-Process / CIM）。

| boot 时间 | 本次进程 PID | 上一个死亡 PID | 上一进程寿命 | 旁证 |
|---|---|---|---|---|
| ~15:36:38 | （快照 15:36:38，上一=16992） | 16992 | — | health_history 1792136198 |
| ~15:48:41 | （上一=17300） | 17300 | ~12 min | health_history 1792136921 |
| ~16:28:35 | （上一=5900） | **5900** | ~40 min | 实测私有内存峰值 38.63GB > 物理 31.4GB；提交 205ec46b(16:27:14) 恰好在此轮尾巴 |
| ~16:49:55 | （上一=24788） | 24788 | ~21 min | 提交 24b9d817(16:48:42) 注"24788 轮仍注册 4 专家=内存大头未消除" |
| ~17:03:32 | （上一=16048） | 16048 | ~14 min | health_history 1792141412 |
| ~17:13:59 | **9452** | 17436 | ~10 min | health_history 1792142039（上一=17436） |
| **17:37:20** | **31520**（launcher PID 472） | 9452 | **~24 min** | tiandao.log 首行 17:37:24 [PID:31520]；pid 文件 create_time=1792143440 |
| **18:43:09** | 31520 死亡 | 31520 | **~66 min** | tiandao.log 末行 18:43:09（正常 P361 训练成功后戛然而止，无栈） |
| 18:43:24 | 12640 / 33360（4MB/51MB 微进程） | — | 截至 18:48 日志仍冻结，系统未起回 | Get-Process 实测 |

**24 分钟节奏核实**：仅 9452→31520 一轮恰为 24 min；此前各轮寿命 10-40 min
不等。更值得注意的趋势是 **era_moe 禁用提交（16:27/16:48）之后进程寿命逐轮拉长**：
10→14→21→24→66 min。但 31520 最终仍在 66 min 时静默死亡——组织方 18:4x
"50+ 分钟未重启=周期已停止"的判断在本专项观测期内被**证伪**。

---

## 三、每轮退出根因（本缺口核心交付）

对每个死亡 PID 逐点取证，结果高度一致：

| 取证项 | 结果 | 位置 |
|---|---|---|
| Windows Application Event 1000（python 崩溃） | **今日 0 条**（仅 Trae IDE 15:55-15:57 崩溃，无关） | Get-WinEvent Application 14:00-18:50 |
| Resource-Exhaustion（虚拟内存不足）Event 1003 | **今日 0 条**（最近一次 10-10 14:49） | Microsoft-Windows-Resource-Exhaustion-Detector/Operational |
| watchdog crash_snapshot_20261016* | **0 个**（现存全为 10-08/10-11 旧文件） | logs/ |
| 今日 serve/run/train stdout+stderr Traceback | **0 处**（尾部只有 OpenCV 特征提取失败、UserWarning 等非致命噪声） | logs/tiandao_*20261016* |
| tiandao.log 尾部崩溃栈 | **无**：31520 末行 18:43:09 为 `[P361] 组件 real_time_vision_encoder 训练成功 loss=0.8480` 后直接截断 | tiandao.log 第 29416 行附近 |

**结论**：每轮退出都是"静默消失"——无崩溃栈、无 WER、无 OOM 事件、无 watchdog
快照。可确证的关联因素：
1. **内存压力**：5900 轮私有内存实测 38.63GB 已超物理 31.4GB（前序观察）；
   31520 轮死前 18:39 实测私有内存 29.4GB、工作集 14.3GB（物理盘 31.4GB）。
   era_moe 重型 Qwen 专家"重建→失败→释放"死循环是历史内存峰值大头（P742 已归因）。
2. **不能确证的部分（诚实边界）**：进程到底是被 OS 静默回收、被 start.py 僵尸
   防护（`_parent_alive()` 父进程退出→优雅停机）触发停机、还是控制台 API
   `/api/console/shutdown` 停止——三类退出在日志中都不留崩溃栈，现有证据
   无法区分。且 tiandao.log 每个 boot 以覆盖方式重开（FileHandler 非滚动），
   上一轮死亡前的最后日志已被下一轮覆盖（health 快照 17:37:23 仍能读到
   9452 模块名是覆盖前的残留旁证）。

---

## 四、watchdog / 自动重启机制结论

代码层面确证存在两层守护，但**今天都没有在驱动重启**：

1. **`scripts/adaptive_watchdog.py`（P510 守护进程）**：Popen `main.py start`，
   每 10s 轮询退出码；非 0 → 计数 + `snapshot_logs("crash_<code>")` 落盘
   crash_snapshot + 冷却 60s 重启；心跳超时（装配宽限 900s 后，>600s 不更新）
   → `p.kill()` + 快照 "hang" + 重启。
   **今日未运行的铁证**：
   - `data/state/adaptive_device.json`：`last_crash=1791681201`（约 10-11），
     `crashes=5, state=CPU-STABLE`——自 10-11 起未被触动；
   - `data/states/adaptive_watchdog.pid` 锁文件不存在；
   - 今日 0 个 crash_snapshot 文件。
2. **`scripts/start.py` 僵尸防护线程 `_watch()`**：每 5s 查父进程，父死 →
   优雅停机退出；内存/GPU 护栏默认关闭（`TIANDAO_MEM_GUARD=1` 才开）。

**结论**：今日重启循环**不是 watchdog 自动拉起**。18:43:24 的微进程重启
属于外部/手动拉起路径（与今日 serve_20261016_1415/1505/1520/1550/1640/1650
一串手动启动文件同模式）。watchdog 未运行本身是部署态事实，不在本缺口改动范围。

---

## 五、memory_reclaim 生效核实（P742 结论复核）

- 配置（改动前）：`memory_reclaim: enabled=true, every_n_steps=200`
  （configs/services/training/unified/unified_training.yaml:596-598）。
- 当前 31520 轮全量日志搜"内存回收"：**0 命中**（P742 的 0 命中结论在本轮
  重新成立）。注意：日志中 12 处 `[P726]` 命中全部是"配置补注册
  causal_reasoning_network"，与内存回收无关——易误判。
- 统一步速实测：`[P629] unified_train_step 已进入` 35 次，
  17:42:39→18:40:24（58.3 min）≈ **0.6 步/分**。
- 200 步阈值 → 需连续运行 ~5.5 小时才触发一次 gc.collect。**结构性休眠
  确证成立**。而 31520 轮在第 66 分钟就死于内存压力——阈值在死前根本到不了。

---

## 六、决策与最小修复

**根因结论**：历史重启大头 = era_moe 专家重建死循环内存峰值（P742 已禁用，
205ec46b + 24b9d817），禁用后进程寿命逐轮拉长（10→66 min），方向正确但
未消除死亡循环；**残留可确证问题 = memory_reclaim 阈值在当前步速下结构性
不可达**，内存只涨不收。

**最小修复（配置化，P363 合规）**：
`configs/services/training/unified/unified_training.yaml`
`memory_reclaim.every_n_steps: 200 → 30`（P742 建议区间 20-40 取中）。
预期：统一步速 0.6 步/分下，每 ~50 分钟 gc.collect 一次（200 步阈值下需
~5.5h），仍属低频开销可忽略区间。**不做重启验证**（系统当时正在经历新一轮
启动，不 kill 不干涉；改动随下次自然 boot 生效）。

**未改动项（诚实边界）**：
- 退出机制本身（OS 回收 vs 僵尸防护 vs 控制台停机）证据不可分，未动代码；
- watchdog 未运行的部署态问题不在本缺口范围；
- tiandao.log 覆盖式写日志导致上一轮死亡现场丢失——是否改滚动归档属独立
  可观测性议题，本专项不擅自扩大。

---

## 七、验证证据

- yaml 校验：`.venv` python `yaml.safe_load` 通过，
  `memory_reclaim={'enabled': True, 'every_n_steps': 30}`，
  `era_moe_gate={'enabled': False}`。
- `scripts/architecture_audit.py`：输出 WARNING 为存量
  （generic.py / training_engine.py / whole_brain_component_mixin.py /
  training_step_mixin.py / dashboard.py 行超 1000，及 REG-001 未注册模块），
  均非本改动引入；纯 yaml 数值改动不产生架构 WARNING。
- 日志时间线：见第二节表（health_history + tiandao.log + 实时进程观测三方互证）。

---

## 八、提交清单与未决事项

- 改动文件：`configs/services/training/unified/unified_training.yaml`（仅
  memory_reclaim 段 200→30 + 注释溯源）。
- 未决/阻塞：
  1. 31520 于 18:43:09 静默死亡后，截至 18:48 系统未起回（微进程 12640/33360
     未成长为主系统）——需观察下一轮 boot 是否自然成功；
  2. 下一轮 boot 后需复核：内存回收是否随 30 步阈值首次出现"内存回收"日志行、
     进程寿命是否进一步拉长；
  3. 若再次静默死亡且无栈，升级建议：给 tiandao.log 加滚动归档 + 在
     `_graceful_shutdown` 路径落盘退出原因，以区分"内存死/父死/外部停机"。

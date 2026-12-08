# P864 watchdog 僵死判定双通道修复（含 P861 心跳时间驱动修正）

> 状态：已改已验（语法 0 错 + 手动跑不误杀 + 2132/33876 存活），代码已提交
> 作者：主侧（MainAgent）；生成日期：2026-10-21；工具来源：Doubao 办公智能体（AI 代理，模型版本不可见）
> 关联：P861 心跳遥测落盘（依赖）、P777/P792/P794 offload 内存治理（无冲突面）、P484 进程树父死子亡
> 编号冲突记录：初编 P863 被 XPU worker 线（P863_训练循环接主线workerXpu实测）占用——按 P431 闸门顺延 P864

## 一、问题（已证实）

`scripts/tiandao_watchdog.ps1` 原僵死判定 = **tiandao.log 5 分钟无更新 → Stop-Process -Force 杀主进程 + 拉起**。

**训练中误杀实锤**（watchdog.log 2026-10-19 15:25 原文）：
`僵死检测：日志 6 分钟无更新 → 杀+拉起`

- light 模式 CPU 训练首步编译预热 **~16 分钟**（实测），单步稳态 110–205 秒——训练计算期间应用层可能长时间不打日志
- 误杀后果：训练中实例被强杀 → 新实例日志覆盖旧实例 → **死因不可考**（10-21 四连死：33668/33820/58436/39532 均无崩溃栈，日志被覆盖）

## 二、修复内容

### 1. watchdog 僵死判定改双通道（`scripts/tiandao_watchdog.ps1`）

- **心跳存在**（`data/states/heartbeat.jsonl`）：`tiandao.log 5 分钟无更新` **且** `heartbeat.jsonl 5 分钟无更新` 才算僵死
- **心跳不存在**（boot 早期/无心跳旧实例）：退回单日志判定（保守兼容）
- 僵死日志同时输出"日志 X 分钟 + 心跳 Y 分钟"，便于排查

### 2. P861 心跳改时间驱动（`system_orchestrator.py` + `system.yaml`）

原心跳 = 每 `interval_ticks=10` 个 run_forever tick 写一行——**tick 频率假设 ~1 秒/次不成立**：循环体含 think 前向（每 3 tick，`self._model_bridge.think(percept)`），tick 间隔可达数十秒 → 心跳可能 **>5 分钟才一行** → watchdog 双通道会误判僵死。

修正：`interval_sec=10` **时间驱动**（`time.time() - _last_heartbeat_ts >= interval_sec` 才写）——不依赖 tick 频率，循环体每轮至少写一次（只要循环体 <5 分钟——若单轮 >5 分钟即真卡死，应杀）。

## 三、验证

| 项目 | 结果 |
|---|---|
| PowerShell Parser 语法检查 | 0 错 |
| py_compile system_orchestrator.py | PASS（exit 0） |
| 配置读取（interval_sec=10） | PASS（探针实测） |
| 手动跑 watchdog（2132 心跳在写） | 无杀动作，2132 存活，watchdog.log 零新增 |
| 33876 实机心跳（时间驱动） | 待 boot 完成进入 run_forever 后持续验证（每 ~10 秒一行） |

## 四、边界与后续

- watchdog 计划任务（TiandaoWatchdog）当前 **Disabled**（10-19 17:40 后未调度）——修复后是否重新启用，待主侧决策（启用前建议先实机观测 33876 心跳频率达标）
- 心跳文件 `data/states/heartbeat.jsonl` 为运行产物，不入库
- 四连死（10-21）直接杀手仍不可考（排除 OOM/watchdog/崩溃事件/资源事件）——P861 心跳生效后，下次死亡可从心跳文件最后一行溯因（ws_mb 尖峰=OOM 证据；均无=外部杀/Job Object 连带）

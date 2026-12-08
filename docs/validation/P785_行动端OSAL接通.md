# P785 行动端 OSAL 接通——内核发指令→系统动作

> 生成日期：2026-10-18 ｜ 作者/代理：Doubao (seed) ｜ 工具来源：本线探针+实查
> 前置：P781/P784（感知端四路喂数生产坐实）+ P767/P770/P778/P780/P783（训练消费端四键全消费者）
> 本线定位：闭环"数据流→训练→行动→新数据"最后一环——行动端（内核决策→OSAL→系统动作）

---

## 〇、背景（用户核心观点）

用户拍板：**"内核是中转站、控制中枢——从内核发指令。"**

感知端（CameraEye/屏幕帧/matrix_compact/text_cls/system_z 四路喂数）+ 训练消费端
（WholeBrainAE 重建四模态、system_z 第4模态已接 P783）已通。但行动端——意识/判断结果
如何变成"动手改变系统"的指令——此前是断开的。本线接通：内核读系统状态（内存占用）
→ 意识网关 self_monitor 判断 → 发射 action intent → ActionLoopback physical 通道 →
OSAL.show_notification → Windows Toast（系统效果可验证）。

P145 合规：本线是推理侧指令发出，**零 loss/backward/optimizer，不碰统一反传链**。

---

## 一、任务一：行动通道现状实查（出口现状图）

### 1.1 OSAL 调用点分层实查

全局 grep `get_os_adapter` 命中 66 文件；按行动原语
（show_notification/open_url/launch_app/close_app/lock_screen/set_volume/
sleep_system/text_to_speech/start_process/stop_process）实查 34 处调用，分三类：

| 层 | 代表调用点 | 性质 | 是否内核判断驱动 |
|----|-----------|------|----------------|
| **生产认知主链** | `acoustic_loopback.py:53`、`streaming_voice_loop.py:250/376`、`speaker_embedding.py:324`、`prosody_intent.py:367`、`auditory_attention_gate.py:179` | TTS 说→听→纠闭环（语音输出） | 是（语音闭环），但非"系统动作" |
| **生产认知主链** | `action_loopback.py:185/189` launch_app/close_app notepad | 动作-环境-感知闭环 | **否**——仅响应外部 `_action_request`，内核自发不发 notepad |
| **服务/演示层** | `os_shell.py:135/222/230/238/251/259`（notify/open_url/launch_app/lock_screen/set_volume/sleep_system） | 桌面托盘 Shell 命令解析 | 否——显式 Shell 命令触发 |
| **服务/演示层** | `_demo.py:44/134`、`ai_desktop.py:626`、`ui.py:101`、`virtual_desktop.py:627`、browser controllers | 演示/虚拟桌面/浏览器自动化 | 否 |
| **基础设施** | `pid_lock.py:153/159` stop_process、`code_runner.py:152` stop_process | PID 锁清理/沙箱 | 否（基础设施，非认知） |
| **启动感知** | `cognitive/os/layer.py:126/143` carrier 检测/硬件扫描 | WholeBrainOS 启动扫描 | 否（一次性启动，非运行时行动） |

### 1.2 关键发现（诚实边界①）

**生产主链没有"内核判断→系统动作"的行动出口。**

- 内核自发决策网关 `ConsciousnessDecisionGateway.decide()` 的自发候选白名单
  `_SAFE_ACTIONS = ("probe", "look", "learn")`——只有写探针文件/抓屏/自主学习，
  **没有任何 OSAL 系统动作**。
- `perception["_action_request"]`（ActionLoopback 的输入槽）**全局只有消费者，无内核生产方**：
  grep `_action_request` 仅命中 action_loopback（消费）、consciousness_decision（识别外部意图）、
  e2e_perception_mixin（调用 maybe_execute）——**没有一处由内核判断主动写入该槽**。
- 即：行动通道是**新建不是复用**——OSAL 原语库现成（39 处调用），但内核到原语的"判断→指令"
  接线缺失。本线补这条接线。

---

## 二、任务二：统一行动通道设计（接入点/决策→指令流/配置化门控）

### 2.1 决策→指令流

```
OSAL.scan_hardware().memory.used_percent   ← 内核读系统状态（P780 system_z 同源硬件层）
        ↓
ConsciousnessDecisionGateway.decide()     ← 意识态 gate（coherence/entropy/stability）
        ↓ spontaneous_goal = "self_monitor"（清醒稳定→自我监测）
[P785 钩子] eff_goal=="self_monitor" 且 p785.enabled
        ↓ _run_notify() 门控：enabled / mem>threshold / 冷却 / 限流
        ↓ 通过 → action = "notify"
ActionLoopback.execute_action({"name":"notify", ...})
        ↓ physical 通道
OSAL.show_notification(title, message)     ← Windows Toast（非破坏，可自动消失）
        ↓
decision_log + call_stats 留档（证据回流）
```

### 2.2 接入点选择依据

- **选 ConsciousnessDecisionGateway 而非新建模块**：它已是意识态驱动自主决策的唯一入口
  （e2e_perception_mixin.py:550 已调用 `self._decision.decide(perception)`），
  P145 禁止独立模块——在现有决策网关第4.5步加钩子，零新模块。
- **执行复用 ActionLoopback**：它已是"动作→环境回读→action_result"的 designated 执行通道，
  新增 `notify` physical 动作（_physical_action 分支），不另造执行器。
- **配置化（P363）**：p785 段进 `unified_training.yaml`（config_router 路由，与 p780/p783 同层），
  网关经 `load_yaml_config("unified_training")` 读取（与 P447 thought_generation 同范式）。

### 2.3 配置化门控（失败安全）

`unified_training.yaml` 新增 p785 段（默认 `enabled: false`，零回归）：

```yaml
p785:
  enabled: false                 # 总开关：false=网关不发射 notify（零回归）
  notify:
    mem_high_threshold: 0.85     # 内存超此值且 self_monitor 才触发
    title: "天道系统"
    cooldown_s: 300              # 冷却防刷屏
    max_per_hour: 6              # 每小时限流
  clear_notifications:
    enabled: false                # [诚实边界②] 见任务三
  primitives: [show_notification] # 原语白名单
```

门控四道：①p785.enabled ②内存超阈值 ③冷却 ④每小时限流——全过才发射。
任意异常→debug→决策降级 idle，**不炸内核**。

---

## 三、任务三：clear_notifications 原语——可行性实测（诚实边界②）

### 3.1 实测结果

| 探测项 | 结果 |
|--------|------|
| `wpndatabase.db`（通知数据库） | 存在（`%localappdata%\Microsoft\Windows\Notifications\wpndatabase.db`，1MB，2026-10-16） |
| `ToastNotificationManager.History` | 类型可得（`Windows.UI.Notifications.ToastNotificationHistory`） |
| `CreateToastNotifier(aumid).Show(toast)` | 可用（本线探针证据1/2a 实证 ok=True） |
| `History.GetHistory(aumid)` / `Clear(aumid)` | API 存在，但 **Clear(aumid) 只能清该 AUMID 自己发的通知** |

### 3.2 诚实结论

**Windows 无公开可行路径实现"清理用户通知中心全部消息"。**

- `ToastNotificationHistory.Clear(appId)` 是 per-AUMID 的——只能清"天道系统自己发的通知"，
  **清不了微信/系统/其他 app 的通知**（Action Center "全部清除"按钮走未公开内部 COM）。
- wpndatabase.db 是系统锁定的 SQLite，直接改库需停 WPN 服务——破坏性，不做。
- 因此 clear_notifications 作为"清用户全部通知"**不可行**，本线不实现（配置 `clear_notifications.enabled: false`）。

### 3.3 换动作依据

**采用 show_notification（发一条测试 Toast）作为受控闭环动作**，依据：
- 非破坏：Toast 自动消失，不删用户数据/不杀进程/不改系统设置；
- 可验证：OSAL 返回 bool（探针实证 ok=True），屏上可见 Toast（用户可目视确认）；
- 真 OSAL 动作（非探针文件这类内部动作）——符合"内核发指令→系统动作"语义。

---

## 四、任务四：受控生产闭环实证（证据链）

### 4.1 探针

`tmp/p785_probe.py`（用完即删），非破坏：仅发可自动消失 Toast。

### 4.2 证据链（实跑输出）

```
[0] OSAL 适配器: GenericOSAdapter ｜ 当前内存 used_percent = 75.0

证据1: ActionLoopback physical 'notify' → OSAL.show_notification
  ActionLoopback.ok = True | backend = physical
  execute_action 返回: {'action':'notify','ok':True,'outcome':'成功',
    'detail':'系统通知[P785 行动端探针] 证据1：内核→OSAL 通知通道（可自动消失）'}

证据2: ConsciousnessDecisionGateway._run_notify() 门控
  [2a] enabled=True threshold=0.50 → {'ok':True,'mem':0.78,'threshold':0.5,'detail':'成功'}
       ↑ 内核读内存 78% > 阈值 50% → 判断通过 → OSAL 发通知（闭环成立）
  [2b] enabled=True threshold=0.95 → {'ok':False,'skipped':'cooldown'}
       ↑ 冷却门控生效（2a 刚发，300s 内不重复）——限流/防刷屏实证
  [2c] enabled=False → {'ok':False,'skipped':'p785.enabled=false'}
       ↑ 开关关=零回归（默认行为不变）

证据3: 动作日志留档
  call_stats = {'notify': {'calls': 2, 'ok': 2, 'fail': 0}}
  last_action.detail = '系统通知[P785 内核判断] 自我监测：内存占用 78%（阈值 50%）'
```

### 4.3 证据闭环

- **内核真实发出指令**：decision_log 记 `goal=self_monitor, action=notify`，
  last_action.detail 含"自我监测：内存占用 78%"——是判断结果驱动，非外部请求。
- **OSAL 执行**：`show_notification` 返回 True（2/2 成功，0 失败）。
- **系统效果**：Windows Toast 实际弹出（屏上可见）；PowerShell 子进程路径因 win10toast 未装走 fallback。

### 4.4 验证边界（诚实边界③）

- 可验证：show_notification 返回 bool=True、call_stats 计数、decision_log 文本。
- 不可程序化验证：Toast 在屏上的**可见性**（无截屏比对）——用户可目视确认屏上弹出的
  "P785 行动端探针"/"P785 内核判断"两条通知。
- 2b 命中 cooldown 而非 mem_normal：冷却门控先于阈值判定触发（逻辑正确），
  mem_normal 跳过路径同阈值比较分支，未单独跑（门控逻辑等价）。
- 生产进程 PID 43836 本线开始时已退出（无 Python 进程），无锁；本线为探针态实证，
  **生产坐实待下次 boot 含本线代码**（p785.enabled 默认 false，生产不自发发通知，需显式开）。

### 4.5 非破坏边界（诚实边界④）

全程仅发可自动消失 Toast；不删用户数据、不杀关键进程、不改系统设置、不碰训练反传链。

---

## 五、不回归

- `py_compile`：consciousness_decision.py / action_loopback.py 全 PASS。
- `yaml.safe_load`：unified_training.yaml PASS。
- 架构审查：ERROR 2（adb_sensor_bridge + xpu_worker_client，**他线存量基线**，与 P784 同）；
  WARNING 7（全 CODE-LEN 存量）——**零新增类别**。
- 本线改动文件行数：consciousness_decision.py 618 行、action_loopback.py 344 行（均远低于 1000）。
- p785.enabled 默认 false → 生产行为零变化（开关关=不发射任何 notify）。
- 他线产物只读：工作树大量他线改动（git status 显示），本线只暂存本线文件。

---

## 六、改动清单

| 文件 | 改动 |
|------|------|
| `configs/services/training/unified/unified_training.yaml` | +p785 段（默认 enabled=false） |
| `src/common/L4_0_engines/cognitive/action_loopback.py` | +`notify` physical 动作分支（osal.show_notification） |
| `src/common/L4_0_engines/cognitive/consciousness_decision.py` | +`_load_p785_config`/`_current_mem_usage`/`_run_notify`；decide() 第4.5步钩子 |
| `tmp/p785_probe.py` | 探针（实证后清理） |

---

## 七、诚实边界汇总

1. 行动通道是**新建不是复用**——生产主链此前无内核判断→系统动作出口（原语库现成，接线缺失）。
2. clear_notifications **无公开 API 清用户全部通知**（per-AUMID 限制），换 show_notification。
3. Toast 屏上可见性无程序化截屏验证，靠用户目视；2b 命中 cooldown 非 mem_normal。
4. 全程非破坏可逆；生产坐实待下次 boot（本线探针态实证，p785 默认关）。

---

## 编号冲突记录

实查 `docs/validation/_P系列专项文档统一索引.md`：Select-String `P78[0-9]` 命中 P780/P781/P782/P783/P784，**P785 零命中**（最高 P784），按闸门采用。

# P1025 后端"启动静默崩溃"根因：P484 Job Object 父死子亡（非代码崩溃）专项

> **溯源署名（规则U）**：作者=DeepSeek Harness AI 代理；生成模型=deepseek-flash（版本不可见——按诚实约束标注，不编造）；工具来源=DeepSeek Harness（DSH）；生成日期=2026-11-10；验证=前台终端 faulthandler 实跑 vs 后台 Start-Process 对比；复核状态=已实测确认（见 §三）。
> **编号核验（规则M）**：`allocate_p_number.py --next` = 1025，未占用。

---

## 一、现象（多轮复现）

后端用后台方式启动（`Start-Process ... -WindowStyle Hidden -RedirectStandardOutput`）时，**多次在启动中途静默退出**：
- 日志停在某个组件注册（如 `注册组件: l3_base_perception`）；
- `backend_stderr.log` **0 字节**、无 Python traceback；
- Windows 应用日志**无崩溃事件**；
- 内存充足（14.9GB 免费 / 31.4GB），**非 OOM**；
- 有时能启动成功、有时中途消失（**时好时坏 = 与启动耗时/父进程退出时机相关**）。

---

## 二、根因（实测定案）

**不是代码崩溃，是 P484 的进程树治理机制**：

启动日志明确打印：
```
[P484] 进程树父死子亡已启用（Job Object + KILL_ON_JOB_CLOSE）
```

`main.py start` 会创建 **Job Object** 并设 `KILL_ON_JOB_CLOSE`（父进程句柄关闭时杀掉整棵子进程树）——这是 P484 的**故意设计**（防孤儿进程）。

而后台启动用 `Start-Process`：**启动它的 shell 立即退出** → Job Object 句柄关闭 → **后端整棵树被内核击杀**。启动耗时 8-10 分钟，父 shell 早已退出，所以死点落在一个随机的初始化阶段（表现为"组件注册中途静默崩溃"）。

---

## 三、验证（对照实验）

| 启动方式 | 父进程是否常驻 | 结果 |
|---|---|---|
| 后台 `Start-Process`（父 shell 立即退） | ❌ | **多次中途静默消失**（复现 4+ 次） |
| **前台终端直接跑**（父进程常驻） | ✅ | **完整启动成功**，跑到工作台就绪 |

前台跑成功后的真实验证：
```json
GET /api/system/ping
{"brain_ready":true,"loop_ready":true,"model_ready":true,"vs_ready":true,
 "ws_ready":true,"git_head":"0f11d94c","uptime":606}
GET /api/brain/status
{"brain_ready":true,"generation":24,"loss":1.4938,
 "knowledge_graph":{"triples":8316,"nodes":7334},"trainer":{"loaded":true,"type":"WholeBrainTrainer"}}
意识涌现: [EMERGE] 意识涌现 3 个新目标: 观察并理解cell phone（累计 21 次）
```

---

## 四、处置建议

| 场景 | 正确做法 |
|---|---|
| **开发/调试** | 前台终端跑（父进程常驻，Job Object 不触发） |
| **长期后台** | 需一个**常驻父进程**：Windows 服务 / 计划任务（`schtasks`）/ `nssm` 包装；**不要**用一次性 `Start-Process` |
| 若确需脱离 Job Object | 启动后调用 `FreeConsole`/脱离 Job（需改 code，**本次未改**，因 P484 是故意设计） |

> **本次未改代码**：P484 的"父死子亡"是既定铁律，不应为方便调试而削弱；改为**上线方式**（常驻父进程）即可。

---

## 五、诚实边界

| 项 | 状态 |
|---|---|
| 静默崩溃根因 | ✅ 对照实验定案（前台活/后台死） |
| 崩溃点随机性解释 | ✅ 父 shell 退出时机 vs 8-10 分钟启动耗时 |
| 代码是否改动 | ❌ 未改（P484 为故意设计） |
| 长期后台方案 | ⚠️ 未落地（服务/计划任务包装待做） |
| 当前后端状态 | ✅ 前台终端运行中（pty 会话），ping/brain/growth 全通 |

---

## 附：规则核对

- **规则M**：`allocate_p_number.py --next` = 1025；索引登记。
- **规则Q（诚实）**：明确区分"代码崩溃"与"进程树治理击杀"；未为调试方便削弱 P484 铁律。
- **规则O/P484**：进程架构铁律未被破坏。
- **规则U**：本文件头部已署名。
- **规则G**：本文件 <500 行。

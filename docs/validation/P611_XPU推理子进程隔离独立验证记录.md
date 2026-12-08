# P611 XPU 推理子进程隔离独立验证记录

> **避号说明**：写前 `Get-ChildItem docs\validation -Filter 'P611*'` 为空（P611 空闲）。P607 并发流占用、P608 主号+P608B、P609（本验证方 CPU 兜底态）、P610（XPU 子进程隔离实现）均已用，本次落盘 **P611**。
> 本专项为**独立验证**：不采信实现方（P610）自述，全部证据从配置/日志/进程/Windows 事件日志重取。前置基线：P609 CPU 兜底态（T+921s 零崩溃）。

---

## 一、方法论与纪律

- **单实例纪律**：启动前杀残留（含 xpu_inference_worker）、删 pid 锁、清 PYTHONEXECUTABLE。验证窗口唯一系统实例为验证方启动。
- **独立取数**：配置读 component_registry.yaml；进程读 CIM（含 ParentProcessId 父子链）；事件读 Get-WinEvent；XPU/握手/心跳证据 grep logs\tiandao.log。
- **长跑时长**：T0=2026-10-11 17:14:23，观测至 T+617s（≥600s）。1 次长跑 + 故障注入（杀 worker）。

---

## 二、状态核验（只读）

| 核验项 | 期望 | 实测 | 结论 |
|--------|------|------|------|
| `inference_runtime` | worker_xpu | `worker_xpu`（L42） | ✅ |
| `disable_xpu` | false | `false`（L45） | ✅ |
| `enable_native` | false | `false`（L16） | ✅ |
| `scripts/xpu_inference_worker.py` | 在位 | 6619 bytes | ✅ |
| `xpu_worker_client.py` | 在位 | 7939 bytes | ✅ |
| P610 已登记索引 | 已登记 | 索引正文有 `| P610 |` 行 | ✅ |
| P611 空闲 | 空闲 | `Get-ChildItem P611*` 空 | ✅ |

**进程拓扑**（CIM 实测）：
```
28764 launcher   (.venv python main.py start, WS≈4MB)
 └─28968 主进程  (uv cpython-3.10.16 main.py start, pidlock=28968, 日志 PID=28968)
     └─24140 worker壳 (.venv python .\scripts\xpu_inference_worker.py)
         └─18836 worker真实 (uv cpython .\scripts\xpu_inference_worker.py, 跑 XPU/YOLO)
```
worker 是主进程后代进程（ParentProcessId 链 28968→24140→18836）✅。

---

## 三、长跑 A 证据表

T0=2026-10-11 17:14:23。

| 时点 | 时刻 | 主进程 28968 | Flask7860 | /api/system/ping | 主进程 WS(MB) | worker 真实 PID | Application Error |
|------|------|-------------|-----------|------------------|--------------|-----------------|-------------------|
| T0 | 17:14:23 | 启动 | – | – | – | – | – |
| T+133 | 17:16:36 | ALIVE | 200 | – | – | 19092（已握手） | – |
| T+203 | 17:17:46 | ALIVE | 200 | – | – | 19092（基线） | – |
| T+248 | 17:18:31 | ALIVE | 200 | – | 21820 | **18836**（重启后） | – |
| T+315 | 17:19:39 | ALIVE | 200 | 200 | 6994 | 18836 | – |
| **T+617** | **17:24:40** | **ALIVE** | **200** | **200** | **10603** | **18836** | **零新增（整窗口）** |

- **事件日志终查**：`Get-WinEvent -FilterHashtable @{LogName='Application';ProviderName='Application Error';StartTime=T0}` → **整窗口零新增**，无 0xc0000005/0xc06d007f/0xc0000374。
- **心跳稳态**：`[P610] 心跳: ok=True degraded=True device=xpu` 每 30s 持续（17:15:12→17:18:22→17:18:52→17:19:22…），下一拍心跳 infer 成功。
- **内存**：主进程 WS 在 6994–21820MB 波动（light 模式 d_model=64 + OS Working Set Trim），非单调持续爬升；提交 PM 21–35GB。

---

## 四、故障注入 B（杀 worker，观察主进程存活+重启）

| 步骤 | 时间 | 证据 |
|------|------|------|
| 基线 worker | T+203 (17:17:46) | worker 真实 PID=19092（Parent=1576 壳）存活 |
| **Stop-Process 杀 worker** | 17:17:46 | `killed 19092` |
| 主进程存活？ | 全程 | 28968 ALIVE，Flask7860=200 |
| 新 worker spawn | 17:18:18 | 日志 `[P610] XPU worker 已 spawn pid=24140`；`[XPU-WORKER] worker 启动 pid=18836` |
| 新 worker 握手 | 17:18:22 | `[P610] worker 握手成功 device=xpu xpu=True detector=True` |
| 下一拍心跳恢复 | 17:18:22 | `[P610] 心跳: ok=True degraded=True device=xpu` |

→ **杀 worker 真实进程 19092 → 主进程全程存活不崩、Flask 200、退避后新 worker 18836 spawn 并握手成功、下一拍心跳 infer 恢复**。隔离+重启机制成立。

---

## 五、XPU 证据 C（worker 内真 XPU / 主进程 CPU）

**worker 侧（XPU 真可用）原文**：
- `[XPU-WORKER] torch.xpu.is_available()=True device=Intel(R) Arc(TM) 130T GPU (16GB)`
- `[XPU-WORKER] YOLO 检测器就绪 device=xpu weights=data/models/yolo/weights\yolov8n.pt`
- `[P610] worker 握手成功 device=xpu xpu=True detector=True`
- `[XPU-WORKER] RPC 循环就绪，等待请求`

**主进程侧（CPU，SYCL 不进主进程）原文**：
- `[P610-main-gate] 主进程 torch.xpu 已禁用（SYCL 不进主进程；XPU 推理走 worker）`
- `ComputeProbe: 计算设备 xpu 不可用: torch.xpu.is_available()=False`
- `[GPUInference] 设备=cpu batch=8`
- 硬件扫描 `xpu_available=False, pytorch_device='cpu', selected_backend='cpu_torch'`

→ XPU 推理确实跑在独立 worker 进程（xpu=True/Arc 130T/YOLO 就绪），主进程保持 CPU（xpu=False）。两者进程隔离成立。

---

## 六、逐条验收结论（四条件基线态）

| # | 验收标准 | 结论 | 证据 |
|---|----------|------|------|
| ① | ≥600s 零崩溃 | **达标** | T+617s 主进程存活、Flask/ping 全程 200、整窗口零新增 Application Error（无三类签名） |
| ② | 杀 worker 主进程存活+重启 | **达标** | 杀 19092→新 worker 18836 spawn 握手成功、主进程全程 28968 ALIVE、Flask 200、心跳恢复 |
| ③ | 推理回 XPU（worker 内证据） | **达标** | worker `torch.xpu.is_available()=True device=Arc 130T`/YOLO 就绪；主进程 xpu=False/GPUInference=cpu |
| ④ | instantiated=0 不回归 | **基本达标（抽查）** | worker 懒启动（守护线程 30s 心跳，非装配期实例化）；本次日志 grep 未再命中 `registered=2747 instantiated=0` 快照行（P610 记录与 P609 独立验证一致），如实记录 |

---

## 七、诚实边界

1. **【架构红线补强前基线态】** 用户下达三条架构级红线（强制，实现方将补强）：①禁止共享内存/跨进程传大张量（只传小对象 JSON/检测框/摘要）；②主进程永不同步阻塞等 worker（异步接收，worker 崩溃只产生 degraded 标记）；③主进程汇入队列设上限（沿用 P605 裁剪，溢出丢弃旧数据+标 degraded）。**本专项仅验证"主进程 CPU + worker XPU + 崩溃隔离重启"机制基线成立；红线终章三个用例（杀 worker→主进程持续 200；大对象误传→被拦截；队列溢出→不 OOM）待实现方补强后追加验证。**
2. **消费点改造仅做探针心跳**：真实视觉消费点（dashboard._vision_worker、camera_eye 检测器）改为向 worker 发请求的接线留后续周期；当前 worker 是独立验证态，心跳守护线程是当前实际驱动的 infer 路径。
3. **装配快照行**：本次日志 grep 未再命中 `registered=2747 instantiated=0`（P610 自测记录与 P609 独立验证一致）；条件④按"worker 懒启动非装配期实例化"佐证，未重取到快照行如实记录。
4. **故障注入方式**：杀 worker 用 `Stop-Process -Force`（不产生 Application Error 事件），非原生 abort 崩溃注入；真机 XPU abort 崩溃只死 worker 的路径未真机复现（worker 未在跑 XPU 推理时自然 abort），隔离机制按"强杀 worker→主进程存活+重启"等价验证。
5. **主进程内存波动**：WS 6994–21820MB（light 模式 + OS Working Set Trim），非单调持续爬升但绝对值偏高，未做 CPU vs XPU 吞吐对比（非验收硬指标）。
6. 工程闭环（py_compile/ruff/architecture_audit）由 P610 完成，本验证未重跑，仅抽查配置/新文件/进程证据。

---

## 八、复现与回滚命令

**复现**：
```powershell
Set-Location 'C:\Users\17880\Desktop\Tiandao-system'
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ? { $_.CommandLine -match 'Tiandao-system|xpu_inference_worker' } | Stop-Process -Force
Remove-Item 'data\states\tiandao_system.pid' -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONEXECUTABLE -ErrorAction SilentlyContinue
Start-Process .\.venv\Scripts\python.exe -ArgumentList 'main.py','start' -WorkingDirectory . -PassThru
# 观测：主进程(pidlock) / worker(xpu_inference_worker 后代) / Flask7860 / 心跳 device=xpu
# 注入：Stop-Process -Id <worker真实PID> -Force → 等~40s 查新 worker PID + 握手行
# 事件：Get-WinEvent -FilterHashtable @{LogName='Application';ProviderName='Application Error';StartTime=(Get-Date)}
```

**回滚（P610 已述）**：`component_registry.layering.disable_xpu: true` → inference_runtime=inprocess_cpu，worker 不 spawn，回到 P608 CPU 兜底稳定态。

**验证方收尾**：已 Stop-Process 主进程 28968 + worker 24140/18836 + launcher 28764、删 pid 锁；Flask 7860 已 down，无残留 tiandao/worker 进程。

---

## 九、红线终章（P610 补强后独立验证，2026-10-11 追加）

> 实现方交付 P610 追加「七、红线补强」：RPC 载荷守卫、异步主 API+后台 dispatch、有界队列。
> 本节为**独立复测**，证据自己取。配置实测：`worker_payload_limit_kb=512`、`worker_queue_max=128`；客户端 `_PAYLOAD_LIMIT=524288B`、`_QUEUE_MAX=128`。

### 9.1 状态核验（只读）
- 配置：`inference_runtime=worker_xpu` / `disable_xpu=false` / `enable_native=false` / `worker_payload_limit_kb=512` / `worker_queue_max=128`。
- 客户端代码在位：`_rpc_raw` L223–225 载荷守卫超限抛 `[P610-payload-guard]`；`infer_vision_async` L255–256 主动剔除 frame_b64/frame/tensor/audio；`_resp_q`/`_req_q` L86–88 `maxsize=_QUEUE_MAX`（128）。
- spawn 日志确认：`[P610] XPU worker 已 spawn pid=... payload_limit=524288B queue_max=128`。

### 9.2 红线用例三连（独立证据）

**R1 大对象误传→被拦截**（tmp 脚本直测客户端，已删）：
- `_rpc_raw` 发 600KB 载荷 → `RuntimeError: [P610-payload-guard] 载荷 614451B 超上限 524288B` ✅
- `infer_vision_async({"frame_b64":<600KB>,"frame":...,"tensor":...,"audio":...,"im_w":64,"im_h":48,"roi":[...]})` → 入队 req 的 params **只剩** `['im_w','im_h','roi']`，四个大键全剔除 ✅
- 主进程不崩、Flask 200。

**R2 杀 worker→主进程 200 持续**（长跑中真机）：
- 基线 worker 真实 PID=15396；17:51:40 `Stop-Process -Id 15396`。
- T+179s（17:52:01）：主进程 31100 ALIVE（WS 9744MB）、Flask=200。
- 17:52:00 日志 `[P610] XPU worker 已 spawn pid=22704` + `worker 启动 pid=28944`；17:52:04 `握手成功 device=xpu xpu=True detector=True`。
- 异步调用立即返回 degraded（不阻塞）：req_q 满时日志 `请求队列满→立即降级（不阻塞调用方）`。

**R3 队列溢出→不 OOM**（tmp 脚本压测，已删）：
- resp_q 灌 10000 行 → `resp_q size=128 (cap=128)` 封顶、`dropped=9872` ✅
- req_q 灌满 128 后 extra puts → 日志 `请求队列满→立即降级（不阻塞调用方）`，不阻塞调用方 ✅
- 主进程内存平稳：长跑 WS 在 5797–9744MB 波动（OS Working Set Trim），无无界爬升。

### 9.3 红线补强后长跑回归（T0=17:49:03）

| 时点 | 主进程 31100 | Flask | ping | worker 真实 PID | 心跳 | Application Error |
|------|-------------|-------|------|-----------------|------|-------------------|
| T+137 | ALIVE | 200 | – | 15396（已握手） | steady | – |
| T+179 | ALIVE | 200 | – | **28944**（杀 15396 后重启） | – | – |
| T+624 | ALIVE | 200 | 200 | 28944 | ok=True device=xpu 每30s | **零新增（整窗口）** |

- 整窗口（含杀 worker）零新增 Application Error，无 0xc0000005/0xc06d007f/0xc0000374。
- 新 worker 28944 握手成功 device=xpu、YOLO 就绪、心跳 steady。

### 9.4 最终逐条验收结论（原四条 + 红线 1/2/3，共七条）

| # | 标准 | 结论 |
|---|------|------|
| ① | ≥600s 零崩溃 | **达标**（T+624s、零 Application Error） |
| ② | 杀 worker 主进程存活+重启 | **达标**（15396→28944 握手成功） |
| ③ | 推理回 XPU（worker 内证据） | **达标**（worker xpu=True/Arc130T；主进程 xpu=False） |
| ④ | instantiated=0 不回归 | **基本达标（抽查）**（worker 懒启动） |
| ⑤ | 红线1 禁传大张量 | **达标**（600KB 载荷被 `[P610-payload-guard]` 拦截；大键剔除） |
| ⑥ | 红线2 主进程不同步阻塞等 worker | **达标**（async 立即返回；同步 RPC 仅后台 dispatch 线程；req_q 满立即降级） |
| ⑦ | 红线3 汇入队列有上限 | **达标**（resp_q/req_q maxsize=128；10000 行灌后 size=128、dropped=9872） |

### 9.5 诚实边界（更新）
- 真实视觉消费点（dashboard._vision_worker、camera_eye 检测器）改接 worker 发请求的接线**仍留后续周期**；本次验证为"补强后机制态"（探针心跳驱动 infer），非生产消费点全链路。
- R1/R3 为客户端单元级压测（mock proc / 直测队列），非真机 worker 边跑大模型边灌数据；R2 为强杀 worker（非原生 abort 自然崩溃）等价验证。
- 工程闭环（py_compile/ruff/audit）由 P610 完成，本验证未重跑。
- 验证方收尾（红线轮）：已 Stop-Process 主进程 31100 + worker 22704/28944 + launcher 30436、删 pid 锁、删 tmp 压测脚本；Flask 7860 down、无残留。

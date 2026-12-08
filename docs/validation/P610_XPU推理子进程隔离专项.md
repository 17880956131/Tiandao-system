# P610 XPU 推理子进程隔离专项

> 日期：2026-10-11 ｜ 状态：✅ 已完成（冒烟 A/B/C 通过）｜ P 编号：P610（写前 `Get-ChildItem docs\validation -Filter P610*` 复核空闲）
> 前置：P608 依赖分层（L0/L1/L2 + main.py early-gate 原生 import 禁入闸 + torch.xpu 禁用补丁）；P609 独立验证（T+921s 零崩溃，CPU 兜底态）。

---

## 一、背景与目标

P608 已坐实根因：本机 Intel Arc 130T 的 XPU 运行时（SYCL/LevelZero）在主进程内 abort 硬崩（0xc06d007f，P590 先例：video_encoder/optical_flow 已因 XPU 硬崩钉 CPU）。P608 用 early-gate monkeypatch `torch.xpu.is_available→False` 让主进程**CPU 兜底**，系统稳定但放弃了 XPU 加速。

本目标：把 XPU 推理从主进程搬进独立 worker 子进程——主进程保持 CPU 稳定（SYCL **永不**进主进程），XPU 推理（YOLO 视觉检测为首，stdio JSON-RPC 可扩展）跑 worker；worker 原生 abort 只死自己，主进程检测后自动重启 worker。交付态 `inference_runtime: worker_xpu` / `disable_xpu: false`（推理回 XPU，走 worker）。

---

## 二、勘察结论（IPC 选型）

勘察 `src/common/L3_0_base/inter_system_communication/`（grpc/mdf/udp_discovery 等）后，判定：现成 RPC 机制对"单模型推理 worker"过重。**复用 `mcp_hub.py` 已验证的 stdio JSON-RPC 行协议**（`_spawn_client` Popen stdin/stdout PIPE、`_rpc` 写一行读一行）——轻量、已有先例、不引入 gRPC 依赖。

worker 宿主脚本同 `scripts/check_gpu_deps.py` 子进程先例（start.py GPU-DEPS 块用 `sys.executable` spawn）。YOLO 后端复用既有 `YOLODetectorBackend(...).load_model().detect(np.ndarray)`，权重走 `resolve('data_models_dir')/models/yolo/weights/yolov8n.pt`（实测存在）。

---

## 三、改动清单

| 文件 | 改动 | 为什么 |
|------|------|--------|
| `scripts/xpu_inference_worker.py`（新建） | XPU worker 宿主：env `TIANDAO_WORKER_ROLE=inference_xpu` 闸门（非此角色 exit 2）；**不装** early-gate blocklist/xpu 补丁（worker 需要 torch.xpu/ultralytics/cv2）；stdio JSON-RPC 循环 op=ping/infer_vision；stderr 打 `[XPU-WORKER]` 结构化日志 | 独立进程跑 XPU，SYCL 崩溃只死自己 |
| `src/.../hardware/unified/hardware/xpu_worker_client.py`（新建） | `XPUWorkerClient` + 模块级懒单例 `get_xpu_worker_client()`：懒 spawn（sys.executable + worker 脚本）、stdout reader 线程+queue 30s 超时、stderr 转发主进程 logger、退避 5s 重启、连续 3 崩永久降级入 degraded_services、shutdown 杀 worker | 主进程侧：worker 未就绪/超时/掉线→降级空结果，主进程不崩不阻塞 |
| `configs/common/registries/component_registry.yaml` | layering 段加 `inference_runtime: worker_xpu` + `disable_xpu: false`（兼容映射：true→inprocess_cpu，false→worker_xpu） | 路由开关：主进程永远 CPU；XPU 推理走 worker |
| `main.py` early-gate | torch.xpu 禁用补丁改为**主进程无条件保留**（`if TIANDAO_WORKER_ROLE != "inference_xpu"` 才打补丁）；worker 是独立进程不打补丁 | 保护主进程：SYCL 永不进主进程 |
| `scripts/start.py` | Flask 早启动后、GPU-DEPS/bootstrap 前，起守护线程 `_p610_worker_probe`：每 30s 发一次空帧心跳 infer_vision；worker 死→下一拍 ensure_worker 退避重启 | 懒启动（不随装配实例化，保 instantiated=0）+ 主动心跳证明 XPU 链路+触发重启 |
| `configs/model/module_registry/common/102_common_L4_0_engines_hardware.yaml` | 注册 `xpu_worker_client`（XPUWorkerClient, service_client） | 消除 architecture_audit REG-001 ERROR |

---

## 四、自测验证记录

### 冒烟 A（主进程稳）
- T0=16:57:48，主进程 PID 24364。
- **T+620s** 主进程存活（5094MB）、Flask 7860=200。
- 装配指标 `[P593] registered=2747 instantiated=0 referenced=715`（日志确认）。
- 事件日志 `Get-WinEvent Application Id=1000` 窗口自 T0 起 **零新增**（无 0xc0000005/0xc06d007f/0xc0000374）。

### 冒烟 B（隔离+重启）
- 16:59:43 `Stop-Process -Id 22336`（worker PID）。
- 17:00:15（下一拍心跳+5s 退避）新 worker **spawn pid=19772**、握手成功 device=xpu。
- 主进程全程存活、Flask 200、心跳恢复 `ok=True device=xpu`。

### 冒烟 C（XPU 证据）
- worker 日志：`[XPU-WORKER] YOLO 检测器就绪 device=xpu weights=data/models/yolo/weights/yolov8n.pt`。
- 客户端：`[P610] worker 握手成功 device=xpu xpu=True detector=True`。
- 心跳稳态每 30s `ok=True degraded=True device=xpu`（空帧推理→降级占位，非崩溃）。
- 主进程日志 GPUInference 设备=cpu、xpu=False（early-gate 补丁生效）。

### 工程闭环
- py_compile 4 文件：OK。
- ruff：All checks passed。
- architecture_audit：CRITICAL=0 / ERROR=0 / WARNING=2（training_engine.py 1031 行、dashboard.py 1011 行，均既有 CODE-LEN，无新增）。

---

## 五、诚实边界与遗留

1. **本周期只落地 YOLO 视觉检测链**（op=infer_vision）；其余 XPU 推理链（STT/OCR/video encoder）worker RPC 协议可扩展，未逐个迁移——后续周期按需加 op。
2. **消费点改造仅做了探针心跳**：真实视觉消费点（dashboard._vision_worker、camera_eye 检测器）改为向 worker 发请求的接线留后续周期；当前 worker 是独立验证态，证明"隔离+重启+XPU"机制成立。
3. **心跳探针是验证用守护线程**（60 拍≈30min 窗口），证明链路用；生产可按需改成事件驱动（首帧推理才 spawn）。
4. CPU vs XPU 单帧吞吐对比未测（非验收硬指标）；取舍留给决策：P601 推理归 XPU vs 本机 Arc XPU 运行时 abort 硬崩（P590 先例已钉 video_encoder/optical_flow CPU）。当前稳定配置 = **主进程 CPU + worker XPU**。

## 六、回滚命令

- 全局回退进程内 CPU：`component_registry.layering.disable_xpu: true`（→ inference_runtime=inprocess_cpu，worker 不 spawn）。
- 单模块：删 `102_common_L4_0_engines_hardware.yaml` 中 `xpu_worker_client` 条目；删 start.py `_p610_worker_probe` 块；worker/客户端文件保留不删。
- early-gate 回退：main.py torch.xpu 补丁块注释即恢复 XPU（主进程会复现硬崩，仅用于对照）。

---

## 七、红线补强（2026-10-11 追加）

用户补三条架构级红线，已落到实现并自测覆盖。

### 7.1 三条设计决策及理由

**红线 1：禁止跨进程传大张量。**
- RPC 载荷大小守卫：客户端 `_rpc_raw` 发送前检查 `len(payload)>layering.worker_payload_limit_kb(默认512KB)` → 抛 `[P610-payload-guard]`，主进程不崩；worker 侧 `_rpc` 主循环同样拒超限行（纵深防御）。
- `infer_vision` 协议去掉 `frame_b64`，只收小参数（im_w/im_h/roi/timestamp/config）；客户端 `infer_vision_async` 主动 `pop` 掉 frame_b64/frame/tensor/audio 键。
- 理由：共享内存段映射进主进程地址空间 = 重新打开原生传染路径；帧/音频/中间张量在 worker 内部取，只把结论（检测框/文本/JSON）传回主进程。

**红线 2：主进程永不同步阻塞等 worker。**
- 主 API 改异步 `infer_vision_async(params, callback)`：立即返回（实测 0.000s）；后台 `_dispatch_loop` 线程做有界 RPC + 握手后回调。
- worker 无响应/崩溃 → 回调立即拿 degraded，不阻塞。
- 唯一同步等待（`_resp_q.get(timeout)`、握手 60s）只发生在独立 dispatch/心跳后台线程；**绝不**进 Flask 请求/装配链/主循环（`infer_vision` 同步封装已注释标红"仅后台线程用"）。

**红线 3：主进程侧汇入队列有上限。**
- `_resp_q`/`_req_q` 改 `queue.Queue(maxsize=layering.worker_queue_max=128)`；reader 满时 `get_nowait` 丢最旧 + `dropped` 计数 + 记 degraded 日志，绝不 put 无限阻塞；EOF 哨兵保留。

### 7.2 改动清单（本追加）

| 文件 | 改动 |
|------|------|
| `component_registry.yaml` | layering 加 `worker_payload_limit_kb:512` + `worker_queue_max:128` |
| `xpu_worker_client.py` | 重写：`infer_vision_async` 异步主 API + `_dispatch_loop` 后台线程；载荷守卫；有界双队列丢旧；`infer_vision` 同步封装标红仅后台用 |
| `xpu_inference_worker.py` | 行大小守卫（拒超 512KB 行）；infer_vision 走小参数不收 frame_b64 |

### 7.3 三个自测用例结果（tmp/ 脚本，用后已删）

- **R1 载荷守卫**：构造 524433B 请求 → 客户端拦截 `[P610-payload-guard] 载荷 524433B 超上限 524288B`，主进程不崩。**PASS**。
- **R2 异步不阻塞**：无 worker 状态下 `infer_vision_async` 返回耗时 0.000s（<0.1s），不阻塞调用方；worker 死 → 回调 degraded。**PASS**。
- **R3 有界队列**：模拟 worker 灌 10000 行 stdout → `resp_q size=128 dropped=9872`，进程内存稳定 294MB，有"应答队列满→丢旧行"降级记录。**PASS**。

### 7.4 补强后冒烟复跑（≥600s）

- T0=17:35:47，主进程 PID 23012。
- T+625s 主进程存活、Flask 7860=200。
- worker spawn pid=20596、`payload_limit=524288B`、握手 device=xpu、心跳 steady `ok=True device=xpu` 至 17:46:09。
- 事件日志窗口自 T0 起**零新增** Application Error（无 0xc0000005/0xc06d007f/0xc0000374）。
- 装配 `[P593] registered=2704 instantiated=0`（instantiated=0 保持；registered 略低于 2747 是装配未完全收尾即杀进程，如实记录）。

### 7.5 工程闭环

- py_compile 改动文件 OK；ruff All checks passed；architecture_audit CRITICAL=0/ERROR=0/WARNING=2（既有 training_engine 1031 + dashboard 1011，无新增）。

### 7.6 回滚命令更新

- 载荷/队列上限：改 `layering.worker_payload_limit_kb` / `worker_queue_max` 即调，无需改代码。
- 异步回同步：把消费点直接调 `infer_vision()`（同步封装）——仅限后台线程，禁止进 Flask/主循环。


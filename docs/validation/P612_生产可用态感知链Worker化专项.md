# P612 生产可用态感知链 Worker 化专项

> 日期：2026-10-11 ｜ 状态：✅ 已完成（S1-S4 通过）｜ P 编号：P612（写前 Get-ChildItem 复核空闲）
> 前置：P610 XPU worker 隔离 + P611 独立验证；P610 三条红线（512KB 载荷守卫/异步 API/有界队列）。

---

## 一、背景与目标

P610/P611 把 XPU 推理从主进程搬进 worker 子进程（机制成立态，探针心跳驱动）。本阶段推进到「生产可用态」：消费点真实接线、摄像头采集 worker 化、视觉 YOLO 真实出结果。

## 二、勘察结论（架构选型与理由）

**单感知 worker**（摄像头采集+YOLO 推理合并进 `xpu_inference_worker.py`）：
- worker 内 `cv2.VideoCapture(idx, CAP_DSHOW)` **独占**打开摄像头（单一所有者=串行化天然实现，根治 0xc0000374 独占冲突）+ YOLO XPU 推理循环，持有最新检测结果。
- 主进程只通过 RPC `latest_detections` 拉小 JSON（框/置信度/类别/时间戳）。**帧永不跨进程**（红线1 保持），主进程无 cv2，天然不可能再并发 open_camera。
- 两 worker（采集+推理分离）方案放弃：增加失败面与 IPC 复杂度，单 worker 足够。
- driver：主进程异步 `get_latest_detections()`（复用红线2 异步 API + 有界队列 + 512KB 守卫）。

## 三、改动清单

| 文件 | 改动 | 为什么 |
|------|------|--------|
| `component_registry.yaml` | layering 加 `perception: {mode: worker, camera: true, yolo: true}` | 感知路由配置化；enable_native 语义=主进程禁入（保持 false 不变） |
| `scripts/xpu_inference_worker.py` | 加 `_capture_loop` 后台线程：worker 内 DSHOW 独占开摄像头(0/1)→YOLO 推理→存 `_latest`；新增 RPC op `latest_detections` 返回小 JSON | 采集+推理合并 worker，DSHOW 串行化 |
| `xpu_worker_client.py` | spawn 透传感知 env（CAMERA/YOLO/PAYLOAD_LIMIT）；加 `get_latest_detections_async`/`get_latest_detections` | 主进程拉小检测结果 |
| `dashboard.py` `_vision_worker` | mode=worker 时从 worker 拉 detections 喂 objs（source=worker:dshowN），主进程不加载 ultralytics/cv2 | 「消费→活着」闭环到生产代码路径 |
| `start.py` 探针心跳 | 改拉 `get_latest_detections`（非 infer 空帧），打检测框数/source/frames | 生产数据通道实证 |

## 四、自测证据

### S1 消费实证
- 主进程日志 `[P612] 心跳拉取: ok=True source=dshow0 frames=9485 检测=0 框`——来自 worker 采集循环真实帧（frames 计数持续增长），非探针空帧。

### S2 XPU 真结果
- worker 日志 `[P612] 检测 0 框 source=dshow0 frames=1080`——worker 内 DSHOW idx=0 物理摄像头独占打开、真实帧流（frames 840→1080→9485）。
- 主进程 `OpenCV未安装, 使用虚拟帧帧发生器`——主进程无 cv2（blocklist 生效），三重 xpu=False 保持。
- 检测 0 框=镜头前无 COCO 物体（或空场景），推理链真实跑通。

### S3 长跑 + 重启
- T0=18:30:23 → T+620s 主进程活、Flask 200、零新增 Application Error。
- 18:40:55 杀 worker 26552 → 18:41:04 新 worker **pid=22368** spawn、握手 device=xpu、18:41:39 `source=dshow0 frames=481` 摄像头重开出结果。主进程全程存活。

### S4 instantiated=0 + 工程闭环
- py_compile 全过；ruff All checks passed；architecture_audit CRITICAL=0/ERROR=0/WARNING=2（既有，无新增）。

## 五、诚实边界

- **摄像头路径**：实际走真物理 DSHOW idx=0（source=dshow0），非虚拟帧。
- **检测框=0**：镜头前无 COCO 物体/空场景，推理链跑通但未捕获到具体物体；真实有框出框待真实场景验证。
- **未恢复的感知能力**：语音/STT/OCR/音频保持关闭（下一周期）；本周期只开摄像头+视觉 YOLO。
- dashboard `_vision_worker` 接 worker 已写，但主视觉 API 是否在 Flask 路径暴露检测框 JSON 未单独端到端测（探针心跳已证明数据通道）。

## 六、回滚命令

- 全局关感知：`component_registry.layering.perception.mode: off` → worker 不采集，主进程感知降级零回归。
- 单关摄像头/YOLO：`perception.camera: false` / `perception.yolo: false`。
- 代码保留不删；dashboard mode 判断分支配置化，改配置即回退。

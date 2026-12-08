# P879-1 视觉链路架构决策：worker 缩略图过 RPC 选型（T1 根因决策线）

> **生成日期**：2026-10-23 ｜ **作者**：天道系统 AI 决策线（豆包 Doubao 子智能体；生成模型版本不可见，不编造模型名）｜ **生成方式**：AI 决策分析（本地代码/日志/文档实查，无模拟数据）｜ **复核**：未独立复核（决策线自查）
> **工具来源**：本地实查（logs/tiandao.log PID 86168、src/、configs/、docs/validation/）
> 关联：P608（原生禁入闸/崩溃定位）、P610（XPU worker 隔离三红线）、P612（感知链 Worker 化/帧不跨进程）、P607（L2 虚拟门）、P563（视觉训练虚拟门控）、P867（cv2 移出禁入名单）、P655（物理设备端到端实证）、P866（内存红线）
> 状态：**决策已下（选 B，界定式放松）；本轮为决策线，未改任何代码/规则，实施规格见 §三，待批准后由独立执行线下实例落地**

---

## 一、根因：现象 → 成因链（先回答"为什么会产生这些问题"）

### 1.1 现象实锤（运行实例 PID 86168，logs/tiandao.log，2026-10-23 18:19→19:37）

| # | 现象（日志原文要点） | 最新计数 |
|---|---|---|
| E1 | `[P612] 检测 0 框 source=dshow0 frames=49500`（xpu_worker，frames 持续涨、框恒 0） | frames≈49.5k，0 框 |
| E2 | `[HardwarePool] 采集状态 cam0: 模式=虚拟 frames=0 audio=0 touch=0 errors=0` | pool frames 恒 0 |
| E3 | `[禁假] 虚拟模式拒绝合成帧推池（累计拒绝=48700）——无真实摄像头则不产假视觉` | 拒绝 48.7k |
| E4 | `[P563] 视觉训练跳过: 虚拟模式（累计跳过=530）`；全程 `视觉训练步: step=` 成功计数 = **0** | 跳过 530，训练 0 步 |
| E5 | `YoloVision: [规则R] YOLO 权重未加载（unavailable），降级 cv2 特征检测 source='cv_fallback'`（主进程侧，周期性） | 降级贯穿全程 |
| E6 | `mss未安装，桌面屏幕捕获不可用`（实为 P608 闸门禁入 mss，非未安装；venv 内 mss 实测可 import） | 屏捕关 |
| E7 | 内存低水位：`系统可用内存 1.1GB < 3GB 低水位 → 强制回收缓存`（P866 敏感） | 可用≈1.1GB |

### 1.2 断点定位：像素到底断在哪一环（本线核心查证，未跳过）

逐环核查 `scripts/xpu_inference_worker.py` `_capture_loop`（L104-167）：

| 环节 | 判定 | 证据 |
|---|---|---|
| ① 采集（worker 内 DSHOW） | **像素真实到达 worker，未断** | L135 `ok, frame = cap.read()`；L136 `if not ok or frame is None: continue`；**`_latest["frames"] += 1`（L159）只在 frame 非 None 后执行**。source 全程=dshow0（1523 条 P612 日志，无一条 virtual/static/none），证明 `cap.read()` 成功约 4.95 万次，驱动吐出真实像素缓冲。worker 握手 `device=xpu xpu=True detector=True`（18:19:06），`摄像头已独占打开 DSHOW idx=0`（18:19:06）。 |
| ② 检测（worker 内 YOLO） | **跑通但 0 框** | 全程无 `YOLO 推理失败` 异常日志；0 框 = 空场景/无 COCO 目标（P612 S2、P655 §三同口径：办公室空场景），非推理崩溃。此环**不是**训练断因。 |
| ③ 传输（worker→主进程） | **断：P612 红线只传小 JSON，像素永不跨进程** | worker RPC `latest_detections`（L206-213）只回 `detections/updated_at/source/frames`，无像素；P610 红线1 禁传大张量/帧（worker L193、client L264-265 剥离 frame_b64/frame/tensor/audio）。 |
| ④ 训练（主进程 P563） | **断：fail-closed 虚拟门控拦截** | `training_step_mixin.py` L2203 `if getattr(CAMERA_EYE,'_virtual_mode',True): 跳过`；CAMERA_EYE 的 `_virtual_mode` 来自 `hw_pool.is_virtual`（camera_eye.py L171），pool 被 P607 强制虚拟（pool.py L228-232）→ fail-closed 默认 True → 不取帧、不训、不写 buffer。L337 另一处摄像头拉取门控同理。 |

**结论：真实像素存在于 worker 进程内（①通），死在 ③传输红线 与 ④训练门控 两道设计态闸门；②检测空框是场景问题，与训练断因无关。**

### 1.3 成因链：设计态红线 × 禁假原则 × 设备现实如何冲突

```
设备现实：DSHOW idx=0 真在线，cap.read() 成功 4.95 万次（真像素在 worker），
          但镜头前空场景 → YOLO 0 框（P655 历史同景）。
        ×
P607 虚拟门（pool.py L217-232）：enable_native=false → 主进程不扫描/不打开物理
          DSHOW（防 0xc06d007f DLL 状态损坏）→ pool.is_virtual=True。
        ×
P612 帧不跨进程（P610 红线1）：原生句柄/帧/张量不进主进程地址空间，只回结论 JSON。
        ×
P563 fail-closed（training_step_mixin.py L2203/L337）：_virtual_mode 缺失按虚拟处理，
          虚拟不取帧/不训/不写 buffer（禁假：合成帧不得冒充真实摄像头帧）。
        ×
禁假原则（E3/E6 + camera_eye.py L378-384/L680-684）：无真实帧 → 拒绝噪声/零矩阵/
          虚拟帧冒充。
        ↓
worker 独吞真实像素；主进程 pool 空、CAMERA_EYE 虚拟、视觉编码器 0 训练步；
系统"在跑"（心跳/意识注入/听觉触觉真训）但视觉轴诚实空转——这是三道防线
**互相叠加**的结果，不是某一处 bug：单独修任何一环都会撞另一道红线。
```

**为什么主进程侧 YoloVision 也降级（E5）**：主进程 `ultralytics` 在 P608 禁入名单（component_registry.yaml L27）→ `_load_torch` ImportError → fallback_cv；且主进程本就无帧可检，降级日志是"无权重+无帧"的双重如实标注，与 worker 内 YOLO（真加载、真推理、空场景 0 框）是两条独立链路，不要混为一谈。

---

## 二、决策：三选项量化比较 → 选 B（界定式放松 P612）

### 2.1 量化比较（收益/风险/带宽/内存/禁假/规则成本）

| 维度 | **A 主池持镜**（pool 重开 DSHOW 常驻采集） | **B worker 缩略图过 RPC**（本线选定） | **C 维持诚实跳过**（现状） |
|---|---|---|---|
| 可测收益 | 帧入 pool，但视觉编码器能否训仍受下游门控牵制 | 真实像素入训：`[P563] 视觉训练步 step=N loss=非零真实值` 出现；worker 缩略图帧数>0 | **0**：维持跳过 530→增长，视觉轴 0 步永久 |
| 崩溃风险 | **高**：主进程常驻 15fps DSHOW = 重开 P607 门控的 0xc06d007f 窗口 + 与 worker 独占句柄冲突 → 0xc0000374 堆损坏（P608 §崩溃表 L27-28 坐实）；P867 只放行 short open-read-release，明确排除"8min 常驻 read" | **低**：主进程不开设备、不引被禁原生（见 §2.2 崩溃面消除论证）；既有 512KB 守卫 + 有界队列 + 真实源门控兜底 | 零 |
| 带宽（RPC） | 无 RPC，但占设备句柄 | 64×64×3 uint8=12,288B(12KB)，base64=16,384B(16KB)/次；按需拉取（~2s/次，非拉流）« 512KB 守卫；队列背压上限 128×16KB≈2.0MB | 零 |
| 内存（P866，当前可用仅 1.1GB） | 主进程常驻帧缓冲，压力大 | 单帧 12KB；环形缓冲 max_size=1000 最坏≈12MB，按需覆盖，无常驻大图 | 零 |
| 禁假合规 | 合规（真设备）但不稳 | **合规**：真实像素降采样；virtual/none/degraded 源仍拒采，不产合成 | 合规 |
| 规则成本 | 推翻 P607/P608 门控，成本最大、回滚难 | **界定式放松** P612（非废除）：走 PROJECT_RULES.md + check_rule_sync --fix | 无 |
| 场景现实 | 同（空场景） | 空场景信号弱但真实；目标入框即有真实监督信号 | 同 |

### 2.2 B 的安全前提论证：cv2/原生崩溃面是否已随 P608 + worker 隔离消除

两类历史崩溃签名（P608 崩溃定位表 L27-28、P609 T+921s 零 Application Error 实证）：

| 崩溃签名 | 历史触发点 | B 是否重新触发 | 论证 |
|---|---|---|---|
| 0xc06d007f KERNELBASE | 主进程并发首载原生（ultralytics/SYCL/sounddevice/whisper/onnxruntime） | **否** | B 在主进程只做 stdlib base64 解码 + numpy `frombuffer` + torch CPU 张量，**不 import 任何禁入名单模块**，SYCL 仍被 P610 补丁挡在主进程外。 |
| 0xc0000374 ntdll 堆损坏 | pool 多组件并发 `open_camera_silently`（DSHOW 独占冲突）；DXGI/ImageGrab 高频截屏 | **否** | DSHOW 独占句柄仍只在 worker；主进程**不开 VideoCapture**；mss/DXGI 路径 B 不碰（屏捕仍关）。 |

补充：cv2 在主进程已于 P867 移出禁入名单，但 B **连主进程 cv2 都不需要**（解码走 numpy），因此 P867"short open-read-release"边界也不被突破。P610 三红线中，红线2（不同步阻塞）、红线3（有界队列）原样保留；仅红线1 从"帧永不跨进程"**界定**为"原生句柄/全分辨率帧/共享内存/中间张量永不跨进程；worker 内编码的低保真缩略图字节例外"。

### 2.3 决策

**选 B：worker 64×64 缩略图经既有 `latest_detections` 通道回传主进程，喂 P563 视觉训练步。**

- 否决 A：重开已被 P608/P607 坐实的崩溃面，与隔离架构背道而驰，不推荐。
- 否决 C 作为终态：C 是 B 未批准前的维持态，零风险但让已在线的真实像素永久闲置、视觉编码器永远拿不到真实输入，不符合 L5 消费层"找到调用方"导向（规则V 精神）。
- B 不是"看起来在跑"：传输的是 worker 真采集的像素降采样，virtual/none/degraded 源依旧拒采，禁假不破。

**本轮边界（决策线纪律）**：运行实例 PID 86168 禁扰、并行线在途文件多（sandbox.py/fusion_weight.py/quantum_neuron.py/_features.py/weight_registry.yaml/routes.yaml 等，本线一律不碰），故本轮只交付决策 + 规则变更草案 + 文件级实施规格，**不落地代码、不改共享规则真源**；批准后由独立执行线下实例实施。

---

## 三、实施规格（批准后下实例执行；本轮未改动）

### 3.1 规则变更记录（正式放松路径，必须先于代码）

1. `PROJECT_RULES.md` 规则O（进程架构铁律）增补一款 P612 缩略图例外：
   > **[P879-1 缩略图例外]** 原生设备句柄、全分辨率帧、共享内存段、中间张量永不跨进程（P610 红线1 保持）；唯一例外：worker 内对真实 dshow*/static* 源编码的低保真缩略图字节（尺寸受 `worker_payload_limit_kb` 约束、纯字节无句柄、无共享内存、真实源门控），可经 stdio JSON-RPC 回主进程供训练；主进程仍禁止打开设备句柄、禁止 import 禁入原生名单模块。
2. 同步修订 P610 §7.1 红线1、P612 §二"帧永不跨进程"措辞为界定版（注明例外指向 P879-1）。
3. 运行 `python scripts/check_rule_sync.py --fix` 重建指针壳（v2 指针壳方案，日常改根即可，--fix 为按需重建）。

### 3.2 配置（P363，不硬编码；component_registry.yaml `layering.perception` 段增补）

```yaml
  perception:
    mode: worker
    camera: true
    yolo: true
    thumbnail:
      enabled: true          # P879-1：worker 缩略图回传开关，false 即回退现状 C
      size: 64               # 与 P563 插值目标 64×64 对齐，主进程免 resize
      max_bytes: 20480       # 16KB 实测 + 余量，« 512KB 守卫；超限 worker 放弃本次缩略图
```

### 3.3 文件级改动点（diff 级规格，非本轮落地）

| 文件 | 改动 | 红线遵守 |
|---|---|---|
| `scripts/xpu_inference_worker.py` `_capture_loop` L132-162 | 帧到手后（L135 成功分支）按配置 `cv2.resize` 到 64×64 → `tobytes()` → base64，缓存进 `_latest["thumb_b64"]/["thumb_shape"]`；仅 source=dshow*/static* 缓存；响应 `latest_detections`（L206-213）附加该字段；超 `max_bytes` 则不附 | 编码在 worker 内（原生留在 worker）；virtual 不产图 |
| `src/.../xpu_worker_client.py` | `latest_detections` 响应原样透传新字段；响应侧加尺寸上限校验，超限丢弃 thumb（保留 detections） | 红线2/3 不动；512KB 守卫保留 |
| `src/.../vision/sources/camera_eye.py` `_bridge_worker_detections` L414-454 | 真实源（dshow/static）且响应带 thumb_b64 时：base64→`np.frombuffer`→reshape(64,64,3) uint8，存入新增 `self._worker_thumb`（**不翻转 `_virtual_mode`**，pool 虚拟门原样保留） | 不开设备、不引禁入原生；非真实源不采信（L444 门控扩展） |
| `src/common/L5_1_system/training_step_mixin.py` P563 视觉块 L2197-2241 | 取帧顺序：`_worker_thumb` 优先 → 否则 pool `_frame_buffer`；门控改"两路皆无才 fail-closed 跳过"；入 buffer 带 `source="worker:dshowN", real=True` | 无真实源仍跳过；不写合成帧 |

**明确不做**：主进程不开 DSHOW、不恢复 mss 屏捕、不传全分辨率帧/JPEG 大流、不共享内存映射、不放松 ultralytics/onnxruntime/sounddevice 等任何名单项。

---

## 四、可测判据与验证方式（全部可复现）

### 4.1 达标判据（下实例启动后应看到）

1. **像素回传**：worker 心跳/桥接日志出现缩略图非空计数，`worker_visual_frames`（camera_eye.py L447 已有字段）持续增长 >0；响应 `< max_bytes`（20KB）。
2. **视觉训练真步**：日志出现 `[P563] 视觉训练步: step=N loss=%.4f (真实摄像头帧/worker缩略图)`，**N 增长、loss 为真实反传浮点**（非 0.0000 占位、非"跳过"）；对照本次运行该计数=0。
3. **稳定性**：观察窗口内零新增 Application Error（0xc06d007f/0xc0000374/0xc0000005），主进程存活、Flask 200。
4. **禁假不破**：worker source=virtual/none/degraded 时仍无 thumb 入训；E3 类拒采日志在无源场景继续出现。
5. **内存**：工作集无新增常驻大图（P866），低水位回收行为不恶化。

### 4.2 验证步骤（执行线落地时执行）

- `py_compile` 全部触碰文件（worker/client/camera_eye/mixin）通过。
- `python scripts/architecture_audit.py` 无新增 WARNING。
- 配置开关回退实验：`perception.thumbnail.enabled: false` → 行为回到现状 C（零回归）。
- 静态受控场景备用通道：`TIANDAO_WORKER_STATIC_IMAGE`（P616）注入真实图片文件，验证 thumb 非空与训练步（不受空场景影响）。

---

## 五、遗留边界（诚实声明）

1. **空场景/黑帧未取证**：本轮禁扰运行实例，未另开摄像头核验画面亮度/内容（第二路 DSHOW 打开可能抢占 worker 独占句柄，故不做）。frames 计数只能证明"驱动吐帧成功"，不能证明"画面有内容"；P655 历史记录为办公室空场景。下实例可在 worker 侧加**不跨进程**的亮度均值/方差日志（`frame.mean()/std()`）自证非黑帧，零 RPC 成本。
2. **0 框 ≠ 链路断**：检测轴（YOLO 目标检出）与训练轴（编码器吃真实像素自监督）分离；B 打通的是训练轴，不保证出现检测框，目标入框前 0 框如实保留。
3. **mss 屏捕仍关闭**：B 不恢复屏幕捕获，E6 维持。
4. **内存敏感**：当前可用仅 1.1GB，B 采用按需拉取小缩略图，禁止演变为帧流常驻缓冲；若低水位持续，优先保听觉/触觉已真训模态。
5. **本轮零代码改动**：未 Edit 任何源文件、未改规则真源、未提交；实施需独立执行线按 §三落地，并遵守规则S（仅 git add 本线文件）、规则T（测试相对路径）、pre-commit 全钩子通过。
6. **主进程 YoloVision fallback_cv（E5）维持**：其修复属"主进程是否需要 YOLO"的独立议题，不在本决策线范围；worker 内 YOLO 才是检测真链路。

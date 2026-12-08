# R8 四断点只读调研清单：camera/rgb 消费链与视觉训练链路（2026-10-27）

> 建立时间：2026-10-27 ｜ 作者：天道系统 AI 治理线（R8 断点调研链代理）｜ 工具来源：本地代码/日志只读实查（未修改任何代码与配置，未执行 git 操作，未触碰运行中 r8 进程）
> 生成模型：AI 助手（模型版本不可见诚实约束：不编造模型名）
> 性质：**只读调研清单，非 P 专项文档**（未申请 P 编号，规则 M 编号闸门不适用）。四断点建议一律**未实施**，标注于各节。
> 关联：P913（RTSP 视觉源）、P490（感知源2兜底）、P563（神经训练循环）、P879-14（图文/音义对齐装配）、P761（训练帧预编码槽）、P891（无梯度守卫）、P366（优化器组注册）、P711（梯度诊断）

## 〇、结论总览

| 断点 | 判定 | 一句话结论 | 建议状态 |
|---|---|---|---|
| A. camera/rgb 实际消费无日志证据 | **未闭环** | 推送/订阅有实证，消费侧全静默（P490 裸 except、consumed 计数器无 dump、sensory 组件未 start） | 加 3 处纯增量日志，未实施 |
| B. P563 视觉步数据源 | **摄像头数据进训练未成立** | P563 视觉步吃 PIL ImageGrab 真实桌面截屏（非 mss、非假帧），不读 camera/rgb | 虚拟分支加"优先读 CameraEye 缓冲"配置开关，未实施 |
| C. neuro_visual_alignment loss=0.0000 | **真空配对 + no_grad 截断**（"活着≠有效"实锤） | 组件已进训练图但主批永不携带文本侧键→诚实零损失；tick 真实配对被 no_grad 包死 60 步不降；另发现 sft 空参数假训练被 P361 包装成成功 | 先明示挂起止损，未实施 |
| D. CameraEye"虚拟模式" vs RTSP 真推 | **非真矛盾**（断点已闭环） | RTSP push 天然豁免虚拟闸门（pool.py:491-493 无 virtual 检查）；"模式=虚拟 frames=N"是共享计数器假象 | 记账口径拆分（必改）+ 文案（可选），未实施 |

**前提修正（hint 旧前提 vs 日志实证，诚实披露）：**

| 旧前提 | 实证 | 证据 |
|---|---|---|
| C：neuro_visual_alignment loss=0.0000 在 11:10:10 附近 | 真实存在，但在 **11:24:47**（11:24:48 同刻 neuro_align 也 0.0000）；11:10:10 前后是 werkzeug API 与 XPU-WORKER 行，无该组件零损失 | r8 日志 11:24:47 `[P361] 组件 neuro_visual_alignment 训练成功, loss=0.0000` |
| B：P563 视觉步吃"mss 桌面捕获" | r8 中 mss **未安装且在 import 禁入闸内**；P563 实际走 PIL ImageGrab.grab() 兜底（Windows GDI 原生截屏） | 日志 11:02:38 `[ScreenSource] mss 未安装`；src\common\L2_0_tools\vision\io.py:56-72 |
| D：虚拟模式与 RTSP 真推"矛盾" | 非矛盾：虚拟判定只管本地 DSHOW 一路，RTSP 是独立路径且 push 不查虚拟标志；`frames=N` 是含 RTSP 的共享计数 | pool.py:527-534/491-493/556-560；帧数涨幅≈RTSP 码率 |

---

## 一、断点 A：camera/rgb 帧的实际消费证据与最小加日志方案

### A-现状证据

**推送侧（实锤）**
- `src\common\L4_0_engines\hardware\unified\hardware\pool.py:491`：RTSP 解码帧直接推池 `self._pool.push("camera/rgb", frame, source=f"rtsp_{src_name}", sensor_type=SensorType.CAMERA_RGB)`。
- r8 日志：11:01:13 `[P913] RTSP camera_rtsp 已连接 (192.168.8.110:554)` → `已推 1 帧`；持续增长至 11:14:45 已推 3300 帧、11:28:36 已推 5100 帧（调研期间仍在推）。

**订阅侧（已订阅，同步分发）**
- `src\common\L4_0_engines\hardware\sensors\sensor\pool\orchestrator.py:210-214`：push() 同步分发订阅者。
- r8 日志：11:02:54 `[CameraEye] 已直接订阅 UnifiedSensorPool(camera/rgb) [降级模式]`（订阅管理器 15s 超时降级）；11:02:02 `[MultiCameraView] 已订阅 camera/rgb`。

**消费侧（关键：无日志实证）**
1. `src\systems\whole_brain_system\L5_1_system\serve_train_coordinator.py:1074-1087`（P490 感知源2兜底，实读确认）：每 tick 经 `:357 _run_inference_phase()` 执行，条件 `sensory is None`；`get_latest("camera/rgb")` 在 `:1079`；**整段裸 `except Exception: pass`（:1086-1087），取到/取不到均静默**。
2. `src\common\L3_0_base\train\sensory_self_supervised.py:258`：`visual_frames = self._pool.get_recent("camera/rgb", count=fetch_count)` —— 但 bootstrap_adapter 只 `_register_trainable_component(trainer)` **从不调用 `.start()`**；r8 全日志无"传感器自监督训练启动"行 → 后台取数线程未启动 → train_step 空 batch → `_pending_batch`(None) → 返回零损失。**未真正消费 RTSP 帧。**
3. `orchestrator.py:237/245`（UnifiedSensorPool 实现）：get_latest/get_recent 命中时 `self._stats["consumed"] += 1` —— **该计数器 r8 全日志无任何 dump**（grep `consumed` 0 命中）。
4. P879-14 图文对齐训练步（`src\common\L5_1_system\training_step_mixin.py:446-493` + `:3081-3120`）图像源 = P761 预编码槽（桌面截图），**非 camera/rgb**（详见断点 B）。

### A-根因
P490 兜底段裸 except 静默；UnifiedSensorPool 有 `_stats["consumed"]` 计数器但无人输出；sensory_self_supervised 组件虽注册（r8 11:xx `✅ 已注册进 ComponentRegistry`）但后台线程从未启动；图文对齐图像走 P761 桌面截图槽与 camera/rgb 无关。

### A-判定
**未闭环。** 推送/订阅有实证，但**无任何日志实证 camera/rgb 帧被训练/感知真实消费**；CameraEye `_on_pool_frame` 成功路径无日志，无法区分"收到真帧"与"空回调"。

### A-最小方案（纯增量日志，未实施）
文件：`src\systems\whole_brain_system\L5_1_system\serve_train_coordinator.py`，3 处 `logger.info`，**不改分支、不改变量、不影响控制流**：

```python
# 插入点1（:1078 _spool 赋值后）——确认分支走到：
        _spool = UnifiedSensorPool.get_instance()
        logger.info("[P490] 感知源2兜底: 进入 get_latest(camera/rgb)")   # ← 新增

# 插入点2（:1085 sensory 赋值后）——实证真吃到 RTSP 帧：
        sensory = frame_np  # 原始帧即感知输入（HWC uint8）
        logger.info("[P490] 感知源2兜底: get_latest(camera/rgb) 取到帧 shape=%s ts=%.3f",
                    getattr(_f, "shape", None), getattr(_sf, "timestamp", 0))  # ← 新增

# 插入点3（:1079 get_latest 后）——区分"没推" vs "没人取"：
    _sf = _spool.get_latest("camera/rgb") or _spool.get_latest("camera/rgb_bgr")
        if _sf is None:  # ← 新增
            logger.info("[P490] 感知源2兜底: get_latest(camera/rgb) 无数据（池空/无人推）")  # ← 新增
```

副作用判定：纯增量日志，r8 本就高频 INFO 输出，无性能/阻塞风险；改后 `python -m py_compile serve_train_coordinator.py` 验语法即可。**未实施。**

---

## 二、断点 B：P563 视觉训练步数据源梳理

### B-数据源（r8 运行态链路，虚拟分支命中）

```
P563 tick (training_step_mixin.py:2867)
 └─ if CAMERA_EYE._virtual_mode is True            (L2878)
     ├─ ① CAMERA_EYE.get_p761_precook(max_age=5s)  (L2893) ← 实际命中
     │    └─ 后台线程 p761-precook: camera_eye.py:1046 _p761_precook_training_frame()
     │        ├─ 先试 offscreen hub: get_offscreen_hub().has_active() (L1069-1074)
     │        │    → 无活动浏览器工作区 → None
     │        └─ 兜底 capture_screen(): src/common/L2_0_tools/vision/io.py:56
     │             ├─ import mss → 被 P608 闸 raise ImportError (start.py:810-812)
     │             │    → 被 io.py:68 except ImportError 静默吞掉
     │             └─ PIL.ImageGrab.grab() (io.py:71-72) → 真实桌面像素（Pillow 12.3.0 可用）
     ├─ ② 本地图像目录兜底 (L2915-2947)：默认空目录=关闭，未命中
     └─ 都失败 → fail-closed 跳过 (L2949-2954)
```

- 帧进训练：`db.add({"image_flat":..., "images": _chw, "source": "screen_frame", "real": True})`（L2976-2979），随后 no_grad 前向 `v_enc.train_step`（L2984-2985），**不 backward 不 step**，梯度归主循环统一优化器。
- 标签"真实屏幕帧"**写死**于 L2909 `_src_note = "真实屏幕帧"`（P761 槽命中即打此标，非动态判定）。
- 物理分支（L2955-2970，读 `CAMERA_EYE._frame_buffer`、打标"真实摄像头帧"）在 `_virtual_mode=True` 时是**死代码**。

### B-话题名与消费者

| 话题 | 生产者 | 消费者 |
|---|---|---|
| `camera/rgb` | UnifiedHardwarePool P913 RTSP 线程（camera_rtsp 192.168.8.110:554） | ① CameraEye `_on_pool_frame`→`_frame_buffer`（camera_eye.py:323-351）；② PerceptionAdapter（CAMERA_ONLY 模式，出 256 维特征）；③ MultiCameraView |
| `camera/rgb/merged` | MultiCameraFusion（r8 已订阅 **0 路**摄像头） | 融合层自身 |
| 屏幕帧 | **无话题**——P761 槽是 CameraEye 内部内存槽（字典+Lock），不走 UnifiedSensorPool | P563 视觉步（L2893）+ P879-14 图文对齐（L460） |

**P563 视觉步不读 camera/rgb，确认之。** camera/rgb 消费者全在感知侧；训练侧（P563 视觉编码器、P879-14）只吃 P761 桌面截图槽。

### B-矛盾解释（"真实屏幕帧" vs "mss 未安装"）
两套独立模块各管各的：
1. `[ScreenSource] mss 未安装，屏幕感知不可用`（11:02:38）与 `virtual_screen/screen_capture.py` 只支持 mss 后端 → 各自 fail-closed——这是**感知适配器/虚拟屏 HUD** 的屏幕通道，与训练无关。
2. P761 槽用第三个截屏实现 `io.py capture_screen()`：mss 抛 ImportError 被精确捕获 → 落到 **PIL ImageGrab** → 真实桌面像素正常落槽。

即：两个"屏幕"命名撞车（感知通道 vs 训练截屏），日志标签误导，**非矛盾；P563 吃到的是真实桌面截图，不是假帧**。

### B-判定
**"摄像头数据进训练"未成立。** RTSP 帧进 camera/rgb → CameraEye `_frame_buffer`（D 断点证实禁假日志 0 命中，缓冲持续有帧），但 P563 虚拟分支只读 P761 屏幕槽，不读缓冲；PerceptionAdapter 消费 camera/rgb 出感知特征是"感知侧进脑"，非 P563 视觉编码器训练数据；P879-14 图文对齐同样吃 P761 屏幕帧。

### B-最小方案（未实施）
- **路径A（推荐，改动面最小）**：`training_step_mixin.py:2878-2913` 虚拟分支内、读 P761 槽**之前**，加"优先读 `CAMERA_EYE._frame_buffer` 非空即当 camera 帧"（复用 L2957-2970 物理分支已有代码），走 P363 配置化——在 `perception.p563_vision_real_source` 下加 `prefer_camera_buffer: true` 开关。数据已在缓冲、形状闸门已做（camera_eye.py:296-303），零新管线；同理 `_p879_14_grab_real_frame`（L446-493）加同源分支，让图文对齐也吃真实摄像头帧。
- **路径B（另接组件订阅 camera/rgb 桥接训练）**：等于重造 CameraEye 已有 `_frame_buffer`，重复建设，**不推荐**。

### B-备注（dshow0）
`scripts/xpu_inference_worker.py:126-132`：XPU 推理**子进程**按 `cv2.VideoCapture(0, CAP_DSHOW)` 独占打开本地 USB 摄像头，源名 `dshow0`；帧仅存 worker 内存 `_latest`(L106)，RPC 拉 JSON，**永不跨进程、不进 camera/rgb、不进任何训练**。0 框 = YOLO 无检出（遮挡/暗光/无目标），非管线断。与主进程 cam0（虚拟）、RTSP camera_rtsp（网络摄像头）是三个互不相干源。

---

## 三、断点 C：neuro_visual_alignment 配对数据与"零损失"判定

### C-组件现状
- 定义：`src\common\L4_0_engines\pipelines\neuroflow\align.py:267-285`，类 `NeuroVisualAlignment(_PairwiseContrastiveBase)`，视觉↔文本双向 InfoNCE。
- 配对键（align.py:278-280）：视觉侧 `("visual_features","visual_embedding","image_flat","images")`；文本侧 `("text_features","language_features","standard_hidden_states","text_embeddings")`。
- **"无配对则诚实零损失"逻辑属实**（align.py:199-264）：任一侧取不到 Tensor → `metrics["paired"]=False, skip_reason="missing_side"`，返回 `zero = 0.0 * sum(p.pow(2).sum())`（L206，带 grad_fn 的诚实零损失，非 float）；批大小不一致/单样本 → `skip_reason="batch_size_mismatch_or_single"`。文件头注释明写"无真实配对数据时返回带 grad_fn 的零损失并置 paired=False，禁止 randn 假配对"。
- 图文/音义配对构造点（training_step_mixin.py，非 align.py）：图 `_p879_14_grab_real_frame()`（L446-493）= **P761 预编码槽（桌面截图）**，非 camera/rgb；文 `_p879_14_next_corpus_vec()`（L418-444）= `data/datasets/apple/processed/text/*.txt` 真实语料字符字袋向量（128 维，确定性）；音义音频侧复用 P563 听觉分支 mel（L3084-3085）。

### C-装配判定（r8 时间线，日志实证）
1. **11:01:36** `[共享参数] target=neuro_visual_alignment 未在训练装配表中，共享声明休眠（跳过）`——boot 阶段不在 engine 表。根因：P148 生产装配唯一数据源 cognitive_matrix_assembly.yaml 无此条；P363 路径读 `unified_training.yaml:2229-2234` 该条 **`enabled: false`** 被跳过。
2. **11:01:33** `[P148] 实例化候选失败(可见化): neuro_visual_pipeline err=...`——是**另一组件**（推理侧 NeuroVisualPipeline，visual_pipeline.py），与 neuro_visual_alignment 无关。
3. **11:05:37** `[P366] 已注册 99 个优化器组: ['sft', ... 'neuro_visual_alignment', 'neuro_align', ...]`——组件**已在 engine 表并拿到优化器组**（经 P563 tick 兜底 `_p879_14_tick_assemble`→`_p879_14_instantiate_from_config`（L342-388，读 `trainable_components.yaml:455` **`enabled: true`**）直例化，被引擎 registry 扫描静默收编）。
4. **11:23:06** `[P711] 梯度诊断: comp=neuro_visual_alignment grads=16/16 (backward真实发生)`（neuro_align 同刻同值）——主循环每轮确实在调它。

**配置矛盾（整条混乱之源）**：`trainable_components.yaml:455` `enabled: true` vs `unified_training.yaml:2234` `enabled: false`——两份配置对同一组件表态相反。

### C-零损失真相（对旧前提的关键修正）
- `neuro_visual_alignment 训练成功 loss=0.0000` **真实存在，但在 11:24:47（r8 日志，复核确认），不在 11:10:10**；11:24:48 同刻 neuro_align 也是 0.0000。
- 它不是"无组件可训跳过"（其前无 P891 跳过警告）——train_step 真跑了，走 align.py:210-215 的 **missing_side 诚实零损失分支**。
- **为什么 missing_side**：主批采样 keys = `['touch_flat','source','images','image_flat','input_ids']`。视觉侧键命中（images/image_flat ✓），文本侧四候选键**一个都没有**——语言流在主批里只是原始 `input_ids`，从未编码成 text_features/standard_hidden_states。于是每步 a_raw 有、b_raw=None → 零损失 → backward 的是 `0.0·Σp²`，16 个参数 grad 全为精确 0（**P711 报 16/16 仅指"grad 非 None"，不指非零——"有梯度≠有用"**）。
- **sft 的 0.0000 是另一"活着≠有效"实锤**（复核确认）：11:02:32 `[SFT] 加载 10 条指令样本 from data/sft/train.jsonl`（数据真实）；但 11:05:06 `[UnifiedOpt] 组 sft 没有可训练参数`、11:12:07 `[P891] 组件 sft 无可训练参数(requires_grad 全 False)——跳过训练`；**P361 在 P891 跳过后仍打"训练成功 loss=0.0000"——日志层把跳过包装成了成功**（空参数组假训练）。
- **tick 侧真实配对 loss 恒平**：step=10@11:05:04 = 0.7005 → step=30@11:11:26 = 0.7157 → step=50@11:24:14 = 0.7164 → step=60@11:27:25 = 0.7156。22 分钟 60 步不降（≈ -ln2≈0.693 随机基线）。原因：tick 调用被 `with _torch.no_grad():` 包死（L3103），而 L3071-3072 注释声称"梯度归主循环统一优化器"——**注释与代码自相矛盾，真实 loss 从未回传，投影头权重零更新**。

### C-判定
**真空配对（已进训练图，但主循环批次永不携带其配对侧）+ no_grad 截断真实梯度，双因叠加 → "活着≠有效"。**
不是"未装配"（P361/P366/P711 三线证据证明在图里、在跑、有组）；不是崩溃 bug（全链路无异常日志，降级路径按设计静默）。

### C-最小方案（未实施）
**推荐先 (b) 明示挂起止损**（22 分钟 loss 不降已证无效，按活性链第七层"活着≠有效"先掐掉误导日志；补配对的真实管线已存在，未来再开）：
1. `configs\services\training\trainable\trainable_components.yaml:455`：`enabled: true` → `enabled: false`，与 unified_training.yaml:2234 对齐。效果：`_p879_14_assemble_alignment`（L198-199）跳过注入，不再进 engine 表，P361 误导性"训练成功 loss=0.0000"行消失。
2. 注意 `_p879_14_instantiate_from_config`（L350-357）**不读 enabled**，tick 兜底仍会直例化。若要彻底静默：`training_step_mixin.py:32` 把 `_P879_14_ALIGN_TARGETS = ("neuro_visual_alignment", "neuro_align")` 置空或移除这两个 id。
3. 顺手修日志掩盖：`training_step_mixin.py:2205` 的 P361 成功行前，对 P891 跳过的组件（如 sft）不应打"训练成功"，应打"跳过(无参数)"——否则空参数假训练永远被绿色 INFO 淹没。

**未来若走 (a) 补配对**（只描述）：配对数据现成（P761 帧 + P873 字袋，tick 已跑通），真正断点在 `training_step_mixin.py:3103` 的 `with _torch.no_grad():`。修法：偶数拍攒满的 (frame, corpus_vec) 对不再在 tick 里调 train_step，写入 tick→主循环共享队列；由 unified_train_step 遍历组件时对该实例喂 `{"images": stack(2帧), "text_features": cat(2字袋)}`（B=2，过 align.py:220 批大小检查），让统一 backward 真正更新 proj_a/proj_b。验收：tick 观测 loss 50 步内 <0.60 单调下降，而非恒平。

---

## 四、断点 D：CameraEye"虚拟模式"判定 vs RTSP 真实推流

### D-判定逻辑（代码实证）
- `camera_eye.py:44` 默认 `self._virtual_mode = True`；`:168-172` 真正赋值：`hw_pool = UnifiedHardwarePool.get_instance(); self._virtual_mode = hw_pool.is_virtual`——**CameraEye 不做设备枚举，只是镜像 UnifiedHardwarePool.is_virtual**（`pool.py:699-701` property）。
- 该 flag 在 CameraEye 内**只用于打日志/上报状态**（`:177-179`"无真实摄像头，拒绝生成噪声/合成帧冒充"；`:429` get_status），**不参与取帧闸门**：`_on_pool_frame`（`:323-353`）无任何 virtual 判断，任何 push 进 camera/rgb 的帧直接写 `_frame_buffer`；`_tick`（`:486-503`）唯一闸门是 `if frame is None`（`:490`）。
- `pool.py` 的 `_virtual_mode=True` 四来源：`:140` OpenCV 缺失；`:191-194` 本地 DSHOW 打开成功数 0；**:230-234（r8 实际命中）** P607 依赖分层 `enable_native=false` → 主动跳过本地 DSHOW 扫描 → 置虚拟；`:757` 环境变量。**判定对象仅"本地 idx/DSHOW 摄像头"，从不读 RTSP 配置**（`_resolve_camera_ids` :210-281 与 `_start_rtsp_sources` :398-436 是两条独立路径）。

### D-拒绝机制
- "禁假 虚拟模式拒绝合成帧推池"发生在 **`pool.py:527-534`，`_capture_loop` 本地 DSHOW 采集线程内**：`if self._virtual_mode:` → 计数+告警，不 push。拒绝对象是本地循环本打算产的合成/噪声帧（旧 `_capture_virtual` 已在 `:671-674` 改为 raise，禁死）。
- **该闸门只在 `_capture_loop` 一个线程里**。RTSP 线程 `_rtsp_loop`（`:438-516`）在 `:491-493` push `source=f"rtsp_{src_name}"`——**整个函数无一处 `self._virtual_mode` 判断，push 路径不查虚拟标志，天然豁免**。
- CameraEye 侧自身禁假（`:493-497`）r8 日志**命中 0 次**——`_frame_buffer` 一直有帧（RTSP 喂进来了），没走拒绝分支。

### D-矛盾结论
**非真矛盾，是"共享计数器 + 两套独立线程"造成的观感冲突：**
1. RTSP 帧真实进池且被消费：11:01:13 起持续"已推 N 帧"；CameraEye 11:02:54 直接订阅 camera/rgb；`_on_pool_frame` 无 virtual 闸门写缓冲；CameraEye 自身禁假日志零命中——三重证据闭环。
2. `[HardwarePool] 采集状态 cam0: 模式=虚拟 frames=N`（`pool.py:556-560`）里的 `frames=` 是**全局共享计数 `self._frame_count`**：本地虚拟循环只加 `frame_log_count` 不加 `_frame_count`，RTSP 循环在 `:498` 每次推完 `self._frame_count += 1`。实证 frames 15s 涨 ~210（≈14fps，正合 RTSP 码率）——`frames=N` 几乎全是 RTSP 帧。
3. `模式=虚拟` 仅描述"本地 DSHOW 那一路"；两行说的是不同线程，被拼在一行造成假象。**CameraEye 未被误伤。**

### D-最小方案（未实施）
- **(必改·记账口径)** `pool.py:556-560` 采集状态行：把 `self._frame_count`（混 RTSP）与本地 DSHOW 计数拆开打印，新增 `self._rtsp_frame_count`（`:498` 单独累加），状态行改为 `本地=虚拟 rtsp_frames=N ...`。当前 `frames=` 把 RTSP 帧记到 cam0 头上是"矛盾感"唯一来源。
- **(可选·语义)** `pool.py:231` 置虚拟标志处、`camera_eye.py:177-179` 日志文案："无真实摄像头"→"本地 DSHOW 未启用/不可用（RTSP 网络源不受此限）"，避免上层误判"全局无视觉"。
- **(不建议)** 把"是否存在 RTSP 源"并入 `_virtual_mode` 判定——会反向污染本地循环的禁假闸门（`_capture_loop` 的虚拟判断必须保持"本地无相机就不产假帧"，与 RTSP 正交；`pool.py:313-315` 注释明确 RTSP"独立于 idx/DSHOW 机制"）。

---

## 五、跨断点合成

1. **共同根因模式**：数据真实到达池/缓冲（RTSP 从 3300 帧推至 5100 帧），但消费链断裂或静默——A：兜底段裸 except 静默 + sensory 未 start；B：P563 虚拟分支只读 P761 屏幕槽、物理分支（读 camera 缓冲）是死代码；C：主批无 side_b 键 + no_grad 包死；D：共享计数器制造假矛盾。
2. **"活着≠有效"三个实锤**（活性链第七层）：
   - neuro_visual_alignment / neuro_align：每步 paired=False 诚实零损失，16/16 grad 全为精确 0（有梯度≠有用）；
   - sft：数据真实加载 10 条样本但参数全冻结，P891 跳过后被 P361 包装成"训练成功 loss=0.0000"（在训≠在学，且日志掩盖）；
   - P879-14 图文对齐：真实配对但 no_grad 调用，60 步 loss 恒平 0.70-0.72（算出来≠用上了）。
3. **摄像头数据进训练的最小闭环路线**：D 已证实 RTSP 帧在 CameraEye `_frame_buffer` 持续可用（禁假日志 0 命中）；B 路径A 只需在 P563 虚拟分支加"优先读缓冲 + 配置开关"即可接通——这是四条断点中最短的真实数据闭环，建议优先实施。
4. **配置矛盾需对齐**：`trainable_components.yaml:455`（true）vs `unified_training.yaml:2234`（false）对同一组件表态相反，是 C 断点混乱之源；对齐为 false 即完成"明示挂起"第一步。
5. **标签诚实性**：多处日志标签误导（"真实屏幕帧"写死、P361 包装跳过为成功、frames 混合计数），建议按活性链"先验活再验效"统一口径——验证结论须给目标指标前后对比，禁止以"有输出/有梯度/有日志"冒充有效。

## 六、未实施声明
本清单为**只读调研产物**：全程未修改任何代码/配置文件，未执行 git add/commit，未触碰运行中的 r8 进程（调研期间 r8 持续运行，RTSP 推帧至 11:28:36 达 5100 帧）。所有建议（A 的 3 处日志、B 的 prefer_camera_buffer 开关、C 的挂起 3 改点、D 的记账拆分）均**未实施**，需另行确认后再动。

# P656 OCR/音频感知 worker 化专项（拓宽感知面，并行 P655 物理设备线）

> 日期：2026-10-12 ｜ 状态：✅ worker 本体独立进程跑通（OCR + 音频特征 op 双稳）｜ P 编号：P656（写前复核：P650-P654 已落、P655 A 线在途，P656 空闲）
> 前置：P608 分层 worker / P610 worker 角色闸门 / P616 内容门（audio 预留）/ P625 STT transcribe op / P644 缓冲单例统一。
> 并行边界：A 线（P655）负责 xpu_inference_worker.py / start.py 物理采集段，本线**不编辑**此二文件（避免同文件冲突）。

---

## 一、背景与目标

感知面此前只有视觉（YOLO 检测框）+ STT（语音转文本）。本周期拓宽两条非物理独占的感知通道，且都不碰物理麦克风（0xc0000374 崩溃史红线由 A 线单一 open）：

1. **OCR worker**：图像文字 → 文本 → language 内容门（min_chars=5）→ 入缓冲 language 通道。
2. **音频感知 worker**：非语音声学特征（RMS 能量 / 过零率 / 频谱质心 / 频谱平坦度）→ auditory 键入缓冲；落地 P616 预留的 audio 内容门判定。

目标：稳定一个开下一个；原生库（pytesseract / sounddevice）只在 worker 进程，主进程 blocklist 14 项禁入保持；独立进程跑通 op 本体，全系统联调（采样批次含 OCR/audio 键）留待 A 线落地后由组织者协调。

## 二、勘察结论（复用既有机制，不造轮子）

- **worker 模板**：`scripts/xpu_inference_worker.py`（P608/P610/P625）——`TIANDAO_WORKER_ROLE` 角色闸门 + stdio JSON-RPC 行协议 + payload 上限守卫 + `_capture_loop` 独占采集。本线照搬该模式。
- **缓冲单例**：`whole_brain_data_buffer.py::get_shared_data_buffer()`（P644 全进程唯一），`add(dict)->bool` 即 add_ok 回执；张量自动 detach.cpu。
- **内容门**：`content_data_gate.py`——`evaluate_language` 已激活（min_chars=5）；`evaluate_audio` 是 P616 预留桩（恒返回 audio_reserved），本线落地。
- **配置路由**：`load_yaml_config("content_data_gate")`；门配置在 `configs/services/training/unified/content_data_gate.yaml`（第二层 系统↔模型级）。
- **STT 对齐键**：start.py L908-918 既定模式——RPC 取 transcribe → evaluate_language → 合格 add `{input_ids: randint(0,1000,(64,)), source:"stt_worker"}`（P636 采样器期望 input_ids；P647 实证"真实内容仅过内容门判定，样本张量对齐通道键"）。
- **环境实测**：Tesseract 二进制在 `C:\Program Files\Tesseract-OCR\`（含 chi_sim）；.venv 内 pytesseract/numpy/scipy/PIL/torch/cv2 可用，rapidocr_onnxruntime/pyaudio 未装（不影响本线——OCR 走 pytesseract，音频特征走 stdlib wave+numpy，不开物理麦）。

## 三、改动清单

| 文件 | 改动 | 为什么 |
|------|------|--------|
| `scripts/p656_perception_worker.py`（新） | 角色闸门 `TIANDAO_WORKER_ROLE ∈ {ocr_perception, audio_perception}`；stdio JSON-RPC；op：ping / ocr / features / features_from_queue；pytesseract 懒加载仅 worker；有界队列 `_INTAKE_Q(maxsize=128,满即drop)` 预留消费 A 线流；**绝不 open 物理麦** | 拓宽感知面，原生库隔离，主进程 blocklist 保持 |
| `whole_brain/content_data_gate.py` | `evaluate_audio` 由预留桩落地：读 features dict（rms/zcr/centroid），rms≥min_rms→ok_acoustic，否则 silent_frame；reserved=true 时退回 audio_reserved | 落地 P616 预留 audio 门判定 |
| `configs/.../content_data_gate.yaml` | audio.reserved: false + min_rms: 0.001（注释写明阈值依据） | 配置化激活 audio 门，保守不误判 |
| `tests/test_p656_audio_gate.py`（新） | 4 用例（音调合格/静音丢弃/近零丢弃/仅 rms 关键字兼容），相对路径 import（规则T） | audio 门独立可测 |
| `tmp/p656_ocr_sample.png`、`tmp/p656_audio_tone.wav`、`tmp/p656_audio_silent.wav`（受控资产） | 白底中英文字图 + 440Hz/0.3 音调 + 全零静音 | 受控验证（非物理摄像头/麦克风） |

**未触碰**（A 线在途，避免同文件冲突）：`scripts/xpu_inference_worker.py`、`scripts/start.py`。

## 四、证据

### U1 OCR worker（ocr_perception）
- 受控图 `tmp/p656_ocr_sample.png`（白底黑字三行）。
- RPC `{"op":"ocr","params":{"image_path":...}}` 返回：
  - 识别原文：`天道系统 P656 OCR 测试 / Perception worker offline / 内容门 min_chars 5 验证`（chars=62）
  - 门：`gate_qualified=true, gate_reason=ok_text`（min_chars=5 通过）
  - **add_ok=true**（入缓冲 language 通道：`input_ids` + `lang_text` 原文留存 + source=ocr_worker）
  - `ping` 返回 `mic_open=false`。

### U2 音频感知 worker（audio_perception）
- 受控音调 `p656_audio_tone.wav`（440Hz, 幅度 0.3）：
  - 特征：rms=0.2121、zcr=0.1099、centroid=441.27Hz、flatness=4.57e-08（纯音频谱平坦度近零，符合预期）
  - 门：`gate_qualified=true, gate_reason=ok_acoustic` → **add_ok=true**（auditory 键入缓冲）
- 负对照 `p656_audio_silent.wav`（全零）：
  - 特征全零 → 门 `gate_qualified=false, gate_reason=silent_frame` → add_ok=false（静音被正确拒入）
- 队列预留 `{"op":"features_from_queue"}`：`gate_reason=empty_queue, note=A线(P655)采集流未落地，队列无帧`；全程 `mic_open=false`（未开物理麦）。

### U3 缓冲直验（get_shared_data_buffer 同单例）
- 独立进程 add：`before=0 → after=2`；`add_ok_ocr=True, add_ok_auditory=True`；stats={size:2, write_count:2, max_size:1000}。

### U4 工程闭环
- `py_compile`：worker + content_data_gate 均 OK。
- `ruff check`（analysis_env）：All checks passed。
- `pytest`：既有 P616 门 5 passed + 新 P656 audio 门 4 passed（共 9，0 failed）。
- `architecture_audit`：CRITICAL=0、ERROR=2（他线存量 adb_sensor_bridge / xpu_worker_client，与 P650/P654 基线一致）、WARNING=2（training_engine.py 1031 行 / dashboard.py 1037 行既有超长）——**本线文件零新增 WARNING/ERROR**。

## 五、诚实边界

- **受控验证，非物理**：OCR 用静态测试图（非物理摄像头帧）；音频用合成 WAV 文件（非物理麦克风采集）。真实物理感知留待 A 线设备流落地后回验证。
- **input_ids 为 schema 对齐占位**：OCR 真实文本走 language 门判定，入缓冲的 `input_ids` 与 STT(P625/P636/P647) 同模式——采样器期望 input_ids，worker 未接 tokenizer，故为对齐通道键的占位张量；真实识别文本留存于 `lang_text` 字段与 RPC 响应（可追溯）。此为项目既定模式，非本线新增妥协。
- **worker 进程缓冲是进程内单例**：独立验证时 worker 在自身进程内 add（add_ok=true 已证）。全系统联调（主进程采样批次含 OCR/audio 键）需主进程经 RPC 取结果后 add 主缓冲（同 start.py L908-918 STT 接线），或经 `_INTAKE_Q` 消费 A 线流——**联调接口就绪状态**：worker op 协议 + 队列接口已文档化，待 A 线落地后由组织者协调接线，本线不无限等待。
- **麦克风红线**：音频 worker 不 import/不 open sounddevice 物理麦；sounddevice/pyaudio 仍在主进程 blocklist 内保持禁入。
- **阈值依据**：audio 门 min_rms=0.001——实测全零 WAV rms=0.0、受控音调 rms=0.212；0.001 比音调低两个数量级、远高于静音地板，拒绝纯静音/近零帧而接受任何真实声能（保守，宁可漏判不误判）。
- **延迟**：worker 首 op 含 torch 懒加载，OCR ~12s、音频音调 ~6s；静音帧因门先失败、不触发 torch，~5ms 即返回。

## 六、回滚命令

- 关 audio 门：`content_data_gate.yaml audio.reserved: true`（退回 P616 预留桩，恒 audio_reserved）。
- 关 OCR/音频缓冲写入：worker 不 spawn（不设 `TIANDAO_WORKER_ROLE` 即角色闸门退出）。
- 代码保留不删；worker 为独立进程入口脚本，不接入主进程即零副作用。

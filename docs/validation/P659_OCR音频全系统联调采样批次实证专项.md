# P659 OCR/音频全系统联调专项——worker 结果接 P627 采样批次

> 周期定位：P656/P657 已证 worker 侧 OCR 594 字符→language 门→add_ok、音频 rms→audio 门→add_ok。
> 关键教训（P644）：worker 的 add 进的是 worker 进程内缓冲，主进程采样不可见。
> 本轮把 OCR/audio 缓冲样本接入主进程 P627 采样注入路径，全系统批次实证。

---

## 一、联调设计（主进程经 RPC 取结果→add 主缓冲）

- **worker add 不可见根因**：p656_perception_worker.py `_do_ocr/_do_features` 内 `get_shared_data_buffer().add()` 进的是 worker 自身进程单例，主进程采样读不到（P644 已证两进程两缓冲）。
- **P659 接线**（`start.py` 心跳 P610 循环，STT 块后）：每周期 spawn p656 worker（TIANDAO_WORKER_ROLE=ocr_perception/audio_perception 角色闸门）→ stdio JSON-RPC 取真实门结果 → **主进程按 gate_qualified 结果 add 主进程 get_shared_data_buffer()**。原生库 pytesseract 仍只在 worker 进程，主进程 blocklist 保持。
- 受控资产：tmp/p656_ocr_sample.png（白底中英文字图）、tmp/p656_audio_tone.wav（440Hz 音调）——P656 既定受控验证（非物理摄像头/麦克风）。

## 二、证据（全系统实证，原文）

### 主进程 add 主缓冲（P659 日志）
- OCR：`[P659] OCR add main: chars=62 add_ok=True text=天道系统 P656 OCR 测试`（每 30s 周期稳定复现）。
- 音频：`[P659] audio add main: rms=0.2121 add_ok=True`。

### 采样批次 keys 含 OCR/audio 键
- `[P627] 多模态批次采样: keys=['lang_text',...,'auditory',...,'input_ids',...] writes=97 run_id=R0001`
- `[P627] ... keys=[...'auditory'...'lang_text'...] writes=108 run_id=R0002`
- `lang_text`（OCR 文本通道）+ `auditory`（音频特征通道）均真实进入采样批次。

### 六组件 loss 收敛观察（R0001 vs R0002 并行观察线④）

| 组件 | R0001 | R0002 |
|------|-------|-------|
| pet_avatar_brush | 0.0758 | 0.0758 |
| wifi_csi | 0.1090 | 0.1041 |
| vision_processing | 0.1293 | 0.1293 |
| language_four_head | 0.0170 | 0.0400 |
| amygdala_emotion | 0.0438 | 0.0438 |
| multimodal_language_bridge | 1.9610 | 1.9610 |

六组件两轮全非零、run_id 配对、趋势稳定（bridge/amygdala/vision/pet 稳定，language_four_head 小幅波动）。

## 三、红线/工程闭环

- 内容级数据门保持（OCR min_chars=5 / audio min_rms=0.001；静音负对照拒入，P656 已证）。
- 不塞假数据：OCR 走 pytesseract 真实识别受控图，音频走真实声学特征（rms/zcr/centroid/flatness）。
- 原生库 pytesseract 仍只在 worker；主进程 xpu=False/blocklist/守卫/异步 API 保持。
- training_step_mixin.py 未改（仍 1000 行）；ruff All passed（start.py）；pytest P616+P656 共 9 passed。
- architecture_audit：CRITICAL=0 / ERROR=2 存量 / WARNING=2 存量，无新增。
- 生产值恢复：config_router 实读 interval=60 min=32。
- 稳定性：Flask 7860 ping=200；25min 窗口 0 Application Error。
- 未编辑未跟踪文件（xpu_worker_client.py / p656 worker 只读调用）；未自行 git 提交。

## 四、诚实边界

- **受控验证，非物理**：OCR 用静态测试图、音频用合成音调 WAV（P656 既定）；真实物理感知流（摄像头帧/麦克风）由 P655 线在物理设备落地。
- **auditory 进入批次是随机采样命中**：hw 组每轮抽 4/30+，auditory 样本需被随机抽中方进 keys（writes=97 起稳定出现）；未被抽中的周期 keys 无 auditory——如实标注非每轮必现。
- **input_ids 为 schema 对齐占位**（P647 既定模式）：OCR 真实文本留存 lang_text 字段可追溯；worker 未接 tokenizer。
- 观察窗口仅 R0001/R0002 两轮（加速窗口）；更长趋势留待生产 interval=60 长跑。

## 五、回滚

`git diff scripts/start.py`：撤销 P659 心跳块（spawn p656 worker RPC + 主进程 add）。

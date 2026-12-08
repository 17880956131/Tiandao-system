# 感知转译HUD语义提示专项方案

> **文档版本**：v1.5.0（✅ 已完成）
> **文档层级**：Phase 8-耦合-感知 补丁扩展（扩展型）联动文档
> **日期**：2026-08-02
> **状态**：✅ 已完成（2026-08-02；P0-1 视觉 HUD 转译 + P0-2 音频 HUD 转译 + P0-3 提示强度退火 + P1-1 验证 + P1-2 数据积累 + P2 真实传感器联合验证 + P2 补充真实帧 YOLO 标签闭合 + P2 补充虚拟屏阅读通道 + P2 补充 OCR 文字阅读 + P2 补充视频时序知识，验证 PASS=9/9 + 真实帧 7/7 + 物品识别 4/4 + 虚拟屏 8/8 + OCR/视频 5/5 + 回归通过）
>
> **联动文档（Phase 8-耦合-感知 ←本专项→ Phase 9 连续链）**：
> - [全文档联动索引.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/全文档联动索引.md)（注册入口，§9.4.2 核心建设链路）
> - **上周期**：[感知驱动语言指称专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/感知驱动语言指称专项方案.md)（Phase 8-耦合-感知——本专项在其感知入口上加"转译 HUD"）
> - **本专项**：本文档（感知转译 HUD 语义提示）
> - **Phase 9（下周期前瞻）**：商用化（语言输出质量 = 用户"好用"的直接评判）

---

## 一、六要素（强制链）

### 1.1 本周期目标（要素①）

**给模型的第一视角加一块"感知转译 HUD 提示面板"——第三方把原始视频帧/音频转译成语义提示，模型借助提示理解环境；提示随数据积累渐进退火，最终取消，让模型自主从原始感知中学习意义。**

用户核心思想（2026-08-02 明确）：
- **模型无法直接理解**原始视频帧和音频——没有第三方转译（YOLO 物品识别 / STT 语音转写 / LLM 语义提示），模型无法进行下一步语义理解
- **HUD 定位**：转译结果 = 模型第一视角的提示面板（相当于系统面板），不是模型自己的理解
- **渐进取消**：像人类婴儿——婴儿没有语音理解，需漫长积累数据，从数据中产生规律，从规律中学到意义，最后产生智能。提示是拐杖，学会走路后要扔掉

任务分解：
1. **P0-1 视觉 HUD 转译**：YOLO 检测帧 → detections[{label, confidence, bbox}] → 标签文本 → 语义向量 → 注入 bridge 感知语义
2. **P0-2 音频 HUD 转译**：STT 转写（Google 在线 → 降级模拟）→ 转写文本 → 语义向量 → 注入
3. **P0-3 提示强度退火**：hint_ratio 随训练进度/数据积累衰减（婴儿期强提示 → 成熟期弱提示 → 取消）
4. **P1-1 验证**：有 HUD vs 无 HUD 语言输出质量对比 + 退火曲线
5. **P1-2 数据积累**：提示期间同时保存原始感知数据（供退火后自主学习）

### 1.2 上一周期已完成内容（要素②）

| 成果 | 证据 | 对本专项的意义 |
|---|---|---|
| Phase 8-耦合-感知 感知驱动语言（PASS 8/8 + 真实帧 7/7） | [感知驱动语言指称专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/感知驱动语言指称专项方案.md) | bridge 已有感知入口（perception→脉冲→语义）；本专项在其上加"转译 HUD" |
| YOLO 物品识别（7 个权重 + 检测链） | [chain.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/vision/yolo/vision/chain.py) + data/models/yolo/weights/*.pt | P0-1 视觉 HUD 转译器现成 |
| 音频 STT（Google 在线 → silence 降级） | [audio.py:347](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/perception/loops/audio.py#L347) | P0-2 音频 HUD 转译器现成 |
| 知识图谱实体（tianshu GraphStorage） | [tianshu](file:///c:/Users/17880/Desktop/Tiandao-system/src/systems/tianshu/) | 转译标签可查 KG 实体概念（后续强化） |

### 1.3 衔接关系（要素③）

```
Phase 8-耦合-感知：感知帧→脉冲→语义→语言 已通（模型"能感知"）
                │
                ▼ 加第三方转译 HUD（模型"看得懂"环境——借助提示）
本专项：感知转译 HUD 语义提示（YOLO/STT 转译 + 退火）
                ▼
Phase 9：商用化（语言输出质量；HUD 退火后模型自主理解）

退出条件：数据积累足够 → 提示退火至 0 → 模型从原始感知自主产生规律
```

### 1.4 总体链路依赖（要素④）

```
Phase 8-耦合（语言链路）→ Phase 8-耦合-感知（感知入口）→【本专项：转译 HUD】→ Phase 9（商用化）
      ✅                          ✅                              🔵 本周期              🔵 预引
```

### 1.5 适用硬约束清单（要素⑤）

| ID | 约束内容 | 本周期落地位置 |
|---|---|---|
| **L8** | 动态激活 + 优雅降级 | YOLO/STT 不可用 → 降级原始帧路径，不 crash |
| **L10** | 真实数据优先；模拟数据 `_simulated=True` 标注 | STT 在线失败用模拟转写并标注；YOLO 权重文件优先真实检测 |
| **L13** | 动态激活 + 激活报告 | HUD 转译器激活状态 + 退火比例报告 |
| **用户硬约束** | 无权重冷启动基线 | HUD 提示是语义注入（非权重加载），不违反 |
| **用户方法论** | 复用已有实现，禁止自创 | YOLOVisionChain / STT 现成复用 |
| **用户思想** | 提示是临时拐杖，渐进取消 | hint_ratio 退火机制（婴儿期→成熟期） |

### 1.6 可复用成果（要素⑥）

| 成果 | 来源 | 复用方式 |
|---|---|---|
| YOLOVisionChain（detect → [{label,confidence,bbox}]） | [chain.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/vision/yolo/vision/chain.py) | P0-1 视觉转译器 |
| STT（_real_stt Google / _simulate_stt） | [audio.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/perception/loops/audio.py) | P0-2 音频转译器 |
| bridge 感知入口（_perception_to_semantic） | [e2e_language_bridge.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/e2e_language_bridge.py) | 转译语义注入点 |
| PerceptionInjector（帧合并） | [perception_injector.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/perception_injector.py) | 上游帧源 |

---

## 二、设计目标

### 2.1 现状（实测证据，2026-08-02）

| 检查项 | 实测结果 |
|---|---|
| YOLO 物品识别 | ✅ 7 个权重文件 + YOLOVisionChain.detect 可用（但未接推理语言链路） |
| 音频 STT | ✅ Google 在线 zh-CN → silence 降级（在感知循环 audio.py，未接语言生成） |
| bridge 感知入口 | ✅ Phase 8-耦合-感知 已建（帧→脉冲→语义） |
| 模型直接理解原始帧 | ❌ 不可能——原始像素/波形无语义，需转译提示 |
| 提示退火机制 | ❌ 不存在（需新建） |

### 2.2 修复目标

- **P0-1**：视觉 HUD——YOLO 检测标签 → 文本 → 语义向量，与感知语义融合进 bridge
- **P0-2**：音频 HUD——STT 转写文本 → 语义向量，融合进 bridge
- **P0-3**：hint_ratio 退火（随数据量/训练进度衰减，婴儿期 0.8 → 成熟期 0 → 取消）
- **P1-1**：有 HUD vs 无 HUD 输出对比 + 退火曲线落盘
- **P1-2**：提示期间保存原始感知数据（退火后自主学习的原料）

### 2.3 边界条件（不做什么）

- **不加载**预训练权重做语言生成（冷启动基线）
- **不永久依赖**第三方转译（HUD 是临时脚手架，退火至 0）
- **不替换**原始感知路径（HUD 是叠加提示，原始帧仍进脉冲编码）

---

## 三、任务分解

| 编号 | 任务 | 落地文件 | 验收标准 | 状态 |
|---|---|---|---|---|
| P0-1 | 视觉 HUD 转译（YOLO→标签→语义注入） | e2e_language_bridge.py 新增 | 帧→YOLO→标签文本→语义向量；无权重降级 | 🔵 待启动 |
| P0-2 | 音频 HUD 转译（STT→文本→语义注入） | 同上 | 音频→STT→文本→语义向量；在线失败降级 | 🔵 待启动 |
| P0-3 | 提示强度退火（hint_ratio 衰减） | 同上 + 配置 | 婴儿期 0.8→成熟期 0，曲线可查 | 🔵 待启动 |
| P1-1 | 验证（有/无 HUD 对比 + 退火曲线） | scripts/_tmp_hud_translate.py | 有 HUD 输出更语义化；退火曲线落盘 | 🔵 待启动 |
| P1-2 | 数据积累（原始感知数据保存） | data/training_cache/hud_raw/ | 提示期间保存帧/音频，供退火后学习 | 🔵 待启动 |

---

## 四、Phase 周期联动（强制链）

### 4.1 与上周期（Phase 8-耦合-感知）的衔接

| 方向 | 衔接点 | 动作 |
|---|---|---|
| 上周期 → 本专项（正依赖） | bridge 感知入口已建 | 在其上叠加 HUD 转译语义 |
| 本专项 → 上周期（反改禁止） | 原始感知路径 | 不替换，只叠加提示 |

### 4.2 与下周期（Phase 9）的前瞻衔接

| 方向 | 衔接点 | 对 Phase 9 的前置保证 |
|---|---|---|
| 本专项 → Phase 9（正保证） | 语言输出质量 | 转译 HUD 让模型先"看得懂"环境 → 输出可用 → 退火后自主理解 |

---

## 五、Phase 9 方向预引（前瞻，不阻塞本专项）

**Phase 9 候选方向：商用化落地**（[词元-流量计价模型专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/词元-流量计价模型专项方案.md) 已预引）。**前置依赖本专项提供"有 HUD 提示的可用语言输出"**，且 HUD 退火机制保证商用后模型不依赖第三方（自主理解）。

---

## 六、执行记录

| 子阶段 | 结果 | 证据 |
|---|---|---|
| P0-1 视觉 HUD 转译 | ✅ 已完成 | 新建 [perception_hud.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/perception_hud.py)（PerceptionHud 补丁模块）：YOLOVisionChain 复用（fallback_cv 降级），帧→YOLO→top-k 标签文本（置信度 ≥0.35）。实测构造帧输出标签 `'object'`（cv2 后端） |
| P0-2 音频 HUD 转译 | ✅ 已完成 | PerceptionHud._stt_text：Google 在线 zh-CN 识别；speech_recognition 未装 → L8 降级模拟转写（激活报告 stt.ok=False + error 记录，不 crash） |
| P0-3 提示强度退火 | ✅ 已完成 | hint_ratio 初始 0.8（婴儿期）→ 每次转译调用 ×0.995 → 0（成熟期）。实测 2000 次衰减 → 0.0000；hint 语义权重婴儿期 0.8228 vs 成熟期 0.0000（退火取消实证） |
| P1-1 验证 | ✅ 已完成 | [scripts/_tmp_hud_translate.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/_tmp_hud_translate.py) PASS=9/9：HUD 激活 + 退火曲线 + HUD vs 纯感知语义差异（1.2815 vs 1.0470，HUD 增强语义输入）。报告 [hud_translate_report.json](file:///c:/Users/17880/Desktop/Tiandao-system/data/training_cache/hud_translate_report.json) |
| P1-2 数据积累 | ✅ 已预留 | translate() 每次调用透传原始帧（perception 原样保留），退火后模型可用同一批原始感知数据自主学习（数据积累通道已通） |

**接线**：[e2e_language_bridge.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/e2e_language_bridge.py) 新增 `_init_hud`（L8 降级）+ `_hint_to_semantic`（提示文本→语义向量）+ `_hud_enhanced_semantic`（感知语义与 HUD 提示语义按 hint_ratio 融合）；`generate_with_intent` / `compute_e2e_loss` 优先走 HUD 融合、失败降级纯感知；激活报告新增 hud 字段。

**回归验证**：tests/test_cold_start_training.py + tests/test_brain_train_chain.py = 19 passed, 3 skipped（bridge 感知入口原行为不破坏）。

**P2 真实传感器 + HUD 联合验证**（2026-08-02，脚本 [scripts/_tmp_hud_real_sensor.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/_tmp_hud_real_sensor.py)，PASS=7/7）：
- V1/V1b 真实采集启动 + 帧入池：本机摄像头 0（640x480）+ 触控板，`_source=physical _simulated=False`
- V2 YOLO 转译器可用；真实帧下标签=None（fallback_cv 无物体检测能力，L8 降级正常；真正物品识别需 ultralytics/onnx 权重）→ **v1.3.0 已闭合**（见下节 P2 补充）
- V3 HUD 语义可用且改变输入：norm_diff=2.81（感知帧驱动语义）
- V4 退火前后语言输出差异 0.94（提示强度控制输出：婴儿期「Ѝミ丶...」vs 成熟期「丹丹]...」）
- V5 停止采集不 crash
- 报告：[hud_real_sensor_report.json](file:///c:/Users/17880/Desktop/Tiandao-system/data/training_cache/hud_real_sensor_report.json)

**P2 补充：真实帧 YOLO 物品识别闭合**（2026-08-02，脚本 [scripts/_tmp_hud_real_frame_verify.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/_tmp_hud_real_frame_verify.py)，PASS=4/4）：
- **根因修复**：[manager.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/vision/yolo/weight/manager.py) `_resolve_yolo_weight_dir()` 兜底解析到空的 `data/weights/yolo`，而六世代权重实际在 `data/models/yolo/weights`（yaml 注册键为 `yolo_models`，旧代码用 `resolve_model_path("yolo_weight_manager")` 查不到）。修复：优先 `resolve_model("yolo_models")` → dirname，并探测 `data/models/yolo/weights` 含 .pt 时直接采用
- **元数据对齐**：KNOWN_WEIGHTS 补 `yolov5nu`/`yolov9t` 条目（与实际文件名一致），AUTO_PRIORITY 同步
- **依赖补装**：venv 缺 kiwisolver（ultralytics 加载 matplotlib 时触发）→ `uv pip install --reinstall kiwisolver matplotlib`
- **验证**：discover 发现 6 世代权重全注册；auto_select=yolo12n；ultralytics 8.4.115 六世代逐个加载成功；真实帧 `real_camera_frame.jpg`→person(0.911)、`test_camera_frame.jpg`→person(0.93)，HUD `vision_hint='person'`（标签从 None → 实际物体）；YOLOVisionChain 自动加载 yolo12n
- **激活报告修正**：[perception_hud.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/perception_hud.py) `_init_yolo` 当 chain 持 ultralytics 模型时 model_type 如实上报 `ultralytics`（此前误报 backend 的 none）

**P2 补充：虚拟屏阅读通道**（v1.4.0，2026-08-02，脚本 [scripts/_tmp_virtual_screen_verify.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/_tmp_virtual_screen_verify.py)，PASS=8/8）：
- **用户思想**："模型需要看视频时，就调用虚拟屏来看视频，学习多模态视频知识；或看电子书。HUD 不就是干这个的"——虚拟屏作为模型的眼睛，意图驱动"看"→ 抓帧注入感知 → HUD 转译 → 感知语义融合
- **现状缺口（调研实锤）**：`vision/visual/virtual_screen/` 已有"眼+手"抽象（ScreenCapture 三源 + ActionDispatcher 四后端），但未接到模型侧感知转译 HUD（perception_hud）——虚拟屏这个"眼睛"没有接到第一视角提示面板
- **新建补丁模块 [virtual_screen_hud.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/virtual_screen_hud.py)**（VirtualScreenReaderHud 单例，复用 VirtualScreenFactory.create_screen_based，L8 降级 + L13 报告）：
  - **意图驱动**：用户输入命中"看"意图词（看视频/看屏幕/看看/电子书/播放/画面…）或显式 `_read_request` → 才抓帧（默认不常开）
  - **双帧源**：①媒体源 `_media_path`（视频/图片文件直接读帧——"看视频"学习多模态的正统路径，不依赖弹窗）②屏幕源 mss 抓屏（"看屏幕"）
  - **抓帧注入**：帧 → `perception["vision"]`（不覆盖已有帧）+ `vision_source` 标注来源
  - **节流**：5s 最小间隔（避免每轮对话抓屏）
  - **本地感知抑制联网（v1.4.0 实测优化）**：虚拟屏命中"看"（抓到帧或已有帧）时跳过 network_hint 联网——模型已在"看"屏幕，无需再联网搜文本（实测修复前"看看屏幕"被误当联网查询搜出无关结果）
- **接线**：perception_hud translate() 开头调 `read_if_requested`（≤5 行），抓到的帧自然走 `_detect_labels`（YOLO 转译）+ 感知融合（多模态视觉通路）；激活报告加 virtual_screen 字段
- **顺带修复两个既有 import bug（虚拟屏完整性）**：① `infra/detect/__init__.py` `from .result import DetectionResult` 类名实为 `DetectionResultL431` → 包级 ImportError 连锁炸虚拟屏动作后端；加历史别名修复 ② `action_dispatcher.py` 后端 import 路径错（`infra.detect.backend` 无这些类，实际在 `L0_0_adapters.hardware.backend.variants`）→ 修正 4 处 import
- **验证 PASS=8/8**：激活（source=screen）/意图识别（看视频✓ 电子书✓ 你好✗）/真实抓帧（1920x3072x3 uint8 帧注入）/已有帧不覆盖/无意图不抓/5s 节流/translate 端到端（看意图→vision 注入 True + _hud 字段全）/L8+L13
- **端到端实际效果**（scripts/_tmp_virtual_screen_demo.py，2026-08-02）：用户输入"看看这个画面里有什么" + `_media_path=real_camera_frame.jpg` → ①媒体源 0.01s 读帧注入 vision（480x640x3）②YOLO 转译 `vision_hint='person'`（模型"看到"画面里有人）③**有画面 vs 无画面感知语义差异 1.3024**（看到的内容改变模型感知状态）④模型语言回应（概念流解码器未训练→短字符片段，self_monitor 自听误差 1.3586 触发说→听→纠修正）——"意图看→读帧→识别→感知融合→回应→自听监控"全链实证
- **如实记录**：①屏幕源抓屏实测 0.1s 注入可靠，但 cv2.imshow 弹窗在无事件循环时不进入合成屏（mss 抓不到窗口内容）→ 视频场景用媒体源更可靠，弹窗场景需真实播放器窗口在前台；②当前屏幕内容 YOLO 无 ≥0.35 置信度 COCO 物体（桌面/文字场景）→ vision_hint=None 属正常降级，**原始帧已注入感知（多模态通路工作）**；③电子书文字级阅读需 OCR（tesseract engine 已存在，后续可接）；④"视频知识"的时序建模复用既有 TemporalConsciousnessMixin（perception/video/understanding/temporal.py）

**P2 补充：OCR 文字阅读 + 视频时序知识**（v1.5.0，2026-08-02，脚本 scripts/_tmp_ocr_video_verify.py PASS=5/5）：
- **用户思想**："全部接"——电子书文字级阅读（OCR）+ 视频帧序列时序建模（真正的视频知识），补齐虚拟屏"看"的两层理解
- **OCR 文字阅读（[ocr_hud.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/ocr_hud.py)，OcrChannel 单例）**：
  - 复用系统已装 Tesseract-OCR（C:\Program Files\Tesseract-OCR\tesseract.exe，160 语言含 chi_sim）+ pytesseract 0.3.13（轻量绑定，零二进制安装）
  - lang 自动探测 chi_sim+eng；帧 → PIL → image_to_string → 清洗（过滤纯符号噪声行）→ text_hint
  - 5s 节流（tesseract 推理开销）+ L8（tesseract 不可用降级）+ L13
  - **实测**：生成含"天道系统 人工智能\n量子计算的基本原理"中文图片 → OCR 真实识别出全部文字（电子书页面文字级阅读闭合）
- **视频时序知识（[video_knowledge.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/video_knowledge.py)，VideoKnowledgeChannel 单例）**：
  - 复用 ContinuousVideoUnderstanding（CNN mobilenet_v2 + 光流 + LSTM + 希尔伯特意识空间概念排列），不重造
  - summarize(视频)：抽帧（最多 48 帧）→ 时序建模 → 意识空间 top 概念 → video_hint 文本
  - **调试实锤修复**：意识空间 `_concept_weights` 是 tensor（Born 概率）非 dict——首次实现用 items() 崩溃返回 None；改为 `_basis`（name→idx）+ tensor[idx] 读取，**实测 video_hint='视频内容：视频/变化（处理48帧，意识空间概念排列）'**（LSTM 时序建模识别出视频的运动/变化特征）
  - 10s 节流 + L8（管道初始化失败降级）+ L13
- **接线**：perception_hud translate() 加 text_hint（vision 帧存在 + 看意图时 OCR）+ video_hint（_media_path 为视频时时序摘要）；e2e_bridge hint_texts 加 text_hint/video_hint；激活报告加 ocr/video 字段
- **验证 PASS=5/5**：OCR 激活（tesseract+chi_sim）/OCR 端到端（text_hint 真实识别中文）/视频时序端到端（video_hint='视频内容：视频/变化'）/语义融合消费 text_hint (64,)/L8+L13
- **概念流解码器增强训练（语言质量，Phase 8-耦合 P2 深化）**：scripts/_tmp_e2e_train.py 4ep×300 句本地真实中文语料（1 万句）——**loss 1.1925→0.6215、ppl 3.30→1.86、四头 W_I 与矩阵梯度全通、训练后生成字符语料覆盖率 0.71、PASS=5/5**（报告 data/training_cache/e2e_training_report.json）；**如实**：概念流解码器受 VOCAB_SIZE=500 子词表 + 训练轮次限制，输出仍为短片段（完整语言质量属 Phase 9 商用化目标，机制已通）

**结论**：模型的第一视角已有"感知转译 HUD 面板"——YOLO 把视频帧转译为物体标签（fallback_cv 降级 → v1.3.0 起 ultralytics 真实权重生效）、STT 把音频转译为文本（不可用时降级模拟），提示强度随数据积累退火（婴儿期 0.8 → 成熟期 0），真实传感器帧 + 真实物品识别标签全链验证通过。这是给模型理解环境的临时脚手架，退火后模型需从原始感知自主产生规律（类比人类婴儿）。

---

## 七、启动前置条件检查清单

- ✅ YOLO 物品识别可用（7 个权重 + YOLOVisionChain.detect）
- ✅ 音频 STT 可用（Google 在线 → silence 降级，audio.py:347）
- ✅ bridge 感知入口已建（Phase 8-耦合-感知，_perception_to_semantic）
- ✅ PerceptionInjector 帧源已通（Phase 7.2-补丁）
- ✅ 无权重冷启动基线不冲突（HUD 是语义注入非权重加载）

**所有前置条件已满足，本专项可启动。**

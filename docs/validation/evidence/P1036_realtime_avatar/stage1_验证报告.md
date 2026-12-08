# 阶段① 本地卡通实时通话端到端 — 闭环验证报告（B1 闭合复验版）

> **溯源署名（规则U）**：作者=MoA 执行子代理；生成模型=Doubao（模型版本不可见，按诚实约束不编造具体版本）；生成日期=2026-12-07；事实来源=本线本机实测（pytest、offscreen Qt、Ollama HTTP、soundfile 读时长、psutil/WMI 内存、PowerShell SAPI、loopback broker HTTP）。
> **范围**：闭环验证 + B1 最小生产化；零下载、零新 pip 安装；未 git commit；未触碰工作区既有未提交文件（除下方「代码改动清单」三处）。
> **项目根**：`C:\Users\17880\Desktop\Tiandao-system`（Windows 10.0.26300，PowerShell 7，Python 3.10.10，venv `.venv`）。

---

## 一、总体结论

| 维度 | 结论 |
|---|---|
| 既有回归测试 | ✅ **通过**：21/21，0 失败（B1 改动后复测） |
| offscreen 装配 + VRM 渲染 | ✅ **通过**（无硬崩溃；截图可见角色模型），附 2 条时序/视角 caveat（B2） |
| 脚本化端到端主门禁 | ✅ **通过**：Ollama 非空应答 → 经中 IL broker 产出真实 SAPI wav（时长>0）→ 环内口型出现非休息态 morph → 句尾回声门复位、状态回 listening |
| 内存（规则W，≤65%） | ✅ E2E 前后 WMI 口径 62.7%→63.1%，≤65%；broker 进程自身 RSS 20.8 MB |
| 麦克风冒烟 | 尽力而为（沿用首轮留存）：采集流可开、whisper tiny 本地离线可加载；无语音输入，识别文本为空 |

**一句话**：听→想→说→口型→VRM 装配与状态机成立；B1（低 IL 致 SAPI COM 被拒、环内 TTS 0 字节）已由「中 IL 常驻 broker + 低 IL 进程 loopback 取 wav」通道闭合，生产代码路径上环内 TTS wav 与口型驱动本次实测跑通。

---

## 二、环境核查（实测）

| 项 | 实测值 |
|---|---|
| venv Python | 3.10.10，`.venv\Scripts\python.exe` 可启动（需前置 Python310 目录到 PATH，规避 0xC0000135） |
| base python310（broker 专用，中 IL） | `C:\Users\17880\AppData\Local\Programs\Python\Python310\python.exe`，路径已实测为该解释器 |
| Ollama | 在线 `http://localhost:11434`；驻留 `qwen2.5:0.5b`（size_vram 1.48GB，context 32768） |
| 音频输入设备 | UGREEN Camera 麦克风、AB13X USB Audio、Intel SST 麦克风阵列 |
| SAPI 语音 | zh-CN Microsoft Huihui Desktop、en-US Microsoft Zira Desktop（均 enabled） |
| broker 端点 | `http://127.0.0.1:18765`，GET `/ping` → `{"ok":true,"msg":"pong"}`；POST `/tts` 返回 `audio/wav` |

> 依赖探针（首轮留存）：同一 Python 进程内先导入 PyQt5 再导入 torch 时 `c10.dll` 初始化 WinError 1114；torch/whisper 先于 PyQt5 导入则正常，与 `avatar_window.py` 顶部 CRT 首载锁定记录一致。

---

## 三、判据逐项结果

### 验活

#### 判据 1：三个既有测试文件全部通过 —— ✅ 通过

命令：`Set-Location 项目根` → `.venv\Scripts\python.exe -m pytest tests\test_realtime_avatar.py tests\test_realtime_lip_sync.py tests\test_tts_viseme.py -q`（`QT_QPA_PLATFORM=offscreen`）。

- **通过 21 / 失败 0**，耗时 16.78s（B1 mixin 改动后复测，exit 0）。
- `test_realtime_avatar.py` 6 项、`test_realtime_lip_sync.py` 12 项、`test_tts_viseme.py` 3 项全过。

#### 判据 2：offscreen 下 RealtimeAvatarRuntime build+start 不崩溃，VRM 渲染出截图 —— ✅ 通过（带 caveat）

- 环境：`QT_QPA_PLATFORM=offscreen`；注入替身 voice_loop（不开麦克风流），thinker / lip / 窗口均为真实装配。
- 结果：construct → build（`RealtimeAvatarWindow`）→ start → shutdown 全程 **exit 0，无硬崩溃**。
- 截图 512×512，画面可见角色背部 T-pose、短发、浅色上衣、深色短裤腿部。
- 证据：
  - 截图：`C:\Users\17880\Desktop\Tiandao-system\docs\validation\evidence\P1036_realtime_avatar\realtime_avatar_offscreen.png`
  - 结果 JSON：`C:\Users\17880\Desktop\Tiandao-system\docs\validation\evidence\P1036_realtime_avatar\offscreen_build_result_b1.json`
  - 首轮留存：`offscreen_build_result.json`、`snapshot_offscreen.json`

**Caveat（B2，如实标注）**：
1. `gl_widget._ready` 在轮询窗口内未置位（offscreen GL 初始化时序），framebuffer 截图已显示绘制后模型，判定以截图像素为准。
2. 未跑真实 desktop 窗口 `app.exec_()` 事件循环；本次仅 offscreen 构建 + 抓帧。
3. 截图为角色背面视角，正面朝向未在本阶段验证。

#### 判据 3：脚本化端到端（注入中文 → Ollama → broker SAPI wav → 口型 → 复位） —— ✅ 通过

注入句：「你好，请用一句中文介绍你自己。」，走 `VoiceLoop._on_sentence` 等价路径，前置状态置为 `listening`。broker 已由 `scripts\start_tts_broker.ps1 start` 起在中 IL。

| 子项 | 结果 | 实测 |
|---|---|---|
| 进入前状态 = listening | ✅ | `_state == listening` |
| 真实 Ollama 非空回答 | ✅ | 回答非空、语义相关（见判据 4） |
| 环内经 broker 合成 wav，时长 >0s | ✅ | 4 个分句 wav 全部 >0s；首条 277792B / 22050Hz / **6.298s** |
| 说话期口型出现至少一次非休息态 | ✅ | 观测到 10 个非休息态 morph（见判据 4 权重） |
| 句尾口型回休息态 | ✅ | `stop()` 后 `{"Fcl_MTH_Neutral": 1.0}` |
| 句尾回声门复位 | ✅ | `echo_active_after = False` |
| 状态句尾回到 listening | ✅ | 时间线：listening → thinking → speaking → listening，末态 `listening` |

环内 TTS wav 清单（22050Hz）：

| 分句 | 字节 | 时长(s) | 路径 |
|---|---|---|---|
| 我是天道系统（Tiandao System）端侧全脑认知模型的语音助手 | 277792 | 6.298 | `data\tts_cache\2b29359703c912a2.wav`（证据副本 `stage1_b1_broker_tts.wav`） |
| 通过全脑模型驱动 | 105456 | 2.390 | `data\tts_cache\2d4f88a43ca9ac52.wav` |
| 能够理解并回应用户的问题 | 131872 | 2.989 | `data\tts_cache\f5da3d66e8b92a95.wav` |
| 提供信息和帮助 | 97210 | 2.203 | `data\tts_cache\a3deab8e47e21ecd.wav` |

> 探针说明（如实）：为移除输出设备变量，探针旁路了 `StreamingTTS._play_wav` 的 sounddevice 外放播放；**合成 wav 与口型驱动均走真实生产路径**，wav 时长用 soundfile 读取校验。外放播放链路不在本门禁内。

证据：`C:\Users\17880\Desktop\Tiandao-system\docs\validation\evidence\P1036_realtime_avatar\e2e_b1_result.json`

### 验效

#### 判据 4：回答语义相关且非空；think 延迟；嘴部 morph 名称与权重 —— ✅

**Ollama 应答（真实，本地 qwen2.5:0.5b）**：

| 轮次 | 输入 | 回答 | think 延迟 |
|---|---|---|---|
| E2E 闭环（热） | 你好，请用一句中文介绍你自己。 | 我是天道系统（Tiandao System）端侧全脑认知模型的语音助手，通过全脑模型驱动，能够理解并回应用户的问题，提供信息和帮助。 | **524.7 ms** |
| E2E 首跑（冷，broker 首次命中） | 同上 | 我是天道系统（Tiandao System）端侧全脑认知模型的语音助手界面，可以回答中文问题，提供语音助手服务。 | **3644.3 ms** |
| offscreen 探针 | 你好 | 你好！有什么可以帮助你的吗？ | **2618.4 ms** |

- 相关性：回扣「天道系统 / 语音助手」主题，非空、非乱码；本轮回答未再出现身份漂移（对比首轮 B3）。

**说话期嘴部 morph（broker 真实 wav 驱动真实口型服务，峰值权重，E2E 热轮）**：

| morph | 峰值权重 |
|---|---|
| Fcl_MTH_U | 1.000 |
| Fcl_MTH_Small | 0.919 |
| Fcl_MTH_A | 0.556 |
| Fcl_MTH_Large | 0.556 |
| Fcl_MTH_Up | 0.400 |
| Fcl_MTH_I | 0.373 |
| Fcl_MTH_Close | 0.375 |
| Fcl_MTH_O | 0.251 |
| Fcl_MTH_E | 0.212 |
| Fcl_MTH_Down | 0.080 |

休息态：`{"Fcl_MTH_Neutral": 1.0}`。完整逐帧快照见 `e2e_b1_result.json` 的 `morph_snapshots`。

#### 判据 5：全程内存 ≤65%（规则W，31.4GB 焊死） —— ✅ 达标

| 测点 | WMI 口径（31.4GB 基准） | psutil 口径 | 进程 RSS |
|---|---|---|---|
| E2E 前 | 62.7%（free 11.7GB） | 62.8% | 59.6 MB |
| E2E 后 | **63.1%**（free 11.6GB） | 64.5% | 367.4 MB |
| offscreen 探针后 | — | 63.4%（19.93GB） | 469.3 MB |
| broker 常驻进程 | — | — | **20.8 MB**（PID 24292，base python310） |

- 判定：E2E 前后 WMI 口径 62.7%→63.1%，**≤65% 达标**；broker 自身占用 20.8MB。
- 提醒（B5）：增量主要来自 Ollama 0.5b + 32k context 驻留与 Qt/VRM 加载；余量偏紧，不宜在同一驻留期再叠加 SER/音频编码器或更大模型常驻。

#### 判据 6：真实麦克风冒烟（尽力而为，沿用首轮留存）

- 采集：默认输入 UGREEN Camera 麦克风，成功开流，RMS=0.0000（现场无人说话，低于 VAD 阈值，符合预期）。
- STT：`faster_whisper` 导入 OK；whisper tiny 本地缓存离线加载成功，静音音频识别为空。
- 证据：`C:\Users\17880\Desktop\Tiandao-system\docs\validation\evidence\P1036_realtime_avatar\mic_smoke.json`
- 缺口（B4，如实留存）：`StreamingSTT._get_model()` 用 hub 名 `"tiny"`，未指向本地缓存 `tmp\whisper_tiny_local`；纯离线环境下生产 STT 是否命中本地缓存未验证。

---

## 四、0xC0000409 / 整包启动阻塞核实

- `avatar_shell.yaml` 记载：生产 `AvatarShellWindow` 整包启动曾受 **0xC0000409** 阻塞；2026-12-06 已在 `avatar_window.py` 顶部加入 System32 CRT 预载（`TIANDAO_CRT_PRELOAD=0` 可关）。
- **本次实测**：offscreen 真实装配 build+start **未复现硬崩溃**，exit 0，未出现 0xC0000409。
- 首轮 WER 仅 1 条（10:38:34，早于本线探针）：`.venv\Scripts\python.exe` + PyQt5 自带 MSVCP140.dll 14.26，异常码 0xc0000005，归属此前进程，不计入本验证序列。
- 结论：CRT 预载在 offscreen 路径生效；**desktop 整包 `exec_()` 真实事件循环未跑**，旧 CRT 冲突在该路径仍是潜在风险，不能宣布彻底消除。

---

## 五、B1 根因与闭合证据

### 根因（上游已逐项实测，本线采信并复核通道）

1. 项目根目录与 `.venv\Scripts\python.exe` 带显式 Low Mandatory Label；Windows 进程 IL 取父令牌 IL 与可执行文件标签的较低者，凡 venv python 启动的进程恒为低 IL（令牌查询：venv python=Low，base python=Medium）。
2. 低 IL 下 SAPI 引擎 COM 实例化被拒：`GetInstalledVoices` 能枚举 2 个语音，但 `SelectVoice`/`Speak` 抛 SPERR_NOT_FOUND（"系统上未安装语音，或没有当前安全设置可用的语音"）。此即环内 TTS 0 字节 wav 的真因，**非装配层缺陷**。
3. 已排除：32/64 位、环境变量污染、窗口站、任务计划程序、CREATE_BREAKAWAY_FROM_JOB。
4. 可行通道：裸 base python310（中 IL）常驻 broker，低 IL venv python 经 loopback HTTP POST `/tts` 取真实 wav。

### 闭合实现（最小、配置驱动）

- broker 常驻中 IL；低 IL 项目进程 loopback 调用；代理不可达/异常/返回体 ≤100 字节时软失败，回退既有直接 powershell 派生路径；`TIANDAO_TTS_BROKER` 置空或 `"0"` 关闭代理（关闭后行为零变化）。

### 闭合实测证据

- broker `/ping`：`{"ok": true, "msg": "pong"}`；进程路径 = base python310，RSS 20.8MB。
- 低 IL venv python 直连 broker 冒烟：223306B / 22050Hz / 5.063s（首轮原型旁证 `tmp\low_il_broker_tts.wav`，已随原型清理）。
- 生产路径 E2E：4 条分句 wav 全部 >0s（首条 6.298s），口型非休息态被观测到，句尾回 Neutral、回声门复位、状态回 listening（见判据 3/4，`e2e_b1_result.json`）。

---

## 六、代码改动清单（本次 B1 生产化，共 3 处）

| 文件 | 类型 | 改动与原因 |
|---|---|---|
| `scripts\tts_sapi_broker.py` | 新建 | 中 IL SAPI TTS 代理，仅标准库（http.server + subprocess + base64 + json）。GET `/ping`、POST `/tts`（入参 text/voice/rate/volume，200 返回 audio/wav，失败 503/400）；host/port 走 `TIANDAO_TTS_BROKER_HOST/PORT`，默认 127.0.0.1:18765；不 import 项目源码/第三方包。 |
| `scripts\start_tts_broker.ps1` | 新建 | `start/stop/status`；经 `.venv\pyvenv.cfg` home 或绝对路径解析**裸 base python310**（禁止 venv python shim，保证中 IL）；日志 `data\logs\tts_broker.log`。 |
| `src\common\L3_0_base\os_abstraction\tts_mixin.py` | 修改 | 新增 `_broker_enabled()` 与 `_tts_via_broker()`（urllib，禁代理 ProxyHandler({})，>100 字节校验，写 out_abs，任何异常软失败返回 False）；Windows 分支优先走 broker，成功即返回，失败回退既有直接 powershell 派生路径。代理 URL 取 `TIANDAO_TTS_BROKER`，默认 `http://127.0.0.1:18765`，置空/`"0"` 关闭。 |

- 未 pip 安装、未下载模型；未新建独立模块/训练器/补丁脚本；未 git commit；除上述三处外未改 `src/`、`configs/` 其他文件（git status 已核对）。
- 调试探针均在 `tmp\`，复验后已清理（见第七节注记）。

---

## 七、仍存在的阻塞与根因（B2–B5，如实留存）

### B2：offscreen GL `_ready` 时序
offscreen GL 初始化晚于首次轮询，`_ready` 未置位；不影响 framebuffer 截图取证，但真实窗口 GL 生命周期未完整覆盖。

### B3：LLM 身份锚定不牢（遗留风险）
qwen2.5:0.5b 能力弱，首轮曾自称「由阿里云研发」偏离 system_prompt 天道自研锚定；本轮 E2E 回答未漂移，但小模型锚定能力未被根治。属模型/提示词强度问题，非链路缺陷。

### B4：生产 STT 模型路径未配置化指向本地缓存
`StreamingSTT._get_model()` 用 hub 名 `"tiny"`；本地离线缓存在 `tmp\whisper_tiny_local`。纯离线环境下生产 STT 是否命中本地缓存未验证，建议后续按配置化规则改为可配置本地模型路径。

### B5：内存余量偏紧
Ollama 0.5b + 32k context 常驻约 1.48GB；叠加 Qt/VRM 后 E2E psutil 口径 64.5%。规则W 下轻量闭环可跑，不建议同驻留期再叠加 SER/音频编码器或大模型常驻。

---

## 八、证据文件绝对路径清单

目录：`C:\Users\17880\Desktop\Tiandao-system\docs\validation\evidence\P1036_realtime_avatar\`

| 文件 | 说明 |
|---|---|
| `e2e_b1_result.json` | **B1 复验**：E2E 状态时间线、think 回答/延迟、4 条 wav 时长/字节、非休息态 morph 峰值、逐帧快照、rest 态、内存、各项 check |
| `stage1_b1_broker_tts.wav` | broker 通道合成首条分句 wav，22050Hz，6.298s，277792B |
| `offscreen_build_result_b1.json` | B1 复验 offscreen 装配各步、think 延迟、内存、截图路径 |
| `realtime_avatar_offscreen.png` | offscreen VRM 渲染截图（判据 2，本次重抓） |
| `offscreen_build_result.json` / `snapshot_offscreen.json` | 首轮 offscreen 留存（未改动） |
| `e2e_scripted_result.json` | 首轮脚本化闭环（B1 修复前，TTS 阻塞快照，留档对照） |
| `stage1_shell_tts.wav` | 首轮直接 shell SAPI wav，22050Hz，5.972s（旁路旁证） |
| `lip_on_real_wav.json` | 首轮真实 wav 驱动口型逐帧 morph（留档） |
| `mic_smoke.json` | 麦克风采集 + whisper tiny 离线加载冒烟结果 |
| `realtime_avatar_tts.wav` / `realtime_avatar_tts.txt` | 2026-12-02 历史旁证 wav，5.663s |
| `evidence_summary.json` / `stats_realtime_avatar.json` | 既有 P1036 留存记录（未改动） |

> tmp 探针（`b1_e2e_probe.py`、`b1_offscreen_probe.py`、`broker_smoke.py` 及临时 wav）属调试产物，复验完成后已从 `tmp\` 清理；生产 broker 脚本在 `scripts\`，不在清理范围。

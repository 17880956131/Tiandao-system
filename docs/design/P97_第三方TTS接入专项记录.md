# P97 第三方 TTS（Piper）接入专项记录

> 状态：🟢 已完成（2026-08-12：权重下载 + 模块接入 + 机制验证 17/17 + 训练接入 10/10）
> 日期：2026-08-12
> 关联：P80（SAPI5 语音配对）、P96（自研 STT 训练数据分布）、P78（语音输出链路）
> 核心文件：third_party_tts.py / third_party_tts.yaml / acoustic_loopback.py / data/models/piper/

## 一、用户指令（2026-08-12）

> "系统侧这边要增加一个，就是下载第3方的tts的一个使用的一个方式，不然到时候这边用不了，也麻烦，是吧？先下载过来，然后用它来这边做一个机制验证，增量训练这些都可以用来，训练下了一个第三方的语音模型权重文件"

**意图**：系统侧发声此前只有 Windows SAPI5（零第三方权重、音色单一机械）；要求下载第三方 TTS 权重文件，系统侧增加使用方式，用于机制验证 + 增量训练（训练语料真实第三方化）。

## 二、现状盘点（如实）

| 项 | 状态 |
|---|---|
| SAPI5 TTS（acoustic_loopback） | 可用（零依赖离线），但音色单一、机械；P80 起训练配对音频全用 SAPI5 |
| 第三方 TTS 权重 | **无**（本次下载前） |
| P96 自研 STT | SAPI5 合成音 hit 0.333 —— 训练数据分布单一（P80 SAPI5 合成音）是主因之一 |

## 三、选型（约束驱动，如实记录评估过程）

| 候选 | 结论 | 原因 |
|---|---|---|
| **Piper TTS（采用）** | ✅ | MIT 许可证；zh_CN-huayan-medium onnx 60.3MB **≤500MB 硬约束**；本地离线推理（L12 零网络）；piper-tts 1.6.0 + onnxruntime 1.23.2，安装**不降级** venv_lock 高版本依赖 |
| MeloTTS（尝试后否决） | ❌ | 中文推理需 chinese-roberta-wwm-ext-large（~1.2GB）**超 500MB 硬约束**；安装时降级 numpy/transformers/networkx（已回滚恢复）；顶层导入强制加载日文 BERT（huggingface 直连超时） |
| edge-tts（未采用） | ⚪ | 在线接口无本地权重文件，每次合成联网（与 L12 本地离线优先冲突）；音质最自然但不符合"下载权重"诉求 |

**教训**：MeloTTS 安装尝试暴露 venv 12 个 dist-info 缺 METADATA（历史清理误删），已全部重装修复；恢复 numpy 2.2.6 / transformers 5.3.0 / networkx 3.4.2 与 venv_lock 一致，**项目环境未受破坏**。

## 四、落地

| # | 文件 | 变更 |
|---|---|---|
| 1 | `data/models/piper/` | zh_CN-huayan-medium.onnx（60.3MB）+ .onnx.json（4.8KB）——从 hf-mirror 下载（huggingface 直连超时） |
| 2 | `configs/model/cognitive/third_party_tts.yaml` | 配置驱动：enabled/backend=piper/model_path/config_path/sample_rate/output_sample_rate=16000/rate_per_min=2/sediment |
| 3 | `third_party_tts.py`（新增） | `piper_available`（权重+模块探测，缓存）/ `piper_synthesize`（文本→16k float32 波形，限流，L8 返回 None）/ `get_activation_report` / `get_call_stats` —— 与 local_stt_bridge 同构 |
| 4 | `acoustic_loopback.py` | `synthesize` 默认路径（无 voice_ctl）**优先 Piper**，失败回退 SAPI5（L8 零回归）；带 voice_ctl 保持 SAPI5（Piper 无原生音色调制，避免降质）；激活报告并入 third_party_tts 状态 |
| 5 | `_tmp_p97_tts_verify.py` | 机制验证脚本（17 项） |
| 6 | `_tmp_p97_train_verify.py` | 训练接入验证脚本（10 项） |

## 五、验证结果

### 5.1 机制验证（17/17）
- V1 piper_available=True（权重+模块探测）；V2 中文合成非空/float32/时长 4.50s/峰值 0.984；
- V3 acoustic.synthesize 集成：激活报告含 third_party_tts、available=True、合成非空 16k；
- V4 L8 降级：无效权重路径 → available=False，配置恢复 → True（不崩溃）；
- V5 激活报告：backend=piper、model_size_mb=60.3、output_sample_rate=16000、call_stats 如实。

### 5.2 增量训练接入（10/10）
- `modality_align_trainer._sample_audio_pair` 配对采样走 Piper（call_stats calls=1 ok=1 实证）——无需改 trainer，acoustic.synthesize 接线自动受益；
- 配对波形 16k float32、时长 0.81s；缓存池机制正常（重复文本 Piper 不重复合成，delta=0）。

## 六、诚实边界
- Piper zh_CN-huayan 音质中性（非 SAPI5 机械、但非最高质量）；作为训练语料 + 系统发声够用；
- SAPI5 仍为默认兜底（带 voice_ctl 调制路径、Piper 不可用时），零回归；
- 训练配对语料从"单一 SAPI5 合成音"变为"Piper 合成音"——分布仍为合成音（非真实人声），但音色来源更真实、质量更高，P96 自研 STT 训练分布改善预期；
- 限流 2/min 与 trainer 自身限流叠加（缓存池命中不限流），正式训练实测需确认无瓶颈。

## 七、意义与后续
**意义**：系统侧发声从"仅 SAPI5"→"真实第三方权重（Piper）优先 + SAPI5 兜底"双通道；训练配对音频真实第三方化（L10 来源标注），自研 STT / 语音模态对齐训练分布改善。

**后续**：
- ① 正式训练验证：Piper 合成音配对下自研 STT hit 率对比（P96 基线 0.333）；
- ② 如需更高音质可评估 CosyVoice 等（需豁免 500MB 约束，另行决策）；
- ③ 多音色扩展（Piper 其余中文/多语言音色按需下载，均 ≤500MB）。

## 八、2026-11-16 运行态活性核查与配置口径治理

> 本次为续记：P97 初版（2026-08-12）完成了权重下载与机制验证 17/17，但未核查"注册状态"与"运行时真实消费"是否一致。2026-11-16 按活性链第七层「有效」铁律（活着 ≠ 有效）复核三处配置口径与真实运行链路，如实记录结论与缺口，不做乐观改写。

### 8.1 配置口径治理（三处同一 Piper 桥接状态不一致）

治理前同一 Piper 桥接在三处配置文件中状态词不统一，经逐文件比对后纠正一处、保留两处并说明词表差异：

| 文件 | 路径 | 治理前 | 治理后 | 处置说明 |
|---|---|---|---|---|
| 组件黄页 | `configs/model/module_registry/quick_reference.yaml`（piper_tts_bridge，行 667-672） | `status: deprecated` | `status: active`，加行内溯源注释 `# [2026-11-16] 实测 piper-tts 1.6.0 真实加载 onnx 并产出非零波形，运行时经 third_party_tts.piper_synthesize 消费，纠正误标 deprecated` | **唯一改动文件**。deprecated 系误标：组件真实可用且被运行时消费（见 8.2），不应标 deprecated |
| 桥接注册表 | `configs/model/module_registry/third_party_bridges.yaml`（piper_tts_bridge，行 27-35） | `status: active` | `status: active`（未改动） | 本就正确，不动 |
| 语言模型树 | `configs/model/language_model_tree.yaml`（piper-tts-zh，行 139-147） | `status: "ready"` | `status: "ready"`（未改动） | 该文件使用**独立生命周期词表**（ready = 权重在位 + bridge 已接 + 可参与加载），与组件注册表的 active/deprecated 词表不同源；语义正确，予以保留并在此说明词表差异，避免后续误改 |

**未动项**：同段 yolo_detection_bridge / stable_diffusion_bridge / embedding_bridge 的 `status: deprecated` 不在本次 Piper 治理范围，未动。

### 8.2 运行时真实消费核查（先验活、再验效；区分"就绪"与"真接线"）

#### 8.2.1 关键事实：注册类 ≠ 运行时消费路径

> **注册 ≠ 消费**。运行时被真实调用的 Piper 链路不是注册类 `PiperTTSBridge`（`piper_bridge.py`），而是 `src/common/L4_1_models/audio/tts/third_party_tts.py` 的模块级函数（`from piper import PiperVoice` 懒加载 onnx）。

- 注册类 `PiperTTSBridge`（`src/common/L4_1_models/audio/tts/piper_bridge.py`）在 `src/` 内**零 import、零实例化**；`third_party_bridges.yaml` 中虽登记了该类，但**无加载器引用它**——属"注册≠消费"的历史双实现遗留。
- 真实运行路径是 `third_party_tts.py` 的模块级函数：`piper_available()` / `piper_synthesize()`，被 `acoustic_loopback.py` 直接调用。
- 这意味着：组件黄页纠正为 active 描述的是"Piper 引擎本身真实可用且被消费"，而非 `PiperTTSBridge` 这个类被实例化消费。两者必须区分。

#### 8.2.2 已验证接线链（自上而下）

```
configs/services/autonomous_value_loop.yaml
  voice_play_enabled=true / voice_interval_s=60.0 / voice_self_listen=true
        ↓
system_orchestrator.run_forever
  ├─ 同步分支
  └─ 异步 _drain_cognitive_results
        ↓ 两路径均调
  _vl_voice_drive
        ↓
  AcousticLoopback.get_instance().speak(play=True)
        ↓
  third_party_tts.piper_synthesize()   # 22050 → 16000 重采样
```

#### 8.2.3 真实运行证据（base 解释器，非 mock）

| 指标 | 实测值 |
|---|---|
| `piper_available()` | `True` |
| `piper_synthesize` 单次产出 | `shape=(47554,)`，dtype=float32，`nonzero_frac=1.0`（非零波形，非全零噪声） |
| `AcousticLoopback.speak(play=False)` | `ok=True`，sr=16000 |
| `call_stats` | `{'calls': 2, 'ok': 2, 'fail': 0}`——第二次仍命中 Piper 而非 SAPI5 兜底 |
| 进程 RSS 峰值 | 约 366 MB |

#### 8.2.4 产物去向

合成波形经三路出口：
1. `self._self_voice`——自声记录（TTS→STT 配对数据回流，对应 `voice_self_listen=true`）；
2. `play=True` 时 `sd.play` 物理外放；
3. `loopback()` 注入 `perception["audio"]` 形成自听闭环。

#### 8.2.5 缺口（如实逐条列出，不掩饰）

1. **注册类 `PiperTTSBridge` 本身运行时无实例化点**——真实路径为平行模块 `third_party_tts.py`；`third_party_bridges.yaml` 登记的类名与实际消费类不一致，属历史双实现遗留，本次仅纠正黄页状态词，未做类合并（避免破坏回退路径）。
2. `src/common/L4_1_models/integrations/voice_conversation_loop.py` 在 `src/` 内**无编排调用方**，且其默认 TTS 为 RealTTS（`real_asr_tts_loop.py`，SAPI5/pyttsx3），**不接 Piper**。
3. **物理外放（`sd.play`）未实测**——验证用 `play=False`，仅验证合成与重采样正确；扬声器是否真实出声未在本次验证中确认。
4. 真实 `run_forever` 受 **60s 节流**与 **concept_text 非空门槛**约束，验证脚本直接调 `speak` 绕过了该门槛——即"闭环是否在真实主循环中被触发"未在本次端到端验证中观测，仅验证了 speak 调用本身可用。

### 8.3 原生界面监控接入

`client/native_console`（PyQt5，独立进程）新增磁盘只读探测，不加载模型：

| 项 | 实现 |
|---|---|
| 探测函数 | `probes.py` 末尾 `probe_local_tts()`——读 `configs/model/cognitive/third_party_tts.yaml` + onnx 存在性/大小 + sidecar JSON（采样率/语言/数据集）+ `import piper` 可导入性 |
| 界面 | `app.py` 顶部新增 `self.tts_label` QLabel 状态条（行 94-97） |
| 刷新 | `QTimer` 5 秒低频刷新（行 128-131），`_refresh_tts_status()`（行 143-170） |
| 展示内容 | 可用性 / 模型标识 `zh_CN-huayan-medium` / 采样率 `22050Hz` / 大小 `60.3MB` / pyttsx3 降级状态 |
| 内存约束 | 全程**不实例化 PiperVoice / PiperTTSBridge、不加载 60MB onnx 模型**——符合 31.4GB 板载内存红线（规则 W） |

真实验证结果：`available=True`、`fallback_pyttsx3=False`、`sample_rate=22050`、`model_size_mb=60.3`。

### 8.4 合规与工具

| 项 | 实测/版本 |
|---|---|
| 内存红线 | 加载前空闲 11.3 GB / 占用 64%（低于 65% 训练红线，规则 W）；加载后进程 RSS 峰值约 366 MB |
| 解释器 | `C:\Users\17880\AppData\Local\Programs\Python\Python310\python.exe`（3.10.10，**禁用 venv**，base 环境直跑） |
| piper-tts | 1.6.0 |
| onnxruntime | 1.23.2 |
| ruff | 仅改动包，All checks passed |
| `scripts/architecture_audit.py` | 仅有 `src/` 下既有 CODE-LEN-001 / REG-001，**无新增 WARNING** |

**明确不做**：
- 不抽 `TTSProvider` 抽象——离线真实引擎仅 Piper 一个，YAGNI；
- 不接 Kokoro / edge-tts——edge-tts 在线与 L12 本地离线优先冲突，Kokoro 权重 >500MB 硬约束。

---

> **署名与溯源**
> - 作者：AI 代理（Doubao 子代理，subagent）执行，依据 OrganizeAgent 下达的已界定子任务续写
> - 生成日期：2026-11-16
> - 使用工具：base Python 3.10.10 解释器（piper-tts 1.6.0 / onnxruntime 1.23.2）、ruff、`scripts/architecture_audit.py`
> - 模型版本：本条目由 AI 代理生成，所用具体模型版本在当前环境不可见，不编造模型名
> - 改动文件：仅 `configs/model/module_registry/quick_reference.yaml`（piper_tts_bridge 状态词纠正 + 溯源注释）；本文档为续记
> - 未做：未 git add / commit，未改任何其他代码/配置，未新建 P 编号文档

---

## 九、2026-11-17 Piper 双实现收敛（类合并）

> 本次为续记：第八章 8.2.1 已定性"注册 ≠ 消费"——注册类 `PiperTTSBridge`（`piper_bridge.py`）在 `src/` 内零实例化，真实消费在平行模块 `third_party_tts.py`，属历史双实现遗留。本章记录该双实现的类合并结果：`third_party_tts.py` 收敛为唯一持有 `PiperVoice` 的引擎，`PiperTTSBridge` 改为薄适配层。验证证据全部来自 `tmp/piper_verify_evidence.json`（base 解释器直跑，非 mock），如实照搬、不做美化。

### 9.1 合并动机与规则依据

第八章 8.2.5 缺口第 1 条已明确：`PiperTTSBridge` 注册了却无人实例化，真实路径是平行模块 `third_party_tts.py`，两条加载路径并存。本次按规则 V（组件下线闸门，P750）执行，而非按"孤儿"草率删除：

- **不以下线理由删除**：规则 V 唯一合法下线理由是"被更优算法替代"，禁止以"无调用/孤儿"为由下线。`PiperTTSBridge` 仍是 `language_model_tree.yaml` 中 `piper-tts-zh` 的 `bridge_class`（bridge 模式注册契约），不能直接删类。
- **先建单一真实引擎、再完成接线**：把 `PiperVoice.load` 收敛到唯一引擎 `third_party_tts.py`，`PiperTTSBridge` 改为委托，使注册类与运行时消费指向同一引擎，消除双加载路径。
- **保留可回滚与 SAPI5 兜底**：薄适配层保留 pyttsx3（SAPI5）懒兜底路径与 `audio_to_brain` torch 投影入口，回退契约不变；SAPI5 兜底逻辑零改动。

### 9.2 合并方向（明确写出）

| 方向 | 收敛前 | 收敛后 |
|---|---|---|
| `PiperVoice` 持有方 | `PiperTTSBridge`（自带 `PiperVoice.load` + torch 投影）与 `third_party_tts.py`（独立 `PiperVoice.load`）**各持一份** | `third_party_tts.py` 成为唯一持有 `PiperVoice` 的引擎；`PiperVoice.load` 全仓仅此一处（grep 已证） |
| `PiperTTSBridge` 角色 | 自带权重加载 + torch 投影的"准引擎" | **薄适配层**：函数级懒导入引擎、`synthesize` 委托 `third_party_tts.piper_synthesize` 返回 16k 音频；pyttsx3 兜底与 torch 投影均改为**首次调用懒初始化**（`__init__` 期不建投影、不 import torch、不加载权重） |
| 引擎数据路径 | 直接拼项目根 | `_resolve_path` 先经 `path_canon.canonicalize()`（P382）规范化，再锚定项目根；绝对路径原样兼容；canonicalize 不可用时退化直接锚定（L8 零阻断） |
| 配置加载 | —— | 仍走 `config_router.get_config_path("third_party_tts")`，路由不可用时退化缺省路径（L8），**未改配置路由机制** |
| 跨层导入 | `PiperTTSBridge`（L4_1_models）导入期即依赖引擎 | 改为 `_engine()` 函数级懒导入 `common.L4_0_engines.cognitive.third_party_tts`，避免 L4_1→L4_0 导入期跨层依赖/循环 |

### 9.3 合并前/后调用链对照（本章重点）

**合并前：两条加载路径、两个引擎实例并存**

```
注册类 PiperTTSBridge（piper_bridge.py）
  ├─ __init__ 自带 PiperVoice.load + torch 投影
  └─ src/ 内零 import、零实例化（注册≠消费，第八章已证）
        ‖ 平行存在
运行时 third_party_tts.piper_synthesize
  └─ 独立 PiperVoice.load → 被 acoustic_loopback 直接调用
= 两条 PiperVoice.load 路径、两个可能的引擎实例
```

| 调用环节 | 合并前 | 合并后 |
|---|---|---|
| 入口 | `PiperTTSBridge`（注册但零实例化）∥ `third_party_tts.piper_synthesize`（真实消费）两条独立链 | `PiperTTSBridge.synthesize` →（`_engine()` 懒导入）`third_party_tts.piper_synthesize` → **唯一 `PiperVoice`** |
| `PiperVoice.load` 点数 | 2（桥接类一份 + 引擎一份） | **1**（仅 `third_party_tts._get_voice()` / `_get_align_voice()`，同模块） |
| 桥接合成返回 | 桥接类自行合成 + 自身投影 | 委托引擎返回 16k float32；桥接层 `projection` 在首次 `audio_to_brain` 时懒建（验证时 `projection_is_none=True`，即合成路径不建投影） |
| SAPI5 兜底 | 桥接类 pyttsx3 + `acoustic_loopback` SAPI5 两处 | `PiperTTSBridge` 仅在引擎返回 None 时懒初始化 pyttsx3；`AcousticLoopback.speak/synthesize` 仍调同一 `piper_synthesize`，失败再 SAPI5 |
| `AcousticLoopback.speak` | → `third_party_tts.piper_synthesize`（独立加载） | → 同一 `piper_synthesize`（命中 Piper，`piper_hit_not_sapi5=True`），失败再 SAPI5 |

**合并后全链路（自上而下）**：

```
PiperTTSBridge.synthesize(text)
  └─ _engine() 懒导入 third_party_tts
       └─ piper_synthesize(text)
            └─ _get_voice() → 唯一 PiperVoice.load（22050 → 16k 重采样）

AcousticLoopback.speak/synthesize
  └─ third_party_tts.piper_synthesize()   # 同一 PiperVoice，命中 Piper
       └─ 失败 → SAPI5 兜底（零改动）
```

全链路仅一个 `PiperVoice` 加载点。

### 9.4 真实验证证据（tmp/piper_verify_evidence.json，原样照搬）

> 以下数值为 base 解释器（非 venv、非 mock）直跑结果，逐项照录证据 JSON，不改写、不四舍五入美化。

| 阶段 | 指标 | 实测值 |
|---|---|---|
| 前置 | 内存占用 / 可用 | `53.0%` / `14.8 GB` |
| 前置 | 进程 RSS（合成前） | `17.8 MB` |
| 探测 | `piper_available` | `true` |
| 引擎直接合成 | `piper_synthesize` | `shape=(49040,)`，dtype=float32，`nonzero_frac=1.0`，`min=-0.9976`，`max=0.6299` |
| 桥接委托 | `PiperTTSBridge.synthesize` | `available=True`、`returned_sr=16000`、`projection_is_none=True`（合成路径未建 torch 投影）；audio `shape=(49412,)`，float32，`nonzero_frac=1.0`，`min=-0.9838`，`max=0.7607` |
| `AcousticLoopback.speak(play=False)` | | `ok=True`、`sample_rate=16000`、`audio_len=28909` |
| call_stats | 合成前 → 合成后 | `{calls:2, ok:2, fail:0, last_ms:165.7}` → `{calls:3, ok:3, fail:0, last_ms:185.1}`（+1 次命中 Piper） |
| 兜底判定 | `piper_hit_not_sapi5` | `true`（证明 speak 命中 Piper、未走 SAPI5） |
| 内存峰值 | 进程 RSS 峰值 | `384.6 MB` |
| 后置 | 内存占用 / 可用 | `54.3%` / `14.4 GB` |

对照说明：桥接委托音频（49412）与引擎直接合成（49040）长度不同系合成文本不同所致，非采样率差异——两者均为 16k float32、`nonzero_frac=1.0`，证明委托链路真实产出非零波形而非空数组。

### 9.5 环境侧发现（如实记录，不掩饰）

本执行会话的 PATH 被裁剪（仅 15 项，**无 `System32` / `WindowsPowerShell` 目录**），导致两个表象问题：

- OSAL 裸调 `powershell` 子进程时抛 `FileNotFoundError`；
- `AcousticLoopback` 的 SAPI5 激活探针在该会话内**初始失败**（找不到 SAPI 子进程）。

处置：验证时仅在该进程内临时补 PATH（**未改持久化环境变量**），随后经绝对路径手动验证 SAPI 本体健康——`System.Speech` 真实产出 wav。结论：此为**执行会话 PATH 裁剪的环境问题，非本次类合并引入**；`AcousticLoopback` 的 SAPI5 兜底逻辑零改动。后续正式会话 PATH 正常时该表象应自动消失，无需改代码。

### 9.6 范围与缺口

| 项 | 状态 |
|---|---|
| `voice_conversation_loop.py` | 按最小原则**未纳入**——其默认 TTS 为 RealTTS（`real_asr_tts_loop.py`，SAPI5/pyttsx3），不接 Piper，且在 `src/` 内无编排调用方；仍是独立缺口（与第八章 8.2.5 第 2 条一致，本次不扩范围） |
| 物理外放 | 验证仍为 `play=False`，`sd.play` 真实扬声器出声**未测**（与第八章缺口第 3 条一致） |
| `language_model_tree.yaml` | `piper-tts-zh` 仅更新 `bridge_class` 行内注释（标注 2026-11-17 已收敛为薄适配层、委托唯一引擎），`status: "ready"` **未改动**（独立生命周期词表，见 8.1） |
| 配置/代码其他文件 | 除上述 `third_party_tts.py`（`_resolve_path` 接 `path_canon`）、`piper_bridge.py`（薄适配层）、`language_model_tree.yaml`（注释）外，未改其他文件 |

---

> **署名与溯源**
> - 作者：AI 代理（Doubao 子代理，subagent）执行，依据 OrganizeAgent 下达的已界定子任务续写
> - 生成日期：2026-11-17
> - 使用工具：base Python 3.10.10 解释器（piper-tts 1.6.0 / onnxruntime 1.23.2）、ruff 0.15.15、`scripts/architecture_audit.py`
> - 模型版本：本条目由 AI 代理生成，所用具体模型版本在当前环境不可见，不编造模型名
> - 改动文件：仅本文档 `docs/design/P97_第三方TTS接入专项记录.md`（追加第九章）；代码/配置改动为本次子任务前已完成的既有状态（`third_party_tts.py` / `piper_bridge.py` / `language_model_tree.yaml`），本章仅据实记录
> - 未做：未 git add / commit，未改任何其他代码/配置，未新建 P 编号文档，未重跑模型（证据取自 `tmp/piper_verify_evidence.json`）

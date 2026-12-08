# P116 流式语音交互闭环与TTS后端统一专项记录

- **编号**：P116（2026-08-29）
- **前置**：[P79 本地语音转写与语言区域对接专项记录](P79_本地语音转写与语言区域对接专项记录.md)、[P80 全脑模型自研语音文字模态对齐专项记录](P80_全脑模型自研语音文字模态对齐专项记录.md)、[P97 第三方TTS接入专项记录](P97_第三方TTS接入专项记录.md)
- **状态**：🟢 代码/接线已落地 + 验证通过（训练闭环+推理闭环+音色整合）

---

## 一、背景

用户在2026-08-29连续提出以下问题，暴露出现有语音子系统的三个缺口：

1. **推理阶段无实时流式交互**：现有`RealASRTTSLoop`是训练用的离线闭环（TTS合成→ASR识别→语义对比），没有"听→想→说→继续听"的实时交互能力。
2. **TTS后端不稳定**：`RealTTS`用pyttsx3同一引擎多次调用`runAndWait()`会卡死（第4句必卡），训练循环无法长时间运行。
3. **音色系统与TTS脱节**：`SelfVoiceIdentity`（自我音色身份）和`VoiceSelfModulation`（音色自调制）已实现，但TTS合成时没有接入，用的是默认音色。

用户明确要求："STT TTS流式交互，这两个不是一个神经网络循环的闭环吗？执行，两个都做"，以及"对于现有文件新增功能，通过补丁的形式来优化"。

---

## 二、落地（新增 + 补丁，双轨记录）

### 2.1 轨道A：新增机制 — 流式语音交互闭环

**新建文件**：`src/common/L4_0_engines/cognitive/streaming_voice_loop.py`

三个核心组件：

| 组件 | 类名 | 职责 | 关键特性 |
|------|------|------|----------|
| 流式语音识别 | `StreamingSTT` | 实时采集→VAD→增量识别→端点检测 | 50ms采集块、VAD能量阈值0.01、0.5秒增量识别、0.8秒停顿端点检测、回声门控 |
| 流式语音合成 | `StreamingTTS` | 分句→SAPI合成wav→sounddevice播放→排队 | PowerShell SAPI独立进程、持久化缓存、音色参数接入、空闲超时1秒自动结束 |
| 语音交互闭环 | `VoiceLoop` | 听→想→说→回声过滤→继续听 | 状态机idle/listening/thinking/speaking、think_callback可注入、播放结束0.5秒恢复监听 |

**设计决策**：
- TTS用PowerShell `System.Speech`独立进程合成wav，每次都是新进程，**彻底避免pyttsx3卡死问题**
- 合成后用`sounddevice`播放wav，合成与播放分离
- 持久化缓存：`data/tts_cache/`，key=文本hash+音色参数，相同文本0ms返回
- 回声门控：TTS播放期间屏蔽STT输入，避免自己听自己的声音

### 2.2 轨道B：迭代补丁 — 现有文件优化

#### 补丁B1：`RealTTS`改用SAPI独立进程（统一训练/推理TTS后端）

**文件**：`src/common/L4_1_models/integrations/real_asr_tts_loop.py`

**改动**：
- `synthesize()`方法默认调用新增的`_synthesize_sapi_subprocess()`（PowerShell SAPI独立进程）
- pyttsx3降为备选兜底（SAPI失败时才用）
- 修复之前的缩进bug：成功时`return output_path`被错误地放在`except`块内，导致永远返回None

**补丁性质**：换代（pyttsx3 → SAPI独立进程），旧引擎实例保留为兜底，不删除。

#### 补丁B2：`StreamingTTS`接入音色身份与自调制

**文件**：`src/common/L4_0_engines/cognitive/streaming_voice_loop.py`（新增方法）

**改动**：
- 新增`_get_voice_params()`：合并音色参数，优先级 `VoiceSelfModulation`（动态，认知状态驱动）> `SelfVoiceIdentity`（基础，身份驱动）> 默认
- 新增`_apply_timbre_dsp()`：合成后用`SelfVoiceIdentity.apply_timbre()`对波形应用音色DSP（基音偏移/明亮度/暖度/气声）
- `_synthesize_wav()`的缓存key包含音色参数，不同音色不同缓存

**补丁性质**：在已有组件上叠加新能力（音色层），不改变原有接口。

---

## 三、音色系统接入详解

### 3.1 两层音色机制

| 层 | 组件 | 驱动源 | 参数 | 持久性 |
|----|------|--------|------|--------|
| 基础层 | `SelfVoiceIdentity` | 身份（名字/角色/代际） | pitch_base, brightness, warmth, breath, rate_base | 持久化JSON，随意识态缓慢演化 |
| 动态层 | `VoiceSelfModulation` | 认知状态（Hilbert态矢能量/相干性/熵） | rate, volume, voice, pitch, emotion | 实时变化，每次说话重新推导 |

### 3.2 合成时的音色应用流程

```
获取音色参数
  ├─ VoiceSelfModulation.derive_voice_ctl()  → 动态参数（如可用）
  ├─ SelfVoiceIdentity.get_voice_ctl()       → 基础参数
  └─ 合并：动态覆盖基础
       ↓
PowerShell SAPI合成wav（应用rate/volume/voice）
       ↓
SelfVoiceIdentity.apply_timbre(waveform)     → 音色DSP（pitch/brightness/warmth/breath）
       ↓
sounddevice播放
```

### 3.3 当前验证状态

测试中音色参数来源=identity（基础层已激活）：
- rate=151（基础rate_base=1）
- pitch=0.0345（基础pitch_base）
- emotion=neutral

动态层（VoiceSelfModulation）需要配置`configs/model/cognitive/voice_self_modulation.yaml`中`enabled: true`且认知系统运行时才会激活，当前为L8降级态（不影响基础音色）。

---

## 四、训练与推理循环统一

### 4.1 训练闭环（已有，TTS后端已统一）

`RealASRTTSLoop`：
```
文本 → RealTTS.synthesize() → wav → RealASR.transcribe() → 识别文本
  → semantic_similarity()对比 → 误差回馈 → 下一循环
```

验证结果：TTS 0.7秒/句，缓存命中0.0秒，ASR识别正常，闭环相似度0.91。

### 4.2 推理闭环（新增）

`VoiceLoop`：
```
麦克风 → StreamingSTT（VAD+增量识别+端点检测）→ 完整句子
  → think_callback（认知系统生成回复）→ StreamingTTS（分句+排队+音色）
  → 扬声器播放 → 回声门控（屏蔽STT）→ 播放结束0.5秒 → 恢复监听
```

验证结果：4句连续播放13秒无卡死，状态序列 `idle→listening→speaking→listening→idle`，回声门控正常。

### 4.3 共享后端

训练和推理现在共享同一套TTS合成机制：
- 都用PowerShell SAPI独立进程（稳定，不卡死）
- 都用`data/tts_cache/`持久化缓存（训练合成过的句子，推理直接命中）
- 都接入音色系统（训练时音色一致，推理时音色动态）

---

## 五、验证记录

### 5.1 训练闭环验证（RealASRTTSLoop）

| 测试项 | 结果 | 耗时 |
|--------|------|------|
| RealTTS合成（SAPI独立进程） | ✅ 文件生成正常 | 0.7秒 |
| 缓存命中（第二次相同文本） | ✅ 0ms返回 | 0.0秒 |
| RealASR识别（faster-whisper tiny） | ✅ "你好世界,这是训练避环测试。" | 1.3秒 |
| 完整闭环（1次循环） | ✅ 相似度0.91 | TTS 0.5s + ASR 1.3s |

### 5.2 推理闭环验证（VoiceLoop）

| 测试项 | 结果 |
|--------|------|
| VoiceLoop初始化 | ✅ STT可用，TTS可用 |
| 启动后状态 | ✅ listening，STT运行中 |
| 主动插话（speak_interrupt） | ✅ 状态→speaking，回声门控激活 |
| 播放结束恢复监听 | ✅ 6.7秒后状态→listening |
| 回声门控解除 | ✅ 播放结束0.5秒后解除 |
| 停止 | ✅ 状态→idle，STT停止 |
| 状态序列 | ✅ `listening→speaking→listening→idle` |

### 5.3 音色整合验证

| 测试项 | 结果 |
|--------|------|
| 音色参数获取 | ✅ 来源=identity，rate=151，pitch=0.0345 |
| 带音色参数合成 | ✅ 3句连续播放13秒无异常 |
| 缓存（含音色参数key） | ✅ 第一次3未命中，第二次3全部命中 |
| 全局意识注册中心联动 | ✅ SelfVoiceIdentity触发ConsciousnessRegistry激活 |

### 5.4 TTS卡死问题修复验证

| 方案 | 第1句 | 第2句 | 第3句 | 第4句 | 结果 |
|------|-------|-------|-------|-------|------|
| pyttsx3原方案 | ✅ | ✅ | ✅ | ❌卡死 | 失败 |
| pyttsx3+每次重新初始化 | ✅ | ✅ | ✅ | ❌卡死 | 失败 |
| **PowerShell SAPI独立进程** | ✅ | ✅ | ✅ | ✅ | **成功** |

---

## 六、使用方式

### 6.1 推理阶段实时交互

```python
from common.L4_0_engines.cognitive.streaming_voice_loop import VoiceLoop

def think(text: str) -> str:
    # 认知系统逻辑：输入听到的文字，输出回复文字
    return f"你刚才说的是，{text}"

loop = VoiceLoop(think_callback=think)
loop.start()   # 开始听→想→说循环
# 对着麦克风说话，停顿0.8秒后自动识别并回复
loop.stop()    # 停止
```

### 6.2 训练阶段语义扩散

```python
from common.L4_1_models.integrations.real_asr_tts_loop import RealASRTTSLoop

loop = RealASRTTSLoop()
result = loop.run_loop("人工智能正在改变世界", n_loops=3)
# result包含每轮的输入/识别/相似度/耗时
```

### 6.3 单独使用流式TTS

```python
from common.L4_0_engines.cognitive.streaming_voice_loop import StreamingTTS

tts = StreamingTTS(rate=150)
tts.speak("你好世界。这是流式TTS测试。", block=True)
# 自动分句、排队播放、音色参数、持久化缓存
```

---

## 七、诚实边界

1. **动态音色未激活**：`VoiceSelfModulation`需要配置`enabled: true`且认知系统运行，当前为L8降级态。基础音色（SelfVoiceIdentity）已正常工作。
2. **STT用faster-whisper tiny**：识别精度有限，"闭环"识别成"避环"是正常误差。可换用更大模型（small/base）提升精度，但会增加CPU负载。
3. **训练闭环是字符级语义对比**：`semantic_similarity()`用Jaccard+编辑距离，不是神经网络梯度更新。真正的梯度训练在全脑模型的统一计算图中进行。
4. **SAPI独立进程有启动开销**：每次合成启动PowerShell进程约0.3-0.5秒，缓存命中后为0ms。长时间训练建议先批量预合成。
5. **回声门控是软件级屏蔽**：TTS播放期间STT忽略输入，不是硬件级回声消除。如果麦克风能听到扬声器声音，播放结束后可能有残留。

---

## 八、关联文档

- [P79 本地语音转写与语言区域对接专项记录](P79_本地语音转写与语言区域对接专项记录.md)
- [P80 全脑模型自研语音文字模态对齐专项记录](P80_全脑模型自研语音文字模态对齐专项记录.md)
- [P97 第三方TTS接入专项记录](P97_第三方TTS接入专项记录.md)
- [P106 语音分离器立项评估专项记录](P106_语音分离器立项评估专项记录.md)
- [语音操作助手专项记录](语音操作助手专项记录.md)
- [M_音频编解码与TTS情感调制模块专项文档](M_音频编解码与TTS情感调制模块专项文档.md)
- 索引：[全文档联动索引](全文档联动索引.md)

---

## 九、修改文件清单

| 文件 | 类型 | 改动 |
|------|------|------|
| `src/common/L4_0_engines/cognitive/streaming_voice_loop.py` | 新增 | StreamingSTT/StreamingTTS/VoiceLoop三个组件 |
| `src/common/L4_1_models/integrations/real_asr_tts_loop.py` | 补丁B1 | RealTTS改用SAPI独立进程，修复缩进bug |
| `data/tts_cache/` | 运行时 | TTS持久化缓存目录（自动创建） |

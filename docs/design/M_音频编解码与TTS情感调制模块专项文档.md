# 音频编解码与 TTS 情感调制模块专项文档

> 状态：🟢 已文档化（模块已实现；TTS 经 P78 语音链路验证）
> 日期：2026-08-11（文档补齐，对账表 🟡→🟢）
> 代码位置：`src/common/L4_1_models/audio/codec.py`（编解码重导出，真实实现在 `L4_1_models/sensory/variants/audio_models.py`）+ `src/common/L4_1_models/tts/emotion_modulator.py`（TTS 情感调制）
> 关联：P78 语音输出两端对齐、P80 自研语音文字模态对齐

---

# 一、音频编解码器（Audio Codec）

## 1.1 设计原理

音频链路（听→编码→理解→表达）的三段式：

| 组件 | 作用 | 类 |
|---|---|---|
| **audio_encoder** | 音频波形 → 潜在表示 + 重建损失（自监督） | `AudioEncoder` |
| **audio_decoder** | 潜在表示 → 波形重建（给定输出长度） | `AudioDecoder` |
| **audio_lm** | 音频语言模型（音频 token 序列 → 语义/下一 token） | `AudioLMModel` |

配置驱动：工厂 `get_audio_codec()` 经 `create_sensory_component("audio_encoder"/"audio_decoder"/"audio_lm_model")` 装配，消除硬编码变体接线（v2.0 治理）。

## 1.2 代码结构

| 成员 | 说明 |
|---|---|
| `AudioEncoder.encode(audio_data)` | 音频 → `{latent, ...}` + 自监督重建 |
| `AudioEncoder.forward(x)` / `recon_loss` | 前向 + 重建损失 |
| `AudioDecoder.forward(x, output_length)` | latent → 指定长度波形 |
| `AudioLMModel.forward(...)` | 音频 token 序列 LM 前向 |
| `VoiceEmbeddingManager` / `TextConditioner` / `StreamingAudioGenerator` | 语音嵌入 / 文本条件 / 流式生成（配套） |
| `create_audio_lm_model(audio_input_dim=80, ...)` | 音频 LM 工厂 |

## 1.3 使用方法

```python
from common.L4_1_models.audio.codec import get_audio_codec

codec = get_audio_codec()
# 编码（音频数据）
feat = codec.audio_encoder.encode(audio_waveform)
# 重建/解码
wave = codec.audio_decoder.forward(latent, output_length=16000)
# 音频语言模型前向
out = codec.audio_lm.forward(audio_tokens, text_tokens=None)
```

## 1.4 验证状态
- 工厂 L8 兜底（sensory 组件创建失败 → 不 crash）；
- 与 P80 语音文字模态对齐（SAPI5 合成配对）配套——文字↔音频确定性本地配对，`modality_align_trainer` 统一入口。

---

# 二、TTS 情感调制器（EmotionModulator）

## 2.1 设计原理

把**认知意识状态读数 → 声音情感参数**（波值调制），与视觉形象（SelfGeneratedAvatar）读同一数据源，保证**视听一致**：

- 状态三轴：能量 energy / 相干性 coherence / 熵 entropy → 情感类别（`_map_to_emotion`）；
- 情感 → 波值参数：pitch_shift（音高偏移）/ speed（语速）/ vibrato（颤音）/ volume_boost（音量）/ brightness（亮度）/ roughness（粗糙度）；
- 7 类情感光谱：NEUTRAL/HAPPY/SAD/ANGRY/SURPRISED/CURIOUS/FATIGUED。

## 2.2 代码结构

| 成员 | 说明 |
|---|---|
| `EmotionProfile` | 情感参数 dataclass（`to_dict()`） |
| `EmotionModulator.derive_emotion(avatar_state, system)` | 认知状态 → EmotionProfile（熵调粗糙度、相干调亮度） |
| `apply_to_wave(wave_dict, profile)` | 应用到波值字典（freq/amp/energy 调制） |
| `apply_to_audio(audio_np, sample_rate, profile)` | 应用到原始波形（音量 + 语速重采样 + 音高偏移，clip 到 [-1,1]） |
| `current_emotion` / `get_statistics()` | 当前情感 / 历史统计（保留最近 50 条） |

## 2.3 使用方法

```python
from common.L4_1_models.tts.emotion_modulator import EmotionModulator

emod = EmotionModulator()
profile = emod.derive_emotion(system=tiandao_system)   # 从认知状态推导情感
wave = emod.apply_to_wave({"freq": 440.0, "amp": 0.5}, profile)   # 波值调制
audio = emod.apply_to_audio(waveform, sample_rate, profile)       # 波形调制
```

## 2.4 验证状态
- 纯 numpy 确定性实现（无随机），可复现；
- 与 P78 语音输出链路配套（自研 TTS 情感驱动层）；无外部依赖。

## 2.5 与全脑架构的关系
- 音频编码器接入感知脉冲反向传播（P46 链路）与三模态对齐训练（P80）；
- 情感调制器接入"意识状态 → 表达"链路（self_modulation 自声调制上游）；
- 两组件均为配置驱动装配，L8 失败降级不影响系统启动。

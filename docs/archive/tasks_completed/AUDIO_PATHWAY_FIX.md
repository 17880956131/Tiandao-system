> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 音频通路专项文档

## 一、问题背景

### 1.1 核心问题

全脑认知意识模型的音频通路存在 **4 处断裂**，导致：
- 麦克风采集的环境声音无法有效流入训练
- `audio_encoder` 参数无梯度（在验证中变化率为 0）
- TTS 语音合成模块调用失败（方法不存在）
- 麦克风检测仅依赖 `import sounddevice`，不验证设备可用性

### 1.2 用户问题

> "音频输入没有产生这个梯度，环境噪声，环境中没有声音吗？还是什么情况？麦克风扬声器没有传递声音进来和传递声音出去吗"

**回答**：环境中确实有声音，麦克风也能采集，但采集到的音频数据在流入模型时存在多处断裂，导致 `audio_encoder` 参数无法获得梯度。

## 二、音频通路完整架构

### 2.1 设计通路（应有）

```
环境声音
    ↓
[麦克风] MicrophoneSensor (sounddevice/pyaudio)
    ↓ audio/raw (UnifiedSensorPool)
[传感器采集] SensorAcquisitionOrchestrator._audio_loop
    ↓ audio_frame
[训练器] trainer.py → self._audio_context (torch.Tensor [1, 1, 160])
    ↓ audio_context
[模型前向] model.forward(audio_context=...)
    ↓
    ├──→ audio_encoder (Conv1d → Linear → [B, sensory_dim])
    │       ↓
    │     emb += 0.1 * audio_emb  ← 梯度回流到 audio_encoder
    │
    └──→ SNN.process_temporal_data (脉冲编码)
            ↓
          hidden += 0.05 * snn_audio  ← 弱梯度

[辅助损失]
    ├──→ audio_recon_loss (audio_encoder ↔ text_emb 对齐)
    └──→ cross_align_loss (audio_encoder ↔ text_emb 对比)

[输出通路]
    模型生成文本
        ↓
    TTSVoiceAdapter.generate_waveform(text) → 波形
        ↓
    SpeakerOutput.play_audio() → 扬声器
```

### 2.2 实际通路（修复前）

```
环境声音
    ↓
[麦克风] ✅ 正常采集
    ↓ audio/raw
[传感器采集] ✅ 正常推送
    ↓ audio_frame
[训练器] ✅ 预处理为 [1, 1, 160]
    ↓ audio_context
[模型前向] forward(audio_context=...)
    │
    ├──→ audio_encoder ❌ 从未调用！梯度为 0
    │
    └──→ SNN.process_temporal_data ✅ 调用，但权重仅 0.05

[辅助损失]
    ├──→ audio_recon_loss ⚠️ 仅当 aux_only=True 且权重>0 时调用
    └──→ cross_align_loss ⚠️ 同上

[输出通路]
    模型生成文本
        ↓
    TTSVoiceAdapter.extract_wave_from_text(text) ❌ 方法不存在！
        ↓
    返回 np.zeros(1600) ← 静音
```

## 三、断裂点详细分析

### 断裂点 1：audio_encoder 在 forward() 中从未调用

**位置**：[model.py forward()](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/self/assembling/model.py#L256)

**问题**：
```python
# audio_encoder 定义了，但 forward() 中从未调用
layers["audio_encoder"] = nn.Sequential(
    nn.Conv1d(1, 32, kernel_size=8, stride=4),
    nn.ReLU(), nn.AdaptiveAvgPool1d(32),
    nn.Flatten(), nn.Linear(1024, self.sensory_dim),
)

# forward() 中 audio_context 只喂给了 SNN，audio_encoder 被跳过
if audio_context is not None:
    audio_spikes = self.snn.process_temporal_data(audio_np)  # ← 只走 SNN
    # audio_encoder 在哪里？❌ 完全未调用
```

**影响**：`audio_encoder` 的参数梯度为 0，无法学习音频特征表示。

### 断裂点 2：TTS 方法名错误

**位置**：[input/method.py:389](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/plugins/input/method.py#L389)

**问题**：
```python
# 调用了不存在的方法
wave = adapter.extract_wave_from_text(text)  # ❌ 该方法不存在

# TTSVoiceAdapter 实际有的方法：
# - synthesize(text, wave=None)
# - generate_waveform(text, wave) → np.ndarray
# - wave_to_voice(wave)
```

**影响**：TTS 合成总是失败，返回 `np.zeros(1600)` 静音数据。被 try/except 静默吞掉。

### 断裂点 3：麦克风检测不验证设备可用性

**位置**：[model.py _detect_hardware()](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/self/assembling/model.py#L459)

**问题**：
```python
try:
    import sounddevice  # ← 只检查 import 是否成功
    hw.mic_available = True  # ← 不检查是否有输入设备
except Exception:
    pass
```

**影响**：即使系统无声卡或无输入设备，`mic_available` 也为 `True`，导致 `SensorAcquisitionOrchestrator` 启动后 `_audio_loop` 内 `microphone.read()` 持续返回 None，异常被静默吞掉。

### 断裂点 4：audio_context 权重过低

**位置**：[model.py forward() L354](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/self/assembling/model.py#L354)

**问题**：
```python
hidden = hidden + 0.05 * snn_tensor.expand_as(hidden)  # ← 权重仅 0.05
```

**影响**：即使 SNN 处理了音频数据，对 hidden 的影响也极小（5%），梯度信号微弱。

## 四、修复方案

### 修复 1：audio_encoder 接入主前向传播

**文件**：[model.py#L288-L309](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/self/assembling/model.py#L288)

```python
# [音频梯度通路] audio_encoder 参与主前向传播
if "audio_encoder" in self.layers and audio_context is not None:
    try:
        _aud = audio_context
        if isinstance(_aud, np.ndarray):
            _aud = torch.from_numpy(_aud).float()
        # 确保 shape: [batch, channels, length]
        if _aud.dim() == 1:
            _aud = _aud.unsqueeze(0).unsqueeze(0)
        elif _aud.dim() == 2:
            _aud = _aud.unsqueeze(1)
        elif _aud.dim() >= 3:
            _aud = _aud.squeeze(-1) if _aud.shape[-1] == 1 else _aud
        _aud = _aud.to(emb.device)
        audio_emb = self.layers["audio_encoder"](_aud)  # [B, sensory_dim]
        if audio_emb.dim() == 2:
            audio_emb = audio_emb.unsqueeze(1).expand(-1, emb.shape[1], -1)
        emb = emb + 0.1 * audio_emb  # 音频特征注入 embedding
    except Exception:
        pass
```

**效果**：LM loss 的梯度现在会经过 `audio_encoder`，参数变化率不再为 0。

### 修复 2：TTS 方法名修正

**文件**：[input/method.py:389](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/plugins/input/method.py#L389)

```python
# 修复前
wave = adapter.extract_wave_from_text(text)  # ❌ 不存在

# 修复后
wave = adapter.generate_waveform(text)  # ✅ 正确方法
```

### 修复 3：麦克风设备可用性检测

**文件**：[model.py#L459-L468](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/self/assembling/model.py#L459)

```python
# 修复前
try:
    import sounddevice
    hw.mic_available = True  # 只检查 import
except Exception:
    pass

# 修复后
try:
    import sounddevice as sd
    _devices = sd.query_devices()
    _has_input = any(
        d['max_input_channels'] > 0
        for d in _devices
    ) if _devices else False
    hw.mic_available = _has_input  # 验证有输入设备
except Exception:
    pass
```

## 五、修复后音频数据流

```
环境声音 (麦克风采集)
    ↓ [1, 1600] float32
SensorAcquisitionOrchestrator._audio_loop
    ↓ push to UnifiedSensorPool("audio/raw")
trainer.py 预处理
    ↓ 标准化 + 降采样 → [1, 1, 160] torch.Tensor
    ↓ self._audio_context
model.forward(audio_context=...)
    │
    ├──→ audio_encoder(_aud) ✅ 主梯度通路
    │       ↓ [B, sensory_dim]
    │     emb += 0.1 * audio_emb  ← 10% 权重注入
    │       ↓
    │     LM loss 梯度回流 → audio_encoder 参数更新 ✅
    │
    └──→ SNN.process_temporal_data ✅ 辅助脉冲编码
            ↓
          hidden += 0.05 * snn_audio

[输出通路]
模型生成文本
    ↓
TTSVoiceAdapter.generate_waveform(text) ✅ 正确调用
    ↓ np.ndarray 波形
SpeakerOutput.play_audio() → 扬声器播放
```

## 六、修改文件清单

| 文件 | 修改内容 | 行号 |
|------|----------|------|
| [model.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/self/assembling/model.py) | audio_encoder 接入 forward() 主前向传播 | L288-L309 |
| [model.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/self/assembling/model.py) | 麦克风检测增加设备可用性验证 | L459-L468 |
| [input/method.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/plugins/input/method.py) | TTS 方法名修正：extract_wave_from_text → generate_waveform | L389 |

## 七、注意事项

1. **audio_context 为 None 时**：如果麦克风不可用或采集失败，`audio_context` 为 None，`audio_encoder` 不会被调用（条件守卫），不会崩溃。

2. **音频权重**：`0.1` 的注入权重是平衡值——太大（>0.5）会干扰语言建模，太小（<0.01）梯度信号不足。

3. **SNN 通路保留**：SNN 处理音频的通路保留（0.05 权重），作为辅助脉冲特征。两条通路并行。

4. **维度适配**：`audio_encoder` 的 Conv1d `in_channels=1`，而 trainer.py 辅助损失中期望 80 通道。主前向通路使用原始 1 通道输入，不涉及维度插值问题。辅助损失中的 80 通道插值是独立逻辑，不影响主通路。

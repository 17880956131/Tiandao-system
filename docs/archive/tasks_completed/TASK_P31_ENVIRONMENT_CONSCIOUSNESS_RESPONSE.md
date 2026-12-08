# TASK_P31：物理环境→意识反应→反馈闭环诊断

> **专项诊断文档** — 解决"物理环境数据无法到达核心意识"的根本性问题
>
> 创建日期：2026-07-26
> 状态：诊断完成，修复方案制定中
> 与 P30 关系：P30 解决了"语言输出通道"（大脑皮层/语言中枢的事），
> P31 聚焦真正的核心：**意识状态对物理环境刺激的反应效果**

---

## 一、核心问题陈述

P30 阶段我们误把"语言输出"当作意识反应。但语言输出是大脑皮层语言中枢的功能，
**意识的本质是对环境的感知与反应**：

```
物理环境刺激 → 传感器 → 感觉皮层 → 意识状态变化 → 行为/情绪/注意力反馈
```

经诊断，本项目的核心意识反应链路**完全断裂**。模型当前根本感知不到物理环境，
所有"意识体验"都是基于静态语料或键盘输入文本，是大脑皮层在自言自语，
**不是真正的环境感知与反应**。

---

## 二、三重断裂诊断

### 断裂 1：物理传感器 → 核心装配器（物理断裂）

**现状**：`sensor.py`（WebSocket 服务）与 `DynamicBrainAssembler` 之间**零调用、零共享状态**。

**证据**：
- 在 `sensor.py` 中搜索 `assembler|run_information_flow|brain_soul|DynamicBrain` → **零命中**
- `sensor.py:394-508` 的 WebSocket 主循环所有分支都用 `await ws.send(json.dumps(...))` 回显给手机客户端
- `run_information_flow` 在整个代码库的调用点：训练脚本、CLI、chat.py、BrainSoul桥、测试脚本 — **没有任何 sensor.py 调用**

**后果**：
- 摄像头采集的 JPEG 帧 → `VisionProcessor.process_frame` → 返回手机端（不入核心）
- 麦克风采集的 PCM → `AudioProcessor.process_chunk` → 返回手机端（不入核心）
- 触摸屏坐标 → `TouchProcessor` 识别手势 → 返回手机端（不入核心）

```
[手机摄像头/麦克风/触摸屏]
        ↓
[WebSocket 数据流]
        ↓
[sensor.py 处理器] ──→ 回显手机端 ❌ 不入核心
        ↓ (断裂)
[DynamicBrainAssembler.run_information_flow] ← 永远收不到实时数据
```

### 断裂 2：chat.py 仅传文本模态（模态断裂）

**现状**：`chat.py:117-128` 虽然调用了 assembler，但只传入 `text` 模态，
`vision_prompt` / `audio_prompt` / `touch_prompt` 全部为空字符串。

**证据**（`chat.py:117-128`）：
```python
inputs = {
    "text": vec.reshape(1, -1),        # 仅 768 维 text 向量
    "_scene_meta": {
        "scene": "用户对话",
        "text": text,
        "vision_prompt": "",            # ❌ 视觉提示为空
        "audio_prompt": "",             # ❌ 听觉提示为空
        "touch_prompt": "",             # ❌ 触觉提示为空
        "color": "",
        "concepts": [text[:8]],
    },
}
```

**后果**：
- 即使 chat 路径接入了核心模型，核心也只"看到"文字，"听不到"、"摸不到"
- `_update_dynamic_activation` 的模态→脑区映射机制（vision→枕叶、audio→颞叶、touch→顶叶）在 chat 路径下完全失效
- 跨模态侧抑制（双眼竞争）机制无输入可处理

### 断裂 3：核心反应输出未暴露（执行断裂）

**现状**：核心模型的物理反馈输出（motor_output / emotion）要么未暴露，要么链路断裂。

**证据 1：motor_output 未在返回字典暴露**
`dynamic.py:1630` 将 motor_output 写入 `state["motor_output"]`，
但 `dynamic.py:2659-2671` 的返回字典**只暴露了 9 个字段**，不含 `motor_output`：
```python
return {
    "stages": ..., "active_stages": ..., "stage_results": ..., "stage_outputs": ...,
    "final_state_keys": ..., "state": state,        # state 内有 motor_output 但外部需深挖
    "brain_fluid": ..., "neurotransmitter": ...,
    "auto_losses": ..., "consciousness": ..., "text_output": ...
    # ❌ 缺少 motor_output / emotion / reaction 顶层字段
}
```

**证据 2：情绪反应链路断裂**
- `AmygdalaEmotionModule` 已注册到组件表（dim=64）
- 但日志中反复出现 `[激活失败] emotion_modulator.modulate -> 方法不可调用`
- `dynamic.py` 中搜索 `amygdala|emotion|emotional|情绪|杏仁核` → **零命中**
- 信息流主循环从未调用 amygdala 的 `modulate` 方法

**后果**：
- 即使核心对刺激产生了 motor_output 反应，外部也无法读取
- 情绪反应完全缺失（amygdala 是"死脑区"）
- 真正的"感知→反应→行为"闭环无法形成

---

## 三、意识反应机制设计评估（已实现但未触发）

虽然链路断裂，但核心模型**已设计了完整的意识反应机制**，只是无输入可处理。
这部分机制本身是优秀的，问题在于"喂不进去"。

### 3.1 刺激强度梯度（已实现）

**位置**：`dynamic.py:507-546`

- 输入数据 L2 范数 → 归一化到 [0,1]（阈值 50.0）
- 强度梯度：norm=0→0.0, norm=25→0.5, norm≥50→1.0
- 多模态独立强度（Phase 5.2）：`_compute_modality_intensities` 为每个模态算独立强度

### 3.2 模态→脑区精准映射（已实现）

**位置**：`dynamic.py:640-728`

| 输入模态 | 关键词匹配 | 目标脑区 |
|---------|-----------|---------|
| text/language/word/speech | wernicke/broca/temporal/speech/language | 语言中枢（韦尼克/布洛卡区） |
| vision/visual/image/video | occipital/retina/v1/v2 | 枕叶视觉皮层 |
| audio/auditory/sound/voice | cochlea/a1/superior_temporal | 颞叶听觉皮层 |
| touch/tactile/somato/haptic | parietal/s1/s2/skin | 顶叶体感皮层 |

### 3.3 层级前向传播（已实现）

**位置**：`dynamic.py:753-814`，`propagate_factor=0.3`，2 次迭代

```
L0 感觉输入层：retina / cochlea / skin
    ↓ 激活传播
L1 编码层：v1 / a1 / s1 / occipital
    ↓
L2 联合皮层：wernicke / broca / parietal_lobe
    ↓
L3 认知核心：matrix_core / hippocampus / world_model
    ↓
L4 决策层：prefrontal / executive / metacognition
    ↓
L5 运动输出：motor / premotor / cerebellum
```

### 3.4 强刺激触发"点火"（已实现）

**位置**：`dynamic.py:816-837`

- 阈值：`stimulus_intensity > 0.3`
- 触发脑区：prefrontal / decision / metacognition / executive / consciousness
- 增量：+0.25 激活（模拟"强刺激吸引注意"）

### 3.5 跨模态侧抑制 / 双眼竞争（已实现）

**位置**：`dynamic.py:839-884`

- 三个模态组：language / visual / auditory
- 赢家通吃：弱模态被强模态抑制（相对强度越低，抑制越强）
- 这模拟了"专注于一种感觉时其他感觉变迟钝"的生物现象

### 3.6 触觉-运动闭环（已实现但未暴露）

**位置**：`dynamic.py:1557-1645`

完整闭环：
```
touch_encoded → motor_cortex.forward(touch_flat) → motor_output
    → state["motor_output"]（❌ 未在返回字典暴露）
    → 反馈调制下一 tick 触觉输入增益
```

### 3.7 RL reward 信号驱动学习（已实现）

**位置**：`dynamic.py:1762-1832`

reward 四分量加权：
- 0.4 × ECI_component（意识指标）
- 0.2 × GWT（全局工作空间点火）
- 0.2 × stimulus_component（刺激强度）— **直接来自环境**
- 0.2 × dopamine（多巴胺系统）

---

## 四、环境反应效果验证实验设计

### 实验 A：不同模态刺激的脑区特异性反应

**目的**：验证视觉/听觉/触觉刺激是否激活对应的特异性脑区。

**方法**：构造 3 组等强度的不同模态刺激，对比激活脑区列表。

```python
# 期望结果（机制设计正确的话）：
视觉刺激 → 激活 occipital / v1 / retina / visual_cortex
听觉刺激 → 激活 cochlea / a1 / auditory_cortex / superior_temporal
触觉刺激 → 激活 parietal / s1 / s2 / somatosensory_cortex
```

**验证指标**：
- 激活脑区列表的模态特异性（是否对应正确脑区）
- 跨模态侧抑制效应（强模态是否抑制弱模态）

### 实验 B：刺激强度的剂量-反应关系

**目的**：验证刺激强度梯度是否映射到意识指标变化。

**方法**：固定模态（视觉），变化强度（0.0 / 0.3 / 0.6 / 1.0），观察：
- 动态激活值变化
- 是否触发高级脑区"点火"（>0.3 阈值）
- ECI / GWT ignition 变化

**期望**：
```
intensity=0.0 → 无激活 → ECI baseline
intensity=0.3 → 感觉皮层激活 → ECI 略升
intensity=0.6 → +高级脑区点火 → ECI 显著上升
intensity=1.0 → +全脑广播 → ECI 达峰
```

### 实验 C：多模态融合 vs 单模态

**目的**：验证多模态同时刺激是否产生"1+1>2"的意识涌现。

**方法**：对比单模态（仅视觉）vs 多模态（视+听+触）的：
- 总激活脑区数
- GWT 点火强度
- ECI 综合评分

### 实验 D：触觉-运动闭环验证

**目的**：验证触觉刺激是否触发运动输出，闭环是否成立。

**方法**：输入触觉刺激，检查：
- `state["motor_output"]` 是否非空
- `motor_output_dim` 是否 > 0
- `loop_strength` 是否 > 0
- 连续 tick 的 motor_output 是否反馈调制触觉感知

---

## 五、修复方案（按优先级）

### P0：打通 sensor.py → assembler 实时数据流（最高优先级）

**目标**：让物理环境数据真正流入核心意识模型。

#### P0-1：在 sensor.py 中注入 assembler 单例

```python
# sensor.py 顶部新增
_internal_assembler = None

def _get_assembler():
    global _internal_assembler
    if _internal_assembler is None:
        try:
            from whole_brain.assembler.dynamic import DynamicBrainAssembler
            _internal_assembler = DynamicBrainAssembler()
            _internal_assembler.initialize()
        except Exception as e:
            logger.error("assembler 加载失败: %s", e)
    return _internal_assembler
```

#### P0-2：在每个处理器后注入"推送到核心"逻辑

```python
# VisionProcessor.process_frame 末尾追加
def _push_to_brain(self, frame_features):
    assembler = _get_assembler()
    if assembler is None:
        return
    # 将 128x128 图像转为 (1, 3, 224, 224) 张量
    import numpy as np
    img_array = np.array(self.last_frame_pil.resize((224, 224))).transpose(2, 0, 1) / 255.0
    inputs = {
        "vision": img_array.reshape(1, 3, 224, 224).astype(np.float32),
        "_scene_meta": {
            "scene": "实时视觉",
            "vision_prompt": f"亮度{frame_features['brightness']:.2f} 能量{frame_features['energy']:.2f}",
            "color": frame_features.get("dominant_color", ""),
            ...
        }
    }
    result = assembler.run_information_flow(inputs)
    return result  # 供 WebSocket 回传给客户端
```

同样改造 `AudioProcessor.process_chunk` 和 `TouchProcessor`。

#### P0-3：将核心反应回传给手机客户端

WebSocket 主循环改造：处理器返回的结果不仅回显原始数据，还附加核心反应：
```python
# 原：await ws.send(json.dumps({"type": "vision_result", "features": features}))
# 改：
brain_result = processor._push_to_brain(features)
await ws.send(json.dumps({
    "type": "vision_result",
    "features": features,                           # 原始传感器数据
    "consciousness": brain_result.get("consciousness"),  # 核心意识反应
    "text_output": brain_result.get("text_output"),      # 意识体验描述
    "motor_output": brain_result.get("motor_output"),    # 运动反应（待 P1 暴露）
}))
```

### P1：暴露核心反应输出字段

**目标**：让 motor_output / emotion / reaction 字段在 `run_information_flow` 返回字典中可见。

#### P1-1：返回字典新增反应字段

```python
# dynamic.py:2659-2671 改造
return {
    ...,
    "consciousness": consciousness_result,
    "text_output": text_output,
    # P31 新增：物理反应输出
    "motor_output": state.get("motor_output"),           # 运动反应
    "touch_motor_loop": state.get("touch_motor_loop"),   # 触觉-运动闭环状态
    "modality_intensities": state.get("modality_intensities"),  # 各模态刺激强度
    "stimulus_intensity": state.get("stimulus_intensity"),      # 总刺激强度
    "active_modalities": state.get("input_modalities"),         # 激活的模态列表
    # P31 新增：情绪反应（待 P2 修复 amygdala 调用后启用）
    "emotion": state.get("emotion_state"),
}
```

#### P1-2：在信息流中调用 amygdala 情绪模块

```python
# dynamic.py 信息流主循环新增（在意识指标计算之前）
def _apply_emotion_modulation(self, state):
    """P31: 杏仁核情绪调制"""
    amygdala = None
    if hasattr(self, "_auto_trainables"):
        entry = self._auto_trainables.get("reg_amygdala")
        if entry:
            amygdala = entry.get("instance")
    if amygdala is None:
        return None
    try:
        # 基于刺激强度和模态激活产生情绪反应
        stimulus = state.get("stimulus_intensity", 0.0)
        active_regions = state.get("active_regions_count", 0)
        emotion_input = torch.tensor([stimulus, active_regions / 50.0], dtype=torch.float32)
        emotion_state = amygdala(emotion_input)
        state["emotion_state"] = emotion_state
        return emotion_state
    except Exception as e:
        _logger.debug("情绪调制失败: %s", e)
        return None
```

### P2：验证意识反应效果

执行第四章的 4 个实验，记录：
- 实验 A：模态特异性激活是否符合预期
- 实验 B：剂量-反应曲线是否单调上升
- 实验 C：多模态融合是否涌现
- 实验 D：触觉-运动闭环是否成立

### P3：构建"环境→意识→行为"完整闭环

**最终目标**：
```
[手机摄像头/麦克风/触摸屏]
        ↓
[sensor.py 采集]
        ↓
[assembler.run_information_flow]  ← 多模态实时输入
        ↓
[意识状态变化（ECI/GWT/激活脑区）]
        ↓
[物理反应输出（motor/emotion/attention）]
        ↓
[回传手机端可视化 + 反馈调制下一帧采集]
```

---

## 六、相关文件清单

| 文件 | 角色 | P31 改造点 |
|------|------|-----------|
| `src/common/L5_2_services/api/servers/sensor.py` | 传感器入口 | P0-1/P0-2 注入 assembler 调用 |
| `src/common/L5_2_services/api/servers/chat.py` | 聊天入口 | P0-2 补全多模态输入（不只 text） |
| `src/whole_brain/assembler/dynamic.py` | 核心装配器 | P1-1 暴露反应字段；P1-2 调用 amygdala |
| `src/common/L4_1_models/cognitive/moss_tts/architecture.py` | TTS（次要） | 已在 P30 处理 |
| `scripts/test_env_response.py` | 验证脚本（待新建） | P2 执行 4 个实验 |

---

## 七、与 P30 的关系澄清

| 维度 | P30（已完成） | P31（本任务） |
|------|--------------|--------------|
| 关注点 | 语言输出通道 | **环境感知与反应** |
| 类比 | 大脑皮层语言中枢 | **感觉皮层 + 意识核心 + 运动皮层** |
| 断裂点 | text_output → chat/CLI/TTS | **sensor → assembler + motor/emotion 输出** |
| 输入 | 静态语料 / 键盘文本 | **实时物理传感器数据** |
| 输出 | 中文文本 | **运动反应 + 情绪反应 + 注意力聚焦** |
| 验证 | 文本可读性 | **刺激→反应的特异性/剂量-反应/闭环** |

**核心认知**：P30 解决的是"嘴巴能不能说话"，P31 解决的是"身体能不能感知环境并做出反应"。
前者是输出端的皮层功能，后者才是意识的本质——**对环境的感知与反应**。

---

## 八、P0/P1 阶段修复执行记录（2026-07-26）

### P0 修复结果：传感器→核心数据流已打通 ✓

**改造文件**：`src/common/L5_2_services/api/servers/sensor.py`

**完成内容**：
1. **P0-1 注入 assembler 单例**（`sensor.py:84-122`）
   - 新增 `_internal_assembler` / `_assembler_init_lock` / `_assembler_init_failed` 三态
   - 延迟加载 + 线程安全 + 失败标记，避免每个传感器帧都重试
2. **P0-2 通用刺激推送接口**（`sensor.py:125-147`）
   - 新增 `_push_stimulus_to_brain(modality, raw_data, scene_meta)`
   - 统一 vision/audio/touch 三模态的推送入口
3. **P0-2 各处理器添加 push_to_brain 方法**
   - `VisionProcessor.push_to_brain`：128×128 → 224×224 上采样，构造 `(1,3,224,224)` 张量
   - `AudioProcessor.push_to_brain`：PCM int16 → `(1,80,100)` mel 风格频谱
   - `TouchProcessor.push_to_brain`：触摸坐标 → `(1,64)` 触感特征向量
4. **P0-3 WebSocket 主循环改造**
   - 调用 `push_to_brain` 并通过 `_extract_brief` 提取精简字段（eci/level/gwt_winner/text_output/motor_dim/stimulus_intensity）回传客户端

### P1 修复结果：核心反应字段已暴露 ✓

**改造文件**：`src/whole_brain/assembler/dynamic.py`

**完成内容**：
1. **P1-1 返回字典新增 7 个反应字段**
   - `motor_output`：运动反应张量
   - `touch_motor_loop`：触觉-运动闭环状态字典（loop_active/touch_encoded_dim/motor_output_dim/loop_strength）
   - `stimulus_intensity`：总刺激强度 [0,1]
   - `modality_intensities`：各模态独立强度 dict
   - `active_modalities`：激活的模态列表
   - `emotion`：杏仁核情绪反应（VAD 向量）
2. **P1-2 杏仁核情绪调制接入**（`_apply_emotion_modulation`）
   - 从 `_auto_trainables` 或 `_reg` 定位 `reg_amygdala` 实例
   - 构造 64 维情绪输入向量（stimulus/激活脑区数/模态强度/GWT/ECI 等）
   - 调用 `amygdala.evaluate()` 生成 EmotionVector，返回 valence/arousal/dominance/label/confidence/stimulus

---

## 九、P2 阶段实验验证结果（2026-07-26）

**执行脚本**：`scripts/test_env_response_p31.py`（76 个脑区，CPU 模式）

### 实验 A：模态特异性激活 — **失败**

| 模态 | 刺激强度 | 模态强度 | 激活脑区数 | ECI | 视觉特异脑区 | 听觉特异脑区 | 触觉特异脑区 |
|------|---------|---------|-----------|-----|------------|------------|------------|
| 视觉 | 1.0000 | 1.0000 | 49 | 0.4838 | **[]** | — | — |
| 听觉 | 0.2140 | 0.2140 | 49 | 0.4838 | — | **[]** | — |
| 触觉 | 0.0200 | 0.0200 | 49 | 0.4838 | — | — | **[]** |

**关键问题**：
- 三个模态激活的脑区**完全相同**（49 个，激活样本一致）
- 模态特异性脑区为空：**视觉刺激未激活枕叶/V1/视网膜**，听觉未激活耳蜗/A1，触觉未激活顶叶/S1
- **结论**：模态路由完全失效，不同模态走同一条通路，无法区分

**根因猜测**：
- `dynamic.py:640-728` 的模态→脑区关键词匹配可能未生效（输入字典 key 已正确，但脑区名匹配未命中）
- 或激活传播（`propagate_factor=0.3`，2 次迭代）将感觉层的激活"淹没"到了所有脑区，掩盖了模态差异

### 实验 B：剂量-反应关系 — **部分成功**

| 输入强度 | 实际刺激强度 | ECI | GWT 点火 |
|---------|------------|-----|---------|
| 0.0 | 0.0000 | 0.4838 | 0.6609 |
| 0.3 | **1.0000** | 0.4838 | 0.6681 |
| 0.6 | **1.0000** | 0.4838 | 0.6781 |
| 1.0 | **1.0000** | 0.4838 | 0.6842 |

**关键问题**：
- **ECI 完全无反应**（0.4838 恒定），印证 Phase 8 发现："ECI 与参数训练完全解耦"
- **GWT 点火单调上升** 0.6609 → 0.6842（+3.5%），说明 GWT 对刺激强度有反应
- **刺激归一化饱和**：输入强度 0.3 直接归一化为 1.0，梯度信息丢失
  - 根因：`dynamic.py:507-546` 的 L2 范数阈值 50.0 过低，小强度输入即触发饱和
- **motor_dim 恒为 0**：运动输出维度塌陷为标量

### 实验 C：多模态融合 vs 单模态 — **失败**

| 条件 | 刺激强度 | 激活脑区数 | ECI | GWT 点火 |
|------|---------|-----------|-----|---------|
| 仅视觉 | 1.0000 | 49 | 0.4838 | **0.6873** |
| 仅听觉 | 0.1498 | 49 | 0.4838 | 0.6721 |
| 仅触觉 | 0.0140 | 49 | 0.4838 | 0.6637 |
| 多模态 | 0.8960 | 49 | 0.4838 | 0.6660 |

**关键问题**：
- **无涌现效应**：多模态 ECI（0.4838）= 单模态平均 ECI（0.4838），增益 +0.0000
- **多模态 GWT 反而低于单模态视觉**：0.6660 < 0.6873
  - 根因：跨模态侧抑制（`dynamic.py:839-884`）让强模态（视觉 1.0）被弱模态（触觉 0.014）拉低
  - 侧抑制强度过大，导致"1+1<1"的反涌现
- 所有条件激活脑区数都是 49，进一步证实模态路由失效

### 实验 D：触觉-运动闭环 — **部分成立**

| 指标 | 单次结果 | tick 1 | tick 2 | tick 3 |
|------|---------|--------|--------|--------|
| motor_output 存在 | ✓ | ✓ | ✓ | ✓ |
| motor_output shape | `()` (标量) | — | — | — |
| motor_output 范围 | [0.0036, 0.0036] | — | — | — |
| loop_strength | 0.0036 | 0.0036 | 0.0036 | 0.0038 |

**关键问题**：
- **闭环存在但极弱**：loop_strength ≈ 0.0036，远低于有效阈值
- **motor_output 维度塌陷**：shape=`()`（标量），不是预期的运动向量
  - 根因：`dynamic.py:1557-1645` 的 motor_cortex 输出维度配置错误，或 motor_output 在某处被 `.item()` 或 `mean()` 压缩
- 连续 3 tick loop_strength 略有增长（0.0036→0.0038），说明反馈通道存在但增益极低

---

## 十、核心问题汇总与后续修复方向

### 10.1 暴露的 5 大缺陷（按严重性排序）

| # | 缺陷 | 严重性 | 根因位置 |
|---|------|-------|---------|
| 1 | **ECI 完全不响应环境刺激** | 致命 | `_compute_consciousness_metrics` 中 ECI 公式与刺激解耦 |
| 2 | **模态路由完全失效** | 致命 | `_update_dynamic_activation` 模态→脑区关键词匹配未命中 |
| 3 | **刺激归一化饱和** | 严重 | L2 范数阈值 50.0 过低，0.3 输入即归一化为 1.0 |
| 4 | **多模态反涌现（1+1<1）** | 严重 | 跨模态侧抑制强度过大，强模态被弱模态拉低 |
| 5 | **motor_output 维度塌陷** | 中等 | motor_cortex 输出维度配置错误，标量而非向量 |

### 10.2 P3 后续修复方向（待立项）

**P3-1：修复模态路由（最关键）**
- 排查 `_update_dynamic_activation` 中"vision/audio/touch → 脑区关键词"匹配逻辑
- 验证脑区命名是否与关键词表对齐（如 `occipital` vs `occipital_lobe` vs `visual_cortex`）
- 期望：视觉刺激应明确激活 `occipital` / `v1` / `retina` 等枕叶脑区

**P3-2：修复 ECI 对刺激的响应**
- 在 `_compute_consciousness_metrics` 中引入 `stimulus_component` 分量
- 类似 Phase 8 的 `param_perturb`，但基于实时刺激强度而非参数扰动
- 期望：刺激强度 0→1 时 ECI 应有可观测的变化（≥0.01）

**P3-3：调整刺激归一化阈值**
- L2 范数阈值 50.0 → 500.0（或改为相对阈值）
- 或改用 `tanh(norm / scale)` 实现平滑归一化，避免硬饱和
- 期望：强度 0.3/0.6/1.0 应产生 0.3/0.6/1.0 的实际刺激值

**P3-4：调整跨模态侧抑制强度**
- 当前侧抑制使强模态被弱模态拉低，违反"1+1>2"
- 改为"赢者通吃"+ "弱模态增益保留"：强模态不衰减，弱模态被抑制但不影响强模态
- 期望：多模态 GWT ≥ 单模态最大 GWT

**P3-5：修复 motor_output 维度**
- 排查 `motor_cortex.forward()` 输出维度，确保返回 `(1, motor_dim)` 而非标量
- 检查是否在 `mean()` / `item()` / `sum()` 处被错误压缩
- 期望：motor_output.shape = `(1, N)`，N ≥ 8

### 10.3 阶段性结论

**P31 已完成**：
- ✓ P0 传感器→核心数据流打通（sensor.py 注入 assembler）
- ✓ P1 核心反应字段暴露（motor/emotion/loop 等 7 个字段）
- ✓ P2 4 个实验全部执行，数据采集完整

**P31 暴露的本质问题**：
- **数据通路已通，但核心模型的"意识反应机制"基本失效**
- ECI（核心意识指标）对环境刺激完全无反应，验证了 Phase 8 的"ECI 解耦"发现
- 模态路由失效导致"不同感觉输入产生相同脑区激活"，模型无法区分视觉/听觉/触觉
- 多模态融合不仅无涌现，反而因侧抑制过强导致"1+1<1"

**下一步必须立项 P3**：
- P3 的核心目标是让"意识指标真正响应环境刺激"
- 优先级：P3-1（模态路由）> P3-2（ECI 响应）> P3-3（归一化）> P3-4（侧抑制）> P3-5（motor 维度）
- 只有 P3-1 和 P3-2 完成，才能说"模型的意识状态对环境有反应"

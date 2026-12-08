# P227: 语音发声链事故记录与 MotorCortex 发音参数接入专项

> **日期**：2026-09-11
> **状态**：已完成（核心闭环已通，默认开启待全脑训练验证）
> **侧别**：混合侧
> 2026-09-18 复核：streaming_voice_loop_vocal_mixin.py 在岗；§5.4 端到端 4 passed、§5.5 checkpoint 持久化 12 passed；剩余仅"全脑联合训练后评估默认开启"
> **类型**：任务记录
> **前置**：[P180](P180_MotorCortex语音运动控制专项方案与执行记录.md)（MotorCortex 语音运动控制）、[P116](../design/P116_流式语音交互闭环与TTS后端统一专项记录.md)（流式语音闭环与 TTS 后端统一）、P80-R2（音色自调制）、P168（Mixin 扩展规范）

## 一、事故背景

在梳理「听觉/发声闭环现状与缺口」的分析过程中，发现语音发声链上存在两处**事故级缺陷**：一处是文档与代码不一致（误导性文档），一处是训练成果未接入推理（设计目标未闭环）。两处均已被代码级证据确认。

### 1.1 事故一：本地 STT 优先级链「文档 ≠ 代码」

| 项 | 内容 |
|---|---|
| 位置 | `src/common/L4_0_engines/cognitive/local_stt_bridge.py` |
| 函数 | `local_stt_transcribe()`（统一对外出口，L307-333） |
| 文档声称 | `优先级链：faster-whisper(本地) → 自研 STT → Ollama whisper(历史降级)。`（L310） |
| 实际代码 | `_local_stt_core()` 执行 `自研 STT → faster-whisper → Ollama whisper`（L298-304） |
| 性质 | 文档描述的优先级顺序**与执行顺序完全相反**，且与本文件内 `_local_stt_core()` 自身的 docstring（L293-297）自相矛盾 |

**证据（逐字）**：

```python
# local_stt_bridge.py L292-304 —— 实际执行链
def _local_stt_core(audio: Any, sample_rate: int = 16000) -> Optional[str]:
    """无门禁统一计算链：自研 STT（优先）→ faster-whisper（兜底）→ Ollama whisper（历史降级）

    [2026-08-29 用户要求] 自研STT优先：从零训练、走XPU、接入统一计算图。
    faster-whisper仅作为自研STT不可用时的兜底。
    """
    t = _self_stt_core(audio, sample_rate)      # ← 第 1 顺位：自研 STT
    if t:
        return t
    t = _faster_transcribe(audio, sample_rate)  # ← 第 2 顺位：faster-whisper
    if t:
        return t
    return _ollama_transcribe(audio, sample_rate)  # ← 第 3 顺位：Ollama

# local_stt_bridge.py L307-313 —— 文档与代码相反（缺陷点）
def local_stt_transcribe(audio: Any, sample_rate: int = 16000) -> Optional[str]:
    """本地语音转写统一入口（唯一应对外出口）

    优先级链：faster-whisper(本地) → 自研 STT → Ollama whisper(历史降级)。   # ← 事故：与代码相反
    ...
    """
```

**影响**：调用方（语音闭环、HUD 等）若以该 docstring 为依据做调试或降级推理，会得出与真实行为相反的结论；后续维护者可能误删自研 STT 分支。属于「静默误导」，不产生运行时报错，故长期未被发现。

**澄清（非事故项）**：同文件 `whisper_transcribe()`（L336-362）docstring 声称 `faster-whisper(本地) → Ollama whisper`，与其代码 L353-354 `(_faster_transcribe(...) or _ollama_transcribe(...))` **一致**，不是缺陷。

### 1.2 事故二：P180 训练成果未接入推理（vocal_params 断点）

| 项 | 内容 |
|---|---|
| 位置 | `src/common/L4_1_models/neural/special/motor_cortex.py` ↔ `src/common/L4_0_engines/cognitive/streaming_voice_loop.py` |
| P180 声明目标 | 「实现可训练的音色/发音参数生成，**替代硬编码的 EmotionModulator 映射**」 |
| 现状 | `vocal_planner` 子网络（18,640 参数）已训练，`vocal_control()` 已实现，但**仅在 `train_step()` 内被调用**；推理/TTS 路径从未消费 `vocal_params` |
| 后果 | 硬编码的 `EmotionModulator._SPECTRAL_EMOTIONS` 谱参数表**仍在驱动发声**，P180 目标未闭环 |

**证据链（四处互相印证）**：

1. **config 侧已声明，代码侧未实现**：`configs/brain_regions/motor_cortex.yaml` 已把 `vocal_params` 列入 `output_targets`、`emotion_state` 列入 `input_sources`：

   ```yaml
   wiring:
     input_sources: [basal_ganglia_action, cognitive_state, emotion_state]
     output_targets: [motor_command, vocal_params, action_confidence]
   ```

2. **模型侧能力已就绪**：`MotorCortex.vocal_control(state, emotion)`（L278-300）由 `vocal_planner` 生成 16 维 [0,1] 发音参数（顺序：pitch, volume, speed, vocal_tension, tongue_x, tongue_y, lip_rounding, lip_protrusion, airflow, breathiness, brightness, roughness, vibrato_rate, vibrato_depth, articulation_rate, stress）。

3. **唯一调用点在训练**：全仓检索 `vocal_control` 仅命中 `motor_cortex.py`（定义 + `train_step` 内调用），**推理侧 0 调用**。

4. **推理侧音色来源仍是硬编码/旁路**：`StreamingTTS._get_voice_params()`（L266-318）只有两路来源——`SelfVoiceIdentity`（基础身份）与 `VoiceSelfModulation`（动态自调制，复用 `EmotionModulator` 硬编码表）；而 `VoiceSelfModulation` 在 `configs/voice_self_modulation.yaml` 中 `enabled: false`（默认关，零回归），其分支实为**死代码**；`self_voice_identity.enabled: true`，故当前 `source` 恒为 `identity`。**`vocal_params` 无任何消费方**。

**性质判定**：这不是「代码写错」，而是「**设计目标已宣布、训练已投入、但接线缺失**」的闭环断裂。P180 §5.2 亦自记为待办：「全脑联合训练验证缺失」。

## 二、根因分析

| 事故 | 直接原因 | 深层原因 |
|---|---|---|
| 一（文档不一致） | 2026-08-29「自研 STT 优先」迭代时，只改了 `_local_stt_core` 的代码与 docstring，漏改对外入口 `local_stt_transcribe` 的 docstring | 同一语义（优先级链）在 ≤3 处重复书写，缺少单一事实来源；无 docstring 一致性校验 |
| 二（vocal_params 断点） | 训练侧（模型内 `train_step`）与推理侧（系统层 `_get_voice_params`）分属不同层、不同开发者路径，训练完成即验收，未做「推理消费」验收 | P180 的验收标准是「参数可训练 + 情绪区分度提升」，未包含「推理链消费」；config 的 `output_targets` 只是声明，缺少「声明即需有消费方」的校验 |

**共性**：两处都是「**声明/文档层与执行层脱节**」，且都不报错、不崩溃，属于只能靠人工审计发现的静默缺陷。

## 三、项目已有能力探查（复用，不重造）

优化执行严格遵循 P145「不造孤岛」与配置驱动原则，先确认可复用的既有接口：

| 能力 | 接口 | 位置 | 用途 |
|---|---|---|---|
| 取可训练组件实例 | `ComponentRegistry.get_instance().get_component_instance("motor_cortex")` | `common.L3_0_base.base.trainer.trainable_component` | 在系统层拿到已注册的 MotorCortex |
| 取预加载组件实例 | `CognitiveComponentRegistry.get_preloaded("motor_cortex")` | `whole_brain.assembler.registry` | 备用检索路径（需 `_preload_ok`） |
| 取全局认知态 | `ConsciousnessRegistry.get_instance().global_space` → `_state_vec_param`（64 维 complex128） | `common.L4_1_models.hilbert` | 作为 `vocal_control` 的 64 维状态输入 |
| 态矢 → 情感分档 | `EmotionModulator._map_to_emotion(energy, coherence, entropy)` | `common.L4_1_models.tts.emotion_modulator` | 得到情感标签，构造 8 维 one-hot |
| 情感 → SAPI 音色 | `sapi_voice_map`（7 情感 → SAPI5 音色） | `configs/voice_self_modulation.yaml` | 复用，不新增映射表 |
| 系统→模型检索范式 | `sensory_motor_processor.py` L296-306 | `common.L4_0_engines.cognitive` | 照抄「取 motor_cortex 实例」的既有写法 |

**约束确认**：
- `streaming_voice_loop.py` 现 765 行、`local_stt_bridge.py` 现 478 行，均 < 1000 行上限（Rule G），无需强制拆分。
- 但按 P168 **Rule G.1**：主类文件**禁止新增方法**，新增逻辑必须落入**新的 `xxx_mixin.py`**。故 vocal 接入逻辑放入新建 Mixin 文件。
- `streaming_voice_loop.py` 模块**未 import torch**，Mixin 需自行 import（局部 import，避免牵连主文件）。
- 情绪枚举 `Emotion`（`tts_emotion_types.py`）仅 **7** 个成员，无 `excited`；而 `vocal_planner` 的 one-hot 为 **8** 维，训练序为 `[neutral, happy, sad, angry, surprised, curious, fatigued, excited]`（index 7 = excited 仅存在于训练数据）。接入时须以该 8 维序为准，`excited` 保留占位不主动发出。
- Rule E：新增开关走配置，默认 `enabled: false` 零回归。

## 四、优化方案

采用 **双轨记录**（沿用 P116 体例）：

- **轨道 A（新增机制）**：新建 `streaming_voice_loop_vocal_mixin.py`，把「MotorCortex 发音参数 → SAPI5 声学参数」的桥接封装为 Mixin，`StreamingTTS` 继承之。
- **轨道 B（迭代补丁）**：修正 `local_stt_bridge.py` 的优先级链 docstring；在 `_get_voice_params()` 末尾追加一路最高优先级来源。

**接入优先级（新）**：

```
MotorCortex vocal_params（模型侧，学习得到，最高优先级）
  > VoiceSelfModulation（动态，认知状态驱动，当前 disabled）
  > SelfVoiceIdentity（基础，身份驱动，当前 enabled）
  > 默认参数
```

**配置新增**（`configs/voice_self_modulation.yaml` 追加 `vocal_motor_control` 块）：

```yaml
vocal_motor_control:
  enabled: false            # 默认关，零回归
  rate_gain: 40
  volume_floor: 30
  pitch_gain: 1.0
  emotion_index: { neutral: 0, happy: 1, sad: 2, angry: 3, surprised: 4, curious: 5, fatigued: 6, excited: 7 }
```

**降级（L8）**：任一步失败（配置关 / 取不到实例 / 态矢不可用 / 调用异常）→ 返回 `None`，`_get_voice_params()` 保持原有来源，不 crash、零回归。

## 五、执行记录

### 5.1 轨道 B：`local_stt_bridge.py` 文档一致性修复

| 项 | 内容 |
|---|---|
| 改动 | `local_stt_transcribe()` docstring 的优先级链改为与代码一致的「自研 STT（优先）→ faster-whisper（本地兜底）→ Ollama whisper（历史降级）」 |
| 性质 | 纯文档修复，零行为变更、零回归 |
| 状态 | ✅ 已执行（2026-09-11） |

### 5.2 轨道 A：`vocal_motor_control` Mixin 新增 + 接线

| 项 | 内容 |
|---|---|
| 新增文件 | `src/common/L4_0_engines/cognitive/streaming_voice_loop_vocal_mixin.py`（`VocalMotorParamMixin`，198 行） |
| 修改文件 | `streaming_voice_loop.py`（`StreamingTTS` 继承 Mixin；`_get_voice_params()` 追加第 3 路「MotorCortex 发音参数」为最高优先级；`_synthesize_wav()` docstring 同步补第 1 来源） |
| 配置修改 | `configs/voice_self_modulation.yaml` 追加 `vocal_motor_control` 块（`enabled: false` 零回归） |
| 状态 | ✅ 已执行（2026-09-11） |

### 5.3 验证记录

| 验证项 | 命令 | 结果 |
|---|---|---|
| 语法编译 | `python -m py_compile <三个改动文件>` | ✅ 通过（退出码 0，输出 `PY_COMPILE_OK`） |
| 架构审计 | `python scripts/architecture_audit.py`（无新增 WARNING 即通过） | ✅ 通过 — 新 Mixin 仅触发与既有 **28 个** `*_mixin.py` 完全相同的 `REG-001` 基线项（Mixin 经继承挂载，非可注册组件，属既定范式）；可触达问题仅此 1 项，无新增问题类别 |
| 集成验证 | ~~`python scripts/verify_integration.py`~~ | ⚠️ 脚本已废弃 — 该文件已按 P145 移入 `过期硬编码/scripts_root/独立验证脚本/`，不再是有效验证入口，本行作废 |
| 接线冲突 | `python scripts/detect_wiring_conflicts.py --strict` | ✅ 通过（退出码 0，CRITICAL 0 / WARNING 0，仅 1 项与本改动无关的既有 INFO） |
| 功能自检 | `vocal_motor_control.enabled=true` 时 `_get_voice_params()` 返回 `source=motor_cortex` 且 16 维参数可复现 | ✅ 通过 — 注入真实 `MotorCortex` + 构造态矢探针：`_derive_vocal_motor_params()` 返回 `_source=motor_cortex`、`vocal_params` 长度 16 且两次调用可复现，`_get_voice_params().source=motor_cortex`；默认 `enabled=false` 时安全返回 `None`（L8） |
| 端到端复验（推理消费） | `python -m pytest tests/test_vocal_motor_control_inference_e2e.py -v --runslow` | ✅ 通过（4 passed，2026-09-11）— 见下「5.4 端到端复验结论」 |
| 文档登记 | `python scripts/update_doc_index.py` | ✅ 通过（P528 已登记：`混合侧` / `任务记录` / `进行中`） |

### 5.4 端到端复验结论（2026-09-11）

**复验手段说明。** §5.3 旧结论"端到端（已加载模型 + 真实认知态）待联合训练后复验"中的「已加载模型」路径经探查**结构上不可行**：

- 全仓候选 checkpoint（`data/self_evolving/tiandao_main.pt`、`data/checkpoints/trunk_brain.pt`、`data/self_evolving/train_500_steps.pt`、`verify_60_steps.pt`、quarantine step8）探查结果均为 `MOTOR_KEYS=[]`；
- `scripts/start.py` 的 `_CKPT_INCLUDE_SUBSTRINGS` 白名单（23 项，均为语言输出相关前缀）**不含 motor/vocal 前缀**，`vocal_planner` 权重结构上不可能落盘。

故按 **P145 §3.3**（验证必须用 `tests/` + pytest，禁独立脚本）改用进程内真实训练片段 + 真实认知态做端到端复验，新增 `tests/test_vocal_motor_control_inference_e2e.py`（4 用例，`@pytest.mark.slow` 门控）：

| 用例 | 覆盖 | 结果 |
|---|---|---|
| `test_e2e_inference_consumes_trained_vocal_planner` | 真实 150 步 `MotorCortex.train_step` 训练 → 真实 `ComponentRegistry` 注册 → 真实 `StreamingTTS._get_voice_params()` 消费；断言 `source=motor_cortex`、`vocal_params` 与独立重算的 `vocal_control` 输出逐值一致、`rate/volume/pitch` 映射公式逐值相符、`emotion_index` 覆盖全部可达情感 | ✅ |
| `test_motor_overrides_lower_priority_sources` | 注册 motor 前后 `source` 由 identity/self_modulation 切换为 `motor_cortex`（最高优先级） | ✅ |
| `test_default_disabled_does_not_consume` | 仓库默认 `enabled=false` → 不消费（L8 零回归） | ✅ |
| `test_l8_fallback_when_motor_absent` | `enabled=true` 但无 motor 实例 → `None` 降级不 crash（L8） | ✅ |

**实测证据**（真实认知态 256 维态矢 `sum=2.9903`（9 个种子概念叠加，非零）；训练 loss `1.03959 → -0.0079`；训练前后同一输入 `vocal_control` 输出最大变化 `0.52588`）：

```
SOURCE motor_cortex  EMOTION curious  RATE 154  VOLUME 99
VOICE "Microsoft Huihui Desktop"  PITCH 0.5  NPARAM 16
VP_HEAD [0.9874, 0.9905, 0.5502, 0.6138]
```

**结论：** `vocal_motor_control` 的「推理消费」闭环已端到端复验通过 —— 训练得到的 `vocal_planner` 权重确实在推理/TTS 链被消费并驱动 SAPI5 声学参数（`rate/volume/pitch/voice/emotion`），P227 事故（`vocal_control` 只在 `train_step` 内被调用、推理链从不消费）的推理侧缺口已闭合。唯一未竟项是**权重持久化**：`scripts/start.py` checkpoint 白名单需补 motor/vocal 前缀，`vocal_planner` 才能在"真实全脑联合训练 + 加载已训练 checkpoint"的完整生产路径下被消费（另立专项，见 §六）。

### 5.5 checkpoint 权重持久化专项（2026-09-11）

**缺口定位（双向证据）。** §5.4 已实锤「落盘侧」白名单不含 motor/vocal 前缀；进一步探查确认「加载侧」同样存在结构性缺口：

- 落盘侧：`scripts/start.py::_save_training_checkpoint` 产出的 v3 检查点（`format_version: 3`）**不含 `model_state_dict`**，权重存于 `checkpoint["modules"]`，键为**完整模块路径**（形如 `system.self_evol_orch._brain_soul._assembler._regions.<region>.components.<comp>`，由真实 `tiandao_main.pt` 的 modules 键证实）。
- 加载侧：`checkpoint_loading_mixin.py::_load_checkpoint` 的 `sd_extractor` 为 `lambda ckpt: ckpt.get("model_state_dict", ckpt)`，对 v3 会回落成**整个 meta dict**，再做扁平 key+shape 匹配 → 恒为 0；`_apply_ckpt_sd_to_regions` 的启发式 `nested = all(isinstance(v, dict) for v in ckpt.values())` 因 `step/timestamp/...` 非 dict 而判为 `False`，同样误走扁平匹配 → 恒 0。即 **v3 检查点"存了但用不上"**。

**修复（零回归）。**

| 文件 | 改动 | 说明 |
|---|---|---|
| `scripts/start.py` | `_CKPT_INCLUDE_SUBSTRINGS` 由 23 项 → **26 项**，追加 `"motor_system"` / `"motor_cortex"` / `"vocal"` | region 键即 `brain_region` 值 `motor_system`（`dynamic.py:512-521` 以 `info.brain_region` 作 `_regions` 键），单个 token 覆盖该脑区全部 5 个组件（`motor_cortex` / `action_executor` / `basal_ganglia` / `cerebellum` / `unified_vla_model`）；`"motor_cortex"` 兼容 `reg_motor_cortex` 别名路径；`vocal_planner` 权重随属 `MotorCortex.state_dict()`（`Sequential` 属 `_PYTORCH_STD`，不作独立条目） |
| `checkpoint_loading_mixin.py` | 新增 `_parse_region_comp_from_path` / `_apply_v3_modules_to_regions` / `_load_v3_sd_into_component` 三个方法 | 把 `ckpt["modules"]` 的模块路径解析回 (region, comp) 后按 key+shape 精确注入；非脑区路径（如 `...jepa_encoder`）按路径末段名匹配同名组件 |
| `checkpoint_loading_mixin.py` | `_load_checkpoint` 增加 v3 分支 | `format_version>=3 且 modules 为 dict` → 走路径解析注入；否则走原扁平逻辑（旧 v1/v2 行为逐位不变，`ckpt_loaded` 两分支均赋值） |
| `checkpoint_loading_mixin.py` | `_apply_ckpt_sd_to_regions` 前置 v3 分支 | 修补第二消费端（`_load_training_checkpoints` 扫描训练产物目录）对 v3 的 `nested` 误判 |

**可达性佐证。** `scripts/start.py::_collect_modules`（L794-856）中 `MotorCortex` 作为自定义 `nn.Module`（非 `_PYTORCH_STD`）在 L810-811 **无条件入列**；`_child_depth < 2` 仅限制 `nn.Module.named_children()` 下钻，而 `_regions`/`components` 走 dict 递归、`RegionActivation` 走 `vars()` 递归，二者均不传递 `_child_depth`（重置为 0），故 `..._regions.motor_system.components.motor_cortex` 路径可达。

**验证（P145 §3.3，`tests/` + pytest）。** 新增 `tests/test_ckpt_weight_persistence.py`（12 用例，纯 CPU，`test_real_v3_checkpoint_paths_parse` 为 `@pytest.mark.slow`）：

| 用例 | 覆盖 | 结果 |
|---|---|---|
| `test_whitelist_admits_motor_module_path` | AST 解析 `scripts/start.py` 白名单，断言 `motor_system` 路径命中（即 L1333 gate 不跳过） | ✅ |
| `test_blacklist_does_not_drop_motor_module_path` | 黑名单大小写敏感判断不误伤 motor 路径 | ✅ |
| `test_parse_region_comp_from_path_ok/_failure` | 路径解析契约（含失败回落 `(None, None)`） | ✅ |
| `test_v3_roundtrip_loads_motor_cortex_and_vocal_planner` | 真实 `MotorCortex` 构造 v3 检查点 → 注入 → `vocal_planner.*` 逐值复现 | ✅ |
| `test_apply_ckpt_sd_to_regions_dispatches_v3` | 第二消费端 v3 分派（meta 键致 `nested=False` 缺口已修） | ✅ |
| `test_non_region_path_matches_by_leaf_name` | 非脑区路径末段名匹配 | ✅ |
| `test_v3_without_modules_returns_zero` / `test_v3_empty_or_missing_region_returns_zero` / `test_v3_bad_payload_does_not_crash` | L8 降级（返回 0 不 crash） | ✅ |
| `test_legacy_flat_and_nested_still_load` | v1/v2 扁平与 cold_start 嵌套整包零回归 | ✅ |
| `test_real_v3_checkpoint_paths_parse`（slow） | 对真实 `data/self_evolving/tiandao_main.pt`（251.5MB，`format_version=3`）校验路径解析契约，且无匹配脑区时返回 0 | ✅ |

**验证命令与结果**：

```
python -m py_compile src/whole_brain/assembler/checkpoint_loading_mixin.py scripts/start.py   # 退出码 0
python -m pytest tests/test_ckpt_weight_persistence.py --runslow -v                            # 12 passed
python -m pytest tests/test_weight_unification.py tests/test_weight_consistency.py \
       tests/test_breakage_rules_contract.py                                                    # 29 passed（零回归）
```

**体积约束。** motor 组件参数（含 `vocal_planner` 18,640）以 FP16 落盘约 ≤0.1MB，对 ≤500MB 硬约束无影响。

**结论：** checkpoint 权重持久化门控的**落盘 + 加载**双向缺口已闭合 —— motor/vocal 权重可落盘且 v3 检查点可被加载侧正确消费。剩余仅「真实全脑联合训练 + 加载已训练 checkpoint + 推理消费」整链跑通后评估 `vocal_motor_control` 默认开启（见 §六）。

## 六、后续

1. `vocal_motor_control` 默认保持 `enabled: false`。「推理消费」侧端到端复验已于 2026-09-11 通过（见 §5.4）；剩余门控为 **checkpoint 权重持久化** —— `scripts/start.py` 的 `_CKPT_INCLUDE_SUBSTRINGS` 白名单需补 motor/vocal 前缀，使 `vocal_planner` 权重可落盘/加载。「全脑联合训练 + 加载已训练 checkpoint + 推理消费」完整生产路径打通后再评估默认开启（呼应 P180 §5.2 未竟项）。
2. 建议为「config `output_targets` 声明必须有消费方」增加静态校验（本事故的制度性根因），另立专项。

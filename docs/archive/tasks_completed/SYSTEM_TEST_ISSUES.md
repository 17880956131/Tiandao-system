> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 天道主系统测试问题案例文档

> **日期**: 2026-07-18
> **测试范围**: 主系统启动、训练、推理、实用技能、多模态输入输出
> **测试脚本**: `full_system_test.py`

---

## 一、测试结果总览

| 测试项 | 状态 | 说明 |
|--------|:----:|------|
| 系统启动 | ✅ | 51.8s 启动完成，38/38 模块激活，41M 参数 |
| 训练步 train_step | ✅ | 3 次训练全部成功，loss 4.28~4.96 |
| 推理/对话 respond | ⚠️ | 回复内容是 fallback 模板，不是真正生成 |
| 意识状态 (Hilbert) | ✅ | 99 个概念，相干性 5.17 |
| 记忆系统 | ✅ | 语义 3 + 情景 17 |
| 工作记忆 | ✅ | 5 个活跃项 |
| 感知系统 | ⚠️ | 属性名不匹配（env_sensor 非 environment_sensor） |
| 世界模型 | ✅ | WorldModelFactory 正常 |
| 音频编码器 | ✅ | [1,80,100] → [1,256] |
| TTS 语音合成 | ❌ | 未在 wiring_rules 中注册 |
| 视觉编码器 | ✅ | [1,3,64,64] → [1,128] |
| 触觉编码器 | ❌ | BatchNorm1d 在 batch=1 时报错 |
| 模型前向传播 | ✅ | lm_forward 成功 |
| 自组织系统 | ⚠️ | 属性名不匹配（self.system 非 _self_organizing） |
| 调用编排引擎 | ✅ | 41 模块，6 阶段全覆盖 |
| 金字塔架构 | ✅ | 288 模块，0 违规 |

---

## 二、问题根因分析

### 问题 1: TTS 语音合成未初始化 [P0]

**现象**:
```
TTS 语音合成: ❌
```

**根因**:
- `TTSVoiceAdapter` 类存在于 [tts_adapter.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/desktop/services/tts_adapter.py#L26)
- 但 [wiring_rules.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/wiring/wiring_rules.yaml) 中没有注册 TTSVoiceAdapter 的 bootstrap 规则
- [call_specs.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/wiring/call_specs.yaml) 中也没有 TTS 的调用语义
- bootstrap.py 中也没有 TTS 相关代码

**修复方案**:
1. 在 `wiring_rules.yaml` 末尾添加 `bootstrap_tts_voice_adapter` 规则
2. 在 `call_specs.yaml` 中添加 `tts_voice_adapter` 调用语义（aux_post 阶段）

---

### 问题 2: 触觉编码器 BatchNorm 问题 [P1]

**现象**:
```
Expected more than 1 value per channel when training, got input size torch.Size([1, 128])
```

**根因**:
- [encoder.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/perception/touch/encoder.py#L16) 中 `TouchEncoder` 使用了 `nn.BatchNorm1d(hidden_dim)`
- BatchNorm1d 在训练模式下要求 batch_size > 1
- 测试时用 batch_size=1 触发了这个限制

**修复方案**:
- 将 `nn.BatchNorm1d` 替换为 `nn.LayerNorm`，后者对 batch_size 没有限制

---

### 问题 3: 环境传感器属性名不匹配 [P2]

**现象**:
```
⚠ 环境传感器未初始化
```

**根因**:
- [wiring_rules.yaml#L1279](file:///c:/Users/17880/Desktop/Tiandao-system/configs/wiring/wiring_rules.yaml#L1279) 中 `target_attr: env_sensor`, `target_key: null`
- 根据 [_set_on_bootstrap](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/connectors/bootstrap_adapter.py#L528-L529) 逻辑，`target_key: null` 时会 `setattr(bt, 'env_sensor', instance)`
- 所以环境传感器被设为 `orch.env_sensor`，而不是 `orch._extension_modules['environment_sensor']`
- 测试脚本用 `ext.get('environment_sensor')` 找不到

**修复方案**:
- 这是测试脚本的属性名错误，不是系统问题
- 环境传感器实际已正确初始化为 `orch.env_sensor`

---

### 问题 4: 自组织系统属性名不匹配 [P2]

**现象**:
```
⚠ 自组织系统未初始化
```

**根因**:
- [bootstrap.py#L507](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py#L507) 中调用 `self.system.organize()`
- 自组织系统存储在 `self.system` 属性上，不是 `_self_organizing`
- 测试脚本用 `getattr(orch, '_self_organizing', None)` 找不到

**修复方案**:
- 这是测试脚本的属性名错误，不是系统问题
- 自组织系统实际已正确初始化为 `orch.system`

---

### 问题 5: 对话回复使用 fallback 模板 [P1]

**现象**:
```
source: fallback_generator
```

**根因**:
- [response.py#L135-L153](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/response.py#L135-L153) 中调用 `gen.generate(user_input, ...)` 时没有传 `kg_query_result` 参数
- [generator.py#L101-L116](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/cognitive/language/generator.py#L101-L116) 中 `generate()` 接受 `kg_query_result` 但默认为 None
- `_generate_from_context` 调用 `composer.compose(facts=ctx.kg_facts, ...)` 时 facts 为空
- composer 返回空文本 → 走 fallback

**修复方案**:
- 在 `respond()` 中先查询知识图谱，将结果传给生成器
- 或修改 composer 使其在没有 facts 时也能基于认知状态生成回答

---

### 问题 6: 训练速度不稳定 [P2]

**现象**:
```
[1] 1.90s  [2] 31.66s  [3] 11.69s
```

**根因**:
- 第二步训练耗时 31.66s，是第一步的 16 倍
- 可能是调用编排中某些模块在 interval 触发时执行了重计算
- 或者是自组织系统 heartbeat 在第 10 步触发时的开销

**修复方案**:
- 需要进一步分析哪个模块在第二步触发了重计算
- 可以通过 call_orchestrator 的日志来确定

---

## 三、修复执行记录

### 修复 1: TTS 语音合成注册 [P0]

**修改文件**:
- [wiring_rules.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/wiring/wiring_rules.yaml) — 添加 bootstrap_tts_voice_adapter 规则
- [call_specs.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/wiring/call_specs.yaml) — 添加 tts_voice_adapter 调用语义

### 修复 2: 触觉编码器 BatchNorm [P1]

**修改文件**:
- [encoder.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/perception/touch/encoder.py) — BatchNorm1d → LayerNorm

### 修复 3: 对话回复 fallback [P1]

**修改文件**:
- [response.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/response.py) — 查询知识图谱后传给生成器

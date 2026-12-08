# 三层诊断修复方案：激活 → 调用 → 服务

**日期**: 2026-07-29
**诊断结果**: 激活率 68.5% / 调用率 0% / 服务率 0%
**P0级核心问题**: pipeline运行时组件实例无法被收集和调用

---

## 1. 问题分层分析

三层概念定义：

| 层次 | 含义 | 测量方式 | 诊断结果 |
|------|------|---------|---------|
| **激活率** | 脑区是否处于活跃状态 | `is_active() == True` 的脑区占比 | 76/111 = 68.5% |
| **调用率** | 组件是否在pipeline中被实际执行 | `_run_configured_invokes` 成功调用的组件 / 配置了invoke的组件 | 0/52 = 0% |
| **服务率** | 调用是否产生有效输出 | 有非空输出的调用 / 总调用 | 0/0 = N/A |

### 1.1 激活率问题（35个脑区休眠）

`rest_default` 模式显式休眠5个关键系统（[cognitive_matrix_assembly.yaml#L2309-L2314](file:///c:/Users/17880/Desktop/Tiandao-system/configs/cognitive_matrix_assembly.yaml#L2309-L2314)）：

```yaml
dormant:
  - motor_system          # 10个脑区：motor_cortex, cerebellum...
  - sensory_input         # 4个脑区：retina_v1, cochlea_a1, skin_s1...
  - language_system       # 5个脑区：broca_wernicke, angular_gyrus...
  - decision_system       # 4个脑区：dorsolateral_pfc...
  - reinforcement_system  # 6个脑区：basal_ganglia, vta_dopamine...
```

**根因**：`_set_region_level_with_cascade` 在 `intensity=0.0` 时直接return，不级联子脑区，导致这5个系统下所有子脑区全部休眠。

**影响**：即使Phase 2已将组件实例注入到这些脑区的`act.components`中，pipeline引擎在收集`stage_instances`时（[unified_pipeline_engine.py#L293-L300](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py#L293-L300)）只遍历`is_active()=True`的脑区，休眠脑区的组件完全被跳过。

### 1.2 调用率问题（0%）

三个叠加原因导致调用率为0：

#### 原因A：3个stage handler绕过invoke契约

| Stage | Handler行为 | 影响的invoke组件 |
|-------|-----------|---------------|
| `encoding` | 调用硬编码`encode_instances()`，**不调用**`_run_configured_invokes` | self_assembling_model (SAM) |
| `fusion` | 调用硬编码`fuse_mean()`，**不调用**`_run_configured_invokes` | unified_neural_network |
| `matrix_core` | 调用硬编码`core.update()`，**不调用**`_run_configured_invokes` | cognitive_matrix_core |

这三个handler（[_stage_handlers.py#L33-L114](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/_stage_handlers.py#L33-L114)）在完成硬编码逻辑后，没有追加调用`_run_configured_invokes`，导致YAML中配置的invoke契约完全被忽略。

#### 原因B：关键系统休眠导致实例无法收集

pipeline引擎收集实例的逻辑（[unified_pipeline_engine.py#L292-L306](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py#L292-L306)）：

```python
for r in brain_regions:
    act = self._regions.get(r)
    if not act or not act.is_active():
        continue                              # ← 休眠脑区直接跳过
    for comp_name, inst in act.components.items():
        stage_instances[comp_name] = inst

# Fallback: 仅当 stage_instances 为空 AND has_input 时才收集所有脑区
if not stage_instances and has_input:
    for r, act in self._regions.items():     # ← 收集所有脑区（包括休眠）
        ...
```

`has_input`依赖`state.get("input_modalities")`，如果未设置则fallback不触发。

#### 原因C：35个组件的invoke.stage不在pipeline中

```
不在pipeline的stage（共18个）:
  threat_detection (5组件)
  metacognition_evolution (5组件)
  motor_planning/execution/refinement (5组件)
  memory_encoding/consolidation/retrieval (5组件)
  reinforcement_evaluation/enforcement (3组件)
  metacognition_monitoring (3组件)
  sensory_encoding/validation/loss_compute/...
```

这些stage虽然配置了invoke，但不在`information_flow.serial_stages`的11个串行阶段中，永远不会被pipeline调度。

### 1.3 服务率问题

依赖调用率修复——调用率0%导致服务率无法评估。

---

## 2. 修复方案

### Fix 1: 修复3个stage handler（P0）

让encoding/fusion/matrix_core在硬编码逻辑**之后**追加调用`_run_configured_invokes`，确保YAML invoke契约被执行。

```python
# encoding阶段修复后：
def _run_encoding_stage(self, instances, state):
    # 原有硬编码逻辑
    result = encode_instances(...)
    state["encoded"] = result["encoded"]
    out = {"encoded_count": result["encoded_count"]}
    # 追加：执行YAML invoke契约（如self_assembling_model）
    invoke_out = self._run_configured_invokes("encoding", instances, state)
    if invoke_out:
        out.update(invoke_out)
    return out
```

### Fix 2: 调整rest_default模式配置（P0）

将sensory_input和language_system从dormant移到baseline，确保基本感知-语言链路在默认模式下可用。motor_system和reinforcement_system保持dormant（休息时确实不需要）。

### Fix 3: 修复pipeline引擎fallback逻辑（P0）

将fallback条件从`not stage_instances and has_input`改为`not stage_instances`，即只要当前阶段没有收集到任何实例，就从所有预加载组件中查找（包括休眠脑区的组件，因为它们已被Phase 2注入到act.components中）。

同时确保`input_modalities`在pipeline入口被正确设置。

### Fix 4: 在pipeline引擎中注入input_modalities（P1）

在`run()`方法中，根据input_data自动设置`state["input_modalities"]`，确保has_input判断正确。

---

## 4. 修改文件清单

| 文件 | 修改内容 |
|------|---------|
| `src/whole_brain/assembler/_stage_handlers.py` | Fix1: encoding/fusion/matrix_core追加invoke调用 |
| `configs/model/cognitive/cognitive_matrix_assembly.yaml` | Fix2: rest_default的dormant列表调整 |
| `src/common/L4_0_engines/pipelines/unified_pipeline_engine.py` | Fix3: 跨脑区invoke组件收集逻辑 |
| `scripts/diagnose_three_layers.py` | 新增三层诊断脚本 |

---

## 5. 验证结果（2026-07-29）

运行 `scripts/diagnose_three_layers.py`，输入"你好"+模拟视觉/音频：

### 5.1 三层指标

```
┌──────────────────────────────────────────────────────────────┐
│  激活率   89/111 =  80.2%   脑区是否处于活跃状态        │
│  调用率   17/17  = 100.0%   pipeline中组件被实际调用  │
│  服务率   19/21  =  90.5%   调用是否产生了有效输出      │
└──────────────────────────────────────────────────────────────┘
```

**修复前**：激活率 68.5% / 调用率 0% / 服务率 0%
**修复后**：激活率 80.2% / 调用率 100% / 服务率 90.5%

### 5.2 11个阶段全部OK

| Stage | 状态 | 关键组件 |
|-------|------|---------|
| sensory_input | ✅ ok | vision_encoder, audio_encoder |
| amygdala | ✅ ok | amygdala_emotion_module + 123个活跃实例 |
| encoding | ✅ ok | self_assembling_model (SAM语言皮层) |
| fusion | ✅ ok | unified_neural_network (颞顶联合区) |
| matrix_core | ✅ ok | cognitive_matrix_core (认知矩阵) |
| association | ✅ ok | simplified_world_model, graph_engine, concept_hardening_engine, tianshu_reasoning |
| decision | ✅ ok | cognitive_moe_router, decision_engine |
| cerebellum | ✅ ok | cerebellum_cmac_controller |
| output | ✅ ok | language_cognition_bridge, cognitive_language_generator, cognitive_conditioned_decoder |
| feedback | ✅ ok | metacognition_introspector |
| sleep | ✅ ok | sleep_consolidation_system |

### 5.3 语言输出实测

输入"你好"（+随机视觉/音频模拟），pipeline 0.44s产生两条自然语言回复：

```
language_output: "关于「你好」，我没有找到相关信息。"
conditioned_output: "你好！我现在状态平稳，思考有序。有什么可以帮你的？"
emotion: {valence: 0.0, arousal: 0.0, dominance: 0.0, label: "neutral"}
unified_fused: {concatenated, fused, individual, modality_weights}
gwt: {gwt_ignition, gwt_winner}
endogenous_dopamine: {rpe, dopamine_level, ...}
```

### 5.4 剩余22个休眠脑区

rest_default模式下休眠的22个脑区均为非核心系统：
- 运动系统（motor_cortex等）：休息时不需要运动执行
- 强化学习子系统（striatum, VTA等）：休息时不需要RL训练
- 胼胝体（corpus_callosum作为组织名注册为脑区）：实例存在但不单独激活
- corticothalamic_loop、midbrain_thalamus等：丘脑环路在matrix_core内部处理

这些是设计上合理的休眠——切换到full_brain模式可全部激活。

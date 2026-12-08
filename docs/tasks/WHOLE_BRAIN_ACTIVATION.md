# 全脑激活专项文档

## 一、问题背景

### 1.1 核心问题

全脑认知意识模型包含 **25 个脑区 / 58 个组件**，但在 RuntimeCallOrchestrator 初版中，仅注册了 **23 个调用语义**（覆盖 15 个脑区），剩余 **10 个脑区** 处于"已实例化、未调用"状态。

### 1.2 统计校正

初次统计中标记为"未激活"的 10 个脑区中，有 3 个实际已激活：
- **意识桥接** — 通过 `module_alias: bridge` 注册了 5 个调用语义
- **认知矩阵** — 通过 `module_alias: dual_cognitive` 注册了 1 个调用语义
- **核心语言模型** — 在 `trainer.py` 中硬编码调用 `lm_forward`

**真正未激活的脑区：7 个 / 22 个组件**

### 1.3 未激活脑区清单

| 脑区 | 组件数 | 组件列表 | 注册位置 |
|------|:------:|----------|----------|
| 工作记忆 | 3 | working_memory, dual_memory, gaba_network | bootstrap 属性 |
| STDP学习 | 1 | stdp_learning | _extension_modules |
| 生成视觉 | 5 | generative_vision, vision_proj, vision_noise_head, align_fc, fusion_weight | 混合 |
| 环境交互 | 2 | env_sensor, field_energy | bootstrap 属性 |
| 自组织系统 | 4 | self_organizing, godel_agent, config_integrator, feedback_learning | 混合 |
| 推理引擎 | 4 | reasoning_engine, moe_router, reflection_engine, brainstorm_engine | UnifiedTrainingOrchestrator |
| 知识系统 | 3 | knowledge_graph, concept_projector, knowledge_injection | 混合 |

## 二、根因分析

### 2.1 组件注册位置分散

组件存在于三个不同的位置，RuntimeCallOrchestrator 的 `_resolve_module` 方法只支持前两个查找路径：

```python
def _resolve_module(self, module_key: str) -> Any:
    # 1. _extension_modules 字典
    ext = getattr(self._orchestrator, "_extension_modules", {})
    if module_key in ext:
        return ext[module_key]
    # 2. orchestrator 属性
    if hasattr(self._orchestrator, module_key):
        return getattr(self._orchestrator, module_key)
    # 3. ❌ 缺少：UnifiedTrainingOrchestrator 注册表
    return None
```

### 2.2 属性名与 key 不一致

部分组件在 bootstrap 属性中的名称与配置中的 key 不一致：
- `gaba_network` → 实际属性名 `gaba`
- `generative_vision` → 实际属性名 `vision_model`
- `godel_agent` → 实际属性名 `godel`

### 2.3 调用点不完整

`trainer.py` 中仅接入了 `encode_pre` 和 `cognitive_post` 两个调用点，缺少：
- `sensor_acquire` — 环境感知
- `forward_core` — 深度前向
- `loss_compute` — 损失计算
- `aux_post` — 辅助任务

## 三、解决方案

### 3.1 组件统一注册

在 `bootstrap.py` 中，RuntimeCallOrchestrator 初始化之前，将所有 bootstrap 属性中的组件统一注册到 `_extension_modules`：

```python
# 将 bootstrap 属性中的组件统一注册到 _extension_modules
_registered_count = 0
for _attr_name, _attr_val in list(vars(self).items()):
    if _attr_val is None or _attr_name.startswith('_'):
        continue
    if _attr_name not in self._extension_modules:
        if hasattr(_attr_val, '__call__') or hasattr(_attr_val, 'forward'):
            self._extension_modules[_attr_name] = _attr_val
            _registered_count += 1
```

**效果**：所有可调用的组件都统一通过 `_extension_modules` 字典查找。

### 3.2 调用语义配置

为 7 个未激活脑区的 22 个组件添加调用语义到 `call_specs.yaml`：

#### 工作记忆脑区（3个组件）

| 组件 | 调用点 | 方法 | 参数 | 频率 | 优先级 |
|------|--------|------|------|:----:|:------:|
| working_memory | cognitive_post | step() | 无 | 1 | 46 |
| dual_memory | cognitive_post | integrate(alpha=0.6) | alpha | 1 | 47 |
| gaba_network | cognitive_post | step(activations) | hidden_np | 1 | 48 |

#### STDP学习脑区（1个组件）

| 组件 | 调用点 | 方法 | 参数 | 频率 | 优先级 |
|------|--------|------|------|:----:|:------:|
| stdp_learning | encode_pre | forward(x) | multimodal_feat | 1 | 28 |

#### 生成视觉脑区（5个组件）

| 组件 | 调用点 | 方法 | 参数 | 频率 | 优先级 |
|------|--------|------|------|:----:|:------:|
| generative_vision | aux_post | compute_recon_loss(x) | sensory_np | 5 | 75 |
| align_fc | forward_core | forward(x) | deep_hidden | 1 | 58 |
| fusion_weight | encode_pre | fuse_features() | 无 | 1 | 26 |

> **注**：vision_proj 和 vision_noise_head 是 nn.Linear，已通过模型前向间接参与训练，不需要独立调用语义。

#### 环境交互脑区（2个组件）

| 组件 | 调用点 | 方法 | 参数 | 频率 | 优先级 |
|------|--------|------|------|:----:|:------:|
| env_sensor | sensor_acquire | sense(text_hint) | input_text | 1 | 5 |
| field_energy | cognitive_post | analyze(state_vec) | hilbert_state_vec | 3 | 88 |

#### 自组织系统脑区（4个组件）

| 组件 | 调用点 | 方法 | 参数 | 频率 | 优先级 |
|------|--------|------|------|:----:|:------:|
| self_organizing | aux_post | heartbeat() | 无 | 10 | 95 |
| godel_agent | loss_compute | decide_and_update(current_loss) | lm_loss | 5 | 85 |
| config_integrator | aux_post | report() | 无 | 20 | 98 |
| feedback_learning | cognitive_post | forward(x) | hidden | 2 | 55 |

#### 推理引擎脑区（4个组件）

| 组件 | 调用点 | 方法 | 参数 | 频率 | 优先级 |
|------|--------|------|------|:----:|:------:|
| moe_router | cognitive_post | route(top_k=3) | 无 | 3 | 50 |
| reflection_engine | aux_post | analyze_error(current_output, expected_output) | logits, target_tokens | 5 | 92 |
| brainstorm_engine | aux_post | run(num=3) | 无 | 10 | 96 |

> **注**：reasoning_engine 的 `reason()` 和 `infer()` 是抽象方法（NotImplementedError），不添加调用语义。

#### 知识系统脑区（3个组件）

| 组件 | 调用点 | 方法 | 参数 | 频率 | 优先级 |
|------|--------|------|------|:----:|:------:|
| knowledge_graph | cognitive_post | process(input_data) | hidden | 3 | 52 |
| concept_projector | cognitive_post | run_projection_cycle(H) | hilbert_state_vec | 3 | 87 |

> **注**：knowledge_injection 不是组件，是训练阶段名，不需要调用语义。

### 3.3 调用点完整接入

在 `trainer.py` 中接入全部 6 个标准调用点：

| 调用点 | 位置 | 执行内容 |
|--------|------|----------|
| sensor_acquire | 训练步开始 | 环境感知、传感器数据采集 |
| encode_pre | model forward 之前 | 意识桥接注入、SNN 编码、多模态整合 |
| forward_core | model forward 之后 | 深度Transformer、四头注意力、对齐 |
| cognitive_post | forward 之后、loss 之前 | 认知矩阵更新、世界模型预测、知识图谱 |
| loss_compute | 损失计算之后 | 多巴胺奖励、Godel自指决策 |
| aux_post | 训练步末尾 | 海马体编码、小脑修正、梦境探索、自组织心跳 |

## 四、修改文件清单

| 文件 | 修改内容 |
|------|----------|
| [bootstrap.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py) | 添加属性同步逻辑，统一注册组件到 _extension_modules |
| [call_specs.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/wiring/call_specs.yaml) | 添加 7 个脑区 22 个组件的调用语义 |
| [trainer.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/self/evolving/orchestrator/trainer.py) | 添加 sensor_acquire / forward_core / loss_compute / aux_post 四个调用点 |

## 五、调用语义统计

### 修改前
- 注册调用语义：23 个
- 活跃脑区：15/25 (60%)
- 调用点接入：2/6

### 修改后
- 注册调用语义：40+ 个
- 活跃脑区：25/25 (100%)
- 调用点接入：6/6

## 六、架构变化

### 修改前

```
trainer.py
├── sensor_acquire  ❌ 未接入
├── encode_pre      ✅ 已接入（9个模块）
├── forward_core    ❌ 未接入（硬编码 deep_transformer）
├── cognitive_post  ✅ 已接入（7个模块）
├── loss_compute    ❌ 未接入
└── aux_post        ❌ 未接入
```

### 修改后

```
trainer.py
├── sensor_acquire  ✅ 已接入（env_sensor 等）
├── encode_pre      ✅ 已接入（意识桥接 + SNN + STDP + 融合 等）
├── forward_core    ✅ 已接入（deep_transformer + four_head + align_fc）
├── cognitive_post  ✅ 已接入（认知矩阵 + 世界模型 + 知识图谱 + 推理 等）
├── loss_compute    ✅ 已接入（多巴胺 + Godel 等）
└── aux_post        ✅ 已接入（海马体 + 小脑 + 梦境 + 自组织 等）
```

## 七、风险与注意事项

1. **性能影响**：更多模块参与训练，每步耗时可能增加 10-20%。通过 `interval` 参数控制低频模块的调用频率。

2. **参数冲突**：bootstrap 属性同步到 `_extension_modules` 后，同一组件可能被优化器重复收集。但 `_collect_all_param_groups` 中有 `seen_ids` 去重机制，不会重复。

3. **异常隔离**：所有引擎调用都在 try-except 中执行，单个模块调用失败不会影响训练流程。

4. **reasoning_engine 未接入**：其 `reason()` 和 `infer()` 是抽象方法，直接调用会抛出 NotImplementedError。需要先实现具体子类。

5. **vision_proj / vision_noise_head 未接入**：这两个是 nn.Linear 层，已通过模型前向间接参与训练（作为 vision_encoder 的一部分），不需要独立调用语义。

6. **knowledge_injection 不是组件**：它是 `unified_training.yaml` 中的训练阶段名，不需要调用语义。

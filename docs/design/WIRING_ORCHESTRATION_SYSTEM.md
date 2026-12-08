# 接线编排系统专项文档

> **文档版本**：v1.0.0  
> **发布日期**：2026-07-14  
> **文档状态**：架构规范 · 已批准  
> **维护者**：天道系统架构组  
> **权威等级**：⭐⭐⭐⭐（与 WHOLE_BRAIN / MATHEMATICAL_FOUNDATIONS_VALIDATION 并列）

> ⚠️ **本文档为接线编排系统的唯一权威规范**。
>
> 📚 **配套文档**：
> - [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) — 全脑架构规范（接线编排的目标装配对象）
> - [COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md](./COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md) — 认知矩阵专题（接线编排的核心操作对象之一）
> - [MATHEMATICAL_FOUNDATIONS_VALIDATION.md](./MATHEMATICAL_FOUNDATIONS_VALIDATION.md) — 数学验证（接线正确性的数学保障）
> - [NEW_MODULE_COMPONENT_GUIDELINES.md](./NEW_MODULE_COMPONENT_GUIDELINES.md) — 新建模块/组件判断流程与检查清单
> - [CONFIG_LINKAGE_CLOSURE_PLAN.md](CONFIG_LINKAGE_CLOSURE_PLAN.md) — 配置联动闭环专项方案（接线层与注册层联动校验权威规范）

---

## 目录

### 第一部分：核心概念
1. [接线编排系统解决什么问题](#1-接线编排系统解决什么问题)
2. [核心原则：配置驱动 + 算子复用](#2-核心原则配置驱动--算子复用)

### 第二部分：五种算子详解
3. [算子体系总览](#3-算子体系总览)
4. [transform：编码/变换算子](#4-transform编码变换算子)
5. [fuse：融合算子](#5-fuse融合算子)
6. [invoke：单组件调用算子](#6-invoke单组件调用算子)
7. [invoke_chain：链式调用算子](#7-invoke_chain链式调用算子)
8. [registry：注册表算子](#8-registry注册表算子)

### 第三部分：配置驱动体系
9. [wiring_groups.yaml 结构](#9-wiring_groupsyaml-结构)
10. [九维分组体系](#10-九维分组体系)
11. [接线规则定义规范](#11-接线规则定义规范)
12. [组合组与下沉声明](#12-组合组与下沉声明)

### 第四部分：代码架构与执行流程
13. [代码架构总览](#13-代码架构总览)
14. [接线规则执行流程](#14-接线规则执行流程)
15. [智能路由与金字塔方向校验](#15-智能路由与金字塔方向校验)

### 第五部分：集成与迁移
16. [DynamicBrainAssembler 集成](#16-dynamicbrainassembler-集成)
17. [bootstrap.py 硬编码 → wiring_groups 迁移路线](#17-bootstrappy-硬编码--wiring_groups-迁移路线)
18. [与 ALG 系统的关系](#18-与-alg-系统的关系)

---

## 第一部分：核心概念

### 1. 接线编排系统解决什么问题

#### 1.1 问题的起源

全脑认知意识模型（WB-CCM）包含 22 个脑区、129 个组件。这些组件不是孤岛——它们需要互相通信、传递数据、协作完成认知任务。

**v2.0 的做法**（硬编码接线）：

```python
# 每个连接都写一个新的 bridge.py / adapter.py
# 导致 341 个硬编码连接文件分散在项目各处

# 示例：bootstrap.py 中的硬编码 try/except 装配块
try:
    from common.L4_1_models.vision.encoder import VisionEncoder
    self.vision_encoder = VisionEncoder(dim=256)
except:
    self.vision_encoder = None

try:
    from common.L4_1_models.cognitive.matrix import CognitiveMatrixCore
    self.cognitive_matrix = CognitiveMatrixCore(...)
except:
    self.cognitive_matrix = None
# ... 重复 ~35 次
```

**问题**：
1. **架构不可见**：谁连接谁、怎么连接的，分散在 341 个文件中，无法一目了然
2. **修改需改代码**：新增一个组件连接，需要创建新的 bridge.py/adapter.py
3. **重复代码泛滥**：每个 try/except 块都是"导入→实例化→打印"的复制粘贴
4. **接线逻辑不可测试**：硬编码的接线无法独立验证

#### 1.2 接线编排系统的答案

**接线编排系统 = 用 YAML 声明"谁连接谁 + 用什么算子"，代码只实现通用算子逻辑。**

```
改接线 = 改 wiring_groups.yaml（一行配置）
不用创建新的 bridge.py / adapter.py
```

#### 1.3 与 WB-CCM 的关系

```
wiring_groups.yaml
        │
        │  定义：谁连接谁、用什么算子
        │
        ↓
DynamicBrainAssembler
        │
        │  执行：按规矩把 129 个组件装配成 WB-CCM
        │
        ↓
WB-CCM（全脑模型）
        │
        │  结果：22 脑区 / 129 组件协同工作
```

**接线编排定义了"装配规则"**，**DynamicBrainAssembler 执行装配**，**WB-CCM 是装配结果**。

---

### 2. 核心原则：配置驱动 + 算子复用

#### 2.1 三大保证

| 保证 | 含义 | 实现 |
|------|------|------|
| **接线图来自 YAML** | 谁连接谁 = wiring_groups.yaml | wiring_rules 段 |
| **变换逻辑复用算子** | 怎么连接 = connectors 已登记的五种算子 | ops/ 目录 |
| **新增连接 = 改配置** | 不创建新文件 | 加一条 wiring_rule |

#### 2.2 算子登记制度

所有接线操作必须使用 **已在 `_GROUP_OPERATOR` 中登记的五种算子**，不得临时创建新的接线逻辑：

```python
# src/common/L2_0_tools/connectors/group_loader.py
_GROUP_OPERATOR: Dict[str, Callable] = {
    "transform":      encode_instances,    # [ops/encode.py]
    "fuse":           fuse_mean,           # [ops/fuse.py]
    "invoke":         invoke_component,    # [ops/invoke.py]
    "invoke_chain":   invoke_chain,        # [ops/invoke.py]
    "registry":       invoke_component,    # [复用 invoke]
}
```

---

## 第二部分：五种算子详解

### 3. 算子体系总览

| 算子 | 组名 | 实现文件 | 核心功能 | 适用场景 |
|------|------|---------|---------|---------|
| `encode_instances` | transform | `ops/encode.py` | 遍历组件 → 调用 encode/forward → 标准化张量 | 编码层（视觉/音频/SNN） |
| `fuse_mean` / `fuse_weighted` | fuse | `ops/fuse.py` | 多输入向量取平均/加权融合 | 多模态融合、注意力汇聚 |
| `invoke_component` | invoke | `ops/invoke.py` | 按名称查找组件 → 调指定方法 → 异常回退 | 单组件调用（杏仁核/小脑） |
| `invoke_chain` | invoke_chain | `ops/invoke.py` | 按链式顺序调用多个组件 | 流水线、bootstrap |
| `invoke_component` (复用) | registry | `ops/invoke.py` | 动态查找 + 调用（同 invoke） | 注册表、loader、exporter |

---

### 4. transform：编码/变换算子

**文件**：[src/common/L2_0_tools/connectors/ops/encode.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/connectors/ops/encode.py)

**通用模式**（从 `_run_encoding_stage` 提取）：

```
遍历 instances → 调用 encode() 或 forward() → detach → numpy → flatten → 截断/填充到 dim
```

**核心代码**：

```python
def encode_instances(
    instances: Dict[str, Any],   # {组件名: 组件实例}
    state: Dict[str, Any],       # 当前状态（含原始输入）
    dim: int = 64,               # 输出向量维度
    fallback_noise: float = 0.01,# 异常回退噪声
) -> Dict[str, Any]:
    for name, inst in instances.items():
        raw = state.get(name)    # 从状态获取原始输入
        if hasattr(inst, "encode"):
            feat = inst.encode(raw)
        elif hasattr(inst, "forward"):
            feat = inst.forward(raw)
        # 张量标准化
        arr = feat.detach().cpu().numpy().flatten()[:dim]
        encoded[name] = arr
    return {"encoded": encoded, "encoded_count": len(encoded)}
```

**使用示例**（YAML）：

```yaml
wiring_rules:
  - id: encoding_to_fusion
    source: encoding_cortex          # 源：编码皮层（脑区 3）
    target: multimodal_association   # 目标：多模态融合（脑区 7）
    via: transform                    # 算子：编码变换
    priority: 10
```

**执行流程**：
1. `WiringGroupLoader.wire()` 解析 `via: transform`
2. 调用 `encode_instances(instances=source组件的实例, state=runtime_state)`
3. 每个组件自动调用 `.encode()` 或 `.forward()`
4. 输出标准化的 embedding 张量字典

---

### 5. fuse：融合算子

**文件**：[src/common/L2_0_tools/connectors/ops/fuse.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/connectors/ops/fuse.py)

**通用模式**（从 `_run_fusion_stage` 提取）：

```
多输入向量 → flatten → padding → stack → 均值/加权 → 单一融合向量
```

**两个变体**：

| 变体 | 函数 | 说明 |
|------|------|------|
| 均值融合 | `fuse_mean(vectors)` | 所有输入向量等权堆叠取平均 |
| 加权融合 | `fuse_weighted(vectors, weights)` | 按权重字典加权求和 |

**核心代码（fuse_mean）**：

```python
def fuse_mean(vectors, dim=64, fallback_noise=0.01):
    # 1. 收集所有有效向量
    valid = [np.asarray(v).flatten()[:dim] for v in vectors]
    # 2. 补齐到最大长度
    max_len = max(len(v) for v in valid)
    padded = [np.pad(v, (0, max_len - len(v))) for v in valid]
    # 3. 堆叠取平均
    fused = np.mean(np.stack(padded), axis=0)
    return {"fused": fused, "fused_dim": fused.shape[0]}
```

**使用示例**（YAML）：

```yaml
wiring_rules:
  - id: multisensory_fusion
    source: [sensory_input, encoding_cortex]  # 多源
    target: matrix_core                        # 目标：认知矩阵
    via: fuse                                   # 算子：融合
    priority: 20
```

**执行流程**：
1. `WiringGroupLoader.wire()` 收集 source 各组的编码输出
2. 提取 `state["encoded"]` 中的向量字典
3. 调用 `fuse_mean(vectors=list(state["encoded"].values()))`
4. 返回单一融合向量 → 存入 `state["fused"]`

---

### 6. invoke：单组件调用算子

**文件**：[src/common/L2_0_tools/connectors/ops/invoke.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/connectors/ops/invoke.py)

**通用模式**（从 `_run_amygdala_stage` / `_run_cerebellum_stage` / `_run_sleep_stage` 提取）：

```
按名称查找组件 → 检查方法存在 → 调用 → 结果写入 state → 异常回退
```

**核心代码**：

```python
def invoke_component(instances, name, method, args=None, kwargs=None,
                     fallback_result=None, state_key=None, state=None):
    inst = instances.get(name)
    if inst is None:
        return {"ok": False, "error": f"组件 {name} 未找到"}
    if not hasattr(inst, method):
        return {"ok": False, "error": f"组件 {name} 无方法 {method}"}
    result = getattr(inst, method)(*args, **kwargs)
    if state is not None and state_key:
        state[state_key] = result         # 结果回写 state
    return {"result": result, "ok": True}
```

**使用示例**（YAML）：

```yaml
wiring_rules:
  - id: amygdala_evaluation
    source: sensory_input                 # 感觉输入
    target: amygdala_system               # 杏仁核（脑区 19）
    via: invoke                            # 算子：调用
    intent: "快速情感评估（~250ms）"
    priority: 5                           # 最高优先级（最先执行）
```

**执行流程**：
1. `WiringGroupLoader.wire()` 解析 `via: invoke`
2. 在 source 组 instances 中查找 amygdala_emotion_module
3. 调用 `inst.evaluate(input_tensor)` → 返回 VAD 三维情感向量
4. 结果写入 `state["emotion"]` → 后续阶段可用

**与 transform 的关键区别**：
- **transform**：对一组组件逐一遍历编码（批量操作）
- **invoke**：对单一组件调用指定方法（精确操作）

---

### 7. invoke_chain：链式调用算子

**文件**：[src/common/L2_0_tools/connectors/ops/invoke.py#L78-L122](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/connectors/ops/invoke.py#L78-L122)

**通用模式**：

```
按链式顺序 → 逐个 invoke_component → 结果收集 → 错误收集
```

**核心代码**：

```python
def invoke_chain(instances, chain, state=None):
    for step in chain:
        name = step["name"]          # 组件名
        method = step["method"]      # 方法名
        args = step.get("args", [])
        kwargs = step.get("kwargs", {})
        state_key = step.get("state_key")      # 结果写入 state 的键
        fallback = step.get("fallback")
        ret = invoke_component(instances, name, method,
                               args, kwargs, fallback, state_key, state)
        results.append(ret["result"])
    return {"results": results, "ok_count": ok_count, "errors": errors}
```

**使用示例**（YAML）：

```yaml
wiring_rules:
  - id: language_pipeline
    source: language_system               # 语言系统（脑区 13，7 个组件）
    target: output_formatter
    via: invoke_chain                      # 算子：链式调用
    chain:
      - name: self_assembling_model       # 步骤 1：语言理解
        method: encode
        state_key: language_encoded
      - name: cognitive_language_generator # 步骤 2：语言生成
        method: generate
        args: ["{{ language_encoded }}"]   # 模板引用上一步结果
        state_key: generated_text
      - name: hermes_transformer          # 步骤 3：后处理
        method: postprocess
        kwargs: {max_length: 512}
```

**适用场景**：
- **Pipeline**：感知编码 → 认知推理 → 语言生成
- **Bootstrap**：12 步启动序列（可替换为配置驱动的 invoke_chain）
- **多阶段处理**：需要前一步的输出作为后一步的输入

---

### 8. registry：注册表算子

**映射关系**（在 `wiring_groups.yaml` 的 `operator_map` 中定义）：

```yaml
operator_map:
  registry:
    operator: "common.L2_0_tools.connectors.invoke_component"  # 复用 invoke
    covers: [registry, loader, exporter, compat]
```

**为什么注册表复用 invoke**：
- `registry` 的核心操作是"按名称查找 + 调用"——这正是 `invoke_component` 的功能
- 区别在于 registry 的 `instances` 字典来自 `CognitiveComponentRegistry` 而非普通组件实例
- registry 需要额外的 `list_all()` / `list_by_role()` 查询——这些属于 registry 自身的方法，不需要走接线

**使用示例**（YAML）：

```yaml
wiring_rules:
  - id: load_component_registry
    source: [cognitive_matrix_assembly.yaml]
    target: DynamicBrainAssembler
    via: registry                        # 算子：注册表查找
    intent: "从 YAML 加载所有 129 个组件的声明"
    priority: 1                          # 最高优先级（最先执行）
```

**执行流程**（在 `DynamicBrainAssembler` 中）：
1. `CognitiveComponentRegistry` 从 `cognitive_matrix_assembly.yaml` 加载 129 个组件声明
2. `registry` 算子（即 `invoke_component`）按组件名懒加载实例
3. 返回的实例存入 `state`，后续 invoke 算子可直接使用

---

## 第三部分：配置驱动体系

### 9. wiring_groups.yaml 结构

**文件**：[configs/wiring/wiring_groups.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/wiring/wiring_groups.yaml)

**五大核心段**：

```yaml
# ═══════════════════════════════════════════════════════════
# 第一部分：算子映射表（operator_map）
# ═══════════════════════════════════════════════════════════
operator_map:
  transform:
    operator: "common.L2_0_tools.connectors.encode_instances"
    covers: [encode, decode, project, calibrate]
  fuse:
    operator: "common.L2_0_tools.connectors.fuse_mean"
    covers: [fusion, align, gate]
  invoke:
    operator: "common.L2_0_tools.connectors.invoke_component"
    covers: [manager, orchestrator, coordinator, dispatcher, ...]
  invoke_chain:
    operator: "common.L2_0_tools.connectors.invoke_chain"
    covers: [pipeline, bootstrap]
  registry:
    operator: "common.L2_0_tools.connectors.invoke_component"
    covers: [registry, loader, exporter, compat]

# ═══════════════════════════════════════════════════════════
# 第二部分：九维分组定义
# ═══════════════════════════════════════════════════════════
functional_groups:
  perception_core:
    chinese: "感知核心"
    brain_analogy: "感觉皮层"
    domains: [visual, auditory, tactile]
    members: [vision_encoder, audio_encoder, touch_encoder]
    default_operator: invoke

  cognition_core:
    chinese: "认知核心"
    brain_analogy: "前额叶+海马"
    members: [cognitive_matrix_core, reasoning_engine, working_memory_buffer]
    default_operator: invoke

  knowledge_core:
    chinese: "知识核心"
    members: [graph_engine, episodic_memory, concept_hardening_engine]

# ... 其他六维分组（service/module/algorithm/component/business/system/definition/tool）

# ═══════════════════════════════════════════════════════════
# 第三部分：接线规则（wiring_rules）
# ═══════════════════════════════════════════════════════════
wiring_rules:
  - id: perception_to_knowledge
    source: perception_service
    target: knowledge_service
    via: transform
    intent: "感知结果写入知识库"
    priority: 10

  - id: cognition_to_execution
    source: cognition_core
    target: execution_service
    via: invoke_chain
    intent: "认知决策转化为执行动作"
    priority: 30

# ═══════════════════════════════════════════════════════════
# 第四部分：组合组（composition_groups）
# ═══════════════════════════════════════════════════════════
composition_groups:
  cognitive_capability:
    description: "认知能力组合包"
    combines:
      - group: perception_core
      - composition: knowledge_capability     # 支持嵌套
      - group: attention_gating

  execution_capability:
    description: "执行能力组合包"
    combines:
      - group: motor_system
      - integration: action_executor

# ═══════════════════════════════════════════════════════════
# 第五部分：下沉声明（sinking_declarations）
# ═══════════════════════════════════════════════════════════
sinking_declarations:
  - abstract_name: "连接治理"
    candidates:
      - file: "src/common/L2_0_tools/connectors/group_loader.py"
        path_component: "WiringGroupLoader"
        status: done
      - file: "src/common/connections/old_bridge.py <!-- 死路径治理核查 -->"
        path_component: "OldBridge"
        status: pending      # 待迁移到 wiring_groups
```

<!-- 历史路径 2026-08-17 死路径治理核查：src/common/connections/old_bridge.py <!-- 死路径治理核查 --> 与 legacy_adapter.py 整组蓝图无对应实现（connections/ 目录已废弃） -->

---

### 10. 九维分组体系

> **核心理念**：同一个组件在不同维度下属于不同分组。接线规则可以引用任意维度的组名。

| 维度 | 配置键 | 层级 | 含义 | 示例 |
|------|--------|:----:|------|------|
| **功能组** | `functional_groups` | L5 | 按认知功能聚合 | perception_core → 视觉+音频+触觉编码器 |
| **服务组** | `service_groups` | L5 | 按业务服务聚合 | knowledge_service → 知识检索+记忆+固化 |
| **模块组** | `module_groups` | L0 | 按算子类型聚合 | encoders → 所有用 transform 的组件 |
| **算法组** | `algorithm_groups` | L4 | 按算法类型聚合 | attention → 四头注意力+模块化注意力 |
| **组件组** | `component_groups` | L4 | 按组件角色聚合 | processors → hilbert_consciousness + feedback_learning |
| **业务组** | `business_groups` | L4 | 按业务流程聚合 | perception_pipeline → 视觉→编码→融合 |
| **系统组** | `system_groups` | L6 | 按 C4 子系统聚合 | tianwang_system → 网络感知+信息采集 |
| **定义组** | `definition_groups` | L1 | 按类型定义聚合 | precision_types → FP16/INT8/INT4 精度枚举 |
| **工具组** | `tool_groups` | L2 | 按工具函数聚合 | optimizers → LaptopOptimizer + DistillationTrainer |

**九维交叉查询**：

```python
from common.L2_0_tools.connectors.group_loader import get_wiring_group_loader

loader = get_wiring_group_loader()

# 查某个组件属于哪些分组
groups = loader.find_group_by_member("vision_encoder")
# → [("functional_groups", "perception_core"),
#    ("module_groups", "encoders"),
#    ("business_groups", "perception_pipeline")]

# 按维度列出所有分组
loader.list_groups("service_groups")
# → ["knowledge_service", "security_service", "execution_service", ...]
```

---

### 11. 接线规则定义规范

**每条 wiring_rule 的必填/可选字段**：

| 字段 | 必填 | 类型 | 说明 |
|------|:----:|------|------|
| `id` | ✅ | string | 唯一标识，命名规范：`{source}_to_{target}` |
| `source` | ✅ | string \| list | 源组名（功能组/服务组/组合组） |
| `target` | ✅ | string \| list | 目标组名 |
| `via` | ✅ | string | 算子组名：`transform` / `fuse` / `invoke` / `invoke_chain` / `registry` |
| `intent` | ❌ | string | 接线意图说明 |
| `priority` | ❌ | int | 优先级（越小越先执行，默认 50） |

**接线规则自洽性校验**（`WiringGroupLoader.validate()`）：

```python
# 校验内容：
# 1. 规则的 source 是否存在于任何分组中（功能组/服务组/组合组）
# 2. 规则的 target 是否存在于任何分组中
# 3. 规则的 via 算子是否已在 _GROUP_OPERATOR 登记
loader = get_wiring_group_loader()
result = loader.validate()
# {
#   "ok": True,
#   "functional_groups": 3,
#   "module_groups": 5,
#   "wiring_rules": 15,
#   "errors": []
# }
```

---

### 12. 组合组与下沉声明

#### 12.1 组合组（composition_groups）

**作用**：将多个功能组/服务组打包为一个"能力包"，接线规则可直接引用组合组名。

```yaml
composition_groups:
  cognitive_capability:
    description: "认知能力组合包"
    combines:
      - group: perception_core            # 感知核心
      - composition: knowledge_capability  # 嵌套组合组
      - group: attention_gating           # 注意力门控
      - group: matrix_core                # 认知矩阵
```

**递归展开**：

```python
# expand_composition 递归展开为原子成员
loader = get_wiring_group_loader()
members = loader.expand_composition("cognitive_capability")
# [
#   {"type": "group", "name": "perception_core"},
#   {"type": "group", "name": "attention_gating"},
#   {"type": "group", "name": "matrix_core"},
#   ...  # knowledge_capability 内层也递归展开
# ]
```

**接线规则引用组合组**：

```yaml
wiring_rules:
  - id: cognitive_capability_to_action
    source: cognitive_capability       # 引用组合组而非单个功能组
    target: execution_capability
    via: invoke_chain
    intent: "认知→执行全链路"
```

#### 12.2 下沉声明（sinking_declarations）

**作用**：跟踪硬编码接线文件的迁移进度。每个 "pending" 的文件需要迁移到 wiring_groups 的配置驱动模式。

```yaml
sinking_declarations:
  - abstract_name: "连接治理"
    candidates:
      - file: "src/common/L2_0_tools/connectors/group_loader.py"
        path_component: "WiringGroupLoader"
        status: done          # ✅ 已迁移
      - file: "src/common/connections/old_bridge.py <!-- 死路径治理核查 -->"
        path_component: "OldBridge"
        status: pending       # 🔄 待迁移
      - file: "src/common/connections/legacy_adapter.py <!-- 死路径治理核查 -->"
        path_component: "LegacyAdapter"
        status: skip          # ⏭ 已废弃（不再使用）
```

**统计查询**：

```python
loader = get_wiring_group_loader()
stats = loader.get_sinking_stats()
# {"done": 12, "pending": 8, "skip": 3}
```

---

## 第四部分：代码架构与执行流程

### 13. 代码架构总览

```
configs/wiring/wiring_groups.yaml          ← 接线规则（WHO→WHO，用哪个算子）
configs/cognitive_matrix_assembly.yaml     ← 组件声明（22 脑区 / 129 组件）
        │ 加载                           │ 加载
        ↓                                ↓
WiringGroupLoader                         CognitiveComponentRegistry
(src/common/L2_0_tools/                   (src/whole_brain/assembler/
 connectors/group_loader.py)               registry.py)
        │                                │
        │  wire()                        │  create_instance()
        │  validate()                    │  list_invoke_by_stage()
        │  smart_route()                 │  get_component()
        │                                │
        └────────────┬───────────────────┘
                     ↓
        DynamicBrainAssembler
        (src/whole_brain/assembler/dynamic.py)
                     │
        ┌────────────┼────────────┐
        ↓            ↓            ↓
   transform     fuse        invoke / invoke_chain / registry
   (encode.py)  (fuse.py)   (invoke.py)
        │            │            │
        └────────────┴────────────┘
                     ↓
              WB-CCM（装配完成）
```

**各层职责**：

| 层级 | 组件 | 职责 |
|------|------|------|
| **配置层** | `wiring_groups.yaml` | 声明接线规则（不改代码） |
| **加载层** | `WiringGroupLoader` | 解析 YAML → WiringRule 数据类 + 算子查找 |
| **装配层** | `DynamicBrainAssembler` | 按接线规则组装 129 个组件 |
| **算子层** | `ops/{encode, fuse, invoke}.py` | 通用变换逻辑（五选一） |
| **结果层** | `WB-CCM` | 22 脑区 / 129 组件协同工作 |

---

### 14. 接线规则执行流程

**单条规则的完整执行链路**（以 `perception_to_knowledge` 为例）：

```
1. 加载阶段
   ┌─────────────────────────────────────────────────────┐
   │ WiringGroupLoader.load()                             │
   │   ├─ 读取 wiring_groups.yaml                         │
   │   ├─ 解析功能组 perception_service, knowledge_service│
   │   ├─ 解析接线规则 perception_to_knowledge             │
   │   │   source: perception_service                     │
   │   │   target: knowledge_service                      │
   │   │   via: transform                                  │
   │   └─ 检查 via=transform → encode_instances 已登记     │
   └─────────────────────────────────────────────────────┘

2. 校验阶段
   ┌─────────────────────────────────────────────────────┐
   │ WiringGroupLoader.validate()                         │
   │   ├─ source "perception_service" 是否在功能组/服务组中？✅│
   │   ├─ target "knowledge_service" 是否在功能组/服务组中？ ✅│
   │   └─ via "transform" 是否有对应算子？                ✅ │
   └─────────────────────────────────────────────────────┘

3. 执行阶段
   ┌─────────────────────────────────────────────────────┐
   │ WiringGroupLoader.wire("perception_to_knowledge",    │
   │   source_instances={vision: VisionEnc(), audio: AudioEnc()}, │
   │   state={vision: raw_image, audio: raw_audio})       │
   │                                                        │
   │   via=transform → 调用 encode_instances()              │
   │     ├─ 遍历 source_instances                           │
   │     ├─ vision_encoder.encode(raw_image) → (256,) array │
   │     ├─ audio_encoder.encode(raw_audio) → (256,) array  │
   │     └─ encoded: {vision: (256,), audio: (256,)}        │
   │                                                        │
   │   返回：{"ok": True, "result": {"encoded": {...}},     │
   │          "targets": ["knowledge_service"]}              │
   └─────────────────────────────────────────────────────┘
```

**算子分发逻辑**（`wire()` 方法的核心）：

```python
# src/common/L2_0_tools/connectors/group_loader.py L211-L226
def wire(self, rule_id, source_instances=None, state=None, **kwargs):
    rule = self._wiring_rules.get(rule_id)
    op = self.resolve_operator(rule.via)    # via → 函调

    if rule.via == "transform":
        result = op(instances=src, state=st, **kwargs)
    elif rule.via == "fuse":
        vectors = kwargs.pop("vectors", list(st.get("encoded", {}).values()))
        result = op(vectors=vectors, **kwargs)
    elif rule.via in ("invoke", "registry"):
        method = kwargs.pop("method", "run")
        name = kwargs.pop("name", next(iter(src), ""))
        result = op(src, name, method, state=st, **kwargs)
    elif rule.via == "invoke_chain":
        chain = kwargs.pop("chain", [])
        result = op(src, chain, state=st)
```

---

### 15. 智能路由与金字塔方向校验

#### 15.1 智能路由（smart_route）

**适用场景**：当源和目标不在同一维度时，自动推断最优接线路径。

```python
# 从不属于任何现有分组的 component 路由到目标分组
loader = get_wiring_group_loader()
rule = loader.smart_route(
    source="new_component",               # 源：新组件（未在任何分组中）
    target_group_type="service_groups",   # 目标维度：服务组
    target_group_name="knowledge_service",# 目标组：知识服务
    intent="新组件接入知识服务"
)
# 自动生成：
# WiringRule(
#   id="route_new_component_to_knowledge_service",
#   source="new_component",
#   target="knowledge_service",
#   via="invoke",                          # 继承目标组的 default_operator
#   priority=50
# )
```

#### 15.2 金字塔方向校验（validate_pyramid_direction）

**设计初衷**：接线只能从上层流向同层或下层（L6→L5→L4→L3→L2→L1），**禁止从下层流向上层**。

```python
def get_pyramid_layer(self, group_type, group_name):
    group = self.get_group(group_type, group_name)
    return group.get("pyramid_layer", 0)   # 默认 0
```

**⚠️ 已知缺陷（v1.0.0）**：此校验**当前不生效**。原因如下：

| 层级推断方式 | 是否被校验使用 | 实际结果 |
|------------|:---:|------|
| `get_pyramid_layer()` — 读 YAML 的 `pyramid_layer` 字段 | ✅ 使用 | 默认返回 0——因为 YAML 中几乎无人显式设置 `pyramid_layer` |
| `get_layer_by_member()` — 从成员路径 `common.L{1-6}_` 前缀推断 | ❌ 未使用 | 能准确推断但**被校验忽略** |

由于所有分组的 `pyramid_layer` 都是默认值 0，校验逻辑 `source_layer < target_layer`（即 `0 < 0`）永远为 false，**不会报任何错**。

**根本原因**：九维分组体系（functional_groups / service_groups / tool_groups 等）**在设计上不包含金字塔层级信息**。同一个组件可以在不同维度下有不同的"层级"含义（例如 `encoders` 模块组的成员路径是 L4，但 `encoders` 工具组的成员路径可能是 L2），用组的层级去校验方向，本身就是错位的。

#### 15.3 改进方案：从"自动推断"改为"声明式方向"

> ⚠️ **待实现**（v1.1.0 目标）

**方案**：不在分组上附加层级信息，而是在每条 wiring_rule 上**显式声明方向**。

**新增字段**（wiring_rule）：

```yaml
wiring_rules:
  - id: encoders_to_tiandao
    source: encoders                    # module_groups 成员（L4 路径）
    target: tiandao_system              # system_groups 成员（L6 路径）
    via: invoke
    intent: "L4 编码器模块向上报告给 L6 天道系统"
    priority: 40
    pyramid_direction: up               # ← 新增：显式声明方向
    pyramid_rationale: "L4 编码器需要向上游 C4 系统注册自己——这不是违反架构，而是注册/报告类调用的正常方向"
```

**字段定义**：

| 值 | 含义 | 校验规则 |
|----|------|---------|
| `down` | 上层→下层（默认、最常见的架构方向） | 无需解释 |
| `same` | 同层互调 | 无需解释 |
| `up` | 下层→上层 | **必须填写 `pyramid_rationale`**（说明为什么向上调用是合理的） |
| `any` | 不限方向（如 tool→tool 工具互调） | `pyramid_rationale` 可选 |

**改进后的校验逻辑**：

```python
def validate_pyramid_direction_v2(self) -> dict:
    """校验接线方向（v2：基于规则的显式声明）"""
    errors = []
    warnings = []

    for rule in self._wiring_rules.values():
        direction = getattr(rule, 'pyramid_direction', 'down')  # 默认向下
        rationale = getattr(rule, 'pyramid_rationale', '')

        if direction == 'up' and not rationale:
            errors.append(
                f"规则 {rule.id} 声明了 pyramid_direction: up "
                f"但未提供 pyramid_rationale（为什么向上调用是合理的）"
            )
        elif direction == 'up':
            warnings.append(
                f"规则 {rule.id} 从下层流向上层。理由: {rationale}"
            )

    return {"ok": not errors, "errors": errors, "warnings": warnings}
```

**对比旧方案的改进**：

| 维度 | 旧方案（v1.0） | 新方案（v1.1 目标） |
|------|-------------|-----------------|
| **层级来源** | 从分组的 `pyramid_layer` 字段推断 | 从规则的 `pyramid_direction` 字段声明 |
| **跨维度可靠性** | ❌ 不可靠——九维分组没有统一的层级定义 | ✅ 可靠——每条规则自己声明方向 |
| **实际效果** | ❌ 不生效（全返回 0） | ✅ 生效 |
| **向上调用** | ❌ 一律禁止（但不生效） | ✅ 允许，但要求提供理由 |
| **可审计性** | ❌ 无从审计 | ✅ 所有 "向上" 调用都在 YAML 中显式记录 |

#### 15.4 跨维度引用案例（v1.1 新增）

> 以下案例说明为什么"跨维度引用"和"金字塔方向校验"需要声明式字段而非自动推断。

##### 案例 1：encoders 模块组 → tiandao C4 系统（合法向上调用）

```yaml
wiring_rules:
  - id: encoders_to_tiandao
    source: encoders                    # module_groups 成员
    target: tiandao_system              # system_groups 成员
    via: invoke
    intent: "L4 编码器模块向上游 C4 系统注册"
    pyramid_direction: up
    pyramid_rationale: "编码器需要在启动时向天道系统注册能力——注册/报告模式，不违反架构分层"
```

**为什么自动推断会误杀**：`encoders` 在 module_groups 维度下，成员路径是 `common.L4_*`（L4 层）；`tiandao_system` 在 system_groups 维度下，成员路径是 `common.L6_*`（L6 层）。自动推断 → L4→L6 → 报错。但实际上"注册报告"是合理的向上调用。

##### 案例 2：optimizer 工具组 → knowledge_service 服务组（合法工具调用）

```yaml
wiring_rules:
  - id: optimizer_to_knowledge_service
    source: optimizers                   # tool_groups 成员
    target: knowledge_service            # service_groups 成员
    via: invoke
    intent: "量化/剪枝工具操作知识服务中的权重"
    pyramid_direction: up
    pyramid_rationale: "L2 工具层的优化器需要对 L5 服务层的知识服务进行量化——工具操作服务，不是架构调用"
```

##### 案例 3：perception_core 功能组 → vision_encoder 组件（标准向下调用，默认行为）

```yaml
wiring_rules:
  - id: perception_to_vision_encoder
    source: perception_core              # functional_groups 成员（L5）
    target: sensory_input                # module_groups 成员（L3）
    via: invoke
    intent: "感知核心驱动视觉编码器"
    # pyramid_direction 不写，默认 down
```

##### 跨维度引用总结

| 场景 | source 维度 | target 维度 | 方向 | 是否需要 rationale |
|------|----------|----------|:----:|:---:|
| 编码器→C4系统 | module_groups (L4) | system_groups (L6) | up | ✅ 必须 |
| 优化器→服务 | tool_groups (L2) | service_groups (L5) | up | ✅ 必须 |
| 功能组→模块 | functional_groups (L5) | module_groups (L3) | down | 可选 |
| 业务组→业务组 | business_groups (L4) | business_groups (L4) | same | 可选 |
| 工具组→工具层 | tool_groups (L2) | tool_groups (L2) | any | 可选 |

---

## 第五部分：集成与迁移

### 16. DynamicBrainAssembler 集成

**当前集成方式**（`dynamic.py`）：

```python
# src/whole_brain/assembler/dynamic.py L25-L30
from common.L2_0_tools.connectors import (
    encode_instances,     # _run_encoding_stage 使用
    fuse_mean,            # _run_fusion_stage 使用
    invoke_component,     # _run_amygdala_stage / cerebellum / sleep 使用
)
```

| DBA 阶段 | 使用的算子 | 说明 |
|----------|----------|------|
| `_run_encoding_stage` | `encode_instances` | 感觉输入组件的编码 |
| `_run_fusion_stage` | `fuse_mean` | 多模态特征融合 |
| `_run_amygdala_stage` | `invoke_component` | 杏仁核情感评估 |
| `_run_cerebellum_stage` | `invoke_component` | 小脑时序修正 |
| `_run_sleep_stage` | `invoke_component` | 睡眠巩固 |
| `_run_configured_invokes` | (通用 fallback) | 其他未登记阶段的自动 invoke |

**理想架构**（待实现）：

```python
# 未来的装配方式：DBA 完全委托给 WiringGroupLoader
from common.L2_0_tools.connectors import get_wiring_group_loader

class DynamicBrainAssembler:
    def __init__(self, config_path):
        self._wiring = get_wiring_group_loader()
        self._registry = CognitiveComponentRegistry(config_path)

    def run_stage(self, stage_name: str, state: dict):
        # 1. 查找这个阶段对应的接线规则
        rule = self._wiring.find_rule_by_stage(stage_name)

        # 2. 根据接线规则获取源组件实例
        source_instances = self._registry.get_instances_for_group(rule.source)

        # 3. 执行接线
        return self._wiring.wire(rule.id, source_instances=source_instances, state=state)
```

**当前差距**：
- ✅ DBA 已使用 connectors 的通用算子（encode/fuse/invoke）
- ❌ DBA 尚未通过 `WiringGroupLoader.wire()` 驱动（直接调用算子）
- ❌ DBA 的阶段处理器表（`_stage_handlers`）尚未与 wiring_groups 的规则建立映射

---

### 17. bootstrap.py 硬编码 → wiring_groups 迁移路线

#### 17.1 当前状态

**文件**：[src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py)

**硬编码统计**：约 **35 个 try/except 初始化块**，分布如下：

| 脑区编号 | 组件数 | 硬编码行号范围 |
|:------:|:-----:|-------------|
| 1 matrix_core | 2 | L609-L633（双需求认知矩阵） |
| 2 sensory_input | 3 | L435-L480（感觉编码器 ×3） |
| 3 encoding_cortex | 2 | L567-L582（JEPA + 多模态融合） |
| 4 attention_gating | 1 | L548-L554（四头注意力） |
| 5 matrix_processors | 2 | L363-L421（意识空间 + 桥接） |
| 6 world_model_system | 1 | L592-L598（世界模型工厂） |
| 7 multimodal_association | 1 | L557-L565（通用子空间） |
| 8 executive_control | 1 | L495-L504（配置集成器） |
| 9 neuron_foundation | 4 | L707-L736（LIF/AdaptiveLIF/STDP/Pulse） |
| 10 liquid_state_system | 4 | L739-L769（水平/垂直/协调/认知桥接） |
| 11 brain_fluid_orchestrator | 1 | L600-L607（SNN 脑液编排） |
| 13 language_system | 3 | L189-L341（权重注入 + 检查点恢复） |
| 14 motor_system | 1 | L691-L703（运动皮层） |
| 15 reinforcement_system | 1 | L673-L680（多巴胺） |
| 16 knowledge_memory_system | 2 | L653-L670（海马体） |
| 18 decision_system | 1 | L838-L845（Godel 自指） |
| 19 amygdala_system | 1 | L773-L796（杏仁核/小脑/睡眠） |
| 20 cerebellum_system | 1 | L773-L796（同上） |
| 21 sleep_system | 1 | L773-L796（同上） |
| 其他辅助组件 | 7 | L424-L643（好奇心/环境感知/丘脑/基底节/梦境等） |

#### 17.2 迁移策略：三步走

**第一步：提取接线规则（不改 bootstrap.py）**

为每个 try/except 块在 `wiring_groups.yaml` 中添加一条 wiring_rule：

```yaml
# 示例：迁移 bootstrap.py L435-L480（感觉编码器 ×3）
wiring_rules:
  - id: bootstrap_sensory_input
    source: bootstrap_initiator
    target: sensory_input
    via: invoke_chain                      # 链式调用三个编码器
    intent: "bootstrap 感觉输入初始化（替代 3 个 try/except 块）"
    priority: 1
    chain:
      - name: vision_encoder               # → L435-L444
        method: "VisionEncoder.__init__"
        kwargs: {dim: 256}
        state_key: vision_encoder
      - name: audio_encoder                # → L467-L480
        method: "AudioEncoder.__init__"
        kwargs: {dim: 256}
        state_key: audio_encoder
      - name: touch_encoder                # → L447-L465
        method: "TouchEncoder.__init__"
        kwargs: {dim: 256}
        state_key: touch_encoder
```

**第二步：创建 bootstrap 适配器**

```python
# src/common/L2_0_tools/connectors/bootstrap_adapter.py（新文件）
class BootstrapWiringAdapter:
    """将 bootstrap.py 的初始化块适配为 wiring_groups 兼容格式"""

    def adapt_try_except_to_chain(self, rule_id: str) -> dict:
        """把一个 try/except 块转换为 invoke_chain 步骤"""
        loader = get_wiring_group_loader()
        rule = loader.list_wiring_rules().get(rule_id)
        # chain 中每步都是 {name, method, kwargs, state_key}
        return rule.metadata.get("chain", [])

    def wire_bootstrap_stage(self, rule_id: str, state: dict):
        """执行一条 bootstrap 接线规则"""
        loader = get_wiring_group_loader()
        registry = CognitiveComponentRegistry()

        source_instances = {}  # bootstrap 中组件由 registry 懒加载
        return loader.wire(rule_id, source_instances=source_instances, state=state)
```

**第三步：替换 bootstrap.py 的 try/except**

```python
# bootstrap.py 改造前（v2.0）：
try:
    from common.L4_1_models.vision.encoder import VisionEncoder
    self.vision_encoder = VisionEncoder(dim=256)
except:
    self.vision_encoder = None

# bootstrap.py 改造后（v3.0 目标）：
from common.L2_0_tools.connectors import get_wiring_group_loader

loader = get_wiring_group_loader()
result = loader.wire(
    "bootstrap_sensory_input",
    state={"dim": 256, "bootstrap_stage": "sensory"}
)
self.vision_encoder = result["result"]["vision_encoder"]
self.audio_encoder = result["result"]["audio_encoder"]
```

#### 17.3 迁移优先级

| 优先级 | 脑区 | 硬编码块数 | 迁移难度 | 说明 |
|:------:|------|:--------:|:------:|------|
| **P0** | 9 neuron_foundation | 4 | 低 | LIF/STDP 是配置驱动模板 |
| **P0** | 10 liquid_state_system | 4 | 低 | 水平/垂直/协调模式相同 |
| **P1** | 2 sensory_input | 3 | 低 | 视觉/音频/触觉编码器模式相同 |
| **P1** | 19/20/21 杏仁核/小脑/睡眠 | 3 | 中 | 单组件调用 → invoke 算子 |
| **P1** | 13 language_system | 3 | 高 | 权重注入 + 检查点恢复涉及复杂状态 |
| **P2** | 其他辅助组件 | ~18 | 中 | 单一组件调用为主 |

---

### 18. 与 ALG 系统的关系

> 本节明确接线编排系统（wiring）与算法优化系统（ALG）的区别与协作关系。

#### 18.1 关键区别

| 维度 | 接线编排系统（wiring） | ALG 系列（算法优化） |
|------|----------------------|---------------------|
| **解决什么问题** | 组件之间怎么连接、数据怎么流动 | 模型怎么训练、怎么压缩 |
| **配置文件** | `configs/model/wiring/wiring_groups.yaml` | `configs/services/training/unified/unified_training.yaml`（quantization 段） |
| **代码位置** | `src/common/L2_0_tools/connectors/` | `src/common/L2_0_tools/optimizer/` + `tools/distill_run.py` |
| **核心类** | `WiringGroupLoader` | `LaptopOptimizer` / `DistillationTrainer` / `BootstrapMixin._auto_quantize()` |
| **操作对象** | 组件实例的调用关系（调用图） | 组件权重的数值（张量） |
| **五种操作** | `transform` / `fuse` / `invoke` / `invoke_chain` / `registry` | `train` / `quantize` / `distill` / `prune` / `merge` |
| **属于哪一层** | 工具层（L2）→ 服务于装配 | 工具层（L2）→ 服务于训练 |

#### 18.2 协作关系

```
            wiring_groups.yaml                    unified_training.yaml
                  │                                       │
                  │ (定义接线)                             │ (定义训练)
                  ↓                                       ↓
        WiringGroupLoader.wire()                 ALG-2: LaptopOptimizer.quantize()
                  │                                       │
                  │ (装配组件)                             │ (压缩权重)
                  ↓                                       ↓
          ┌──────────────────────────────────────────────────┐
          │            WB-CCM（全脑模型）                     │
          │  129 个组件已接线完毕                             │
          │                                                  │
          │  ┌─────┐  ┌─────┐  ┌─────┐  ┌─────┐             │
          │  │视觉 │  │音频 │  │矩阵 │  │语言 │ ...         │
          │  │编码 │→ │编码 │→ │核心 │→ │生成 │             │
          │  └─────┘  └─────┘  └─────┘  └─────┘             │
          │      ↑ 接线编排定义了这些箭头                      │
          └──────────────────────────────────────────────────┘
                  │                                       │
                  │ ALG-1：训练接线后的 LIF/STDP            │
                  │ ALG-2：量化接线后的全脑权重              │
                  │ ALG-3：蒸馏接线后的全脑模型              │
                  ↓                                       ↓
             模型产出（已训练/已量化/已蒸馏的权重）
```

**一句话总结**：
- **接线编排系统 = 定义"谁调用谁"**（装配层面）
- **ALG 系列 = 定义"怎么训练/压缩"**（训练层面）
- 接线跑完后得到 WB-CCM，ALG 在 WB-CCM 上执行训练/量化/蒸馏

---

## 附录

### A. 相关文件索引

| 文件 | 路径 | 状态 |
|------|------|------|
| **本文档** | `docs/design/WIRING_ORCHESTRATION_SYSTEM.md` | ✅ v1.0.0 |
| 接线配置文件 | `configs/model/wiring/wiring_groups.yaml` | ✅ 核心 |
| 接线组加载器 | `src/common/L2_0_tools/connectors/group_loader.py` | ✅ 核心 |
| 编码算子 | `src/common/L2_0_tools/connectors/ops/encode.py` | ✅ 已实现 |
| 融合算子 | `src/common/L2_0_tools/connectors/ops/fuse.py` | ✅ 已实现 |
| 调用算子 | `src/common/L2_0_tools/connectors/ops/invoke.py` | ✅ 已实现 |
| 工具集成加载器 | `src/common/L2_0_tools/connectors/tool_integration.py` | ✅ 已实现 |
| 接线冲突检测 | `scripts/detect_wiring_conflicts.py` | ✅ 脚本 |
| AB 轨分类 | `scripts/classify_wiring_ab.py` | ✅ 脚本 |
| L4 接线提取 | `scripts/extract_l4_wiring.py` | ✅ 脚本 |
| 接线图生成 | `scripts/_gen_wiring_diagrams.py` | ✅ 脚本 |
| 动态装配器 | `src/whole_brain/assembler/dynamic.py` | ⚠️ 部分集成 |
| 组件注册表 | `src/whole_brain/assembler/registry.py` | ✅ 组件声明 |
| Bootstrap | `src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py` | ⚠️ ~35 硬编码待迁移 |
| ALG 量化 | `configs/services/training/unified/unified_training.yaml` | ✅ 独立体系 |
| ALG 蒸馏 | `tools/distill_run.py` | ✅ 独立体系 |

### B. 术语表

| 术语 | 英文 | 定义 |
|------|------|------|
| 接线编排 | Wiring Orchestration | 用 YAML 声明"谁连接谁 + 用什么算子"，替代硬编码连接文件 |
| 算子 | Operator | 五种通用接线操作：transform / fuse / invoke / invoke_chain / registry |
| 接线规则 | Wiring Rule | wiring_groups.yaml 中的一条 `wiring_rules` 条目 |
| 功能组 | Functional Group | 按认知功能聚合的组件分组（九维之一） |
| 组合组 | Composition Group | 多个功能组/服务组的打包（支持递归展开） |
| 下沉声明 | Sinking Declaration | 跟踪硬编码文件到 wiring_groups 的迁移进度 |
| 智能路由 | Smart Route | 自动推断最优接线路径（源→目标分组） |
| 金字塔方向校验 | Pyramid Direction Validation | 校验接线是否从上层流向下层（禁止逆方向）——v1.0 已知不生效，v1.1 目标改为声明式 |
| 跨维度引用 | Cross-Dimension Reference | wiring_rule 的 source 和 target 属于不同的九维分组维度（如 module_groups→system_groups） |
| 声明式方向 | Declarative Direction | wiring_rule 的 `pyramid_direction` 字段：down / same / up / any（v1.1 新增） |
| 方向理由 | Pyramid Rationale | `pyramid_direction: up` 时必须填写的 `pyramid_rationale` 字段，解释为何允许逆向调用 |

---

**文档结束**

> 本文档是天道系统接线编排的唯一权威规范。任何新增组件之间的连接都应通过 wiring_groups.yaml 声明，不得创建新的 bridge.py / adapter.py 硬编码文件。

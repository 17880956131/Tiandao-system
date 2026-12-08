# 种子世代化叠加硬约束违规诊断与修正案例

> **文档版本**：v1.0.0
> **日期**：2026-07-31
> **状态**：已修正
> **优先级**：P0（硬约束违规，认知梯度被抹平）
> **关联文档**：[COGNITIVE_GRADIENT_FORMATION_CASE.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/archive/tasks_completed/COGNITIVE_GRADIENT_FORMATION_CASE.md)、[INJECTION_UNIFICATION_CASE.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/archive/tasks_completed/INJECTION_UNIFICATION_CASE.md)、[FOUR_LAYER_LANDSCAPE_ANALYSIS.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/FOUR_LAYER_LANDSCAPE_ANALYSIS.md)

---

## 一、问题陈述

### 1.1 事件背景

在执行 Phase 1「预训练种子三版本迭代叠加」时，实现了 `_blend_seed_weights` 方法对三个 Qwen 版本（2.5-0.5B / 3-0.6B / 3.5-0.8B）的权重做"重叠参数加权融合、独有参数保留"的静态融合。

用户指出该实现与项目已有文档记录的机制不符。

### 1.2 核心问题

经搜索发现，项目 [project_memory.md](file:///c:/Users/17880/.trae-cn/memory/projects/-c-Users-17880-Desktop-Tiandao-system/project_memory.md) 中有 **4 条硬约束** 明确禁止这种做法：

| 硬约束行号 | 原文 | 违规情况 |
|---|---|---|
| L24 | "Language model weights must be injected as generational snapshots into CognitiveWeightStack, **not static weighted averages**, to preserve cognitive gradients" | ❌ 实现了静态加权平均 |
| L31 | "Weight injection must **preserve per-generation snapshots instead of merging** to maintain the ability to compute inter-generational cognitive gradients" | ❌ 合并了世代快照 |
| L34 | "Cognitive stack must **push each model generation sequentially** to enable gradient calculation (gen2 - gen1, gen3 - gen2) **rather than averaging all models into one static weight set**" | ❌ 正是 averaging |
| L30 | "Generation order for model snapshots must follow **actual release timeline** (Qwen2.5→Qwen3→Qwen3.5)" | ⚠️ 未按发布时间排序（按配置文件顺序） |

### 1.3 问题本质

`_blend_seed_weights` 方法做的"重叠参数 alpha 加权融合"本质上就是硬约束禁止的 "static weighted averages"——把三个版本的权重平均成一组静态权重，抹平了代际认知差异。

---

## 二、已有正确机制

### 2.1 世代化快照机制（已存在）

**文件**：[pretrained_inject.py#L1407-L1652](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/seeds/pretrained_inject.py#L1407-L1652)

已有实现逻辑：
```
3个分支 → 各自保留权重快照 → 按代际顺序 push 到 CognitiveWeightStack → 计算代际认知梯度
```

而非：
```
3个分支 → 加权平均 → 1组静态权重  ← 这正是错误实现
```

### 2.2 认知梯度的定义（已存在）

**文件**：[COGNITIVE_GRADIENT_FORMATION_CASE.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/archive/tasks_completed/COGNITIVE_GRADIENT_FORMATION_CASE.md)

```
认知梯度 = 相邻世代权重之差：
∇C[n→n+1] = W(gen[n+1]) - W(gen[n])
```

三个关键指标：
| 指标 | 公式 | 含义 |
|---|---|---|
| 梯度范数 | `‖∇C‖₂ = √(Σ‖w_i‖² / N)` | 认知变化强度 |
| 变化参数数 | `count(∇C[i] ≠ 0)` | 有多少参数发生代际变化 |
| 方向余弦 | `cos(∇C₁, ∇C₂)` | 演化方向一致性 |

方向余弦解读：
| 值 | 含义 | 认知演化状态 |
|---|---|---|
| > 0.5 | 线性演化 | 同一方向持续改进（渐进式认知提升） |
| -0.5 ~ 0.5 | 正交变化 | 引入新认知维度（能力扩展而非简单改进） |
| < -0.5 | 振荡回退 | 方向反转（知识遗忘或退化） |

### 2.3 已验证的认知梯度数据

**来源**：[COGNITIVE_GRADIENT_FORMATION_CASE.md#L127-L133](file:///c:/Users/17880/Desktop/Tiandao-system/docs/archive/tasks_completed/COGNITIVE_GRADIENT_FORMATION_CASE.md#L127-L133)

```json
{
  "generations": 3,
  "generation_names": ["Qwen2.5-0.5B-Instruct", "Qwen3-0.6B", "Qwen3.5-0.8B"],
  "gradients": [
    {"from": "Qwen2.5", "to": "Qwen3", "gradient_norm": 29.26, "params_changed": 25},
    {"from": "Qwen3", "to": "Qwen3.5", "gradient_norm": 19.98, "params_changed": 25}
  ],
  "direction_cosine": -0.409538,
  "direction_interpretation": "orthogonal_shift"
}
```

方向余弦 = -0.41（正交变化），说明三版本不是简单的"越新越好"，而是每代引入了不同的认知维度。

### 2.4 CognitiveWeightStack 的 4 种 blend 策略

**文件**：[cognitive_stack.py#L149-L194](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/modeling/weights/cognitive_stack.py#L149-L194)

| 方法 | 实现 | 说明 |
|---|---|---|
| `weighted_sum` | `_blend_weighted_sum` | 加权平均叠加（默认） |
| `exponential` | `_blend_exponential` | 指数衰减（越新越大） |
| `equal` | `_blend_equal` | 等权叠加 |
| `latest_only` | 内联 | 仅使用最新一代 |

注意：`blend()` 产生的是**统筹权重用于注入**，但世代快照保留在 stack 中，可随时计算梯度。这与"把所有权重平均成一组静态权重"是不同的——blend 是注入手段，push 是保留手段，两者并行。

---

## 三、错误实现详情

### 3.1 错误方法：`_blend_seed_weights`

```python
# ❌ 错误：静态加权融合，抹平了代际差异
def _blend_seed_weights(self, collected: list) -> Dict[str, Any]:
    # 重叠参数 → alpha 加权融合
    # 独有参数 → 原值保留
    # 结果：一组融合后的静态权重
```

### 3.2 错误原因

1. **未先检查硬约束**：实现前未搜索 `project_memory.md` 中的相关约束
2. **未先检查已有实现**：`pretrained_inject.py` 已有世代化快照机制，未发现
3. **概念混淆**：把"认知统筹"（blend 注入）和"认知梯度"（世代快照）混为一谈，以为只能二选一
4. **自创融合逻辑**：未复用已有的 `CognitiveWeightStack.blend()`，另起炉灶

### 3.3 与正确机制的根本差异

| 维度 | 错误实现 | 正确机制 |
|---|---|---|
| 世代快照 | ❌ 合并后丢弃 | ✅ push 后保留在 stack 中 |
| 认知梯度 | ❌ 无法计算（快照已丢） | ✅ 可计算 ∇C = W(n+1) - W(n) |
| 注入权重 | 自定义加权融合 | `stack.blend()` 统筹权重 |
| 代际排序 | 配置文件顺序 | 发布时间顺序（Qwen2.5→Qwen3→Qwen3.5） |
| 硬约束合规 | 违反 L24/L31/L34 | 全部合规 |

---

## 四、修正内容

### 4.1 移除错误方法

移除 `_blend_seed_weights` 方法（~90行），该方法做的正是硬约束禁止的 "static weighted averages"。

### 4.2 新增正确方法：`_compute_cognitive_gradient`

**文件**：[dynamic.py#L718-L795](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py#L718-L795)

```python
def _compute_cognitive_gradient(self, stack, generation_snapshots: list) -> Dict[str, Any]:
    """计算代际认知梯度。

    硬约束 L25/L27: 认知梯度 = 相邻世代权重之差
      ∇C[n→n+1] = W(gen[n+1]) - W(gen[n])
    """
    # 1. 计算相邻世代梯度范数
    for i in range(len(generation_snapshots) - 1):
        sd_from = generation_snapshots[i][0]
        sd_to = generation_snapshots[i + 1][0]
        # 梯度 = W(gen[n+1]) - W(gen[n])
        diff = w_to.detach() - w_from.detach()
        grad_norm = math.sqrt(grad_norm_sq / params_changed)

    # 2. 方向余弦（至少3代）
    cosine = stack.gradient_direction_cosine(
        gen1_from=0, gen1_to=1,
        gen2_from=1, gen2_to=2,
    )
    # >0.5 线性演化 / -0.5~0.5 正交变化 / <-0.5 振荡回退
```

### 4.3 修正 `_load_seed_layers` 主流程

**文件**：[dynamic.py#L515-L716](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py#L515-L716)

修正后的完整流程：

```
1. 读取 pretrained.yaml sources 列表
2. 按发布时间排序（_GEN_ORDER: Qwen2.5=1, Qwen3=2, Qwen3.5=3）
3. 逐代 push 到 CognitiveWeightStack（保留世代快照）
4. 计算代际认知梯度（_compute_cognitive_gradient）
   - 梯度范数 ‖∇C‖₂
   - 方向余弦 cos(∇C₁,∇C₂)
5. stack.blend() 产生统筹权重（用于注入）
6. 注入到 SelfAssemblingModel
7. Provenance 追踪注册
```

### 4.4 关键设计：blend 与 push 并行

修正后的设计明确了两个概念的分离：

| 概念 | 机制 | 目的 |
|---|---|---|
| **认知统筹** | `stack.blend(weighted_sum)` → 注入权重 | 让语言中枢获得3个版本的综合知识 |
| **认知梯度** | `stack.push()` 保留世代快照 → `gradient_norm` / `direction_cosine` | 记录并量化3个版本之间的认知差异 |

**blend 是注入手段，push 是保留手段，两者并行不悖。** blend 产生的统筹权重用于注入模型，但世代快照保留在 stack 中，可随时计算梯度。这正是 [COGNITIVE_GRADIENT_FORMATION_CASE.md#L230-L233](file:///c:/Users/17880/Desktop/Tiandao-system/docs/archive/tasks_completed/COGNITIVE_GRADIENT_FORMATION_CASE.md#L230-L233) 所说的：

> "认知梯度不改变最终注入的权重，但它**记录并量化了**3个版本之间的认知差异"

---

## 五、配置文件修正

### 5.1 文件名修正

发现 `data/seeds/` 下实际存在的 GGUF 文件与最初配置的文件名不一致：

| 最初配置（错误） | 实际文件（正确） |
|---|---|
| `Qwen2.5-0.5B-Instruct-Q3_K_M.gguf` | `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` |
| `Qwen2.5-1.5B-Instruct-Q3_K_M.gguf` | `Qwen3-0.6B-Q4_K_M.gguf`（不是1.5B，是Qwen3-0.6B） |
| `Qwen3.5-0.8B-Q3_K_M.gguf` | `Qwen_Qwen3.5-0.8B-Q3_K_M.gguf` |

### 5.2 三个版本迭代关系

修正后的三个 Qwen 版本（按发布时间）：

| 代际 | 版本 | 发布时间 | 量化格式 | alpha | 角色 |
|---|---|---|---|---|---|
| gen1 | Qwen2.5-0.5B-Instruct | 2024年 | Q4_K_M | 0.3 | 基础语言层 |
| gen2 | Qwen3-0.6B | 2025年初 | Q4_K_M | 0.5 | 语义推理层 |
| gen3 | Qwen3.5-0.8B | 2025年末 | Q3_K_M | 0.8 | 工具调用+深度思考层 |

---

## 六、涉及文件清单

### 6.1 代码文件

| 文件 | 变更类型 | 说明 |
|---|---|---|
| [dynamic.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py) | 修正 | 移除 `_blend_seed_weights`，新增 `_compute_cognitive_gradient`，重写 `_load_seed_layers` |

### 6.2 配置文件

| 文件 | 变更类型 | 说明 |
|---|---|---|
| [pretrained.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/pretrained.yaml) | 修正 | sources 文件名修正为实际文件 |
| [unified_training.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/unified_training.yaml) | 修正 | model_names 修正 |
| [weight_registry.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/weight_registry.yaml) | 修正 | scan_order + sources 修正 |
| [model_registry.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/model_registry.yaml) | 修正 | aliases 修正 |

### 6.3 相关已有文档（未修改，作为参考）

| 文件 | 角色 |
|---|---|
| [COGNITIVE_GRADIENT_FORMATION_CASE.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/archive/tasks_completed/COGNITIVE_GRADIENT_FORMATION_CASE.md) | 认知梯度定义和验证数据 |
| [FOUR_LAYER_LANDSCAPE_ANALYSIS.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/FOUR_LAYER_LANDSCAPE_ANALYSIS.md) | 认知统筹定义 |
| [INJECTION_UNIFICATION_CASE.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/archive/tasks_completed/INJECTION_UNIFICATION_CASE.md) | L2 迭代叠加层定义 |
| [project_memory.md](file:///c:/Users/17880/.trae-cn/memory/projects/-c-Users-17880-Desktop-Tiandao-system/project_memory.md) | 硬约束 L24-L35 |

---

## 七、教训与预防

### 7.1 根本原因

实现新功能前**未先检查已有硬约束和文档记录**。项目在 `project_memory.md` 中有明确的硬约束，在 `docs/tasks/` 下有完整的案例文档，在 `pretrained_inject.py` 中有已有实现，三者都指向"世代化快照"而非"静态加权融合"。

### 7.2 预防措施

| 检查项 | 检查位置 | 何时检查 |
|---|---|---|
| 硬约束 | `project_memory.md` | 实现任何权重相关功能前 |
| 已有案例 | `docs/tasks/` 目录 | 实现任何新方法前 |
| 已有实现 | `src/common/L2_0_tools/` 目录 | 编写新方法前 |
| CognitiveWeightStack 接口 | `cognitive_stack.py` | 使用权重堆栈前 |

### 7.3 检查清单

实现权重叠加/融合/注入相关功能时，必须确认：

- [ ] 是否搜索了 `project_memory.md` 中的硬约束？
- [ ] 是否搜索了 `docs/tasks/` 下的已有案例？
- [ ] 是否复用了 `CognitiveWeightStack` 而非自创融合逻辑？
- [ ] 是否按发布时间排序而非按大小/分数/alpha排序？
- [ ] 是否逐代 push 而非合并成静态权重？
- [ ] 是否保留世代快照用于梯度计算？
- [ ] 是否计算了梯度范数和方向余弦？

---

## 八、结论

### 8.1 违规已修正 ✅

1. **移除** `_blend_seed_weights`（静态加权融合，违反 L24/L31/L34）
2. **新增** `_compute_cognitive_gradient`（代际认知梯度计算，合规 L25/L27）
3. **修正** `_load_seed_layers`（世代化 push + 认知梯度 + blend 注入）

### 8.2 修正后的合规性

| 硬约束 | 修正前 | 修正后 |
|---|---|---|
| L24: 世代快照非静态平均 | ❌ | ✅ 逐代 push |
| L25: 认知梯度 = 相邻世代差 | ❌ | ✅ ∇C = W(n+1) - W(n) |
| L27: 方向余弦和范数计算 | ❌ | ✅ _compute_cognitive_gradient |
| L30: 按发布时间排序 | ⚠️ | ✅ _GEN_ORDER 排序 |
| L31: 保留世代快照 | ❌ | ✅ generation_snapshots |
| L34: 逐代 push 非平均 | ❌ | ✅ 逐代 push |

### 8.3 设计原则确认

**blend 是注入手段，push 是保留手段，两者并行不悖：**
- `stack.push()` — 保留每代快照，计算认知梯度（记录代际差异）
- `stack.blend()` — 产生统筹权重，注入 SelfAssemblingModel（综合知识注入）

认知梯度不改变最终注入的权重，但它记录并量化了三个版本之间的认知差异，证明语言中枢的权重空间中存在多维认知梯度场。

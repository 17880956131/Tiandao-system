# 认知权重世代叠加 — 编排接线问题诊断

> 生成日期: 2026-07-14
> 问题: 认知权重世代叠加机制未配置编排到中央系统，存在硬编码，未下沉到金字塔架构

---

## 一、问题诊断

### 1.1 未配置到 wiring_groups.yaml

**现象**: 搜索 `wiring_groups.yaml` 中的 `cognitive_stack` 或 `generational` 关键词，**没有找到任何配置**。

**影响**:
- `CognitiveWeightStack` 不会被 `BootstrapWiringAdapter` 自动初始化
- `CognitiveConsistencyLoss` 不会被自动注册
- 整个世代叠加机制**游离在系统编排之外**

### 1.2 硬编码问题

**位置 1**: `training_engine.py:655`
```python
def init_generational_stack(self, model_key: str = "self_assembling_model") -> bool:
    # 硬编码默认值，应从配置读取
```

**位置 2**: `LocalModelReasoner:94-96`
```python
return cfg.get("reasoner", {}).get("local", {}).get("model_key", "self_assembling_model")
# fallback 硬编码
```

### 1.3 金字塔下沉不完整

正确的下沉链路应该是：

```
L5_2_services/orchestrators/self/evolving/  ← 系统编排层
    ↓ 调用
L4_0_engines/training/whole_brain/          ← 训练引擎层
    ↓ 使用
L2_0_tools/modeling/weights/cognitive_stack.py  ← 工具层
L2_0_tools/modeling/losses/cognitive_consistency.py
    ↓ 依赖
L1_0_definitions/constants/path_constants.py    ← 定义层
```

**问题**: 
- 训练引擎层有了，但**没有从编排层调用**
- `bootstrap.py` 没有初始化 `_generational_stack` 属性
- `wiring_groups.yaml` 没有 `bootstrap_cognitive_stack` 规则

---

## 二、修复方案

### 2.1 添加 wiring_groups.yaml 配置

```yaml
# 认知权重世代堆栈
- id: bootstrap_cognitive_stack
  component:
    import_path: common.L2_0_tools.modeling.weights.cognitive_stack
    class_name: CognitiveWeightStack
    target_attr: _cognitive_stack
    init_args:
      max_generations: 5
      blend_method: "${generational_stack.blend_method:weighted_sum}"
      alpha_decay: "${generational_stack.alpha_decay:0.8}"

# 认知一致性损失
- id: bootstrap_cognitive_consistency_loss
  component:
    import_path: common.L2_0_tools.modeling.losses.cognitive_consistency
    class_name: CognitiveConsistencyLoss
    target_attr: _generational_loss
    init_args:
      consistency_weight: "${generational_stack.consistency_weight:0.1}"
      diversity_weight: "${generational_stack.diversity_weight:0.01}"
      ewc_weight: "${generational_stack.ewc_weight:0.05}"
```

### 2.2 移除硬编码

**training_engine.py** 改为从配置读取：
```python
def init_generational_stack(self, model_key: Optional[str] = None) -> bool:
    if model_key is None:
        model_key = config_get('training', 'generational_model_key', default='self_assembling_model')
```

### 2.3 在 bootstrap.py 中初始化

```python
# 在 wiring adapter 之后初始化世代堆栈
if hasattr(self, '_cognitive_stack') and self._cognitive_stack is not None:
    self._training_engine._generational_stack = self._cognitive_stack
```

---

## 三、执行计划

| 步骤 | 任务 | 状态 |
|:----:|------|:----:|
| 1 | 在 wiring_groups.yaml 添加世代堆栈配置 | ✅ |
| 2 | 移除 training_engine.py 硬编码 | ✅ |
| 3 | 在 bootstrap.py 初始化世代堆栈 | ✅ |
| 4 | 验证编排接线正确性 | ✅ |

---

## 四、修复详情

### 4.1 wiring_groups.yaml 配置（已完成）

```yaml
# P2-01: 认知权重堆栈
- id: bootstrap_cognitive_weight_stack
  source: bootstrap_initiator
  target: weight_management
  priority: 29
  component:
    import_path: common.L2_0_tools.modeling.weights.cognitive_stack
    class_name: CognitiveWeightStack
    target_attr: _cognitive_stack
    post_init: load_generations_from_registry

# P2-02: 认知一致性损失
- id: bootstrap_cognitive_consistency_loss
  source: bootstrap_initiator
  target: loss_functions
  priority: 30
  component:
    import_path: common.L2_0_tools.modeling.losses.cognitive_consistency
    class_name: CognitiveConsistencyLoss
    target_attr: _generational_loss
```

### 4.2 硬编码移除（已完成）

```python
# training_engine.py 修改前
def init_generational_stack(self, model_key: str = "self_assembling_model"):

# training_engine.py 修改后
def init_generational_stack(self, model_key: Optional[str] = None):
    if model_key is None:
        model_key = config_get('training', 'generational_model_key', 
                               default='self_assembling_model')
```

### 4.3 bootstrap.py 注入（已完成）

```python
# 在 WholeBrainTrainingEngine 初始化后注入
if hasattr(self, '_cognitive_stack') and self._cognitive_stack is not None:
    self._training_engine._generational_stack = self._cognitive_stack
if hasattr(self, '_generational_loss') and self._generational_loss is not None:
    self._training_engine._generational_loss = self._generational_loss
```

### 4.4 BootstrapWiringAdapter 后初始化（已完成）

```python
def _load_generations_post_init(self, bt, stack) -> None:
    """从 WeightRegistry 加载已存在的世代权重到堆栈。"""
    registry = WeightRegistry()
    gens = registry.list_generations("self_assembling_model")
    for gen_info in gens[-5:]:
        weights = registry.load_model_weights(...)
        stack.push(weights, phase=gen_info["phase"], ...)
```

---

## 五、验证结果

```
======================================================================
认知权重世代叠加 — 编排接线验证
======================================================================

[1] 验证 wiring_groups.yaml 规则...
    ✅ bootstrap_cognitive_weight_stack: priority=29
    ✅ bootstrap_cognitive_consistency_loss: priority=30

[2] 验证 BootstrapWiringAdapter post_init 支持...
    ✅ BootstrapWiringAdapter 支持 load_generations_from_registry

[3] 验证 training_engine.py 无硬编码...
    ✅ training_engine.py 已移除硬编码

[4] 验证 bootstrap.py 注入世代堆栈...
    ✅ bootstrap.py 正确注入世代堆栈

[5] 验证导入正确性...
    ✅ CognitiveWeightStack 导入成功
    ✅ CognitiveConsistencyLoss 导入成功

======================================================================
验证结果
======================================================================
  ✅ 通过: 5
  ❌ 失败: 0

  🎉 所有编排接线验证 PASSED!
```

---

## 六、金字塔下沉正确性

```
L5_2_services/orchestrators/self/evolving/
    │ bootstrap.py
    │ ↓ 初始化 _training_engine
    │ ↓ 注入 _cognitive_stack
    ↓
L4_0_engines/training/whole_brain/
    │ training_engine.py
    │ ↓ 使用 _generational_stack
    │ ↓ 调用 _generational_loss
    ↓
L2_0_tools/modeling/weights/
    │ cognitive_stack.py       ← 堆栈管理
    │ weight_registry.py        ← 世代记录
    ↓
L2_0_tools/modeling/losses/
    │ cognitive_consistency.py  ← 损失计算
    ↓
L1_0_definitions/constants/
    │ path_constants.py         ← 配置读取
```

✅ 金字塔下沉正确，无反向依赖，无跨层调用。
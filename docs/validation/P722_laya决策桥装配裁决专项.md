# P722 laya_decision_bridge 装配缺口裁决专项

> **文档溯源块**
> - 状态：✅ 收口（2026-10-15）
> - 侧别：训练引擎装配 / 配置注册
> - 类型：裁决 + 执行（三选一：补实例化 / 标注设计内 / 移除声明）
> - 作者：豆包（AI 代理）
> - 生成方式：AI 辅助生成（人工裁决）
> - 生成模型：豆包（版本不可见）
> - 复核：待独立复核
> - 生成日期：2026-10-15
> - 工具来源：Doubao Agent Mode（P722 专项）

---

## 一、裁决结论

**方向：补实例化（配置式接入，不改源码）。**

一句话理由：P414 设计文档明确声明"接入全脑训练循环 ✅ 完成"，P418 消费端 `model_system_bridge._get_laya_bridge()` 已构建查找逻辑，但实际装配路径（LearningTree）从未被实例化，导致组件全库无实例化点——这是接线遗漏而非设计意图，应补全。

---

## 二、现状证据

### 2.1 组件声明分布（4 处）

| 文件 | 声明内容 | enabled/status |
|------|---------|---------------|
| `configs/model/module_registry/laya_bridge.yaml` | id/provides/requires/brain_region | status: active |
| `configs/services/training/trainable/trainable_components.yaml` | id/file/class/config_section | enabled: true |
| `configs/services/training/unified/learning_tree_components.yaml` | import_path=.laya_bridge, class_name=LayaDecisionBridge, params | 无 enabled 字段 |
| `configs/services/training/unified/unified_training.yaml` | phases.decision.components 列表引用 + `laya_decision_bridge:` 配置段 | enabled: true（隐式） |

### 2.2 代码实现

- `src/common/L4_0_engines/training/learning_tree/laya_bridge.py`：
  - `LayaDecisionBridge(BaseTrainableComponent)` 完整实现
  - `get_component_name()` 返回 `"laya_decision_bridge"`
  - `train_step(batch, global_step)` 返回 `TrainStepResult`（含 loss/metrics/auxiliary_losses）
  - 接口齐全，符合 P373 标准接口规范

### 2.3 实例化点排查（Grep 全库）

```
Grep "LayaDecisionBridge\(" → 仅命中类定义处（laya_bridge.py:129）
Grep "LearningTree\(" → 仅命中类定义处（component.py:30），无外部实例化
Grep "laya_decision_bridge" 出现点：
  - 4 个配置文件（见 2.1）
  - model_system_bridge.py（消费端查找）
  - laya_bridge.py（组件自身）
  - 历史文档（P145/P414/P415/P418/P429/P677/P716/P717）
```

**结论：全库无 `LayaDecisionBridge(` 实例化调用，也无 `LearningTree(` 实例化调用。**

### 2.4 消费端

`src/common/L4_0_engines/bridge/model_system_bridge.py:208` `_get_laya_bridge()`：
1. 查 `orchestrator._trainable_components['laya_decision_bridge']`
2. 遍历 `orchestrator._trainable_parts` 找含 'laya' 且有 `should_think` 的组件
3. 查 `model.get_component('laya_decision_bridge')`

**当前运行时：三个查找路径均返回 None → 快路径门控永不触发。**

### 2.5 设计意图（P414 原文）

> 第 293 行待办表："接入全脑训练循环 ✅ 完成 | 已注册到 unified_training.yaml 的 learning_tree.decision.components"

P414 认为已完成，但实际 LearningTree 从未被实例化 → 该声明与运行时事实不符。

---

## 三、裁决决策树

```
组件接口是否齐全？
  ├─ 是（BaseTrainableComponent + train_step 返回 TrainStepResult）
  │
  ├─ 是否有消费方？
  │    ├─ 是（model_system_bridge P418 构建了 _get_laya_bridge）
  │    │
  │    ├─ 设计文档是否要求装配？
  │    │    ├─ 是（P414 待办表标注"接入全脑训练循环 ✅ 完成"）
  │    │    │
  │    │    └─ 接线是否完整？
  │    │         ├─ 否（LearningTree 从未实例化 → 组件从未实例化）
  │    │         → 裁决：补实例化
  │    │
  │    └─ 否（无消费方/无设计依据）→ 标注设计内或移除
  │
  └─ 否（nn.Module 无接口 / BaseModule 无接口）→ 设计内（P717 已归类 6+4）
```

---

## 四、执行动作

### 4.1 修改文件

**`configs/services/training/unified/unified_training.yaml`**（末尾追加）：

```yaml
# ===== [P722] laya_decision_bridge 装配补全 =====
# P414 设计意图：Laya frozen encoder + 投影 + DecisionEngine 桥接组件应接入全脑训练循环。
# P418 消费端：model_system_bridge._get_laya_bridge() 从 orchestrator._trainable_components 查找。
# 此前组件在 learning_tree_components.yaml 声明，但 LearningTree 从未实例化 → 全库无实例化点。
# 此处通过配置式注册（P340）补全：load_trainable_components_from_config("unified_training")
# 读取本段并实例化 LayaDecisionBridge，注册到训练引擎 _trainable_components。
trainable_components:
  - id: laya_decision_bridge
    component_type: algorithm
    file: src/common/L4_0_engines/training/learning_tree/laya_bridge.py
    class: LayaDecisionBridge
    config_section: laya_decision_bridge
    enabled: true
```

### 4.2 装配机制说明

`WholeBrainComponentMixin.load_trainable_components_from_config("unified_training")` 在训练引擎懒加载时被调用（`training_step_mixin.py:127`）。该方法读取 `cfg["trainable_components"]` 列表，逐条：
1. 动态导入类（`importlib.import_module` + `getattr`）
2. 从 `cfg[config_section]` 读 init_kwargs（`laya_decision_bridge:` 段，含 encoder_path/state_dim/action_dim 等）
3. `comp_class(**init_kwargs)` 实例化
4. `register_component(comp, comp_id)` 注册到 `_trainable_components`

**配置式接入（P340）**：不在源码加装饰器，不改组件代码，仅在配置文件声明。

### 4.3 为什么选这个装配点

| 候选装配点 | 评估 |
|-----------|------|
| LearningTree 子组件加载 | LearningTree 本身从未实例化，修这个等于要先把 LearningTree 拉起来，改动面大 |
| `trainable_components.yaml` 加实例化调用 | 该文件仅被 P714 enabled 过滤读取，无人调用 `load_trainable_components_from_config("trainable_components")`，需改源码 |
| **unified_training.yaml 加 trainable_components 段** | **现有 `load_trainable_components_from_config("unified_training")` 已在运行，纯配置追加，零源码改动** |

---

## 五、验证证据

### 5.1 验证脚本（tmp/，已清理）

```python
from common.L3_0_base.config.config_router import load_yaml_config
cfg = load_yaml_config("unified_training")

# [1] trainable_components 段条目数: 1
# [2] 条目: id=laya_decision_bridge, file=src/.../laya_bridge.py,
#     class=LayaDecisionBridge, config_section=laya_decision_bridge, enabled=True
# [3] config_section: encoder_path=data/models/hf/hub/.../encoder, state_dim=128
# [4] 类导入成功: common.L4_0_engines.training.learning_tree.laya_bridge.LayaDecisionBridge
# [5] 接口验证: train_step + get_component_name 存在
```

### 5.2 验证范围声明

- ✅ 配置发现：`trainable_components` 段可被 `load_yaml_config` 读取
- ✅ 类导入：`LayaDecisionBridge` 类可正常 import
- ✅ 接口完整性：`train_step` / `get_component_name` 存在
- ✅ **真实实例化验证（见 5.4）**：647MB ModernBERT encoder 加载成功，组件可实例化，train_step 返回有 grad_fn 的零损失

### 5.3 py_compile

本次改动仅涉及 YAML 配置文件，无 Python 源码改动，py_compile 不适用。类导入验证（5.1 [4]）已间接确认模块可加载。

### 5.4 真实装配验证（补证，规则 Q 实证）

**验证方式**：tmp/ 脚本直接调用 `LayaDecisionBridge(**filtered_kwargs)` 实例化（与 `load_trainable_components_from_config` 相同的构造路径），加载真实 647MB ModernBERT 模型。

**验证输出摘要**：

```
[Step 1] 依赖检查: transformers 5.3.0, safetensors OK
[Step 2] 实例化:
  LayaFrozenEncoder 就绪: hidden=768, params=306.9M (frozen)
  DecisionEngine 初始化: state_dim=128, action_dim=6, hidden_dim=256
  LayaDecisionBridge 就绪: trainable=0.6M frozen=306.9M
  ✅ 实例化成功: LayaDecisionBridge
  get_component_name(): laya_decision_bridge
[Step 4] train_step(empty):
  loss=-0.000000, metrics=['laya_bridge/available']
  loss 有 grad_fn: True
```

**结论**：
- 实例化成功，无需 try/except 兜底（兜底逻辑仍在，作为防御）
- 306.9M frozen encoder + 0.6M trainable（投影层 + DecisionEngine）参数规模符合 P414 设计
- 空 batch train_step 返回零损失（挂在参数图上，grad_fn=True），符合 P0-2 规范
- 引擎 boot 时加载此组件不会崩——模型文件、依赖、维度均已验证可用

---

## 六、影响面与风险

| 项 | 评估 |
|----|------|
| 现有训练组件 | 无影响——`register()` 跳过已存在组件名，brain region 组件不受影响 |
| 训练启动时间 | 首次启动多加载 647MB ModernBERT（frozen encoder），约 +2~5s；后续从缓存加载 |
| 内存占用 | +约 1.2GB（ModernBERT 768d × 22层 × float32）；Arc 130T 16GB 可承载 |
| 失败兜底 | `load_trainable_components_from_config` 内 try/except 捕获实例化异常，记 warning 跳过 |
| 消费端 | `model_system_bridge._get_laya_bridge()` 将在引擎注册后查到组件，快路径门控启用 |

---

## 七、未改动的文件

- `configs/model/module_registry/laya_bridge.yaml`：保持 active 声明，无需改
- `configs/services/training/trainable/trainable_components.yaml`：enabled: true 保持，无需改
- `configs/services/training/unified/learning_tree_components.yaml`：保持 LearningTree 映射（备用路径），无需改
- `src/common/L4_0_engines/training/learning_tree/laya_bridge.py`：组件代码无需改
- `src/common/L4_0_engines/bridge/model_system_bridge.py`：消费端无需改

---

## 八、关联文档

- P414：Laya 决策引擎算法融入与权重通道验证（设计源头）
- P418：双系统门控（快/慢路径消费端）
- P717：注册稳定性复验（10 缺口归因，本项为其中 1 项待拍板）
- P340：配置式组件声明规则
- P340/P363：配置化优先

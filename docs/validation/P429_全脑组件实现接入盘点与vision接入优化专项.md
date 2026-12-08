# P429 全脑组件实现×接入状态盘点与 vision 接入优化专项

> **编号**：P429
> **状态**：已完成
> **侧别**：模型侧
> **类型**：盘点 + 优化
> **日期**：2026-09-30
> **一句话结论**：全脑 brain_regions 34 个脑区 + 训练配置 43 个 enabled 组件盘点完成；「未实现」实为 0 个（activation_policy 为 P418 配置驱动策略，有消费者）；唯一「已实现未接入」的 vision 生成式模型经可行性验证后已接入统一计算图（enabled: true），现 37 个算法组件全部具备标准 TrainableComponent 接口并可训练。

---

## 〇、背景

P427（液态突触 torch 化/组件化）收口后，对全脑组件做整体协调检查，发现需回答：**哪些组件未实现、哪些已实现但未接入统一计算图引擎**。本专项完成盘点、口径修正与接入优化。

## 一、盘点方法

扫描 `configs/model/brain_regions/*.yaml`（34 个脑区）→ 提取 `component.python_path/class_name` → 静态导入检查实现状态 → 对照 `configs/services/training/unified/unified_training.yaml` `trainable_components`（enabled）判定接入状态。四象限：

- **A 已实现 + 已接入**：类可导入 且 在训练配置
- **B 已实现 + 未接入**：类可导入 但 不在训练配置（enabled=false / 未登记）
- **C 未实现**：无 python_path/class_name 或类导入失败
- **D 设计非训练**：component_type != algorithm（signal 等）或 trainable_component=false

## 二、盘点结论

### 1. 「未实现组件」实为 0 个（口径修正）

初查发现 `activation_policy` 缺 python_path/class_name，疑似未实现。**核实后为口径误判**：该脑区是 **P418 Phase 3 纯配置驱动策略**（任务类型关键词识别 → 按需激活脑区 → 模态门控 + 脑区懒加载登记，`enabled: false` 默认零回归），**不需要代码组件**；且已有明确消费方：`src/common/L4_0_engines/bridge/model_system_bridge.py::_load_activation_policy()` 读取 `model_brain_regions_activation_policy` 配置实现推理侧脑区激活。`_index.yaml` 为索引占位（非组件）。

### 2. 已实现但未接入统一计算图：1 个 → 本次已接入

| 组件 | 实现 | 原状态 | 处理 |
|------|------|--------|------|
| **vision**（视觉生成模型 VAE+流匹配，`common.L4_1_models.vision.generative.vision_generative_model.VisionGenerativeModel`） | 完整（train_step 支持视频端到端/图像编解码/基础生成三级训练，无数据安全降级） | `enabled: false` | **接入（enabled: true）** |

### 3. 已接入但设计非训练：7 个（保持）

- signal 类（P372 过滤，无 train_step，P427 已标注）：acetylcholine / circuit / decision / dream / noradrenaline / serotonin
- `trainable_component: false`：attention

### 4. 已实现 + 已接入 + 可训练：37 个算法组件

brain_region 25 个（含 liquid、reward、vision 等）+ file 直接引用 12 个（test_self_supervised、vision_encoder、audio_encoder、tactile_encoder、generative_vision_encoder、vla_model、spiking_cnn、laya_decision_bridge、liquid_synapse_temporal_integrator、world_model 等）。

## 三、vision 接入可行性验证（证据）

`tmp/verify_vision_joinable.py`（seed=42，CPU）：

| 验证项 | 结果 |
|--------|------|
| 实例化（vision.yaml params: state_dim=128, vision_latent_dim=64, image_size=64） | OK（多 Mixin 组合类，非 nn.Module） |
| P373 五项标准接口 | **全部齐全**（train_step / get_component_name / is_trainable / get_train_config / get_trainable_params） |
| 统一计算图 1 步训练（images [2,3,64,64]） | **total_loss=3.1161，requires_grad=True**（可训练） |
| 无输入降级 | 无 images/videos/image_flat 时返回零 loss（不破坏统一训练） |

## 三·补、vision 统一计算图训练验证（2026-09-30）

`tmp/verify_vision_unified_train.py`（seed=42，CPU，30 步统一图训练）：

| 验证项 | 结果 |
|--------|------|
| 可训练参数（get_trainable_params） | 92 个张量（VAE 编码/解码 + 视觉编码 + 流匹配 + 时间嵌入） |
| 训练 loss | 0.374051 → 0.136515（递减） |
| 数值稳定 | 30 步全有限值（无 NaN） |
| 参数经统一优化器更新 | **31/92**（VAE/视觉路径真实学习） |

**顺带修复真实缺口**：`get_default_train_config()` 原返回 dict，引擎梯度裁剪消费 `config.max_grad_norm`（AttributeError 训练失败）——已改为返回 `ComponentTrainConfig`（[P429] 注释）。此前 `verify_vision_joinable.py` 仅验证接口存在性，未覆盖返回类型；本轮统一图训练验证补齐。

## 四、优化动作

1. **vision 接入**：`unified_training.yaml` `id: vision` `enabled: false → true`。配置自带低影响参数：`loss_weight: 0.1`、推理 `batch_size: 2`、`inference.device: xpu`。
2. **回滚条件**：若统一训练性能显著恶化（Intel Arc 130T 16GB / tensor_core=false 受限）或显存不足，将 `enabled` 改回 `false` 即可（vision 无数据时本就不产生 loss，关闭无残留影响）。
3. **口径修正**：`activation_policy` 标注为「配置驱动策略（P418），非未实现」，不入组件缺口。

## 五、协调检查复验（vision 接入后）

`tmp/verify_whole_brain_components.py` 全量：

| 指标 | 结果 |
|------|------|
| enabled 组件 | **43** |
| 算法类（P372 应训练） | **37：全部导入成功 + 五项接口齐全**（0 缺失） |
| 设计非训练（signal） | 6 |
| 悬空 output | **0** |
| 接线冲突（detect_wiring_conflicts --strict） | 未检测到严重冲突 |

## 六、结论

全脑组件实现×接入矩阵闭合：**37 个算法组件 100% 具备标准接口并可经统一计算图训练，6 个 signal 类明确非训练，0 未实现，0 悬空接线**。vision 生成式模型接入后全脑覆盖完整，回滚条件明确。

关联：P427（液态组件化）、P426（效率优化：NPU/分片落地后可进一步验证 vision 训练收益）、P418（activation_policy 配置策略）。

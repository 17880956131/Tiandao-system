# P182 自组装语言模型循环Transformer+自适应扩展优化专项方案

> 日期：2026-09-05
> 背景：SelfAssemblingModel有硬件自适应组装机制，但缺少循环Transformer机制，使用自己的Transformer实现而非StandardTransformerBlock，且没有运行时动态维度/层数扩展。需要将自适应维度/层数扩展机制与循环Transformer机制结合，统一标准骨干架构。
> 核心原则：P168 Mixin扩展模式（主类保持精简，新功能通过新增Mixin文件扩展）；标准Transformer骨干统一；四头认知层/I头/认知意识矩阵作为可选增强层；量化压缩/训练循环/权重分离加载机制保留。

---

## 一、现状分析

### 1.1 SelfAssemblingModel现状

| 特性 | 状态 | 说明 |
|------|------|------|
| 硬件自适应组装 | ✅ 有 | 初始化时根据GPU/RAM/摄像头/麦克风确定d_model/n_heads/vocab_size/n_layers |
| 架构指纹重配置 | ✅ 有 | assemble_from_fingerprint方法 |
| 标准Transformer骨干 | ❌ 无 | 使用自己的ModuleDict实现（fha/norm1/ff1/gate_proj/act/ff2/norm2/dropout） |
| 循环Transformer | ❌ 无 | 没有num_loops/loop_gate/adaptive_loops |
| 运行时自适应扩展 | ❌ 无 | 只有初始化时和assemble_from_fingerprint时的静态配置 |
| I头→认知意识矩阵 | ❌ 无 | 只有cognitive_to_language/hidden_to_cognitive投影层 |
| TrainableComponent接口 | ❌ 无 | 没有get_trainable_params/get_component_name/is_trainable/train_step |
| MoE | ✅ 有 | RAM>8GB时启用 |
| SNNProcessor | ✅ 有 | 脉冲神经网络处理 |

### 1.2 FourHeadLanguageModel现状（参考架构）

| 特性 | 状态 |
|------|------|
| 标准Transformer骨干（StandardTransformerBlock） | ✅ Qwen2.5架构对齐（RoPE/GQA/RMSNorm/SwiGLU） |
| 循环Transformer | ✅ num_loops/adaptive_loops/loop_gate/loop_position_encoding/loop_controller |
| I头→认知意识矩阵 | ✅ IntentHead/CognitiveAwarenessMatrix/awareness_proj |
| 四头认知层 | ✅ FourHeadCognitiveLayer（门控控制） |
| TrainableComponent接口 | ✅ |
| 硬件自适应组装 | ❌ 配置文件固定 |
| 运行时自适应扩展 | ❌ 无 |

### 1.3 核心问题

1. **架构不统一**：SelfAssemblingModel和FourHeadLanguageModel使用不同的Transformer实现，无法共享权重和机制
2. **缺少循环机制**：SelfAssemblingModel没有循环Transformer，无法通过权重共享增加等效深度
3. **缺少运行时自适应**：维度/层数在初始化时固定，无法根据训练状态动态扩展
4. **认知增强层缺失**：没有I头→认知意识矩阵架构，无法实现意图提取和意识反馈

---

## 二、优化方案

### 2.1 统一标准骨干

- SelfAssemblingModel的core_encoder改用`StandardTransformerBlock`（从four_head_model.py导入）
- 保持Qwen2.5架构对齐：RoPE/GQA/RMSNorm/SwiGLU
- 旧的ModuleDict实现标记为deprecated，逐步迁移

### 2.2 集成循环Transformer

通过新增Mixin`AdaptiveLoopTransformerMixin`实现：

| 组件 | 说明 |
|------|------|
| num_loops | 循环次数（默认4，等效深度=n_layers×num_loops） |
| adaptive_loops | 自适应循环开关（根据输入复杂度动态调整） |
| max_loops | 最大循环次数（默认8） |
| loop_gate | 循环间门控（防止梯度消失/爆炸） |
| loop_position_encoding | 循环位置编码（区分不同轮次） |
| loop_norm | 循环归一化层 |
| loop_controller | 自适应循环控制器（根据输入复杂度计算循环次数） |

### 2.3 运行时自适应扩展

在Mixin中添加：

| 方法 | 说明 |
|------|------|
| expand_dimensions(target_dim) | 运行时扩展d_model（通过线性投影层适配旧权重） |
| expand_layers(target_layers) | 运行时增加Transformer层数（新层随机初始化） |
| expand_loops(target_loops) | 运行时增加循环次数（无需重建层） |
| get_adaptive_config() | 获取当前自适应配置（d_model/n_layers/num_loops） |
| should_expand(metrics) | 根据训练指标判断是否需要扩展（梯度热度/损失平台/硬件利用率） |

### 2.4 可选认知增强层

四头认知层/I头/认知意识矩阵作为可选组件：
- 通过配置开关`enable_cognitive_enhancement`控制
- 启用时通过门控接入（与FourHeadLanguageModel一致）
- 禁用时纯标准Transformer骨干+循环机制

### 2.5 TrainableComponent接口

添加标准接口，接入WholeBrainTrainingEngine：
- get_trainable_params()
- get_component_name()
- is_trainable()
- train_step(batch, global_step) → (loss, metrics)

---

## 三、执行计划

### 阶段1：创建Mixin（adaptive_loop_transformer_mixin.py）
- 循环Transformer机制
- 运行时自适应扩展方法
- 统一StandardTransformerBlock使用

### 阶段2：修改SelfAssemblingModel
- 导入并继承AdaptiveLoopTransformerMixin
- __init__添加循环机制初始化
- core_encoder改用StandardTransformerBlock
- forward添加循环逻辑
- 添加TrainableComponent接口

### 阶段3：验证
- 模型初始化（不同硬件配置）
- 循环前向传播
- 训练step（梯度反传）
- 自适应扩展（expand_dimensions/expand_layers/expand_loops）
- 架构审查无新增WARNING

---

## 四、关联文档

- `docs/validation/P181_语言区域架构优化专项方案与执行记录.md`
- `docs/validation/P168_代码长度治理专项方案与执行记录.md`（Mixin扩展模式）
- `src/common/L4_0_engines/language/four_head_model.py`（StandardTransformerBlock参考）
- `src/common/L4_0_engines/modeling/self/assembling/model.py`（SelfAssemblingModel）
- `PROJECT_RULES.md` / `AGENTS.md`（项目规则）

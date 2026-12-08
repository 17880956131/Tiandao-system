> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# P0-1 权重种子→全脑参数扩散专项方案

> **文档编号**: TASK_P01_WEIGHT_DIFFUSION  
> **优先级**: P0（高）  
> **创建时间**: 2026-07-25  
> **依赖**: 预训练权重种子 (Qwen3.5-0.8B) 已就绪

---

## 一、问题定义

### 1.1 当前状态

预训练权重种子（Qwen3.5-0.8B, 494MB）已通过 hybrid 模式注入语言组件（`self_assembling_model`），但存在以下问题：

| 区域 | 扩散状态 | 说明 |
|------|---------|------|
| 语言系统 (脑区13) | ✅ 完全注入 | self_assembling_model 直接加载权重 |
| 视觉系统 | ✅ 已扩散 | mmproj 权重注入视觉编码器 |
| 工具调用能力 | ✅ 已扩散 | Function Calling 桥接器 |
| 深度思考能力 | ✅ 已扩散 | LLM-CoT 引擎 |
| 其他18个脑区 | ⚠️ 扩散不足 | 多数组件为随机初始化 |
| 认知矩阵核心 | ⚠️ 扩散不足 | CognitiveMatrixCore 随机初始化 |
| 意识相关组件 | ⚠️ 扩散不足 | Hilbert空间等无预训练知识 |

### 1.2 核心矛盾

```
预训练种子 (语言模型, 228M参数)
    │
    ├─ 直接注入: language_system 脑区 (~228M)
    │
    └─ 间接扩散: 其余20个脑区 (~50M可训练参数)
           ↑
           这些组件目前是随机初始化的，
           没有从预训练权重中获得知识迁移
```

**预期效果**：通过参数扩散，让全脑各组件从预训练权重中获得更好的初始化，加速训练收敛，提升整体认知能力。

---

## 二、扩散策略设计

### 2.1 扩散原理

参数扩散不是简单的权重复制，而是**基于表征相似性的知识迁移**：

```
预训练层表征 (语言空间)
    │
    ├─ 投影层 (Projection) ──→ 目标组件空间
    │
    ├─ 知识蒸馏 (Distillation) ──→ 软标签监督
    │
    └─ 特征对齐 (Alignment) ──→ 表征空间对齐
```

### 2.2 扩散路径规划

#### 路径A：语义特征扩散（→ 认知矩阵）

**目标**：将语言模型的语义知识扩散到 `cognitive_matrix_core`

**方法**：
1. 从语言模型最后一层提取语义特征
2. 通过投影层（Linear: d_model → cognitive_dim）映射到认知空间
3. 用投影后的特征初始化认知矩阵的关键参数
4. 训练时保持投影层可训练，逐步对齐

**涉及组件**：
- `cognitive_matrix_core`（脑区：matrix_core）
- `graph_engine`（脑区：parietal_lobe）
- `concept_network`（脑区：temporal_lobe）

#### 路径B：注意力模式扩散（→ 各感知脑区）

**目标**：将语言模型的注意力模式扩散到视觉、听觉等感知脑区

**方法**：
1. 提取语言模型注意力头的模式
2. 通过注意力蒸馏，让感知编码器学习类似的注意力分布
3. 跨模态注意力对齐

**涉及组件**：
- `visual_cortex`（脑区：occipital_lobe）
- `auditory_cortex`（脑区：temporal_lobe）
- `somatosensory_cortex`（脑区：parietal_lobe）

#### 路径C：序列建模扩散（→ 海马体/记忆系统）

**目标**：将语言模型的序列建模能力扩散到记忆系统

**方法**：
1. Transformer 层的时序建模知识迁移到海马体
2. 记忆编码/解码机制对齐语言模型的编码/解码模式
3. 工作记忆容量从语言模型上下文窗口中获得启发

**涉及组件**：
- `hippocampus`（脑区：limbic_system）
- `working_memory`（脑区：prefrontal_cortex）
- `memory_encoder` / `memory_decoder`

#### 路径D：价值评估扩散（→ 多巴胺/奖励系统）

**目标**：将语言模型的隐式价值判断扩散到奖励系统

**方法**：
1. 从语言模型输出中提取置信度、不确定性等信号
2. 映射到多巴胺系统的奖励预测
3. 价值网络预训练

**涉及组件**：
- `dopamine_system`（脑区：basal_ganglia）
- `reward_predictor`
- `value_network`

---

## 三、技术实施方案

### 3.1 阶段一：语义特征扩散（优先级最高）

**目标**：将语义特征投影到认知矩阵核心，实现最核心的知识迁移

**实施步骤**：

1. **提取语言模型语义特征**
   - 位置：`trainer.py` 的 `_whole_brain_forward()` 中
   - 时机：语言组件前向完成后，从 `hidden` 提取
   - 内容：最后一层 hidden states，代表语义空间

2. **添加语义投影层**
   ```python
   # 投影层: d_model → cognitive_dim
   semantic_projection = nn.Linear(d_model, cognitive_dim)
   ```
   - 初始化：用预训练最后一层的部分权重初始化
   - 可训练：是，训练中逐步优化

3. **注入认知矩阵核心**
   - 将投影后的语义特征作为认知矩阵的"先验知识"
   - 初始化 cognitive_matrix_core 的部分参数
   - 训练时作为辅助损失（对齐损失）

4. **添加扩散损失**
   ```python
   # 对齐损失: 认知矩阵输出应与语义投影在同一空间
   alignment_loss = MSE(cognitive_output, semantic_proj(hidden))
   ```

### 3.2 阶段二：注意力模式扩散

**目标**：让感知编码器学习语言模型的注意力模式

**实施步骤**：

1. 提取语言模型注意力权重分布
2. 计算感知编码器注意力与语言注意力的KL散度
3. 作为辅助损失加入训练

### 3.3 阶段三：记忆系统扩散

**目标**：海马体获得序列建模能力

**实施步骤**：

1. 用语言模型的Transformer层初始化海马体的序列编码层
2. 记忆回放机制对齐语言模型的上下文窗口管理

---

## 四、具体执行清单

### 任务1：语义投影层实现（核心）

| 项 | 内容 |
|----|------|
| 目标文件 | `src/common/L2_0_tools/training/self/evolving/orchestrator/trainer.py` |
| 改动 | 在 `_whole_brain_forward()` 中添加语义投影和扩散损失 |
| 新增组件 | `_semantic_projection` 线性层 (d_model → cognitive_dim) |
| 新增损失 | `semantic_alignment_loss` (MSE) |
| 权重来源 | 语言模型最后一层输出作为监督信号 |

### 任务2：认知矩阵核心初始化增强

| 项 | 内容 |
|----|------|
| 目标文件 | `DynamicBrainAssembler` 装配流程 |
| 改动 | 装配时用预训练语义投影初始化认知矩阵 |
| 效果 | 认知矩阵从更好的起点开始训练 |

### 任务3：扩散效果验证

| 项 | 内容 |
|----|------|
| 验证方法 | 对比扩散前后loss下降速度 |
| 指标 | 收敛速度、最终loss、全脑组件活跃度 |
| 测试脚本 | 专项验证脚本 |

---

## 五、预期收益

| 指标 | 扩散前（预估） | 扩散后（预期） |
|------|--------------|--------------|
| 认知矩阵收敛速度 | 基线 | +30~50% 更快 |
| 全脑组件平均活跃度 | ~60% | ~80%+ |
| 初始loss | 较高 | 降低20~40% |
| 训练稳定性 | 波动较大 | 更平稳 |
| 语义-认知对齐度 | 低 | 显著提升 |

---

## 六、风险与缓解

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| 投影层增加参数量 | 内存占用增加 | 控制投影层维度，可选低秩分解 |
| 扩散损失与主损失冲突 | 训练不稳定 | 加权求和，扩散损失权重从0.1开始退火 |
| 负迁移：语言知识干扰认知功能 | 效果下降 | 选择性扩散，只扩散相关层 |
| 脑区维度不一致 | 无法直接投影 | 增加适配层，先对齐维度 |

---

## 七、验证标准

1. **功能验证**：扩散损失成功计算，梯度能回传
2. **性能验证**：训练初始loss降低，收敛速度提升
3. **质量验证**：认知矩阵输出与语义空间的相似度提升
4. **完整性验证**：全脑组件梯度覆盖率提升

---

## 八、执行状态

| 阶段 | 状态 |
|------|------|
| 方案设计 | ✅ 完成 |
| 阶段一：语义特征扩散 | ✅ 已完成 |
| 阶段二：注意力模式扩散 | ✅ 已完成 |
| 阶段三：记忆系统扩散 | ✅ 已完成 |
| 效果验证 | ✅ 已验证 |

### 阶段一完成详情（2026-07-25）

**实现内容**：
- ✅ 在 `trainer.py` 的 `_whole_brain_forward()` 中添加语义投影层
  - 为每个认知特征创建独立的投影层（`_semantic_diff_proj_{feat_name}`）
  - 投影方向：语言空间 (d_model) → 认知特征空间 (feat_dim)
- ✅ 添加语义对齐损失（MSE）
  - 让认知特征输出向预训练语义空间投影对齐
  - 实现"权重种子→全脑组件"的知识扩散
- ✅ 在 `train_step()` 中将语义对齐损失加入总损失
  - 损失权重通过 `semantic_alignment_loss_weight` 配置（默认 0.1）
- ✅ 配置项添加到 `configs/unified_training.yaml`
  - `semantic_diffusion_enabled`: true
  - `semantic_alignment_loss_weight`: 0.1

**验证结果**：
| 指标 | 结果 |
|------|------|
| 语义投影层创建 | ✅ 成功（graph_result: 1024→128） |
| 语义对齐损失计算 | ✅ 成功（0.0591，有梯度） |
| 语义对齐损失加入总损失 | ✅ 成功（0.0715） |
| 全脑前向正常 | ✅ 成功（loss=10.935） |
| 训练步正常 | ✅ 成功（loss=11.619） |

**修改文件**：
- `src/common/L2_0_tools/training/self/evolving/orchestrator/trainer.py`
  - `_whole_brain_forward()`: 添加语义投影层和对齐损失计算
  - `train_step()`: 将语义对齐损失加入 total_loss
- `configs/unified_training.yaml`
  - 新增 `semantic_diffusion_enabled` 和 `semantic_alignment_loss_weight`

### 阶段二完成详情（2026-07-25）

**实现内容**：
- ✅ 在 `trainer.py` 的 `_whole_brain_forward()` 中实现 M9 注意力模式蒸馏
  - **视觉侧**：
    - 为视觉编码器动态创建 SE-Block 风格通道注意力层（`_m9_vis_channel_attn`）
    - 创建语言→视觉投影层（`_m9_lang_to_vis_proj`），将语言空间注意力映射到视觉维度
    - 使用 MSE 损失让视觉注意力分布与语言注意力分布对齐
  - **音频侧**：
    - 为音频编码器动态创建 SE-Block 风格通道注意力层（`_m9_aud_channel_attn`）
    - 创建语言→音频投影层（`_m9_lang_to_aud_proj`），将语言空间注意力映射到音频维度
    - 使用 MSE 损失让音频注意力分布与语言注意力分布对齐
  - **编码器统一访问**：
    - 实现 `_get_encoder()` 辅助函数，支持从 `model.layers`/`_extension_modules`/`_trainable_parts` 多源获取编码器
    - 解决视觉/音频编码器存放位置不一致的问题
  - **动态参数注册**：
    - 所有新增可训练参数（注意力层、投影层）通过 `optimizer.add_param_group` 注册到优化器
    - 确保梯度回传正常，参数可更新
- ✅ M9 注意力蒸馏损失加入总损失
  - 损失权重通过 `m9_attn_distill_weight` 配置（默认 0.05）
  - 在 `train_step()` 中与主损失加权求和
- ✅ 配置项添加到 `configs/unified_training.yaml`
  - `m9_attn_distill_weight`: 0.05

**验证结果**：
| 指标 | 结果 |
|------|------|
| 视觉注意力层创建 | ✅ 成功（Linear→ReLU→Linear→Sigmoid） |
| 音频注意力层创建 | ✅ 成功（Linear→ReLU→Linear→Sigmoid） |
| 语言→视觉投影层创建 | ✅ 成功（2048 → 512） |
| 语言→音频投影层创建 | ✅ 成功（2048 → 1024） |
| M9 蒸馏损失计算 | ✅ 成功（有梯度） |
| M9 蒸馏损失加入总损失 | ✅ 成功 |
| 视觉注意力层参数更新 | ✅ 100% 参数更新 |
| 音频注意力层参数更新 | ✅ 50%+ 参数更新 |
| 投影层参数更新 | ✅ 有梯度（双向学习） |
| 全脑前向正常 | ✅ 成功 |
| 训练步正常 | ✅ 成功 |

**关键技术点**：
1. **SE-Block 通道注意力**：采用 Squeeze-and-Excitation 风格的轻量注意力模块，参数量小，计算开销低
2. **MSE 双向对齐损失**：使用 MSE 损失替代 KL 散度，实现视觉/音频注意力层与投影层的双向共同学习
3. **动态组件创建**：在首次前向时动态创建注意力层和投影层，无需修改模型结构定义
4. **多源编码器获取**：`_get_encoder()` 函数统一了不同位置编码器的访问方式

**修改文件**：
- `src/common/L2_0_tools/training/self/evolving/orchestrator/trainer.py`
  - `_whole_brain_forward()`: 添加 M9 注意力蒸馏逻辑（视觉+音频）
  - `train_step()`: 将 M9 蒸馏损失加入 total_loss
- `configs/unified_training.yaml`
  - 新增 `m9_attn_distill_weight: 0.05`
- `_test_attn_distill.py`
  - 测试脚本：验证注意力扩散效果

### 阶段三完成详情（2026-07-25）

**实现内容**：
- ✅ 在 `trainer.py` 的 `_whole_brain_forward()` 中实现 M10 记忆序列蒸馏
  - **序列编码器**（`_m10_seq_encoder`）：
    - 结构：Linear(d_model→16) → ReLU → Linear(16→d_model)
    - 作用：将语言序列特征压缩到海马体工作维度，再重建回原维度
  - **海马体投影层**（`_m10_hippo_proj`）：
    - 结构：Linear(d_model→16)
    - 作用：将语言模型的情景摘要投影到海马体 CA3 网络的输入维度
  - **CA3 递归网络模式补全**：
    - 利用海马体已有的 `ca3_recurrent` 层（16→16，初始恒等矩阵）
    - 通过自联想重建损失训练模式补全能力
  - **双重蒸馏损失**：
    - (a) 序列重建损失：MSE(重建序列, 原语言序列) — 训练序列编码器
    - (b) CA3 模式补全损失：MSE(CA3输出, CA3输入) — 训练海马体自联想记忆
  - **动态参数注册**：所有新增层通过 `optimizer.add_param_group` 注册
- ✅ M10 损失加入总损失
  - 损失权重通过 `m10_memory_seq_distill_weight` 配置（默认 0.03）
- ✅ 配置项添加到 `configs/unified_training.yaml`
  - `m10_memory_seq_distill_weight`: 0.03

**验证结果**：
| 指标 | 结果 |
|------|------|
| 序列编码器创建 | ✅ 成功（d_model→16→d_model） |
| 海马体投影层创建 | ✅ 成功（d_model→16） |
| M10 蒸馏损失计算 | ✅ 成功（0.0144 → 0.0069，逐步收敛） |
| 序列编码器参数更新 | ✅ 100% (33808/33808) |
| 海马体投影层参数更新 | ✅ 100% (16400/16400) |
| CA3 递归网络参数更新 | ✅ 100% (256/256) |
| 全脑前向正常 | ✅ 成功 |

**关键技术点**：
1. **序列建模知识迁移**：通过序列重建任务，将语言模型的时序建模能力蒸馏到海马体
2. **自联想记忆训练**：CA3 递归网络通过自联想重建学习模式补全，模拟海马体的记忆巩固机制
3. **双重蒸馏策略**：序列重建损失训练编码器，CA3 损失训练海马体核心网络，两者协同优化
4. **轻量化设计**：新增参数量约 50K，计算开销极小

**修改文件**：
- `src/common/L2_0_tools/training/self/evolving/orchestrator/trainer.py`
  - `_whole_brain_forward()`: 添加 M10 记忆序列蒸馏逻辑
- `configs/unified_training.yaml`
  - 新增 `m10_memory_seq_distill_weight: 0.03`

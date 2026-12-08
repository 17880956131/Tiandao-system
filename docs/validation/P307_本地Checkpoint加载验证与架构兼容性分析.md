# P307 本地Checkpoint加载验证与架构兼容性分析

> **创建时间**: 2026-09-15
> **状态**: 已完成验证
> **结论**: 旧checkpoint与当前模型架构不兼容，无法直接加载

---

## 一、验证背景

在P306系统启动验证中发现，系统启动时未加载任何语言区域的预训练checkpoint，导致语言模型perplexity高达5.7B（训练初期状态）。

项目中存在 `data/checkpoints/whole_brain_joint/components_20/` 目录，包含30个组件的checkpoint文件，总计约7GB。其中语言区域有4个分片，共约1.5GB。

## 二、Checkpoint文件清单

### 语言区域（component_00_language_region）

| 文件名 | 大小 |
|--------|------|
| component_00_language_region__part000.pt | 494.6 MB |
| component_00_language_region__part01.pt | 495.4 MB |
| component_00_language_region__part002.pt | 499.4 MB |
| component_00_language_region__part003.pt | 25.2 MB |
| **合计** | **1,514.6 MB** |

### 其他组件

| 组件 | 大小 |
|------|------|
| component_01_vision_region.pt | 30.7 MB |
| component_02_auditory_encoder.pt | 6.8 MB |
| component_03_recursive_consciousness_core.pt | 0.5 MB |
| component_05_jepa_world_model.pt | 1.5 MB |
| component_06_jepa_hierarchical_world_model.pt | 6 MB |
| component_11_multimodal_cognitive_matrix.pt | 8 MB |
| component_14_ttt_visual_encoder.pt | 3 MB |
| component_15_vision_generative_model.pt | 56.4 MB |
| component_16_video_encoder.pt | 3.8 MB |
| optimizer.pt | 196.3 MB |

## 三、架构兼容性分析

### 3.1 Checkpoint（旧架构）

- **总参数量**: 401,802,327 (401.8M)
- **参数数量**: 381个
- **架构特征**:
  - 24层 `core_encoder`（每层12个参数）
  - MoE层: `layers.moe.experts`（16个参数）
  - SNN脉冲神经网络: `snn.spiking_models`
  - 视觉编码器: `layers.vision_encoder`
  - 音频编码器: `layers.audio_encoder`
  - 参数名格式: `layers.core_encoder.20.fha._inner.W_Q.bias`

### 3.2 当前模型（新架构）

- **总参数量**: 405,015,064 (405.0M)
- **参数数量**: 231个
- **架构特征**:
  - 12层 `layers`（每层有W_Q/W_K/W_V等）
  - 认知层专家: `cognitive_layer.experts.0-3`（4个专家）
  - 意图头: `intent_head`
  - 阅读编码器: `intent_head.reading_encoder`
  - 参数名格式: `layers.6.gate_proj.weight`

### 3.3 兼容性对比

| 对比项 | 旧Checkpoint | 当前模型 | 兼容 |
|--------|-------------|---------|------|
| 总参数量 | 401.8M | 405.0M | ⚠️ 接近 |
| 层数 | 24层 | 12层 | ❌ 不同 |
| 参数名 | `layers.core_encoder.X.fha._inner.W_Q` | `layers.X.W_Q` | ❌ 完全不同 |
| MoE | `layers.moe.experts` | `cognitive_layer.experts` | ❌ 不同 |
| SNN | 有 | 无 | ❌ 不同 |
| 共同参数 | **0个** | - | ❌ 完全不兼容 |

## 四、验证结果

### 4.1 参数匹配测试

```
共同参数: 0
仅模型有: 231个
仅checkpoint有: 381个
```

**结论**: 无法直接加载，参数名完全不匹配。

### 4.2 推理测试

当前模型（未加载checkpoint）推理测试通过，输出正常。

## 五、原因分析

旧checkpoint是项目早期版本的模型架构，经过多次重构后：
1. **层数减半**: 24层 → 12层（可能是循环机制替代了深度堆叠）
2. **参数名重构**: `core_encoder.fha._inner` → 扁平化的 `layers`
3. **MoE架构变更**: `layers.moe.experts` → `cognitive_layer.experts`
4. **SNN移除**: 脉冲神经网络模块被移除或整合
5. **新增组件**: intent_head、reading_encoder等

## 六、建议方案

### 方案A: 保留旧checkpoint作为历史存档（推荐）

- 旧checkpoint移至 `data/checkpoints/archive/` 目录
- 记录架构版本信息
- 当前模型从零开始训练

### 方案B: 尝试部分参数映射（不推荐）

- 仅embedding层可能可以映射（如果词表相同）
- 但层数不同，Transformer层无法映射
- 工作量大，收益有限

### 方案C: 使用CrossArchitectureProjection做知识蒸馏（长期）

- 用旧模型作为教师，当前模型作为学生
- 通过知识蒸馏迁移语言能力
- 需要额外的训练时间和数据

## 七、第三方模型权重状态

| 模型 | 权重状态 | 系统使用 |
|------|---------|---------|
| qwen-1.5b-q4 | ❌ 空壳（仅manifest） | 未使用 |
| qwen-3b-q8 | ❌ 空壳（仅manifest） | 未使用 |
| stable-diffusion-v1-5 | ✅ 2.3GB | 未在主训练中使用 |
| yolo系列 | ✅ 5个版本 | 未在主训练中使用 |
| whisper (ggml-small) | ✅ 465MB | 未在主训练中使用 |

## 八、训练对齐状态

| 对齐机制 | 状态 |
|---------|------|
| CrossArchitectureProjection | ✅ 已实现（跨架构投影） |
| training_types.py对齐类型 | ✅ 已定义 |
| 实际执行训练对齐 | ❌ 未执行 |
| 第三方权重→本地参数扩散 | ❌ 未执行 |

## 九、下一步行动

1. **短期**: 当前模型继续从零训练，重点验证机制正确性
2. **中期**: 下载qwen实际权重，作为外部工具接入（不参与主训练）
3. **长期**: 考虑知识蒸馏方案，用第三方大模型提升语言能力

---

**验证脚本**: `tmp/p307_verify_checkpoint2.py`
**验证日志**: `tmp/p307_verify_checkpoint2.py` 输出

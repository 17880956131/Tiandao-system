# 天道系统核心架构

> ⚠️ **文档状态：需与最新架构规范对齐**
>
> 本文档的核心流程描述仍有效，但"主模型"的定义和架构理念已更新。
>
> **最新权威架构规范**请参阅：
> - 📄 [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) — 全脑认知意识模型架构规范
>
> **核心认知更新**：
> - ✅ 本文档"算法组件≠子系统"的澄清仍然正确
> - ✅ 本文档"模型-系统分离原则"仍然正确
> - 🔄 "认知意识矩阵"的定位已更新：它是**全脑模型的一个核心脑区**，不是主模型本身
> - 🔄 主模型 = **全脑认知意识模型（Whole Brain Model）**，包含所有129个组件
>
> 本文档后续将逐步更新以对齐新规范。

---

> **文档版本**：v2.1.0 | **更新日期**：2026-07-14
>
> **重要澄清**：算法组件≠子系统。所有神经网络模块都是**全脑认知意识模型**的一部分，
> 天网（Skynet）、天书（Tianshu）是与天道同级的独立系统。
> 详见 [CODE_WIKI.md](./CODE_WIKI.md) 第 2 章"模型-系统分离原则"。
>
> **全脑模型权威文档**：[WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md)

## 核心流程

```
虚拟屏
  ↓
多模态输入（三线认证机制）
  ↓
认知意识矩阵（核心处理）
  ↓
验证 + 模拟验证 + 世界模型
  ↓
多模态输出
  ↓
虚拟屏操作
```

## 核心原则

✅ **权重和参数数据是分离的**

## 核心文件（必须保留）

### 1. 虚拟屏相关
- （待识别）

### 2. 多模态输入输出（三线认证）
- `src/common/L4_1_models/cognitive/triple/line/verification.py` - 三线验证
- `src/common/L4_1_models/cognitive/bidirectional/verification/loop.py` - 双向验证循环

### 3. 认知意识矩阵（核心）
- `src/common/L4_1_models/cognitive/cognitive_matrix_*.py` - 认知矩阵系列
- `src/common/L4_1_models/matrix/variants/unified.py` - 统一入口（2026-08-21 路径修正：原 `cognitive/cognitive_matrix_unified.py` 为 deprecated stub 已删，真实落点为 `matrix/variants/unified.py` 的 `CognitiveMatrixUnified`）

### 4. 世界模型
- `src/common/L4_1_models/world_model/models/unified.py` - 统一世界模型

### 5. 多模态集成
- `src\common\L3_0_base\models_multimodal\multimodal_integration.py` - 多模态集成

## 认知矩阵文件说明

### 保留文件（核心功能）

| 文件 | 功能 | 状态 |
|------|------|------|
| `cognitive_matrix_feature_extraction.py` | 特征提取 | ✅ 保留 |
| `cognitive_matrix_frequency_features.py` | 频率特征 | ✅ 保留 |
| `cognitive_matrix_wave_processing.py` | 波动处理 | ✅ 保留 |
| `cognitive_matrix_spatio_temporal_processing.py` | 时空处理 | ✅ 保留 |
| `cognitive_matrix_representation_fusion.py` | 表示融合 | ✅ 保留 |
| `matrix/variants/unified.py` | 统一入口（2026-08-21 修正，原 cognitive_matrix_unified.py stub 已删） | ✅ 迁移保留 |

### 重复文件（需要处理）

- 其他类似功能的文件需要评估是否重复，保留最好的实现

## 核心流程之外的文件

### 分类定义

核心流程之外的文件分为两类：

#### 1. 基础功能模块
- SNN相关
- Transformer相关
- 强化学习相关
- 工具类

#### 2. 优化功能模块
- 各种注意力优化
- 各种矩阵优化变体
- 各种记忆优化变体
- 各种世界模型优化变体

### 处理规则

✅ **可以保留** - 有用的基础功能和优化  
✅ **可以扩展** - 优化核心流程  
❌ **删除重复** - 完全重复的功能要删除  
❌ **不删除所有** - 不要一次性删除所有文件

## 重复文件处理流程

1. **概念查重** - 使用工具检测重复
2. **评估保留** - 保留最好的实现
3. **删除重复** - 删除其他重复文件
4. **更新入口** - 在统一入口中保留访问

## 开发规则

详细规则请参考：
- `.trae/rules/personal_rules.md` - 个人开发规则
- `.trae/rules/CHECKLIST_IMPLEMENTATION.md` - 功能实现检查清单

## 工具使用

### 概念查重
```bash
python scripts/detect_similar_concepts.py --dir src/common/L4_1_models/cognitive --threshold 0.5
```

### 功能映射查询
```bash
python scripts/check_function_mapping.py -q "功能关键词"
python scripts/check_function_mapping.py -l
```

### 使用统一入口
```python
from tiandao.L4_1_models.cognitive import list_features, get_cognitive_matrix
list_features()
```

---

## 统一训练系统（v3.1 — 2026-06-26）

> **核心原则**: 整个主模型是一个整体，权重和训练状态必须统一累积，不允许分散。
> 详见: [TRAINING_SYSTEM.md](./TRAINING_SYSTEM.md)

> **重要澄清（v3.1，已于2026-07-25更新）**: 这里训练的不是"7个子系统"，而是**全脑
> 模型（WB-CCM）的 7 个早期可训练组件**（v3.1 视角，当时仅覆盖语言组件等少数模块）。
> 当前权威架构为：**主模型 = 全脑认知意识模型（WB-CCM）**，包含22脑区129组件，由
> `DynamicBrainAssembler` 装配；下方"7个组件"是历史最小子集，全脑统一训练应通过
> `WholeBrainTrainingEngine`（规划中）。
> SelfEvolvingOrchestrator 是训练管理器（类似 HuggingFace Trainer），不是"子系统编排器"。
> 所有算法组件本质上都是主模型架构的一部分，不是独立系统。

### 唯一训练架构

```
configs/unified_training.yaml (唯一权威配置)
  → phases: 4 阶段循环训练（core_language / perception / consciousness / knowledge）
  → components: 7 个主模型组件注册（model / bridge / vision_model / spiking_cnn / four_head_attention / universal_subspace / jepa_encoder）
  → optimizer: AdamW(base_lr=0.001, 各组件 lr_scale 独立)
  → scheduler: CosineAnnealingWarmRestarts

SelfEvolvingOrchestrator (唯一训练管理器)
  → _unified_init_optimizer() → 7 个 param_groups 统一 AdamW
  → train_step() → 6 个子 loss 加权求和 → 单一 backward
  → save_checkpoint() → data/self_evolving/tiandao_main.pt

UnifiedTrainingSystem (外观包装器)
  → 内部委托给 SelfEvolvingOrchestrator，不自行跑训练
```

### 7 个主模型组件统一训练（参数量 3,245,815）

> ⚠️ 注意：这是 7 个**主模型组件**（C2 级别），不是 7 个"子系统"（C4 级别）。
> 子系统只有 3 个：天道、天网、天书。

| 组件 | 类 | 参数量 | 训练内容 | 级别 |
|------|---|--------|---------|------|
| model | SelfAssemblingModel | 1,265,433 | 语言建模 loss | C2 组件 |
| bridge | TrainableConsciousnessBridge | 133,383 | Hilbert 指标预测 loss | C2 组件 |
| vision_model | GenerativeVisionEncoder | 754,307 | 视觉重建 + 跨模态对齐 | C2 组件 |
| spiking_cnn | SpikingCNN | 224,384 | 脉冲视觉恒等变换 loss | C2 组件 |
| four_head_attention | FourHeadAttention | 84,676 | 多头注意力恒等变换 loss | C2 组件 |
| universal_subspace | UniversalSubspace | 634,256 | 子空间压缩重建 loss | C2 组件 |
| jepa_encoder | JEPAEncoder | 149,376 | 世界模型预测 loss | C2 组件 |

### 统一 Checkpoint 格式

```python
# data/self_evolving/tiandao_main.pt
{
    "step": N,                         # 全局步数
    "modules": {                       # 7 个主模型组件完整 state_dict
        "model": {...},
        "bridge": {...},
        "vision_model": {...},
        "spiking_cnn": {...},
        "four_head_attention": {...},
        "universal_subspace": {...},
        "jepa_encoder": {...},
    },
    "optimizer_state_dict": {...},       # AdamW 完整状态
    "scheduler_state_dict": {...},      # CosineAnnealingWarmRestarts 状态
    "hilbert_state": {                 # Hilbert 意识空间完整状态
        "state_vector": complex128[dim],
        "concepts": [...],
        "dim": N,
    }
}
```

### 验证命令

```bash
# 验证 7 个主模型组件全部同步更新
python scripts/test_unified_training.py

# 验证 checkpoint 完整性
python -c "
import torch
ckpt = torch.load('data/self_evolving/tiandao_main.pt',
                  map_location='cpu', weights_only=False)
assert len(ckpt['modules']) == 7
assert 'scheduler_state_dict' in ckpt
assert 'hilbert_state' in ckpt
print('✅ 完整通过')
"
```

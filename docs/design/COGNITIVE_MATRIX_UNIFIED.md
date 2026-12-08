# 认知矩阵统一入口

> ⚠️ **定位更新：认知矩阵是全脑模型的核心脑区，不是主模型**
>
> 本文档描述的认知矩阵相关组件，是**全脑认知意识模型**的一个核心脑区（前额叶认知区）的组成部分，不是主模型本身。
>
> **主模型权威文档**请参阅：
> - 📄 [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) — 全脑认知意识模型架构规范
>
> **定位澄清**：
> - ❌ 旧认知：认知矩阵是"真正的主模型"，其他组件是它的编解码器
> - ✅ 新认知：认知矩阵是全脑模型的**高级认知推理脑区**，负责逻辑推理、决策规划、工作记忆等功能
> - ✅ 主模型 = 整个全脑（22个脑区、129个组件 + 意识空间）
>
> 本文档的功能列举和使用方式仍然有效，但请在"全脑一体"的框架下理解认知矩阵的定位。

---

> **版本**: v1.2 · 2026-07-14
> **关联文档**: [TRINITY_ARCHITECTURE_MIGRATION_PLAN.md](./TRINITY_ARCHITECTURE_MIGRATION_PLAN.md)
> **权威架构**: [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md)

> ⚠️ **v1.1 路径同步说明**：自三才四层架构迁移（v2.1，2026-07-07）起，原 `src/tiandao/L4_1_models/cognitive/` 实际落位为 **`src/common/L4_1_models/cognitive/`**（tiandao 仅为薄壳重导出）。本文件下述所有路径以 `common/` 为准。
>
> ⚠️ **v1.2 定位更新**：认知矩阵是全脑模型的一个核心脑区，不是主模型。详见文档头部说明。

## 概述

这是一个**不删除现有文件**的方案，而是创建一个统一入口来聚合所有认知矩阵相关的功能，方便组合使用。

## 文件说明

### 核心文件

- `src/common/L4_1_models/matrix/variants/unified.py` - 统一入口类（2026-08-21 路径修正：原 `cognitive/cognitive_matrix_unified.py` 为 deprecated stub 已删，真实落点为 `matrix/variants/unified.py` 的 `CognitiveMatrixUnified`）
- `src/common/L4_1_models/cognitive/__init__.py` - 包导出文件
- `examples/cognitive_matrix_example.py` - 使用示例

### 魂层薄壳（v1.1 新增）

- `src/whole_brain/core/__init__.py` - 魂层薄壳，物理实现仍在 `common/`

### 现有文件保持不变

所有现有的 `cognitive_matrix_*.py`、`recursive_cognition*.py`、`target_matrix*.py` 文件都**不删除**，继续存在。

## 使用方式

### 方式1：快速列出所有功能

```python
from common.L4_1_models.cognitive import list_features
list_features()
```

### 方式2：获取统一实例

```python
from common.L4_1_models.cognitive import get_cognitive_matrix

cm = get_cognitive_matrix()

# 获取某个模块
module = cm.get_module("cognitive_matrix_feature_extraction")

# 获取某个类
cls = cm.get_class("recursive_cognition.RecursiveConsciousnessCore")

# 获取某个函数
func = cm.get_function("cognitive_matrix_feature_extraction.extract_spatio_temporal_info")
```

### 方式3：直接导入（推荐）

```python
# 直接导入需要的模块
from common.L4_1_models.cognitive import (
    cognitive_matrix_feature_extraction,
    cognitive_matrix_frequency_features,
    cognitive_matrix_wave_processing,
    recursive_cognition
)

# 组合使用
data = ...
features = cognitive_matrix_feature_extraction.extract_visual_features(data)
freq = cognitive_matrix_frequency_features.extract_frequency_features(features)
```

### 方式4：魂层入口（推荐 v1.1）

```python
# 通过魂层薄壳导入（与 AGENT_RULES 规则 9"魂不碰体"一致）
from whole_brain import CognitiveMatrixCore, MatrixState
```

## 已发现的功能

### 模块 (14个)

- `cognitive_matrix_feature_extraction` - 特征提取
- `cognitive_matrix_frequency_features` - 频率特征
- `cognitive_matrix_initialization` - 初始化
- `cognitive_matrix_knowledge_queries` - 知识查询
- `cognitive_matrix_model_interaction` - 模型交互
- `cognitive_matrix_orchestrator` - 编排器
- `cognitive_matrix_processing_flows` - 处理流程
- `recursive_cognition` - 递归认知
- `recursive_cognition_cores` - 递归认知核心
- `recursive_cognition_memory` - 递归认知记忆
- `recursive_cognition_states` - 递归认知状态
- `target_matrix_tracker_image_enhancer` - 图像增强
- `target_matrix_tracker_matrix_tracking_core` - 矩阵追踪核心
- `target_matrix_tracker_target_matrix_tracker` - 目标矩阵追踪

### 类 (11个)

- `RecursiveConsciousnessCore` - 递归意识核心
- `CognitiveCore` - 认知核心
- `DriveCore` - 驱动核心
- `EmbodiedCore` - 具身核心
- `MetaCore` - 元认知核心
- `MemorySystem` - 记忆系统
- 等等...

### 函数 (27个)

- `extract_spatio_temporal_info` - 提取时空信息
- `extract_frequency_features` - 提取频率特征
- `knowledge_graph_lookup` - 知识图查询
- 等等...

## 设计理念

### 1. 不删除现有文件
所有已有的实现都保持不变，继续可用。

### 2. 提供统一入口
通过 `CognitiveMatrixUnified` 类来聚合所有功能，方便查找和使用。

### 3. 支持组合使用
可以根据需要导入和组合不同的功能模块。

### 4. 不使用Git
不依赖版本控制，所有文件都在文件系统中。

## 优势

✅ **无需重构** - 现有代码不动  
✅ **易于发现** - 可以列出所有功能  
✅ **灵活组合** - 根据需要选择使用  
✅ **渐进改进** - 有新功能直接添加即可  

## 下一步

- 实际使用中如果发现某个模块特别好用，可以重点完善
- 如果某个功能被证明更好用，可以逐步引导大家使用那个
- 保持所有实现可用，根据需求选择

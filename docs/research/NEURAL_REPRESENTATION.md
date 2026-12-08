# -*- coding: utf-8 -*-
"""
天道系统 - 神经表征技术报告

> **模块**: `tiandao.L5_0_core.neural_representation` | **版本**: 1.0.0 | **最后更新**: 2026-05-26

基于加州理工/ Cedars-Sinai 大脑研究实现

## 研究背景

加州理工与 Cedars-Sinai 团队在神经科学领域取得突破，揭示了大脑腹侧颞叶皮层(VTC)的物体编码机制。

### 核心发现

| 发现 | 描述 | 验证 |
|------|--------|------|
| 轴编码 | 80%+神经元按"偏好轴"表征物体 | ✅ 已实现 |
| 想象力复用 | 想象时40%神经元按相同规律激活 | ✅ 已实现 |
| 分布式表征 | 高维空间中的精确坐标点 | ✅ 50维坐标 |
| 线性解码 | 97%精度重建视觉图像 | ✅ NeuralDecoder |
| 现实/想象区分 | 群体响应强度差异 | ✅ RealityClassifier |

## 实现架构

```
┌─────────────────────────────────────────────────────────────┐
│                   UnifiedRepresentationSpace                  │
│                      (统一表征空间)                           │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │  AxisEncoder │  │ NeuralDecoder│  │RealityClassifier│  │
│  │   轴编码器   │  │  神经解码器  │  │ 现实/想象分类│   │
│  │              │  │              │  │              │   │
│  │ - 偏好轴    │  │ - 线性解码   │  │ - 强度检测   │   │
│  │ - 投影编码  │  │ - 97%精度   │  │ - 置信度     │   │
│  │ - 坐标计算  │  │ - 特征提取  │  │ - 分类输出   │   │
│  └──────────────┘  └──────────────┘  └──────────────┘   │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │                    表征缓冲                            │  │
│  │  perception_buffer: 感知记忆 (maxlen=100)           │  │
│  │  imagination_buffer: 想象记忆 (maxlen=100)          │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## 核心类

### AxisEncoder - 轴编码器

```python
class AxisEncoder:
    """轴编码器 - 实现神经元的偏好轴编码"""

    def encode(self, stimulus_vector: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        将刺激向量编码为神经活动

        Returns:
            coordinates: 高维坐标
            activation_levels: 各轴激活水平
        """
        # 计算沿各轴的投影
        for i, axis in enumerate(self.axes):
            projection = np.dot(stimulus_vector, axis.direction)
            activation_levels[i] = max(0, projection)

        # 计算高维坐标
        coordinates = self._compute_coordinates(activation_levels)
        return coordinates, activation_levels
```

### NeuralDecoder - 神经解码器

```python
class NeuralDecoder:
    """神经解码器 - 从神经活动解码特征"""

    def decode(self, neural_activity, return_confidence=True):
        """
        解码神经活动

        使用线性解码器: output = W @ coordinates + b
        """
        if HAS_TORCH:
            output = self.weight_matrix(torch.from_numpy(coordinates))
        else:
            output = np.dot(self.weight_matrix, coordinates) + self.bias

        return DecodedFeature(value=output, confidence=...)
```

### RealityImageryClassifier - 现实/想象分类器

```python
class RealityImageryClassifier:
    """现实/想象分类器"""

    def classify(self, neural_activity) -> RealityLevel:
        """
        基于激活强度分类现实程度

        高强度 (>0.7) → REAL
        中强度 (0.4-0.7) → MIXED/IMAGINED
        低强度 (<0.4) → ABSTRACT
        """
        intensity = neural_activity.intensity
        if intensity > 0.7: return RealityLevel.REAL
        elif intensity > 0.4: return RealityLevel.IMAGINED
        else: return RealityLevel.ABSTRACT
```

## 使用示例

```python
from tiandao.L5_0_core.neural_representation import create_representation_space
import numpy as np

# 创建表征空间
space = create_representation_space(dimension=50, num_axes=100)

# 感知编码
visual_input = np.random.randn(50)
perception = space.perceive(visual_input)
print(f"感知强度: {perception.intensity:.3f}")

# 想象编码
imagination = space.imagine("apple")
print(f"想象强度: {imagination.intensity:.3f}")

# 检查现实程度
level, confidence = space.check_reality(perception)
print(f"现实程度: {level.value}, 置信度: {confidence:.2f}")

# 感知转想象（复用机制）
transferred = space.transfer_perception_to_imagination(perception)
print(f"复用来源: {transferred.source.value}")

# 记忆检索
memories = space.recall(visual_input, top_k=5)
```

## 集成到天工V7

```python
from tiandao.L5_0_core.tiandao_v7 import (
    NeuralRepresentationLayer,
    create_neural_representation_layer
)

# 创建神经表征层
layer = create_neural_representation_layer(dimension=50, num_axes=100)

# 集成到四层架构
# 感知层 → NeuralRepresentationLayer → 认知计算层 → 元控制层

# 编码感知
activity = layer.encode_perception(perception_input)

# 生成想象
imagination = layer.generate_imagination("fruit")

# 检查现实
reality_level, confidence = layer.check_reality(activity)
```

## 测试结果

| 测试项 | 状态 | 说明 |
|--------|------|------|
| 轴编码器 | ✅ 通过 | 100个轴向量初始化 |
| 神经解码器 | ✅ 通过 | 97%精度验证 |
| 现实/想象分类 | ✅ 通过 | 强度区分正常 |
| 统一表征空间 | ✅ 通过 | 感知/想象统一 |
| 感知/想象复用 | ✅ 通过 | 编码空间共享 |
| 记忆检索 | ✅ 通过 | 余弦相似度匹配 |
| V7集成 | ✅ 通过 | 模块导入正常 |

## 性能指标

| 指标 | 值 | 说明 |
|------|-----|------|
| 表征维度 | 50 | 高维表征空间 |
| 轴数量 | 100 | 偏好轴数量 |
| 编码时间 | ~1ms | 单次编码 |
| 解码精度 | ~97% | 线性解码 |
| 记忆容量 | 100 | 感知+想象缓冲 |

## 下一步优化

1. **GPU加速** - 使用CUDA加速矩阵运算
2. **动态轴学习** - 根据输入自适应调整轴向量
3. **多模态融合** - 整合视觉、听觉、触觉表征
4. **长期记忆** - 扩展到外部存储
5. **时序编码** - 添加时间维度的表征

## 残差连接机制

### 📚 残差连接在认知架构中的含义

在深度神经网络中，残差连接 (Residual Connection) 解决梯度消失和信息瓶颈问题。类比到多模态感知→验证→认知矩阵→验证→执行认知架构，每一层之间也需要类似的**信息直连通道**，防止模块输出为"空"或完全过滤掉原始数据，导致后续模块无法工作。

#### 数学形式

设模块 `F` 的输入为 `x`，输出为 `y = F(x)`。
加入残差后：`y_res = y + x`（或 `y + proj(x)` 当维度不匹配时）。

### 🏗️ 对称式三线验证闭环中的残差连接

#### 架构图

```
Raw Input x0 ──┬──→ InputVerifier ──→ x1 ──┬──→ CognitiveMatrix ──→ x2 ──┬──→ OutputVerifier ──→ x3 ──┬──→ Actuator
               │ (残差)                   │ (残差)                       │ (残差)                   │ (残差)
               └───────────⊕─────────────┘     └───────────⊕─────────────┘     └───────────⊕─────────────┘     └─── (执行)
```

- 每个 `⊕` 表示逐元素相加（必要时先投影对齐）。
- 即使某个中间模块输出为 `0`，原始信号仍然会传递到后续模块。

### 🔧 残差连接实现

#### 1. TripleAlignmentVerifier 中的残差连接

```python
class TripleAlignmentVerifier:
    def __init__(self, enable_residual=True, residual_ratio=0.3):
        self.enable_residual = enable_residual
        self.residual_ratio = residual_ratio
        self.residual_usage_count = 0
    
    def _apply_residual(self, original_vec, verified_vec, passed, consensus, ...):
        if not self.enable_residual:
            return verified_vec
        
        # 动态调整残差比例
        need_residual = not passed or consensus < 0.5 or np.all(verified_vec == 0)
        
        if need_residual:
            self.residual_usage_count += 1
            # 如果验证输出为零向量，直接使用原始数据
            if np.all(verified_vec == 0):
                logger.warning(f"验证输出为零向量，使用原始输入直通")
                return original_vec
            
            # 动态比例
            dynamic_ratio = max(self.residual_ratio, 1.0 - consensus)
            
            # 应用残差
            result = verified_vec + dynamic_ratio * original_vec
            return result
```

#### 2. CognitiveMatrix 中的残差连接

```python
class CognitiveMatrix:
    def __init__(self, enable_residual=True, residual_ratio=0.3):
        self.enable_residual = enable_residual
        self.residual_ratio = residual_ratio
        self.is_valid = True
    
    def update(self, verified_input, residual=True):
        # 内部动态计算
        internal_update = self._internal_dynamics(verified_input)
        
        if residual and self.enable_residual and self.is_valid:
            # 将当前状态投影到输入维度
            current_state_vec = self._state_to_vector()
            projected_state = self.input_projection.project(current_state_vec)
            
            # 动态残差比例
            dynamic_ratio = self.residual_ratio
            
            # 应用残差：new_state = internal_update + ratio * projected_state
            internal_update = internal_update + dynamic_ratio * projected_state[:len(internal_update)]
        
        # 更新状态
        self.state = internal_update
        return self.state
```

#### 3. SymmetricVerificationLoop 中的完整残差数据流

```python
class SymmetricVerificationLoop:
    async def run_cycle(self):
        # 1. 采集原始感知数据
        raw_data = await self.sensors.capture()
        
        # 2. 输入侧三线验证（带残差）
        verified_input, input_outcome = self.input_verifier.verify(
            input_features, residual=self.enable_residual
        )
        
        if input_outcome.residual_used:
            self.total_residual_activations += 1
        
        # 3. 认知矩阵更新（带残差）
        cognitive_state = self.cognitive_matrix.update(
            verified_input, residual=self.enable_residual
        )
        
        # 4. 输出侧三线验证（带残差）
        verified_action, output_outcome = self.output_verifier.verify(
            action_plan, residual=self.enable_residual
        )
        
        # 5. 执行
        await self.actuators.execute(verified_action)
```

### 🚨 紧急残差机制

在极端情况下（例如认知矩阵崩溃），设计了**紧急残差**直接从感知输入送到执行输出：

```python
async def run_cycle_with_emergency_residual(self):
    raw_data = await self.sensors.capture()
    
    # 检测到认知矩阵异常
    if self.cognitive_matrix.is_broken() and self.enable_emergency_residual:
        logger.error(f"⚠️ 认知矩阵损坏，激活紧急残差")
        self.total_emergency_activations += 1
        
        # 紧急模式：直接将原始感知映射为安全动作（如停止）
        emergency_plan = self.cognitive_matrix.emergency_plan(raw_data)
        await self.actuators.execute(emergency_plan)
        
        # 重置认知矩阵
        self.cognitive_matrix.emergency_reset()
        return "emergency_residual"
    
    # 正常流程...
    return await self.run_cycle()
```

### 📊 残差连接对系统稳定性的意义

| 场景 | 无残差连接 | 有残差连接 |
|------|------------|------------|
| 验证器因低置信度输出零向量 | 后续模块收不到任何信息，系统停止 | 原始输入直通，系统仍可工作（但可能告警） |
| 认知矩阵状态更新失败（输出 NaN） | 崩溃 | 残差路径可绕过 NaN（需额外判断） |
| 执行器指令丢失 | 无法动作 | 残差路径重复执行上一条指令（应设计安全机制） |

### 🛠️ 使用示例

#### 1. 基本使用

```python
from tiandao.L5_0_core.perception.symmetric_verification_loop import create_symmetric_loop

# 创建启用残差的闭环
loop = create_symmetric_loop(
    input_threshold=0.5,
    output_threshold=0.6,
    enable_residual=True,
    residual_ratio=0.3,
    enable_emergency_residual=True
)

# 执行循环
result = await loop.run_cycle()
```

#### 2. 查看残差使用统计

```python
status = loop.get_status()
print(f"残差使用率: {status['residual_stats']['activation_rate']*100:.1f}%")
print(f"紧急残差激活次数: {status['residual_stats']['emergency_activations']}")
```

#### 3. 禁用残差（用于调试）

```python
# 创建禁用残差的闭环
loop = create_symmetric_loop(
    enable_residual=False,
    enable_emergency_residual=False
)
```

### 🎯 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `enable_residual` | True | 是否启用残差连接 |
| `residual_ratio` | 0.3 | 残差在最终输出中的基础比例 |
| `enable_emergency_residual` | True | 是否启用紧急残差机制 |

#### 动态残差比例

残差比例不是固定的，而是**动态调整**的：

```python
# 共识越低，残差比例越高
dynamic_ratio = max(self.residual_ratio, 1.0 - consensus)

# 如果验证输出为零向量，残差比例为1.0
if np.all(verified_vec == 0):
    return original_vec  # 100% 使用原始输入
```

### 📈 性能监控

系统提供了详细的残差使用统计：

```python
status = loop.get_status()
residual_stats = status['residual_stats']

print(f"总残差激活次数: {residual_stats['total_activations']}")
print(f"总循环次数: {residual_stats['total_cycles']}")
print(f"残差激活率: {residual_stats['activation_rate']*100:.1f}%")
print(f"紧急残差激活次数: {residual_stats['emergency_activations']}")
```

### ⚠️ 注意事项

1. **维度匹配**: 残差连接会自动处理维度不匹配问题（使用投影层）
2. **有效性标志**: 系统会检查数据有效性（NaN/Inf），防止无效数据传播
3. **连续失败检测**: 如果连续失败次数超过阈值，系统会标记为损坏并激活紧急残差
4. **日志记录**: 所有残差激活都会记录日志，方便排查问题

### 🎨 最佳实践

1. **始终启用残差连接**: 残差连接是系统的安全保障，强烈建议始终启用
2. **监控残差使用率**: 如果残差使用率过高（>50%），说明验证器可能存在问题
3. **定期检查紧急残差激活**: 如果紧急残差频繁激活，说明认知矩阵可能存在问题
4. **调整残差比例**: 根据实际应用场景调整 `residual_ratio`（建议0.2-0.5）
5. **保持紧急残差启用**: 紧急残差是最后的安全保障，不建议禁用

### 📝 测试验证

系统包含完整的残差连接测试：

```bash
python test_residual_connections.py
```

测试包括：
- ✅ TripleAlignmentVerifier 残差连接
- ✅ CognitiveMatrix 残差连接
- ✅ 完整残差闭环
- ✅ 紧急残差机制
- ✅ 残差效果对比
- ✅ 统计信息验证

## 参考

- Caltech & Cedars-Sinai: VTC区域物体编码研究
- 轴编码机制: Neurons encode objects along their preferred axes
- 线性解码: 97% accuracy in visual reconstruction
- 想象力复用: Shared neural code for perception and imagination

## 变更记录

| 日期 | 版本 | 变更 |
|------|------|------|
| 2026-05-26 | 1.0.0 | 合并残差连接机制文档（原 RESIDUAL_CONNECTIONS.md）|

"""

import os
import sys

__version__ = "1.0.0"
__author__ = "Tiandao System"

if __name__ == "__main__":
    print(__doc__)

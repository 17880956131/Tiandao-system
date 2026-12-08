# 轻量级认知系统 (Lightweight Cognitive System)

## 概述

轻量级认知系统是天道系统的一个完全独立的、不依赖任何预训练模型的认知处理模块。它使用传统的计算机视觉和机器学习技术，通过合成数据和自监督学习来实现认知功能。

## 核心特性

- ✅ **零依赖**: 不依赖任何预训练模型或外部API
- ✅ **轻量级**: 代码简洁，资源消耗低
- ✅ **自监督学习**: 使用合成数据进行训练
- ✅ **传统计算机视觉**: 基于OpenCV和NumPy实现
- ✅ **模块化设计**: 各个组件可以独立使用
- ✅ **易于扩展**: 添加新功能非常简单

## 核心组件

### 1. TraditionalVision (传统视觉特征提取)

不使用深度学习，而是利用传统计算机视觉技术提取特征：
- 颜色直方图
- 边缘检测
- 关键点特征
- 纹理统计

### 2. OpticalFlow (光流计算)

计算帧间的运动信息：
- Farneback光流算法
- 简单帧差作为备选方案
- 降采样处理

### 3. LightweightKnowledgeBase (轻量级知识库)

基于向量相似度的内存数据库：
- 向量存储和检索
- 余弦相似度计算
- 元数据支持
- 限制容量的FIFO策略

### 4. OnlineLearner (在线学习器)

使用Hebbian学习和动量更新：
- 两层神经网络
- 奖励调制的权重更新
- 动量优化
- 权重归一化

### 5. SyntheticDataGenerator (合成数据生成器)

生成训练数据，无需真实数据：
- 基本几何形状（圆、方、三角、矩形）
- 多种颜色
- 运动序列生成

### 6. SelfSupervisedTrainer (自监督训练器)

使用一致性损失进行训练：
- 时间一致性
- 运动一致性
- 状态稳定性

### 7. LightweightCognitiveSystem (轻量级认知系统)

集成所有组件的主系统：
- 统一处理接口
- 认知状态管理
- 在线学习支持
- 统计信息收集

## 快速开始

### 基本使用

```python
from tiandao.L4_1_models.cognitive import LightweightCognitiveSystem, SyntheticDataGenerator

# 创建系统
system = LightweightCognitiveSystem()

# 创建数据生成器
data_gen = SyntheticDataGenerator()

# 生成并处理数据
frame, label = data_gen.generate_frame()
result = system.process(frame)

# 查看结果
print(f"特征维度: {result.features.shape}")
print(f"最相似: {result.knowledge[0]}")
```

### 自监督学习

```python
# 训练系统
system.train_self_supervised(steps=1000, verbose=True)

# 测试系统
for i in range(10):
    frame, label = data_gen.generate_frame()
    result = system.process(frame)
    print(f"处理时间: {result.processing_time_ms}ms")
```

### 自定义配置

```python
system = LightweightCognitiveSystem(config={
    'kb_dimension': 256,        # 知识库向量维度
    'max_kb_entries': 1000,     # 最大知识条目
    'input_dim': 65,            # 输入维度
    'output_dim': 64,           # 输出维度
    'state_shape': (4, 32, 32, 32)  # 认知状态形状
})
```

## 运行演示

### 基本演示

```bash
python examples/lightweight_cognitive_demo.py
```

### 神经元生命周期测试

```bash
python examples/test_lifecycle_management.py
```

## 架构设计

### 处理流程

```
输入图像 → [特征提取] → [运动感知] → [知识库查询] → [状态更新] → [在线学习]
         ↓
    处理结果（特征、运动、知识、状态）
```

### 状态表示

认知状态是一个4维张量：`(channels, height, width, depth)`，默认为`(4, 32, 32, 32)`。

## 与其他系统的集成

### 与SNN的集成

轻量级认知系统可以与SNN（脉冲神经网络）系统无缝集成：

```python
from tiandao.L4_1_models.snn import LifecycleAwareSNN

# 创建SNN
snn = LifecycleAwareSNN(layer_dims=[128, 64, 10])

# 使用轻量级系统的特征作为SNN的输入
frame, _ = data_gen.generate_frame()
features = system.vision.extract(frame)
result = snn.forward_with_cellular(features)
```

### 与认知矩阵的集成

可以将轻量级系统的输出接入到更复杂的认知矩阵系统中。

## 扩展指南

### 添加新的特征提取器

```python
class MyVisionExtractor(TraditionalVision):
    def __init__(self):
        super().__init__()
    
    def extract(self, frame):
        # 你的特征提取逻辑
        features = super().extract(frame)
        # 添加你的特征
        my_feature = compute_my_feature(frame)
        return np.concatenate([features, [my_feature]])
```

### 添加新的学习规则

```python
class MyLearner(OnlineLearner):
    def update(self, state, reward=0.0):
        # 你的学习规则
        pass
```

## 性能特征

- **处理速度**: ~10-50ms/帧（取决于硬件）
- **内存占用**: <100MB
- **训练速度**: ~1000步/分钟
- **无外部依赖**: 只需要NumPy，可选OpenCV

## 适用场景

1. **资源受限设备**: 边缘设备、嵌入式系统
2. **离线环境**: 没有网络连接的场景
3. **教育用途**: 学习认知系统的工作原理
4. **快速原型**: 快速验证想法
5. **隐私敏感**: 不需要上传数据到云端

## 未来计划

- [ ] 添加更多传统视觉特征
- [ ] 集成到完整的天道认知系统
- [ ] 添加强化学习能力
- [ ] 支持更多类型的合成数据
- [ ] 优化性能和内存使用

## 贡献

欢迎提交Issue和Pull Request！

## 许可证

MIT License
